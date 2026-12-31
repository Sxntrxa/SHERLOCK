use bevy::math::{Vec2, Vec3};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;

pub const HAND_CONNECTIONS: [(usize, usize); 21] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
];

pub const YUNET_FILE: &str = "face_detection_yunet_2023mar.onnx";
pub const PALM_FILE: &str = "palm_detection_mediapipe_2023feb.onnx";
pub const HANDPOSE_FILE: &str = "handpose_estimation_mediapipe_2023feb.onnx";

const PALM_INPUT_SIZE: usize = 192;
const HAND_INPUT_SIZE: usize = 224;
const PALM_SCORE_THRESHOLD: f32 = 0.50;
const PALM_NMS_THRESHOLD: f32 = 0.30;
const HAND_CONF_THRESHOLD: f32 = 0.55;
const FACE_SCORE_THRESHOLD: f32 = 0.60;

#[derive(Debug, Clone, Copy)]
pub struct FaceOverlay {
    pub nose: Vec2,
    pub left_eye: Vec2,
    pub right_eye: Vec2,
    pub bbox: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct OnnxInferenceOutput {
    pub face: Option<FaceOverlay>,
    pub head_offset: Option<Vec3>,
    pub hands: Vec<[[f32; 2]; 21]>,
}

#[derive(Debug, Clone)]
struct PalmDetection {
    bbox: [f32; 4],
    landmarks: [[f32; 2]; 7],
    score: f32,
}

pub struct OnnxVisionPipeline {
    _env: Environment,
    face_session: Option<Session>,
    face_input_w: usize,
    face_input_h: usize,
    palm_session: Option<Session>,
    hand_session: Option<Session>,
    palm_anchors: Vec<[f32; 2]>,
    face_buf: Vec<f32>,
    palm_buf: Vec<f32>,
    hand_buf: Vec<f32>,
}

impl OnnxVisionPipeline {
    pub fn try_load(model_dir: &Path) -> Result<Self, String> {
        let face_path = model_dir.join(YUNET_FILE);
        let palm_path = model_dir.join(PALM_FILE);
        let hand_path = model_dir.join(HANDPOSE_FILE);

        let mut missing = Vec::new();
        if !face_path.is_file() {
            missing.push(YUNET_FILE);
        }
        if !palm_path.is_file() {
            missing.push(PALM_FILE);
        }
        if !hand_path.is_file() {
            missing.push(HANDPOSE_FILE);
        }

        if missing.len() == 3 {
            return Err(format!(
                "ONNX models missing in {}. Run ./scripts/download_models.sh.",
                model_dir.display()
            ));
        }

        let env = ort::init()
            .with_name("sherlock-vision")
            .build()
            .map_err(|e| format!("ONNX Runtime init failed: {e}"))?;

        let face_session = if face_path.is_file() {
            Some(build_session(&env, &face_path)?)
        } else {
            None
        };
        let palm_session = if palm_path.is_file() {
            Some(build_session(&env, &palm_path)?)
        } else {
            None
        };
        let hand_session = if hand_path.is_file() {
            Some(build_session(&env, &hand_path)?)
        } else {
            None
        };

        // face_detection_yunet_2023mar.onnx uses static NCHW [1, 3, 640, 640]; top-left pad 640x480 directly.
        let (face_input_w, face_input_h) = (640usize, 640usize);

        Ok(Self {
            _env: env,
            face_session,
            face_input_w,
            face_input_h,
            palm_session,
            hand_session,
            palm_anchors: generate_palm_anchors(),
            face_buf: vec![0.0; 3 * face_input_w * face_input_h],
            palm_buf: vec![0.0; PALM_INPUT_SIZE * PALM_INPUT_SIZE * 3],
            hand_buf: vec![0.0; HAND_INPUT_SIZE * HAND_INPUT_SIZE * 3],
        })
    }

    pub fn has_hands(&self) -> bool {
        self.palm_session.is_some() && self.hand_session.is_some()
    }

    pub fn has_face(&self) -> bool {
        self.face_session.is_some()
    }

    pub fn infer(&mut self, rgba: &[u8], width: usize, height: usize) -> OnnxInferenceOutput {
        let (face, head_offset) = self.run_face(rgba, width, height);
        let hands = self.run_hands(rgba, width, height);
        OnnxInferenceOutput {
            face,
            head_offset,
            hands,
        }
    }

    #[cfg(test)]
    fn smoke_verify_all_sessions(&mut self, rgba: &[u8], width: usize, height: usize) -> (bool, bool, bool) {
        let face_ok = if let Some(session) = self.face_session.as_mut() {
            let input = TensorRef::from_array_view((
                [1usize, 3, self.face_input_h, self.face_input_w],
                self.face_buf.as_slice(),
            ));
            match input.and_then(|t| session.run(ort::inputs![t])) {
                Ok(out) => out.get("cls_8").is_some() && out.get("kps_8").is_some(),
                Err(e) => {
                    eprintln!("YuNet run error: {e}");
                    false
                }
            }
        } else {
            false
        };

        let palm_ok = if let Some(session) = self.palm_session.as_mut() {
            let input = TensorRef::from_array_view((
                [1usize, PALM_INPUT_SIZE, PALM_INPUT_SIZE, 3],
                self.palm_buf.as_slice(),
            ));
            match input.and_then(|t| session.run(ort::inputs![t])) {
                Ok(out) => out.len() >= 2,
                Err(e) => {
                    eprintln!("Palm run error: {e}");
                    false
                }
            }
        } else {
            false
        };

        let hand_ok = if let Some(session) = self.hand_session.as_mut() {
            let input = TensorRef::from_array_view((
                [1usize, HAND_INPUT_SIZE, HAND_INPUT_SIZE, 3],
                self.hand_buf.as_slice(),
            ));
            match input.and_then(|t| session.run(ort::inputs![t])) {
                Ok(out) => out.len() >= 2,
                Err(e) => {
                    eprintln!("HandPose run error: {e}");
                    false
                }
            }
        } else {
            false
        };

        let _ = self.infer(rgba, width, height);
        (face_ok, palm_ok, hand_ok)
    }

    fn run_face(&mut self, rgba: &[u8], width: usize, height: usize) -> (Option<FaceOverlay>, Option<Vec3>) {
        let Some(session) = self.face_session.as_mut() else {
            return (None, None);
        };

        let in_w = self.face_input_w;
        let in_h = self.face_input_h;
        let plane = in_w * in_h;

        // YuNet consumes NCHW BGR floats in 0..255; fit preserving aspect ratio into top-left of 640x640.
        let scale = (in_w as f32 / width as f32).min(in_h as f32 / height as f32);
        let copy_w = ((width as f32 * scale).round() as usize).min(in_w);
        let copy_h = ((height as f32 * scale).round() as usize).min(in_h);

        self.face_buf.fill(0.0);
        if copy_w == width && copy_h == height {
            for y in 0..height {
                let src_row = y * width * 4;
                let dst_row = y * in_w;
                for x in 0..width {
                    let s = src_row + x * 4;
                    let d = dst_row + x;
                    self.face_buf[d] = rgba[s + 2] as f32;
                    self.face_buf[plane + d] = rgba[s + 1] as f32;
                    self.face_buf[2 * plane + d] = rgba[s] as f32;
                }
            }
        } else {
            for y in 0..copy_h {
                let src_y = ((y as f32 + 0.5) / scale).min((height - 1) as f32);
                let dst_row = y * in_w;
                for x in 0..copy_w {
                    let src_x = ((x as f32 + 0.5) / scale).min((width - 1) as f32);
                    let [r, g, b] = sample_rgb_bilinear(rgba, width, height, src_x, src_y);
                    let d = dst_row + x;
                    self.face_buf[d] = b;
                    self.face_buf[plane + d] = g;
                    self.face_buf[2 * plane + d] = r;
                }
            }
        }

        let Ok(input) = TensorRef::from_array_view(([1usize, 3, in_h, in_w], self.face_buf.as_slice()))
        else {
            return (None, None);
        };

        let Ok(outputs) = session.run(ort::inputs![input]) else {
            return (None, None);
        };

        let norm_w = copy_w.max(1) as f32;
        let norm_h = copy_h.max(1) as f32;
        let mut best_score = FACE_SCORE_THRESHOLD;
        let mut best_face: Option<FaceOverlay> = None;

        for stride in [8usize, 16, 32] {
            let cls_name = format!("cls_{stride}");
            let obj_name = format!("obj_{stride}");
            let bbox_name = format!("bbox_{stride}");
            let kps_name = format!("kps_{stride}");

            let (Some(cls_v), Some(obj_v), Some(bbox_v), Some(kps_v)) = (
                outputs.get(cls_name.as_str()),
                outputs.get(obj_name.as_str()),
                outputs.get(bbox_name.as_str()),
                outputs.get(kps_name.as_str()),
            ) else {
                continue;
            };

            let (Ok((_, cls)), Ok((_, obj)), Ok((_, bbox)), Ok((_, kps))) = (
                cls_v.try_extract_tensor::<f32>(),
                obj_v.try_extract_tensor::<f32>(),
                bbox_v.try_extract_tensor::<f32>(),
                kps_v.try_extract_tensor::<f32>(),
            ) else {
                continue;
            };

            let cols = in_w / stride;
            let rows = in_h / stride;
            let stride_f = stride as f32;

            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    if idx >= cls.len()
                        || idx >= obj.len()
                        || idx * 4 + 3 >= bbox.len()
                        || idx * 10 + 9 >= kps.len()
                    {
                        continue;
                    }
                    let c_score = cls[idx].clamp(0.0, 1.0);
                    let o_score = obj[idx].clamp(0.0, 1.0);
                    let score = (c_score * o_score).sqrt();
                    if score < best_score {
                        continue;
                    }

                    let cx = (c as f32 + bbox[idx * 4]) * stride_f;
                    let cy = (r as f32 + bbox[idx * 4 + 1]) * stride_f;
                    let bw = bbox[idx * 4 + 2].exp() * stride_f;
                    let bh = bbox[idx * 4 + 3].exp() * stride_f;

                    let re = Vec2::new(
                        ((kps[idx * 10] + c as f32) * stride_f / norm_w).clamp(0.0, 1.0),
                        ((kps[idx * 10 + 1] + r as f32) * stride_f / norm_h).clamp(0.0, 1.0),
                    );
                    let le = Vec2::new(
                        ((kps[idx * 10 + 2] + c as f32) * stride_f / norm_w).clamp(0.0, 1.0),
                        ((kps[idx * 10 + 3] + r as f32) * stride_f / norm_h).clamp(0.0, 1.0),
                    );
                    let nose = Vec2::new(
                        ((kps[idx * 10 + 4] + c as f32) * stride_f / norm_w).clamp(0.0, 1.0),
                        ((kps[idx * 10 + 5] + r as f32) * stride_f / norm_h).clamp(0.0, 1.0),
                    );

                    best_score = score;
                    best_face = Some(FaceOverlay {
                        nose,
                        left_eye: le,
                        right_eye: re,
                        bbox: [
                            ((cx - bw * 0.5) / norm_w).clamp(0.0, 1.0),
                            ((cy - bh * 0.5) / norm_h).clamp(0.0, 1.0),
                            (bw / norm_w).clamp(0.0, 1.0),
                            (bh / norm_h).clamp(0.0, 1.0),
                        ],
                    });
                }
            }
        }

        let head_offset = best_face.map(|f| {
            let eye_span = f.left_eye.distance(f.right_eye);
            Vec3::new(
                (f.nose.x - 0.5) * 2.1,
                (0.5 - f.nose.y) * 1.8,
                (0.13 - eye_span) * 5.0,
            )
        });

        (best_face, head_offset)
    }

    fn run_hands(&mut self, rgba: &[u8], width: usize, height: usize) -> Vec<[[f32; 2]; 21]> {
        if self.palm_session.is_none() || self.hand_session.is_none() {
            return Vec::new();
        }

        let palms = self.detect_palms(rgba, width, height);
        let mut results = Vec::with_capacity(palms.len());
        for palm in palms.into_iter().take(2) {
            if let Some(lm) = self.estimate_handpose(rgba, width, height, &palm) {
                results.push(lm);
            }
        }
        results
    }

    fn detect_palms(&mut self, rgba: &[u8], width: usize, height: usize) -> Vec<PalmDetection> {
        let Some(session) = self.palm_session.as_mut() else {
            return Vec::new();
        };

        let w_f = width as f32;
        let h_f = height as f32;
        let in_f = PALM_INPUT_SIZE as f32;
        let ratio = (in_f / w_f).min(in_f / h_f);
        let scaled_w = (w_f * ratio).floor() as usize;
        let scaled_h = (h_f * ratio).floor() as usize;
        let pad_left = (PALM_INPUT_SIZE - scaled_w) / 2;
        let pad_top = (PALM_INPUT_SIZE - scaled_h) / 2;

        self.palm_buf.fill(0.0);
        for y in 0..scaled_h {
            let src_y = ((y as f32 + 0.5) / ratio).min(h_f - 1.0);
            let dst_y = y + pad_top;
            for x in 0..scaled_w {
                let src_x = ((x as f32 + 0.5) / ratio).min(w_f - 1.0);
                let [r, g, b] = sample_rgb_bilinear(rgba, width, height, src_x, src_y);
                let idx = (dst_y * PALM_INPUT_SIZE + (x + pad_left)) * 3;
                self.palm_buf[idx] = r / 255.0;
                self.palm_buf[idx + 1] = g / 255.0;
                self.palm_buf[idx + 2] = b / 255.0;
            }
        }

        let Ok(input) = TensorRef::from_array_view((
            [1usize, PALM_INPUT_SIZE, PALM_INPUT_SIZE, 3],
            self.palm_buf.as_slice(),
        )) else {
            return Vec::new();
        };

        let Ok(outputs) = session.run(ort::inputs![input]) else {
            return Vec::new();
        };
        if outputs.len() < 2 {
            return Vec::new();
        }

        let (Ok((_, reg_data)), Ok((_, score_data))) = (
            outputs[0].try_extract_tensor::<f32>(),
            outputs[1].try_extract_tensor::<f32>(),
        ) else {
            return Vec::new();
        };

        let scale = w_f.max(h_f);
        let pad_bias_x = pad_left as f32 / ratio;
        let pad_bias_y = pad_top as f32 / ratio;

        let mut candidates = Vec::new();
        for (i, anchor) in self.palm_anchors.iter().enumerate() {
            if i >= score_data.len() || i * 18 + 17 >= reg_data.len() {
                break;
            }
            let score = sigmoid(score_data[i]);
            if score < PALM_SCORE_THRESHOLD {
                continue;
            }

            let base = i * 18;
            let cx = (reg_data[base] / in_f + anchor[0]) * scale - pad_bias_x;
            let cy = (reg_data[base + 1] / in_f + anchor[1]) * scale - pad_bias_y;
            let bw = (reg_data[base + 2] / in_f) * scale;
            let bh = (reg_data[base + 3] / in_f) * scale;

            let mut landmarks = [[0.0f32; 2]; 7];
            for k in 0..7 {
                landmarks[k] = [
                    (reg_data[base + 4 + k * 2] / in_f + anchor[0]) * scale - pad_bias_x,
                    (reg_data[base + 4 + k * 2 + 1] / in_f + anchor[1]) * scale - pad_bias_y,
                ];
            }

            candidates.push(PalmDetection {
                bbox: [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5],
                landmarks,
                score,
            });
        }

        nms_palms(candidates, PALM_NMS_THRESHOLD, 2)
    }

    fn estimate_handpose(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        palm: &PalmDetection,
    ) -> Option<[[f32; 2]; 21]> {
        let session = self.hand_session.as_mut()?;

        // Align palm upright using wrist base (0) -> middle finger MCP (2), matching mp_handpose.py.
        let p0 = Vec2::from_array(palm.landmarks[0]);
        let p2 = Vec2::from_array(palm.landmarks[2]);
        let mut angle = std::f32::consts::FRAC_PI_2 - (-(p2.y - p0.y)).atan2(p2.x - p0.x);
        angle -= std::f32::consts::TAU * ((angle + std::f32::consts::PI) / std::f32::consts::TAU).floor();

        let palm_cx = (palm.bbox[0] + palm.bbox[2]) * 0.5;
        let palm_cy = (palm.bbox[1] + palm.bbox[3]) * 0.5;
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        let mut min_rx = f32::MAX;
        let mut min_ry = f32::MAX;
        let mut max_rx = f32::MIN;
        let mut max_ry = f32::MIN;

        for pt in &palm.landmarks {
            let dx = pt[0] - palm_cx;
            let dy = pt[1] - palm_cy;
            let rx = dx * cos_a + dy * sin_a;
            let ry = -dx * sin_a + dy * cos_a;
            min_rx = min_rx.min(rx);
            min_ry = min_ry.min(ry);
            max_rx = max_rx.max(rx);
            max_ry = max_ry.max(ry);
        }

        let box_w = (max_rx - min_rx).max(16.0);
        let box_h = (max_ry - min_ry).max(16.0);
        let rot_cx = (min_rx + max_rx) * 0.5;
        let rot_cy = (min_ry + max_ry) * 0.5 - 0.4 * box_h;
        let crop_side = (box_w.max(box_h) * 3.0).max(48.0);
        let half_crop = crop_side * 0.5;

        let in_f = HAND_INPUT_SIZE as f32;
        for y in 0..HAND_INPUT_SIZE {
            let ry = rot_cy - half_crop + ((y as f32 + 0.5) / in_f) * crop_side;
            for x in 0..HAND_INPUT_SIZE {
                let rx = rot_cx - half_crop + ((x as f32 + 0.5) / in_f) * crop_side;
                let src_x = palm_cx + rx * cos_a - ry * sin_a;
                let src_y = palm_cy + rx * sin_a + ry * cos_a;

                let idx = (y * HAND_INPUT_SIZE + x) * 3;
                if src_x >= 0.0 && src_x < (width - 1) as f32 && src_y >= 0.0 && src_y < (height - 1) as f32 {
                    let [r, g, b] = sample_rgb_bilinear(rgba, width, height, src_x, src_y);
                    self.hand_buf[idx] = r / 255.0;
                    self.hand_buf[idx + 1] = g / 255.0;
                    self.hand_buf[idx + 2] = b / 255.0;
                } else {
                    self.hand_buf[idx] = 0.0;
                    self.hand_buf[idx + 1] = 0.0;
                    self.hand_buf[idx + 2] = 0.0;
                }
            }
        }

        let input = TensorRef::from_array_view((
            [1usize, HAND_INPUT_SIZE, HAND_INPUT_SIZE, 3],
            self.hand_buf.as_slice(),
        ))
        .ok()?;
        let outputs = session.run(ort::inputs![input]).ok()?;
        if outputs.len() < 2 {
            return None;
        }

        let (_, lm_data) = outputs[0].try_extract_tensor::<f32>().ok()?;
        let (_, conf_data) = outputs[1].try_extract_tensor::<f32>().ok()?;
        if conf_data.first().copied().unwrap_or(0.0) < HAND_CONF_THRESHOLD || lm_data.len() < 63 {
            return None;
        }

        let mut normalized = [[0.0f32; 2]; 21];
        let scale = crop_side / in_f;
        for i in 0..21 {
            let lx = (lm_data[i * 3] - in_f * 0.5) * scale + rot_cx;
            let ly = (lm_data[i * 3 + 1] - in_f * 0.5) * scale + rot_cy;
            let orig_x = palm_cx + lx * cos_a - ly * sin_a;
            let orig_y = palm_cy + lx * sin_a + ly * cos_a;
            normalized[i] = [
                (orig_x / width as f32).clamp(0.0, 1.0),
                (orig_y / height as f32).clamp(0.0, 1.0),
            ];
        }

        Some(normalized)
    }
}

fn build_session(env: &Environment, path: &Path) -> Result<Session, String> {
    Session::builder(env)
        .map_err(|e| format!("Session builder error: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .unwrap_or_else(|e| e.recover())
        .with_intra_threads(2)
        .unwrap_or_else(|e| e.recover())
        .commit_from_file(path)
        .map_err(|e| format!("Failed loading {}: {e}", path.display()))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

fn sample_rgb_bilinear(rgba: &[u8], width: usize, height: usize, x: f32, y: f32) -> [f32; 3] {
    let x0 = (x.floor() as usize).min(width - 1);
    let y0 = (y.floor() as usize).min(height - 1);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = (x - x0 as f32).clamp(0.0, 1.0);
    let fy = (y - y0 as f32).clamp(0.0, 1.0);

    let i00 = (y0 * width + x0) * 4;
    let i10 = (y0 * width + x1) * 4;
    let i01 = (y1 * width + x0) * 4;
    let i11 = (y1 * width + x1) * 4;

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = rgba[i00 + c] as f32 * (1.0 - fx) + rgba[i10 + c] as f32 * fx;
        let bot = rgba[i01 + c] as f32 * (1.0 - fx) + rgba[i11 + c] as f32 * fx;
        out[c] = top * (1.0 - fy) + bot * fy;
    }
    out
}

pub fn generate_palm_anchors() -> Vec<[f32; 2]> {
    let mut anchors = Vec::with_capacity(2016);
    for (grid, per_cell) in [(24usize, 2usize), (12usize, 6usize)] {
        let g = grid as f32;
        for r in 0..grid {
            let cy = (r as f32 + 0.5) / g;
            for c in 0..grid {
                let cx = (c as f32 + 0.5) / g;
                for _ in 0..per_cell {
                    anchors.push([cx, cy]);
                }
            }
        }
    }
    anchors
}

fn box_iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-6 {
        0.0
    } else {
        inter / union
    }
}

fn nms_palms(mut dets: Vec<PalmDetection>, iou_threshold: f32, max_keep: usize) -> Vec<PalmDetection> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<PalmDetection> = Vec::with_capacity(max_keep);
    for det in dets {
        if kept.iter().all(|k| box_iou(&k.bbox, &det.bbox) < iou_threshold) {
            kept.push(det);
            if kept.len() >= max_keep {
                break;
            }
        }
    }
    kept
}

pub fn is_open_palm_21(landmarks: &[[f32; 2]; 21]) -> bool {
    let wrist = Vec2::from_array(landmarks[0]);
    let pairs = [(8usize, 6usize), (12, 10), (16, 14), (20, 18)];
    let all_fingers_open = pairs.iter().all(|&(tip, pip)| {
        Vec2::from_array(landmarks[tip]).distance(wrist)
            > Vec2::from_array(landmarks[pip]).distance(wrist) * 1.18
    });
    let thumb_spread =
        Vec2::from_array(landmarks[4]).distance(Vec2::from_array(landmarks[5])) > 0.075;
    all_fingers_open && thumb_spread
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palm_anchors_match_mediapipe_2016_layout() {
        let anchors = generate_palm_anchors();
        assert_eq!(anchors.len(), 2016);
        assert!((anchors[0][0] - 0.5 / 24.0).abs() < 1e-6);
        assert!((anchors[0][1] - 0.5 / 24.0).abs() < 1e-6);
        assert!((anchors[1152][0] - 0.5 / 12.0).abs() < 1e-6);
        assert!((anchors[2015][0] - 11.5 / 12.0).abs() < 1e-6);
        assert!((anchors[2015][1] - 11.5 / 12.0).abs() < 1e-6);
    }

    #[test]
    fn open_palm_21_detects_extended_hand_vs_fist() {
        let mut open = [[0.5f32, 0.7f32]; 21];
        open[0] = [0.50, 0.80];
        open[4] = [0.34, 0.60];
        open[5] = [0.46, 0.58];
        open[6] = [0.45, 0.52];
        open[8] = [0.44, 0.36];
        open[10] = [0.50, 0.50];
        open[12] = [0.50, 0.32];
        open[14] = [0.55, 0.52];
        open[16] = [0.56, 0.35];
        open[18] = [0.60, 0.56];
        open[20] = [0.62, 0.41];
        assert!(is_open_palm_21(&open));

        let mut fist = open;
        fist[8] = [0.46, 0.64];
        fist[12] = [0.50, 0.64];
        fist[16] = [0.54, 0.64];
        fist[20] = [0.58, 0.66];
        assert!(!is_open_palm_21(&fist));
    }

    #[test]
    fn nms_keeps_two_separate_palms_and_suppresses_duplicates() {
        let dets = vec![
            PalmDetection {
                bbox: [10.0, 10.0, 110.0, 110.0],
                landmarks: [[0.0; 2]; 7],
                score: 0.92,
            },
            PalmDetection {
                bbox: [14.0, 12.0, 114.0, 112.0],
                landmarks: [[0.0; 2]; 7],
                score: 0.85,
            },
            PalmDetection {
                bbox: [300.0, 100.0, 400.0, 200.0],
                landmarks: [[0.0; 2]; 7],
                score: 0.88,
            },
        ];
        let kept = nms_palms(dets, 0.3, 2);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].score - 0.92).abs() < 1e-6);
        assert!((kept[1].score - 0.88).abs() < 1e-6);
    }

    #[test]
    fn real_onnx_models_load_and_infer_when_present() {
        let model_dir = Path::new("models");
        if !model_dir.join(YUNET_FILE).is_file() {
            return;
        }
        let mut pipe = OnnxVisionPipeline::try_load(model_dir)
            .expect("expected downloaded ONNX models to load cleanly");
        assert!(pipe.has_face());
        assert!(pipe.has_hands());

        let rgba = vec![96u8; 640 * 480 * 4];
        let (face_ok, palm_ok, hand_ok) = pipe.smoke_verify_all_sessions(&rgba, 640, 480);
        assert!(face_ok, "YuNet face session inference failed");
        assert!(palm_ok, "Palm detection session inference failed");
        assert!(hand_ok, "HandPose 21-point session inference failed");
    }
}
