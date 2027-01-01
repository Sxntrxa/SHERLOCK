use bevy::math::{Vec2, Vec3};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use std::collections::VecDeque;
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

pub const ROI_MARGIN_RATIO: f32 = 0.35;
pub const FACE_DETECT_INTERVAL: u64 = 4;

const PALM_INPUT_SIZE: usize = 192;
const HAND_INPUT_SIZE: usize = 224;
const PALM_SCORE_THRESHOLD: f32 = 0.50;
const PALM_NMS_THRESHOLD: f32 = 0.30;
const HAND_CONF_THRESHOLD: f32 = 0.55;
const FACE_SCORE_THRESHOLD: f32 = 0.60;
const PALM_REDISCOVER_INTERVAL: u32 = 15;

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandRoi {
    pub center_x: f32,
    pub center_y: f32,
    pub crop_side: f32,
    pub angle: f32,
}

impl HandRoi {
    fn from_palm(palm: &PalmDetection) -> Self {
        // Align palm upright using wrist base (0) -> middle finger MCP (2), matching mp_handpose.py.
        let p0 = Vec2::from_array(palm.landmarks[0]);
        let p2 = Vec2::from_array(palm.landmarks[2]);
        let mut angle = std::f32::consts::FRAC_PI_2 - (-(p2.y - p0.y)).atan2(p2.x - p0.x);
        angle -= std::f32::consts::TAU
            * ((angle + std::f32::consts::PI) / std::f32::consts::TAU).floor();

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

        Self {
            center_x: palm_cx + rot_cx * cos_a - rot_cy * sin_a,
            center_y: palm_cy + rot_cx * sin_a + rot_cy * cos_a,
            crop_side,
            angle,
        }
    }

    /// Derives a rotated next-frame ROI from 21 normalized hand landmarks, expanding each side
    /// by `margin_ratio` (e.g. `0.35` -> `1.70x` total crop side). Returns `None` if the hand
    /// exits frame bounds or collapses, forcing an immediate full-frame palm detector fallback.
    pub fn from_landmarks(
        landmarks: &[[f32; 2]; 21],
        width: usize,
        height: usize,
        margin_ratio: f32,
    ) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let w_f = width as f32;
        let h_f = height as f32;

        let mut mean_x = 0.0f32;
        let mut mean_y = 0.0f32;
        let mut edge_clipped = 0usize;
        for pt in landmarks {
            if !pt[0].is_finite() || !pt[1].is_finite() {
                return None;
            }
            mean_x += pt[0];
            mean_y += pt[1];
            if pt[0] <= 0.005 || pt[0] >= 0.995 || pt[1] <= 0.005 || pt[1] >= 0.995 {
                edge_clipped += 1;
            }
        }
        mean_x /= 21.0;
        mean_y /= 21.0;

        if !(0.03..=0.97).contains(&mean_x) || !(0.03..=0.97).contains(&mean_y) || edge_clipped > 6
        {
            return None;
        }

        let p0 = Vec2::new(landmarks[0][0] * w_f, landmarks[0][1] * h_f);
        let p9 = Vec2::new(landmarks[9][0] * w_f, landmarks[9][1] * h_f);
        let mut angle = if (p9 - p0).length_squared() >= 4.0 {
            std::f32::consts::FRAC_PI_2 - (-(p9.y - p0.y)).atan2(p9.x - p0.x)
        } else {
            0.0
        };
        angle -= std::f32::consts::TAU
            * ((angle + std::f32::consts::PI) / std::f32::consts::TAU).floor();

        let px_mean = mean_x * w_f;
        let py_mean = mean_y * h_f;
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        let mut min_rx = f32::MAX;
        let mut min_ry = f32::MAX;
        let mut max_rx = f32::MIN;
        let mut max_ry = f32::MIN;

        for pt in landmarks {
            let dx = pt[0] * w_f - px_mean;
            let dy = pt[1] * h_f - py_mean;
            let rx = dx * cos_a + dy * sin_a;
            let ry = -dx * sin_a + dy * cos_a;
            min_rx = min_rx.min(rx);
            min_ry = min_ry.min(ry);
            max_rx = max_rx.max(rx);
            max_ry = max_ry.max(ry);
        }

        let box_w = max_rx - min_rx;
        let box_h = max_ry - min_ry;
        if box_w.max(box_h) < 4.0 {
            return None;
        }

        let rot_cx = (min_rx + max_rx) * 0.5;
        let rot_cy = (min_ry + max_ry) * 0.5;
        let center_x = px_mean + rot_cx * cos_a - rot_cy * sin_a;
        let center_y = py_mean + rot_cx * sin_a + rot_cy * cos_a;
        if center_x < 0.0 || center_x > w_f || center_y < 0.0 || center_y > h_f {
            return None;
        }

        let expansion = 1.0 + 2.0 * margin_ratio.max(0.0);
        let crop_side = (box_w.max(box_h) * expansion).clamp(56.0, w_f.max(h_f));

        Some(Self {
            center_x,
            center_y,
            crop_side,
            angle,
        })
    }

    fn overlaps(&self, other: &Self, factor: f32) -> bool {
        let dx = self.center_x - other.center_x;
        let dy = self.center_y - other.center_y;
        let min_dist = self.crop_side.min(other.crop_side) * factor;
        dx * dx + dy * dy < min_dist * min_dist
    }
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
    frame_index: u64,
    cached_face: Option<FaceOverlay>,
    cached_head_offset: Option<Vec3>,
    tracked_rois: Vec<HandRoi>,
    roi_frames_since_palm: u32,
    last_dims: (usize, usize),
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
            frame_index: 0,
            cached_face: None,
            cached_head_offset: None,
            tracked_rois: Vec::with_capacity(2),
            roi_frames_since_palm: 0,
            last_dims: (0, 0),
        })
    }

    pub fn has_hands(&self) -> bool {
        self.palm_session.is_some() && self.hand_session.is_some()
    }

    pub fn has_face(&self) -> bool {
        self.face_session.is_some()
    }

    pub fn infer(&mut self, rgba: &[u8], width: usize, height: usize) -> OnnxInferenceOutput {
        if self.last_dims != (width, height) {
            self.last_dims = (width, height);
            self.tracked_rois.clear();
            self.roi_frames_since_palm = 0;
            self.cached_face = None;
            self.cached_head_offset = None;
            self.frame_index = 0;
        }

        if self.frame_index % FACE_DETECT_INTERVAL == 0 {
            let (face, head_offset) = self.run_face(rgba, width, height);
            self.cached_face = face;
            self.cached_head_offset = head_offset;
        }
        self.frame_index = self.frame_index.wrapping_add(1);

        let hands = self.run_hands(rgba, width, height);
        OnnxInferenceOutput {
            face: self.cached_face,
            head_offset: self.cached_head_offset,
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

        if !self.tracked_rois.is_empty() {
            self.roi_frames_since_palm = self.roi_frames_since_palm.saturating_add(1);
            let current_rois = std::mem::take(&mut self.tracked_rois);
            let mut results = Vec::with_capacity(2);
            let mut next_rois: Vec<HandRoi> = Vec::with_capacity(2);

            for roi in current_rois {
                if let Some(lm) = self.estimate_handpose_roi(rgba, width, height, &roi) {
                    if let Some(next_roi) =
                        HandRoi::from_landmarks(&lm, width, height, ROI_MARGIN_RATIO)
                    {
                        if !next_rois.iter().any(|existing| existing.overlaps(&next_roi, 0.35)) {
                            next_rois.push(next_roi);
                            results.push(lm);
                        }
                    }
                }
            }

            // Periodic 2nd-hand discovery when tracking 1 hand so 2-Hand Explode stays responsive
            // without risking flicker on the already-locked primary hand.
            if next_rois.len() == 1 && self.roi_frames_since_palm >= PALM_REDISCOVER_INTERVAL {
                self.roi_frames_since_palm = 0;
                let primary_roi = next_rois[0];
                let palms = self.detect_palms(rgba, width, height);
                for palm in palms.into_iter().take(2) {
                    let candidate_roi = HandRoi::from_palm(&palm);
                    if primary_roi.overlaps(&candidate_roi, 0.45) {
                        continue;
                    }
                    if let Some(lm) =
                        self.estimate_handpose_roi(rgba, width, height, &candidate_roi)
                    {
                        if let Some(next_roi) =
                            HandRoi::from_landmarks(&lm, width, height, ROI_MARGIN_RATIO)
                        {
                            if !primary_roi.overlaps(&next_roi, 0.35) {
                                next_rois.push(next_roi);
                                results.push(lm);
                                break;
                            }
                        }
                    }
                }
            }

            if !next_rois.is_empty() {
                self.tracked_rois = next_rois;
                return results;
            }
            // All tracked ROIs dropped (low confidence or exited bounds): fall back to full-frame palm detector.
        }

        self.roi_frames_since_palm = 0;
        let palms = self.detect_palms(rgba, width, height);
        let mut results = Vec::with_capacity(palms.len());
        let mut next_rois: Vec<HandRoi> = Vec::with_capacity(palms.len());
        for palm in palms.into_iter().take(2) {
            let roi = HandRoi::from_palm(&palm);
            if let Some(lm) = self.estimate_handpose_roi(rgba, width, height, &roi) {
                if let Some(next_roi) =
                    HandRoi::from_landmarks(&lm, width, height, ROI_MARGIN_RATIO)
                {
                    if !next_rois.iter().any(|existing| existing.overlaps(&next_roi, 0.35)) {
                        next_rois.push(next_roi);
                    }
                }
                results.push(lm);
            }
        }
        self.tracked_rois = next_rois;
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

    fn estimate_handpose_roi(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        roi: &HandRoi,
    ) -> Option<[[f32; 2]; 21]> {
        let session = self.hand_session.as_mut()?;

        let cos_a = roi.angle.cos();
        let sin_a = roi.angle.sin();
        let crop_side = roi.crop_side;
        let half_crop = crop_side * 0.5;
        let in_f = HAND_INPUT_SIZE as f32;

        for y in 0..HAND_INPUT_SIZE {
            let ry = -half_crop + ((y as f32 + 0.5) / in_f) * crop_side;
            for x in 0..HAND_INPUT_SIZE {
                let rx = -half_crop + ((x as f32 + 0.5) / in_f) * crop_side;
                let src_x = roi.center_x + rx * cos_a - ry * sin_a;
                let src_y = roi.center_y + rx * sin_a + ry * cos_a;

                let idx = (y * HAND_INPUT_SIZE + x) * 3;
                if src_x >= 0.0
                    && src_x < (width - 1) as f32
                    && src_y >= 0.0
                    && src_y < (height - 1) as f32
                {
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
            let lx = (lm_data[i * 3] - in_f * 0.5) * scale;
            let ly = (lm_data[i * 3 + 1] - in_f * 0.5) * scale;
            let orig_x = roi.center_x + lx * cos_a - ly * sin_a;
            let orig_y = roi.center_y + lx * sin_a + ly * cos_a;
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

#[cfg(test)]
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

pub fn palm_scale_21(landmarks: &[[f32; 2]; 21], aspect_ratio: f32) -> f32 {
    let aspect = aspect_ratio.clamp(0.5, 3.0);
    let pt = |idx: usize| Vec2::new(landmarks[idx][0] * aspect, landmarks[idx][1]);
    let wrist = pt(0);
    let d_index = wrist.distance(pt(5));
    let d_middle = wrist.distance(pt(9));
    let d_pinky = wrist.distance(pt(17));
    let palm_width = pt(5).distance(pt(17));
    (d_index + d_middle + d_pinky + palm_width) * 0.25
}

fn check_fist_curled(
    landmarks: &[[f32; 2]; 21],
    aspect_ratio: f32,
    tip_to_pip_ratio: f32,
    tip_to_palm_ratio: f32,
) -> bool {
    let aspect = aspect_ratio.clamp(0.5, 3.0);
    let pt = |idx: usize| Vec2::new(landmarks[idx][0] * aspect, landmarks[idx][1]);
    let wrist = pt(0);
    let mid_mcp = pt(9);
    let palm_ref = wrist.distance(mid_mcp);
    if palm_ref < 1e-3 || !palm_ref.is_finite() {
        return false;
    }

    let palm_center = (wrist + mid_mcp) * 0.5;
    let fingers = [(8usize, 6usize), (12, 10), (16, 14), (20, 18)];
    fingers.iter().all(|&(tip, pip)| {
        let tip_p = pt(tip);
        let pip_p = pt(pip);
        let curled_past_pip = tip_p.distance(wrist) <= pip_p.distance(wrist) * tip_to_pip_ratio;
        let tucked_to_palm = tip_p.distance(palm_center) <= palm_ref * tip_to_palm_ratio;
        curled_past_pip && tucked_to_palm
    })
}

pub fn is_fist_21(landmarks: &[[f32; 2]; 21], aspect_ratio: f32) -> bool {
    check_fist_curled(landmarks, aspect_ratio, 1.08, 1.20)
}

pub fn is_fist_hold_21(landmarks: &[[f32; 2]; 21], aspect_ratio: f32) -> bool {
    check_fist_curled(landmarks, aspect_ratio, 1.18, 1.38)
}

/// Checks whether the hand is held upright (index and middle tips clearly above the wrist,
/// middle tip above middle MCP, and not curled into a fist). Supports both palm-facing and
/// sideways knife-hand ("slap") orientations up to ~61 degrees of tilt.
pub fn is_upright_hand_21(landmarks: &[[f32; 2]; 21], aspect_ratio: f32) -> bool {
    let aspect = aspect_ratio.clamp(0.5, 3.0);
    let palm_ref = palm_scale_21(landmarks, aspect);
    if palm_ref < 0.01 || !palm_ref.is_finite() {
        return false;
    }
    if is_fist_21(landmarks, aspect) {
        return false;
    }

    let wrist = landmarks[0];
    let mid_mcp = landmarks[9];
    let index_tip = landmarks[8];
    let middle_tip = landmarks[12];

    let min_rise = (palm_ref * 0.45).max(0.04);
    let index_above = index_tip[1] + min_rise < wrist[1];
    let middle_above = middle_tip[1] + min_rise < wrist[1];
    let extended_above_knuckle = middle_tip[1] + 0.015 < mid_mcp[1];

    let rise = wrist[1] - middle_tip[1];
    let horiz_span = ((middle_tip[0] - wrist[0]) * aspect).abs();
    let upright_axis = rise > horiz_span * 0.55;

    index_above && middle_above && extended_above_knuckle && upright_axis
}

pub const FINGER_NAMES: [&str; 5] = ["Thumb", "Index", "Middle", "Ring", "Pinky"];
pub const PRECISION_TRIGGER_THRESHOLD: f32 = 85.0;
pub const STABILITY_TRIGGER_THRESHOLD: f32 = 65.0;
pub const STABILITY_WINDOW_FRAMES: usize = 5;

const FINGER_TIP_INDICES: [usize; 5] = [4, 8, 12, 16, 20];

pub fn joint_angle_deg(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    let ba = a - b;
    let bc = c - b;
    let denom = ba.length() * bc.length();
    if denom < 1e-6 || !denom.is_finite() {
        return 180.0;
    }
    let cos_theta = (ba.dot(bc) / denom).clamp(-1.0, 1.0);
    cos_theta.acos().to_degrees()
}

pub fn compute_finger_joint_angles(landmarks: &[[f32; 2]; 21], aspect_ratio: f32) -> [f32; 5] {
    let aspect = aspect_ratio.clamp(0.5, 3.0);
    let pt = |idx: usize| Vec2::new(landmarks[idx][0] * aspect, landmarks[idx][1]);

    // Average proximal + distal hinge angles per finger: 180 deg = straight, lower = flexed.
    let thumb =
        0.5 * joint_angle_deg(pt(1), pt(2), pt(3)) + 0.5 * joint_angle_deg(pt(2), pt(3), pt(4));
    let index =
        0.5 * joint_angle_deg(pt(0), pt(5), pt(6)) + 0.5 * joint_angle_deg(pt(5), pt(6), pt(7));
    let middle =
        0.5 * joint_angle_deg(pt(0), pt(9), pt(10)) + 0.5 * joint_angle_deg(pt(9), pt(10), pt(11));
    let ring =
        0.5 * joint_angle_deg(pt(0), pt(13), pt(14)) + 0.5 * joint_angle_deg(pt(13), pt(14), pt(15));
    let pinky =
        0.5 * joint_angle_deg(pt(0), pt(17), pt(18)) + 0.5 * joint_angle_deg(pt(17), pt(18), pt(19));

    [thumb, index, middle, ring, pinky]
}

pub fn compute_finger_joint_angles_from_vec42(vec42: &[f32; 42]) -> [f32; 5] {
    let mut lm = [[0.0f32; 2]; 21];
    for i in 0..21 {
        lm[i] = [vec42[i * 2], vec42[i * 2 + 1]];
    }
    compute_finger_joint_angles(&lm, 1.0)
}

pub fn average_finger_angles(samples: &[[f32; 5]]) -> Option<[f32; 5]> {
    if samples.is_empty() {
        return None;
    }
    let mut acc = [0.0f32; 5];
    for s in samples {
        for i in 0..5 {
            acc[i] += s[i];
        }
    }
    let inv = 1.0 / samples.len() as f32;
    for v in &mut acc {
        *v *= inv;
    }
    Some(acc)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GesturePrecisionMetrics {
    pub cosine: f32,
    pub precision_pct: f32,
    pub finger_deltas_deg: [f32; 5],
    pub worst_finger_idx: usize,
    pub deviation_hint: Option<String>,
}

fn cosine_sim_42(a: &[f32; 42], b: &[f32; 42]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..42 {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-6 || !denom.is_finite() {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0)
}

pub fn evaluate_gesture_precision(
    live_vec: &[f32; 42],
    target_vec: &[f32; 42],
    live_angles: &[f32; 5],
    target_angles: &[f32; 5],
) -> GesturePrecisionMetrics {
    let cosine = cosine_sim_42(live_vec, target_vec);

    let mut deltas = [0.0f32; 5];
    let mut abs_sum = 0.0f32;
    let mut max_abs = -1.0f32;
    let mut worst_idx = 0usize;

    for i in 0..5 {
        let d = live_angles[i] - target_angles[i];
        deltas[i] = d;
        let ad = d.abs();
        abs_sum += ad;
        if ad > max_abs {
            max_abs = ad;
            worst_idx = i;
        }
    }

    let mean_abs = abs_sum / 5.0;
    let cos_score = ((cosine - 0.65) / 0.35).clamp(0.0, 1.0);
    let angle_score = (1.0 - mean_abs / 55.0).clamp(0.0, 1.0);
    let peak_score = (1.0 - max_abs / 90.0).clamp(0.0, 1.0);

    let precision_pct =
        ((0.45 * cos_score + 0.40 * angle_score + 0.15 * peak_score).clamp(0.0, 1.0)) * 100.0;

    let deviation_hint = if precision_pct >= PRECISION_TRIGGER_THRESHOLD && max_abs < 10.0 {
        Some("LOCKED".to_string())
    } else if max_abs >= 8.0 {
        let rounded = deltas[worst_idx].round() as i32;
        if rounded == 0 {
            Some(format!("{} off", FINGER_NAMES[worst_idx]))
        } else {
            Some(format!("{} {:+}°", FINGER_NAMES[worst_idx], rounded))
        }
    } else {
        let mut tip_worst_idx = worst_idx;
        let mut tip_worst_dist = -1.0f32;
        for (fi, &lm_idx) in FINGER_TIP_INDICES.iter().enumerate() {
            let dx = live_vec[lm_idx * 2] - target_vec[lm_idx * 2];
            let dy = live_vec[lm_idx * 2 + 1] - target_vec[lm_idx * 2 + 1];
            let d = (dx * dx + dy * dy).sqrt();
            if d > tip_worst_dist {
                tip_worst_dist = d;
                tip_worst_idx = fi;
            }
        }
        Some(format!("{} off", FINGER_NAMES[tip_worst_idx]))
    };

    GesturePrecisionMetrics {
        cosine,
        precision_pct,
        finger_deltas_deg: deltas,
        worst_finger_idx: worst_idx,
        deviation_hint,
    }
}

#[derive(Debug, Clone, Default)]
pub struct HandStabilityTracker {
    window: VecDeque<([f32; 42], Vec2)>,
}

impl HandStabilityTracker {
    pub fn reset(&mut self) {
        self.window.clear();
    }

    pub fn push_and_score(&mut self, norm_vec: [f32; 42], wrist_pos: Vec2) -> f32 {
        self.window.push_back((norm_vec, wrist_pos));
        while self.window.len() > STABILITY_WINDOW_FRAMES {
            self.window.pop_front();
        }
        let n = self.window.len();
        if n < 2 {
            // Require at least two consecutive frames before reporting high stability.
            return 55.0;
        }

        let inv = 1.0 / n as f32;
        let mut mean_vec = [0.0f32; 42];
        let mut mean_wrist = Vec2::ZERO;
        for (v, w) in &self.window {
            for i in 0..42 {
                mean_vec[i] += v[i];
            }
            mean_wrist += *w;
        }
        for v in &mut mean_vec {
            *v *= inv;
        }
        mean_wrist *= inv;

        let mut pose_var_sum = 0.0f32;
        let mut wrist_var_sum = 0.0f32;
        for (v, w) in &self.window {
            for i in 0..42 {
                let d = v[i] - mean_vec[i];
                pose_var_sum += d * d;
            }
            wrist_var_sum += (*w - mean_wrist).length_squared();
        }

        let pose_rms = (pose_var_sum / (n as f32 * 42.0)).sqrt();
        let wrist_rms = (wrist_var_sum / n as f32).sqrt();
        let combined_jitter = pose_rms + wrist_rms * 2.5;

        ((1.0 - combined_jitter / 0.14).clamp(0.0, 1.0)) * 100.0
    }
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

    fn straight_hand_landmarks() -> [[f32; 2]; 21] {
        let mut lm = [[0.0f32; 2]; 21];
        lm[0] = [0.50, 0.90];
        // Thumb pointing straight diagonally up-left.
        lm[1] = [0.44, 0.84];
        lm[2] = [0.39, 0.79];
        lm[3] = [0.34, 0.74];
        lm[4] = [0.29, 0.69];
        // Four fingers straight upward.
        let xs = [0.44, 0.50, 0.56, 0.62];
        for (fi, &x) in xs.iter().enumerate() {
            let base = 5 + fi * 4;
            lm[base] = [x, 0.70];
            lm[base + 1] = [x, 0.55];
            lm[base + 2] = [x, 0.42];
            lm[base + 3] = [x, 0.30];
        }
        lm
    }

    #[test]
    fn computes_per_finger_joint_angles_for_straight_and_bent_fingers() {
        let mut lm = straight_hand_landmarks();
        let straight = compute_finger_joint_angles(&lm, 1.0);
        // Straight middle finger (0->9->10->11 collinear along x=0.50) must be ~180 deg.
        assert!((straight[0] - 180.0).abs() < 1.0);
        assert!((straight[2] - 180.0).abs() < 1.0);

        // Bend ring finger PIP (13->14->15) to 90 degrees horizontally.
        lm[15] = [0.69, 0.55];
        let bent = compute_finger_joint_angles(&lm, 1.0);
        assert!(bent[3] < straight[3] - 35.0);
        assert!((bent[2] - straight[2]).abs() < 1e-4);
    }

    #[test]
    fn evaluates_precision_score_and_reports_worst_finger_deviation_hint() {
        let target_vec = [0.2f32; 42];
        let target_angles = [170.0, 175.0, 175.0, 172.0, 168.0];

        let exact = evaluate_gesture_precision(
            &target_vec,
            &target_vec,
            &target_angles,
            &target_angles,
        );
        assert!((exact.precision_pct - 100.0).abs() < 1e-4);
        assert_eq!(exact.deviation_hint.as_deref(), Some("LOCKED"));

        let mut bent_ring = target_angles;
        bent_ring[3] = 154.0; // -18 deg on Ring finger
        let off = evaluate_gesture_precision(
            &target_vec,
            &target_vec,
            &bent_ring,
            &target_angles,
        );
        assert!(off.precision_pct < 100.0 && off.precision_pct > 75.0);
        assert_eq!(off.worst_finger_idx, 3);
        assert_eq!(off.deviation_hint.as_deref(), Some("Ring -18°"));
    }

    #[test]
    fn stability_tracker_scores_steady_hand_high_and_filters_fast_jitter() {
        let mut tracker = HandStabilityTracker::default();
        let steady_vec = [0.35f32; 42];
        let wrist = Vec2::new(0.50, 0.70);

        let first = tracker.push_and_score(steady_vec, wrist);
        assert!(first < STABILITY_TRIGGER_THRESHOLD);
        let mut steady_score = 0.0;
        for _ in 0..5 {
            steady_score = tracker.push_and_score(steady_vec, wrist);
        }
        assert!((steady_score - 100.0).abs() < 1e-4);

        // Sweeping hand rapidly across the camera frame drops stability below trigger threshold.
        let mut shaky_score = 100.0;
        for step in 0..5 {
            let mut v = steady_vec;
            v[8] += step as f32 * 0.12;
            let moved_wrist = Vec2::new(0.20 + step as f32 * 0.14, 0.70);
            shaky_score = tracker.push_and_score(v, moved_wrist);
        }
        assert!(shaky_score < STABILITY_TRIGGER_THRESHOLD);
    }

    #[test]
    fn fist_and_palm_scale_distinguish_closed_fist_from_pinch_and_open_palm() {
        // Construct an open palm around wrist (0.50, 0.80).
        let mut open = [[0.50f32, 0.80]; 21];
        let x_offsets = [-0.08, -0.04, 0.0, 0.04, 0.08];
        for f in 0..5 {
            let base = 1 + f * 4;
            for j in 0..4 {
                open[base + j] = [0.50 + x_offsets[f], 0.65 - j as f32 * 0.09];
            }
        }
        assert!(!is_fist_21(&open, 16.0 / 9.0));

        // Curl all 4 non-thumb fingers into a closed fist.
        let mut fist = open;
        for &(mcp, pip, dip, tip) in &[
            (5usize, 6usize, 7usize, 8usize),
            (9, 10, 11, 12),
            (13, 14, 15, 16),
            (17, 18, 19, 20),
        ] {
            let mx = fist[mcp][0];
            fist[pip] = [mx, 0.56];
            fist[dip] = [mx, 0.64];
            fist[tip] = [mx, 0.69];
        }
        assert!(is_fist_21(&fist, 16.0 / 9.0));
        assert!(is_fist_hold_21(&fist, 16.0 / 9.0));

        // Pinch gesture (thumb + index meet, middle/ring/pinky extended) must NOT register as fist.
        let mut pinch = open;
        pinch[4] = [0.47, 0.48];
        pinch[8] = [0.48, 0.48];
        assert!(!is_fist_21(&pinch, 16.0 / 9.0));

        // Moving hand closer to camera scales palm_scale_21 proportionally.
        let base_scale = palm_scale_21(&pinch, 16.0 / 9.0);
        let mut closer = pinch;
        for pt in &mut closer {
            pt[0] = 0.50 + (pt[0] - 0.50) * 1.4;
            pt[1] = 0.80 + (pt[1] - 0.80) * 1.4;
        }
        let closer_scale = palm_scale_21(&closer, 16.0 / 9.0);
        assert!(closer_scale > base_scale * 1.35);
    }

    #[test]
    fn upright_hand_detects_palm_and_knife_slap_but_rejects_fist_and_downward() {
        let aspect = 16.0 / 9.0;

        // 1. Flat palm facing camera.
        let mut palm = [[0.50f32, 0.80]; 21];
        let x_offsets = [-0.08, -0.04, 0.0, 0.04, 0.08];
        for f in 0..5 {
            let base = 1 + f * 4;
            for j in 0..4 {
                palm[base + j] = [0.50 + x_offsets[f], 0.64 - j as f32 * 0.09];
            }
        }
        assert!(is_upright_hand_21(&palm, aspect));

        // 2. Sideways knife-hand slap (foreshortened palm width, slightly tilted).
        let mut knife = [[0.50f32, 0.80]; 21];
        let knife_x = [-0.015, -0.008, 0.0, 0.006, 0.012];
        for f in 0..5 {
            let base = 1 + f * 4;
            for j in 0..4 {
                let tilt = -0.015 * (j as f32 + 1.0);
                knife[base + j] = [0.50 + knife_x[f] + tilt, 0.64 - j as f32 * 0.085];
            }
        }
        assert!(is_upright_hand_21(&knife, aspect));

        // 3. Closed fist must NOT pass upright swipe check.
        let mut fist = palm;
        for &(mcp, pip, dip, tip) in &[
            (5usize, 6usize, 7usize, 8usize),
            (9, 10, 11, 12),
            (13, 14, 15, 16),
            (17, 18, 19, 20),
        ] {
            let mx = fist[mcp][0];
            fist[pip] = [mx, 0.56];
            fist[dip] = [mx, 0.64];
            fist[tip] = [mx, 0.69];
        }
        assert!(!is_upright_hand_21(&fist, aspect));

        // 4. Downward-pointing hand must NOT pass upright swipe check.
        let mut downward = palm;
        for pt in &mut downward {
            pt[1] = 1.0 - pt[1];
        }
        assert!(!is_upright_hand_21(&downward, aspect));
    }

    #[test]
    fn hand_roi_expands_35_percent_margin_and_falls_back_when_clipped() {
        // Upright hand in 640x360: wrist at (320, 270), fingertips at (320, 150) -> height = 120px, width = 80px.
        let mut hand = [[0.50f32, 0.75]; 21];
        let x_offsets = [-40.0f32, -20.0, 0.0, 20.0, 40.0];
        for f in 0..5 {
            let base = 1 + f * 4;
            for j in 0..4 {
                let px = 320.0 + x_offsets[f];
                let py = 240.0 - j as f32 * 30.0;
                hand[base + j] = [px / 640.0, py / 360.0];
            }
        }
        // Wrist at (320, 270), middle MCP (index 9) at (320, 240) -> angle = 0 rad.
        hand[0] = [320.0 / 640.0, 270.0 / 360.0];

        let roi = HandRoi::from_landmarks(&hand, 640, 360, ROI_MARGIN_RATIO)
            .expect("centered hand produces valid ROI");
        assert!(roi.angle.abs() < 1e-4, "upright hand angle should be ~0");
        assert!((roi.center_x - 320.0).abs() < 1.0);
        assert!((roi.center_y - 210.0).abs() < 1.0);
        // Bounding box height is 270 - 150 = 120px; +35% margin per side = 1.70 * 120 = 204px.
        assert!((roi.crop_side - 120.0 * 1.70).abs() < 1.0);

        // Tilted 90 degrees clockwise (wrist -> middle MCP points right): angle should track rotation.
        let mut tilted = [[0.0f32; 2]; 21];
        for i in 0..21 {
            let dx = hand[i][0] * 640.0 - 320.0;
            let dy = hand[i][1] * 360.0 - 210.0;
            tilted[i] = [(320.0 - dy) / 640.0, (210.0 + dx) / 360.0];
        }
        let tilted_roi = HandRoi::from_landmarks(&tilted, 640, 360, ROI_MARGIN_RATIO)
            .expect("rotated hand produces valid ROI");
        assert!((tilted_roi.angle.abs() - std::f32::consts::FRAC_PI_2).abs() < 0.05);
        assert!((tilted_roi.crop_side - 120.0 * 1.70).abs() < 1.5);

        // Hand pushed out to the left frame edge must return None to trigger palm_detector fallback.
        let mut edge_clipped = hand;
        for pt in &mut edge_clipped {
            pt[0] = (pt[0] - 0.48).clamp(0.0, 1.0);
        }
        assert!(
            HandRoi::from_landmarks(&edge_clipped, 640, 360, ROI_MARGIN_RATIO).is_none(),
            "edge-clipped hand must fall back to full-frame palm detection"
        );

        // Degenerate zero-size hand must also return None.
        let collapsed = [[0.50f32, 0.50]; 21];
        assert!(HandRoi::from_landmarks(&collapsed, 640, 360, ROI_MARGIN_RATIO).is_none());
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

        let rgba = vec![96u8; 640 * 360 * 4];
        let (face_ok, palm_ok, hand_ok) = pipe.smoke_verify_all_sessions(&rgba, 640, 360);
        assert!(face_ok, "YuNet face session inference failed");
        assert!(palm_ok, "Palm detection session inference failed");
        assert!(hand_ok, "HandPose 21-point session inference failed");
    }
}
