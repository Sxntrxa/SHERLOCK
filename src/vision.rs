use crate::audio::AudioState;
use crate::onnx_vision::{is_open_palm_21, FaceOverlay, OnnxVisionPipeline};
use crate::optics::{HoloState, OpticsMode};
use crate::watson::{LogTone, WatsonState};
use bevy::prelude::*;
use linux_video::types::{BufferType, CapabilityFlag, ContentType, FourCc, In, Mmap, PixFormat};
use linux_video::Device;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use zune_jpeg::JpegDecoder;

pub const PINCH_ENGAGE: f32 = 0.04;
pub const PINCH_RELEASE: f32 = 0.06;
pub const PINCH_DEADZONE: f32 = 0.0032;
pub const OPEN_PALM_HOLD_SECS: f32 = 1.0;

pub const CUSTOM_GESTURE_RECORD_SECS: f32 = 2.0;
pub const CUSTOM_GESTURE_SIMILARITY_THRESHOLD: f32 = 0.92;
pub const CUSTOM_GESTURE_HOLD_SECS: f32 = 0.6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GestureCommand {
    Explode,
    Collapse,
    Reset,
    #[serde(rename = "mode:peppers_ghost")]
    ModePeppersGhost,
    #[serde(rename = "mode:monitor")]
    ModeMonitor,
    PauseMotion,
    TogglePreview,
    RecenterHead,
}

impl GestureCommand {
    pub const ALL: [Self; 8] = [
        Self::Explode,
        Self::Collapse,
        Self::Reset,
        Self::ModePeppersGhost,
        Self::ModeMonitor,
        Self::PauseMotion,
        Self::TogglePreview,
        Self::RecenterHead,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Explode => "explode",
            Self::Collapse => "collapse",
            Self::Reset => "reset",
            Self::ModePeppersGhost => "mode:peppers_ghost",
            Self::ModeMonitor => "mode:monitor",
            Self::PauseMotion => "pause_motion",
            Self::TogglePreview => "toggle_preview",
            Self::RecenterHead => "recenter_head",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomGesture {
    pub name: String,
    pub command: GestureCommand,
    pub vector: Vec<f32>,
}

impl CustomGesture {
    pub fn as_array42(&self) -> Option<[f32; 42]> {
        if self.vector.len() != 42 {
            return None;
        }
        let mut arr = [0.0f32; 42];
        arr.copy_from_slice(&self.vector);
        Some(arr)
    }
}

pub fn default_gestures_path() -> PathBuf {
    let base = std::env::var("XDG_DATA_HOME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".local/share"))
        })
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("sherlock").join("gestures.json")
}

pub fn load_custom_gestures(path: &Path) -> Vec<CustomGesture> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<CustomGesture>>(&raw)
        .unwrap_or_default()
        .into_iter()
        .filter(|g| !g.name.trim().is_empty() && g.vector.len() == 42)
        .collect()
}

pub fn save_custom_gestures(path: &Path, gestures: &[CustomGesture]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let body = serde_json::to_string_pretty(gestures)
        .map_err(|e| format!("Failed to serialize gestures JSON: {e}"))?;
    fs::write(path, body).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub fn normalize_hand_landmarks(landmarks: &[[f32; 2]; 21]) -> Option<[f32; 42]> {
    let wx = landmarks[0][0];
    let wy = landmarks[0][1];
    let ref_dx = landmarks[9][0] - wx;
    let ref_dy = landmarks[9][1] - wy;
    let scale = (ref_dx * ref_dx + ref_dy * ref_dy).sqrt();
    if !scale.is_finite() || scale < 1e-4 {
        return None;
    }

    let mut out = [0.0f32; 42];
    for i in 0..21 {
        out[i * 2] = (landmarks[i][0] - wx) / scale;
        out[i * 2 + 1] = (landmarks[i][1] - wy) / scale;
    }
    Some(out)
}

pub fn cosine_similarity(a: &[f32; 42], b: &[f32; 42]) -> f32 {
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

pub fn average_hand_vectors(samples: &[[f32; 42]]) -> Option<[f32; 42]> {
    if samples.is_empty() {
        return None;
    }
    let mut acc = [0.0f32; 42];
    for s in samples {
        for i in 0..42 {
            acc[i] += s[i];
        }
    }
    let inv = 1.0 / samples.len() as f32;
    for v in &mut acc {
        *v *= inv;
    }
    Some(acc)
}

#[derive(Debug, Clone, Default)]
pub struct CustomMatchOutput {
    pub active_name: Option<String>,
    pub score: f32,
    pub progress: f32,
    pub triggered: Option<CustomGesture>,
}

#[derive(Debug, Clone, Default)]
pub struct CustomGestureMatcher {
    candidate_name: Option<String>,
    held_secs: f32,
    // Prevents repeated command firing while user keeps holding the same trained pose.
    latched: bool,
}

impl CustomGestureMatcher {
    pub fn reset(&mut self) {
        self.candidate_name = None;
        self.held_secs = 0.0;
        self.latched = false;
    }

    pub fn update(
        &mut self,
        hand_vec: &[f32; 42],
        gestures: &[CustomGesture],
        dt_secs: f32,
    ) -> CustomMatchOutput {
        let mut best: Option<(&CustomGesture, f32)> = None;
        for g in gestures {
            let Some(ref_vec) = g.as_array42() else {
                continue;
            };
            let sim = cosine_similarity(hand_vec, &ref_vec);
            if sim >= CUSTOM_GESTURE_SIMILARITY_THRESHOLD {
                if best.map(|(_, s)| sim > s).unwrap_or(true) {
                    best = Some((g, sim));
                }
            }
        }

        let Some((matched, score)) = best else {
            self.reset();
            return CustomMatchOutput::default();
        };

        let same_candidate = self.candidate_name.as_deref() == Some(matched.name.as_str());
        if !same_candidate {
            self.candidate_name = Some(matched.name.clone());
            self.held_secs = 0.0;
            self.latched = false;
        }

        if self.latched {
            return CustomMatchOutput {
                active_name: Some(matched.name.clone()),
                score,
                progress: 1.0,
                triggered: None,
            };
        }

        self.held_secs += dt_secs.max(0.0);
        let progress = (self.held_secs / CUSTOM_GESTURE_HOLD_SECS).clamp(0.0, 1.0);
        if self.held_secs >= CUSTOM_GESTURE_HOLD_SECS {
            self.latched = true;
            CustomMatchOutput {
                active_name: Some(matched.name.clone()),
                score,
                progress: 1.0,
                triggered: Some(matched.clone()),
            }
        } else {
            CustomMatchOutput {
                active_name: Some(matched.name.clone()),
                score,
                progress,
                triggered: None,
            }
        }
    }
}

struct GestureRecorder {
    name: String,
    command: GestureCommand,
    elapsed_secs: f32,
    samples: Vec<[f32; 42]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveGesture {
    None,
    OrbitPinch,
    ExplodeDualPinch,
    OpenPalmHold,
    ResetTriggered,
}

impl ActiveGesture {
    pub fn hud_badge(self) -> &'static str {
        match self {
            Self::None => "IDLE",
            Self::OrbitPinch => "1-HAND ORBIT",
            Self::ExplodeDualPinch => "2-HAND EXPLODE",
            Self::OpenPalmHold | Self::ResetTriggered => "RESETTING...",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandSample {
    pub landmarks: [[f32; 2]; 21],
    pub thumb_tip: Vec2,
    pub index_tip: Vec2,
    pub open_palm: bool,
}

impl HandSample {
    pub fn from_landmarks(landmarks: [[f32; 2]; 21]) -> Self {
        Self {
            thumb_tip: Vec2::from_array(landmarks[4]),
            index_tip: Vec2::from_array(landmarks[8]),
            open_palm: is_open_palm_21(&landmarks),
            landmarks,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HandOverlay {
    pub landmarks: [[f32; 2]; 21],
    pub pinched: bool,
    pub pinch_centroid: Vec2,
}

#[derive(Debug, Clone, Copy)]
pub struct SpanOverlay {
    pub points: [Vec2; 2],
    pub distance: f32,
}

#[derive(Debug, Clone, Default)]
pub struct LandmarkFrame {
    pub head_offset: Option<Vec3>,
    pub face: Option<FaceOverlay>,
    pub hands: Vec<HandSample>,
}

#[derive(Debug, Clone, Default)]
pub struct GestureDelta {
    pub head_offset: Option<Vec3>,
    pub rotate_delta: Option<Vec2>,
    pub explode_target: Option<f32>,
    pub reset_triggered: bool,
    pub gesture: Option<ActiveGesture>,
    pub open_palm_progress: f32,
    pub hands_overlay: Vec<HandOverlay>,
    pub span_overlay: Option<SpanOverlay>,
}

#[derive(Debug, Clone)]
pub struct GestureProcessor {
    smoothed_head: Vec3,
    head_origin_bias: Vec3,
    last_raw_head: Option<Vec3>,
    pinch_states: [bool; 2],
    single_pinch_pos: Option<Vec2>,
    dual_span_baseline: Option<f32>,
    dual_explode_baseline: f32,
    smoothed_span: f32,
    open_palm_held_secs: f32,
    // Stays latched after a reset until the user closes or lowers their open palm.
    open_palm_latched: bool,
}

impl Default for GestureProcessor {
    fn default() -> Self {
        Self {
            smoothed_head: Vec3::ZERO,
            head_origin_bias: Vec3::ZERO,
            last_raw_head: None,
            pinch_states: [false, false],
            single_pinch_pos: None,
            dual_span_baseline: None,
            dual_explode_baseline: 0.0,
            smoothed_span: 0.0,
            open_palm_held_secs: 0.0,
            open_palm_latched: false,
        }
    }
}

impl GestureProcessor {
    pub fn reset(&mut self) {
        self.pinch_states = [false, false];
        self.single_pinch_pos = None;
        self.dual_span_baseline = None;
        self.open_palm_held_secs = 0.0;
        self.open_palm_latched = false;
    }

    pub fn reset_open_palm(&mut self) {
        self.open_palm_held_secs = 0.0;
        self.open_palm_latched = false;
    }

    pub fn recenter_head(&mut self) {
        if let Some(raw) = self.last_raw_head {
            self.head_origin_bias = raw;
            self.smoothed_head = Vec3::ZERO;
        } else {
            self.head_origin_bias = Vec3::ZERO;
            self.smoothed_head = Vec3::ZERO;
        }
    }

    pub fn update(
        &mut self,
        frame: &LandmarkFrame,
        dt_secs: f32,
        current_explode: f32,
        smoothing: f32,
    ) -> GestureDelta {
        let mut out = GestureDelta::default();

        let alpha = smoothing.clamp(0.05, 0.85);
        let head_alpha = (alpha * 0.8).clamp(0.05, 0.75);

        if let Some(raw_head) = frame.head_offset {
            self.last_raw_head = Some(raw_head);
            let centered = raw_head - self.head_origin_bias;
            self.smoothed_head = self.smoothed_head.lerp(centered, head_alpha);
            out.head_offset = Some(self.smoothed_head);
        }

        if frame.hands.is_empty() {
            self.reset();
            out.gesture = Some(ActiveGesture::None);
            return out;
        }

        let mut pinched_centroids: Vec<Vec2> = Vec::with_capacity(2);
        for (idx, hand) in frame.hands.iter().take(2).enumerate() {
            let pinch_dist = hand.thumb_tip.distance(hand.index_tip);
            let mut pinched = self.pinch_states[idx];
            if !pinched && pinch_dist < PINCH_ENGAGE {
                pinched = true;
            } else if pinched && pinch_dist > PINCH_RELEASE {
                pinched = false;
            }
            self.pinch_states[idx] = pinched;

            let centroid = (hand.thumb_tip + hand.index_tip) * 0.5;
            out.hands_overlay.push(HandOverlay {
                landmarks: hand.landmarks,
                pinched,
                pinch_centroid: centroid,
            });

            if pinched {
                pinched_centroids.push(centroid);
            }
        }

        if frame.hands.len() < 2 {
            self.pinch_states[1] = false;
        }

        if pinched_centroids.len() == 2 {
            self.single_pinch_pos = None;
            self.open_palm_held_secs = 0.0;
            self.open_palm_latched = false;

            let raw_span = pinched_centroids[0].distance(pinched_centroids[1]);
            out.span_overlay = Some(SpanOverlay {
                points: [pinched_centroids[0], pinched_centroids[1]],
                distance: raw_span,
            });

            match self.dual_span_baseline {
                None => {
                    self.dual_span_baseline = Some(raw_span);
                    self.smoothed_span = raw_span;
                    self.dual_explode_baseline = current_explode;
                }
                Some(baseline) => {
                    self.smoothed_span += (raw_span - self.smoothed_span) * alpha;
                    let delta = self.smoothed_span - baseline;
                    out.explode_target =
                        Some((self.dual_explode_baseline + delta * 2.4).clamp(0.0, 1.0));
                }
            }
            out.gesture = Some(ActiveGesture::ExplodeDualPinch);
            return out;
        }

        self.dual_span_baseline = None;

        if pinched_centroids.len() == 1 {
            self.open_palm_held_secs = 0.0;
            self.open_palm_latched = false;
            let target = pinched_centroids[0];
            match self.single_pinch_pos {
                None => {
                    self.single_pinch_pos = Some(target);
                }
                Some(prev) => {
                    let next = prev.lerp(target, alpha);
                    let delta = next - prev;
                    let dist = delta.length();
                    if dist > PINCH_DEADZONE {
                        self.single_pinch_pos = Some(next);
                        // Subtract deadzone radius continuously to avoid a jump when leaving rest.
                        let effective = delta * ((dist - PINCH_DEADZONE) / dist);
                        // Coordinates are already mirrored horizontally so moving hand right orbits right.
                        out.rotate_delta = Some(Vec2::new(effective.x * 6.0, effective.y * 4.5));
                    }
                }
            }
            out.gesture = Some(ActiveGesture::OrbitPinch);
            return out;
        }

        self.single_pinch_pos = None;

        let any_open_palm = frame.hands.iter().any(|h| h.open_palm);
        if any_open_palm {
            if self.open_palm_latched {
                out.open_palm_progress = 1.0;
                out.gesture = Some(ActiveGesture::ResetTriggered);
                return out;
            }

            self.open_palm_held_secs += dt_secs.max(0.0);
            let progress = (self.open_palm_held_secs / OPEN_PALM_HOLD_SECS).clamp(0.0, 1.0);
            out.open_palm_progress = progress;

            if self.open_palm_held_secs >= OPEN_PALM_HOLD_SECS {
                self.open_palm_held_secs = 0.0;
                self.open_palm_latched = true;
                out.reset_triggered = true;
                out.gesture = Some(ActiveGesture::ResetTriggered);
            } else {
                out.gesture = Some(ActiveGesture::OpenPalmHold);
            }
            return out;
        }

        self.open_palm_held_secs = 0.0;
        self.open_palm_latched = false;
        out.gesture = Some(ActiveGesture::None);
        out
    }
}

#[derive(Debug, Clone)]
pub struct PreviewFrame {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionStatus {
    Off,
    ActiveV4l2 {
        device: String,
        width: u32,
        height: u32,
        pixel_format: String,
        onnx_hands: bool,
        onnx_face: bool,
    },
    FallbackError(String),
}

enum WorkerEvent {
    Started {
        device: String,
        width: u32,
        height: u32,
        pixel_format: String,
        onnx_hands: bool,
        onnx_face: bool,
        onnx_note: Option<String>,
    },
    Frame {
        landmarks: LandmarkFrame,
        dt_secs: f32,
        vision_fps: f32,
        frames_captured: u64,
    },
    Error(String),
    Stopped,
}

#[derive(Resource)]
pub struct VisionState {
    pub status: VisionStatus,
    pub detail: String,
    pub gesture: ActiveGesture,
    pub open_palm_progress: f32,
    pub frames_captured: u64,
    pub vision_fps: f32,
    pub preview_visible: bool,
    pub gesture_smoothing: f32,
    pub hands_overlay: Vec<HandOverlay>,
    pub face_overlay: Option<FaceOverlay>,
    pub span_overlay: Option<SpanOverlay>,
    pub custom_gestures: Vec<CustomGesture>,
    pub gestures_path: PathBuf,
    pub custom_gesture_label: Option<String>,
    pub custom_gesture_progress: f32,
    pub custom_gesture_score: f32,
    pub recording_gesture_name: Option<String>,
    pub recording_progress: f32,
    pub trainer_status: Option<String>,
    processor: GestureProcessor,
    recorder: Option<GestureRecorder>,
    custom_matcher: CustomGestureMatcher,
    stop_flag: Option<Arc<AtomicBool>>,
    preview_upload_enabled: Arc<AtomicBool>,
    latest_preview: Arc<Mutex<Option<PreviewFrame>>>,
    preview_seq: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
    event_rx: Option<Mutex<Receiver<WorkerEvent>>>,
}

impl Default for VisionState {
    fn default() -> Self {
        let gestures_path = default_gestures_path();
        let custom_gestures = load_custom_gestures(&gestures_path);
        Self {
            status: VisionStatus::Off,
            detail: "Camera off. Mouse Fallback active (drag orbit, scroll explode, R reset, P Ghost, V Preview).".to_string(),
            gesture: ActiveGesture::None,
            open_palm_progress: 0.0,
            frames_captured: 0,
            vision_fps: 0.0,
            preview_visible: true,
            gesture_smoothing: 0.30,
            hands_overlay: Vec::new(),
            face_overlay: None,
            span_overlay: None,
            custom_gestures,
            gestures_path,
            custom_gesture_label: None,
            custom_gesture_progress: 0.0,
            custom_gesture_score: 0.0,
            recording_gesture_name: None,
            recording_progress: 0.0,
            trainer_status: None,
            processor: GestureProcessor::default(),
            recorder: None,
            custom_matcher: CustomGestureMatcher::default(),
            stop_flag: None,
            preview_upload_enabled: Arc::new(AtomicBool::new(true)),
            latest_preview: Arc::new(Mutex::new(None)),
            preview_seq: Arc::new(AtomicU64::new(0)),
            worker: None,
            event_rx: None,
        }
    }
}

impl VisionState {
    pub fn is_active(&self) -> bool {
        matches!(self.status, VisionStatus::ActiveV4l2 { .. })
    }

    pub fn is_recording_gesture(&self) -> bool {
        self.recorder.is_some()
    }

    pub fn hud_gesture_badge(&self) -> String {
        if let Some(name) = &self.recording_gesture_name {
            let pct = (self.recording_progress * 100.0).round() as u32;
            return format!("RECORDING '{name}' {pct}%");
        }
        if let Some(name) = &self.custom_gesture_label {
            return name.clone();
        }
        self.gesture.hud_badge().to_string()
    }

    pub fn start_gesture_recording(&mut self, name: &str, command: GestureCommand) {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            self.trainer_status = Some("กรุณาตั้งชื่อท่ามือก่อนบันทึก".to_string());
            return;
        }
        if !self.is_active() {
            self.trainer_status = Some("กรุณาเปิดกล้อง (Camera: On) ก่อนบันทึกท่ามือ".to_string());
            return;
        }
        self.custom_matcher.reset();
        self.custom_gesture_label = None;
        self.custom_gesture_progress = 0.0;
        self.custom_gesture_score = 0.0;
        self.recording_gesture_name = Some(trimmed.to_string());
        self.recording_progress = 0.0;
        self.trainer_status = Some(format!("ค้างท่ามือ '{trimmed}' ไว้ 2 วินาที..."));
        self.recorder = Some(GestureRecorder {
            name: trimmed.to_string(),
            command,
            elapsed_secs: 0.0,
            samples: Vec::with_capacity(64),
        });
    }

    pub fn delete_custom_gesture(&mut self, index: usize) {
        if index >= self.custom_gestures.len() {
            return;
        }
        let removed = self.custom_gestures.remove(index);
        self.custom_matcher.reset();
        match save_custom_gestures(&self.gestures_path, &self.custom_gestures) {
            Ok(()) => {
                self.trainer_status = Some(format!("ลบท่ามือ '{}' แล้วครับ", removed.name));
            }
            Err(err) => {
                self.trainer_status = Some(format!("บันทึกไฟล์ท่ามือไม่สำเร็จ: {err}"));
            }
        }
    }

    pub fn set_preview_upload_enabled(&self, enabled: bool) {
        self.preview_upload_enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn preview_sequence(&self) -> u64 {
        self.preview_seq.load(Ordering::Acquire)
    }

    pub fn take_latest_preview_frame(&self) -> Option<PreviewFrame> {
        self.latest_preview.lock().ok().and_then(|mut slot| slot.take())
    }

    pub fn recenter_head(&mut self) {
        self.processor.recenter_head();
    }

    pub fn toggle_camera(&mut self) {
        if self.stop_flag.is_some() {
            self.stop_camera();
        } else {
            self.start_camera();
        }
    }

    pub fn start_camera(&mut self) {
        self.stop_camera();

        let (tx, rx) = mpsc::channel::<WorkerEvent>();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let preview_flag = Arc::clone(&self.preview_upload_enabled);
        let latest_preview = Arc::clone(&self.latest_preview);
        let preview_seq = Arc::clone(&self.preview_seq);

        let handle = thread::Builder::new()
            .name("sherlock-v4l2-vision".to_string())
            .spawn(move || {
                v4l2_capture_worker(stop_clone, preview_flag, latest_preview, preview_seq, tx)
            })
            .ok();

        if let Some(h) = handle {
            self.stop_flag = Some(stop_flag);
            self.worker = Some(h);
            self.event_rx = Some(Mutex::new(rx));
            self.detail = "Opening native Linux V4L2 camera at 640x480...".to_string();
        } else {
            self.status = VisionStatus::FallbackError("Thread spawn failed".to_string());
            self.detail = "Failed to start V4L2 capture thread. Mouse Fallback active.".to_string();
        }
    }

    pub fn stop_camera(&mut self) {
        if let Some(flag) = self.stop_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.event_rx = None;
        self.processor.reset();
        self.recorder = None;
        self.recording_gesture_name = None;
        self.recording_progress = 0.0;
        self.custom_matcher.reset();
        self.custom_gesture_label = None;
        self.custom_gesture_progress = 0.0;
        self.custom_gesture_score = 0.0;
        self.status = VisionStatus::Off;
        self.gesture = ActiveGesture::None;
        self.open_palm_progress = 0.0;
        self.frames_captured = 0;
        self.vision_fps = 0.0;
        self.hands_overlay.clear();
        self.face_overlay = None;
        self.span_overlay = None;
        if let Ok(mut slot) = self.latest_preview.lock() {
            *slot = None;
        }
        self.detail =
            "Camera off. Mouse Fallback active (drag orbit, scroll explode, R reset, P Ghost, V Preview)."
                .to_string();
    }
}

impl Drop for VisionState {
    fn drop(&mut self) {
        if let Some(flag) = self.stop_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PixelEncoding {
    Yuyv,
    Mjpg,
    Rgb24,
    Bgr24,
}

impl PixelEncoding {
    fn label(self) -> &'static str {
        match self {
            Self::Yuyv => "YUYV",
            Self::Mjpg => "MJPG",
            Self::Rgb24 => "RGB3",
            Self::Bgr24 => "BGR3",
        }
    }

    fn from_fourcc(fc: FourCc) -> Option<Self> {
        match fc {
            FourCc::Yuyv => Some(Self::Yuyv),
            FourCc::Mjpeg | FourCc::Jpeg => Some(Self::Mjpg),
            FourCc::Rgb24 => Some(Self::Rgb24),
            FourCc::Bgr24 => Some(Self::Bgr24),
            _ => None,
        }
    }
}

fn model_directory() -> PathBuf {
    std::env::var("SHERLOCK_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("models"))
}

fn open_first_v4l2_camera() -> Result<(String, Device, u32, u32, PixelEncoding), String> {
    let devices = Device::list().map_err(|e| format!("Cannot enumerate /dev/video*: {e}"))?;
    let mut candidates: Vec<PathBuf> = devices.filter_map(|d| d.ok()).collect();
    candidates.sort();

    if candidates.is_empty() {
        return Err("No V4L2 webcam found under /dev/video*.".to_string());
    }

    let mut last_err = "No video-capture capable V4L2 device found.".to_string();
    for path in candidates {
        let dev = match Device::open(&path) {
            Ok(d) => d,
            Err(err) => {
                last_err = format!("{}: {err}", path.display());
                continue;
            }
        };

        let Ok(caps) = dev.capabilities() else {
            continue;
        };
        if !caps
            .capabilities()
            .contains(CapabilityFlag::VideoCapture)
        {
            continue;
        }

        let mut negotiated_w = 640u32;
        let mut negotiated_h = 480u32;
        let mut encoding = PixelEncoding::Yuyv;

        if let Ok(mut fmt) = dev.format(BufferType::VideoCapture) {
            // Prefer MJPG or YUYV at 640x480 for fast native decoding on Linux UVC webcams.
            for preferred in [FourCc::Mjpeg, FourCc::Yuyv] {
                if let Some(pix) = fmt.try_mut::<PixFormat>() {
                    pix.set_width(640);
                    pix.set_height(480);
                    pix.set_pixel_format(preferred);
                }
                if dev.set_format(&mut fmt).is_ok() {
                    if let Some(pix) = fmt.try_ref::<PixFormat>() {
                        if let Some(enc) = PixelEncoding::from_fourcc(pix.pixel_format()) {
                            negotiated_w = pix.width();
                            negotiated_h = pix.height();
                            encoding = enc;
                            break;
                        }
                    }
                }
            }

            if let Ok(cur) = dev.format(BufferType::VideoCapture) {
                if let Some(pix) = cur.try_ref::<PixFormat>() {
                    negotiated_w = pix.width();
                    negotiated_h = pix.height();
                    if let Some(enc) = PixelEncoding::from_fourcc(pix.pixel_format()) {
                        encoding = enc;
                    }
                }
            }
        }

        return Ok((
            path.display().to_string(),
            dev,
            negotiated_w,
            negotiated_h,
            encoding,
        ));
    }

    Err(last_err)
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

pub fn decode_yuyv_mirrored_rgba(src: &[u8], width: usize, height: usize, dst: &mut Vec<u8>) -> bool {
    let needed = width * height * 2;
    if src.len() < needed || width < 2 || width % 2 != 0 {
        return false;
    }
    dst.resize(width * height * 4, 255);

    for y in 0..height {
        let row_src = y * width * 2;
        let row_dst = y * width * 4;
        for x in (0..width).step_by(2) {
            let i = row_src + x * 2;
            let y0 = src[i] as i32;
            let u = src[i + 1] as i32 - 128;
            let y1 = src[i + 2] as i32;
            let v = src[i + 3] as i32 - 128;

            let c0 = (y0 - 16).max(0) * 298;
            let c1 = (y1 - 16).max(0) * 298;
            let r_delta = 409 * v + 128;
            let g_delta = -100 * u - 208 * v + 128;
            let b_delta = 516 * u + 128;

            // Mirror horizontally so the preview and ONNX coordinates match user hand motion.
            let mx0 = width - 1 - x;
            let mx1 = width - 2 - x;

            let d0 = row_dst + mx0 * 4;
            dst[d0] = clamp_u8((c0 + r_delta) >> 8);
            dst[d0 + 1] = clamp_u8((c0 + g_delta) >> 8);
            dst[d0 + 2] = clamp_u8((c0 + b_delta) >> 8);
            dst[d0 + 3] = 255;

            let d1 = row_dst + mx1 * 4;
            dst[d1] = clamp_u8((c1 + r_delta) >> 8);
            dst[d1 + 1] = clamp_u8((c1 + g_delta) >> 8);
            dst[d1 + 2] = clamp_u8((c1 + b_delta) >> 8);
            dst[d1 + 3] = 255;
        }
    }
    true
}

fn decode_mjpg_mirrored_rgba(
    src: &[u8],
    fallback_w: usize,
    fallback_h: usize,
    dst: &mut Vec<u8>,
) -> Option<(usize, usize)> {
    let mut decoder = JpegDecoder::new(Cursor::new(src));
    let rgb = decoder.decode().ok()?;
    let (w, h) = decoder
        .dimensions()
        .unwrap_or((fallback_w, fallback_h));
    if w == 0 || h == 0 {
        return None;
    }

    dst.resize(w * h * 4, 255);
    let channels = rgb.len() / (w * h);
    if channels == 3 {
        for y in 0..h {
            let row_src = y * w * 3;
            let row_dst = y * w * 4;
            for x in 0..w {
                let si = row_src + x * 3;
                let di = row_dst + (w - 1 - x) * 4;
                dst[di] = rgb[si];
                dst[di + 1] = rgb[si + 1];
                dst[di + 2] = rgb[si + 2];
                dst[di + 3] = 255;
            }
        }
        Some((w, h))
    } else if channels == 1 {
        for y in 0..h {
            let row_src = y * w;
            let row_dst = y * w * 4;
            for x in 0..w {
                let luma = rgb[row_src + x];
                let di = row_dst + (w - 1 - x) * 4;
                dst[di] = luma;
                dst[di + 1] = luma;
                dst[di + 2] = luma;
                dst[di + 3] = 255;
            }
        }
        Some((w, h))
    } else {
        None
    }
}

fn decode_raw_rgb_mirrored_rgba(
    src: &[u8],
    width: usize,
    height: usize,
    bgr: bool,
    dst: &mut Vec<u8>,
) -> bool {
    if src.len() < width * height * 3 {
        return false;
    }
    dst.resize(width * height * 4, 255);
    for y in 0..height {
        let row_src = y * width * 3;
        let row_dst = y * width * 4;
        for x in 0..width {
            let si = row_src + x * 3;
            let di = row_dst + (width - 1 - x) * 4;
            if bgr {
                dst[di] = src[si + 2];
                dst[di + 1] = src[si + 1];
                dst[di + 2] = src[si];
            } else {
                dst[di] = src[si];
                dst[di + 1] = src[si + 1];
                dst[di + 2] = src[si + 2];
            }
            dst[di + 3] = 255;
        }
    }
    true
}

fn decode_frame(
    encoding: PixelEncoding,
    raw: &[u8],
    width: usize,
    height: usize,
    rgba_buf: &mut Vec<u8>,
) -> Option<(usize, usize)> {
    match encoding {
        PixelEncoding::Yuyv => {
            decode_yuyv_mirrored_rgba(raw, width, height, rgba_buf).then_some((width, height))
        }
        PixelEncoding::Mjpg => decode_mjpg_mirrored_rgba(raw, width, height, rgba_buf),
        PixelEncoding::Rgb24 => {
            decode_raw_rgb_mirrored_rgba(raw, width, height, false, rgba_buf)
                .then_some((width, height))
        }
        PixelEncoding::Bgr24 => {
            decode_raw_rgb_mirrored_rgba(raw, width, height, true, rgba_buf)
                .then_some((width, height))
        }
    }
}

fn v4l2_capture_worker(
    stop_flag: Arc<AtomicBool>,
    preview_upload_enabled: Arc<AtomicBool>,
    latest_preview: Arc<Mutex<Option<PreviewFrame>>>,
    preview_seq: Arc<AtomicU64>,
    tx: Sender<WorkerEvent>,
) {
    let (device_name, device, width, height, encoding) = match open_first_v4l2_camera() {
        Ok(opened) => opened,
        Err(reason) => {
            let _ = tx.send(WorkerEvent::Error(reason));
            return;
        }
    };

    let mut onnx = match OnnxVisionPipeline::try_load(&model_directory()) {
        Ok(pipe) => (Some(pipe), None),
        Err(note) => (None, Some(note)),
    };

    let onnx_hands = onnx.0.as_ref().map(|p| p.has_hands()).unwrap_or(false);
    let onnx_face = onnx.0.as_ref().map(|p| p.has_face()).unwrap_or(false);

    let stream = match device.stream::<In, Mmap>(ContentType::Video, 4) {
        Ok(s) => s,
        Err(err) => {
            let _ = tx.send(WorkerEvent::Error(format!(
                "V4L2 mmap stream failed on {device_name}: {err}"
            )));
            return;
        }
    };

    if tx
        .send(WorkerEvent::Started {
            device: device_name,
            width,
            height,
            pixel_format: encoding.label().to_string(),
            onnx_hands,
            onnx_face,
            onnx_note: onnx.1.take(),
        })
        .is_err()
    {
        return;
    }

    let mut frame_count: u64 = 0;
    let mut last_tick = Instant::now();
    let mut ema_fps = 0.0f32;
    let mut rgba_buf = Vec::with_capacity((width * height * 4) as usize);

    while !stop_flag.load(Ordering::Relaxed) {
        match stream.next() {
            Ok(buffer) => {
                let decoded_dims = {
                    let guard = buffer.lock();
                    decode_frame(
                        encoding,
                        guard.as_ref(),
                        width as usize,
                        height as usize,
                        &mut rgba_buf,
                    )
                };

                let Some((fw, fh)) = decoded_dims else {
                    continue;
                };

                frame_count += 1;
                let now = Instant::now();
                let dt = (now - last_tick).as_secs_f32().clamp(0.001, 0.25);
                last_tick = now;
                let inst_fps = 1.0 / dt;
                ema_fps = if ema_fps <= 0.1 {
                    inst_fps
                } else {
                    ema_fps * 0.85 + inst_fps * 0.15
                };

                let mut landmarks = LandmarkFrame::default();
                if let Some(pipeline) = onnx.0.as_mut() {
                    let inferred = pipeline.infer(&rgba_buf, fw, fh);
                    landmarks.face = inferred.face;
                    landmarks.head_offset = inferred.head_offset;
                    landmarks.hands = inferred
                        .hands
                        .into_iter()
                        .map(HandSample::from_landmarks)
                        .collect();
                }

                // Skip RGBA preview copy when preview panel is hidden or Pepper's Ghost is active.
                if preview_upload_enabled.load(Ordering::Relaxed) {
                    if let Ok(mut slot) = latest_preview.lock() {
                        *slot = Some(PreviewFrame {
                            width: fw,
                            height: fh,
                            rgba: rgba_buf.clone(),
                        });
                        preview_seq.fetch_add(1, Ordering::Release);
                    }
                }

                if tx
                    .send(WorkerEvent::Frame {
                        landmarks,
                        dt_secs: dt,
                        vision_fps: ema_fps,
                        frames_captured: frame_count,
                    })
                    .is_err()
                {
                    break;
                }
            }
            Err(err) => {
                let _ = tx.send(WorkerEvent::Error(format!("V4L2 capture read error: {err}")));
                return;
            }
        }
    }

    let _ = tx.send(WorkerEvent::Stopped);
}

pub struct VisionPlugin;

impl Plugin for VisionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<VisionState>()
            .add_systems(Update, poll_vision_worker);
    }
}

fn execute_custom_gesture_command(
    command: GestureCommand,
    holo: &mut HoloState,
    vision: &mut VisionState,
) -> String {
    match command {
        GestureCommand::Explode => {
            holo.set_explode(1.0);
            "แยกชิ้นส่วน 100 เปอร์เซ็นต์ครับ".to_string()
        }
        GestureCommand::Collapse => {
            holo.set_explode(0.0);
            "ประกอบชิ้นส่วนกลับแล้วครับ".to_string()
        }
        GestureCommand::Reset => {
            holo.reset_pose();
            "รีเซ็ตมุมมองกลับค่าเริ่มต้นแล้วครับ".to_string()
        }
        GestureCommand::ModePeppersGhost => {
            holo.optics_mode = OpticsMode::PeppersGhost;
            "สลับเป็นโหมดเพปเปอร์โกสต์แล้วครับ".to_string()
        }
        GestureCommand::ModeMonitor => {
            holo.optics_mode = OpticsMode::Monitor;
            "สลับเป็นโหมดจอมอนิเตอร์แล้วครับ".to_string()
        }
        GestureCommand::PauseMotion => {
            holo.motion_paused = !holo.motion_paused;
            if holo.motion_paused {
                holo.angular_velocity = Vec2::ZERO;
                "หยุดการหมุนโฮโลแกรมชั่วคราวแล้วครับ".to_string()
            } else {
                "เปิดการหมุนโฮโลแกรมต่อแล้วครับ".to_string()
            }
        }
        GestureCommand::TogglePreview => {
            vision.preview_visible = !vision.preview_visible;
            if vision.preview_visible {
                "เปิดหน้าต่างภาพกล้องแล้วครับ".to_string()
            } else {
                "ปิดหน้าต่างภาพกล้องแล้วครับ".to_string()
            }
        }
        GestureCommand::RecenterHead => {
            vision.recenter_head();
            holo.set_head_offset(Vec3::ZERO);
            "ตั้งศูนย์ตำแหน่งศีรษะใหม่แล้วครับ".to_string()
        }
    }
}

fn poll_vision_worker(
    mut vision: ResMut<VisionState>,
    mut holo: ResMut<HoloState>,
    mut watson: ResMut<WatsonState>,
    audio: Res<AudioState>,
) {
    let mut events = Vec::new();
    if let Some(rx_lock) = &vision.event_rx {
        if let Ok(rx) = rx_lock.lock() {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }
    }

    for ev in events {
        match ev {
            WorkerEvent::Started {
                device,
                width,
                height,
                pixel_format,
                onnx_hands,
                onnx_face,
                onnx_note,
            } => {
                vision.status = VisionStatus::ActiveV4l2 {
                    device: device.clone(),
                    width,
                    height,
                    pixel_format: pixel_format.clone(),
                    onnx_hands,
                    onnx_face,
                };
                holo.camera_tracking_active = onnx_face || onnx_hands;
                vision.detail = if onnx_hands && onnx_face {
                    format!("V4L2 {device} ({width}x{height} {pixel_format}) + ONNX Hand/Face active.")
                } else if let Some(note) = onnx_note {
                    format!("V4L2 {device} ({width}x{height} {pixel_format}) live. {note} Mouse Fallback active.")
                } else {
                    format!("V4L2 {device} ({width}x{height} {pixel_format}) partial ONNX loaded.")
                };
            }
            WorkerEvent::Frame {
                landmarks,
                dt_secs,
                vision_fps,
                frames_captured,
            } => {
                vision.frames_captured = frames_captured;
                vision.vision_fps = vision_fps;
                vision.face_overlay = landmarks.face;

                if let Some(mut rec) = vision.recorder.take() {
                    vision.hands_overlay = landmarks
                        .hands
                        .iter()
                        .take(2)
                        .map(|h| HandOverlay {
                            landmarks: h.landmarks,
                            pinched: false,
                            pinch_centroid: (h.thumb_tip + h.index_tip) * 0.5,
                        })
                        .collect();
                    vision.span_overlay = None;

                    rec.elapsed_secs += dt_secs.max(0.0);
                    if let Some(primary) = landmarks.hands.first() {
                        if let Some(norm) = normalize_hand_landmarks(&primary.landmarks) {
                            rec.samples.push(norm);
                        }
                    }

                    if rec.elapsed_secs >= CUSTOM_GESTURE_RECORD_SECS {
                        vision.recording_gesture_name = None;
                        vision.recording_progress = 0.0;
                        if rec.samples.len() >= 3 {
                            if let Some(avg) = average_hand_vectors(&rec.samples) {
                                let new_gesture = CustomGesture {
                                    name: rec.name.clone(),
                                    command: rec.command,
                                    vector: avg.to_vec(),
                                };
                                let lower_name = rec.name.to_lowercase();
                                if let Some(existing) = vision
                                    .custom_gestures
                                    .iter_mut()
                                    .find(|g| g.name.to_lowercase() == lower_name)
                                {
                                    *existing = new_gesture;
                                } else {
                                    vision.custom_gestures.push(new_gesture);
                                }
                                match save_custom_gestures(
                                    &vision.gestures_path,
                                    &vision.custom_gestures,
                                ) {
                                    Ok(()) => {
                                        let msg = format!(
                                            "บันทึกท่ามือ '{}' -> {} ({} เฟรม) แล้วครับ",
                                            rec.name,
                                            rec.command.label(),
                                            rec.samples.len()
                                        );
                                        vision.trainer_status = Some(msg.clone());
                                        watson.push_log("TRAINER", msg, LogTone::Tool);
                                    }
                                    Err(err) => {
                                        vision.trainer_status =
                                            Some(format!("บันทึกไฟล์ท่ามือไม่สำเร็จ: {err}"));
                                    }
                                }
                            }
                        } else {
                            vision.trainer_status =
                                Some("ไม่พบมือในกรอบกล้องระหว่างบันทึก 2 วินาที".to_string());
                        }
                    } else {
                        vision.recording_progress =
                            (rec.elapsed_secs / CUSTOM_GESTURE_RECORD_SECS).clamp(0.0, 1.0);
                        vision.recorder = Some(rec);
                    }
                    continue;
                }

                let current_explode = holo.target_explode;
                let smoothing = vision.gesture_smoothing;
                let delta = vision
                    .processor
                    .update(&landmarks, dt_secs, current_explode, smoothing);

                vision.hands_overlay = delta.hands_overlay;
                vision.span_overlay = delta.span_overlay;

                let is_pinching = matches!(
                    delta.gesture,
                    Some(ActiveGesture::OrbitPinch | ActiveGesture::ExplodeDualPinch)
                );

                let custom_match = if !is_pinching && !vision.custom_gestures.is_empty() {
                    if let Some(primary) = landmarks.hands.first() {
                        if let Some(norm) = normalize_hand_landmarks(&primary.landmarks) {
                            let gestures_snapshot = vision.custom_gestures.clone();
                            vision
                                .custom_matcher
                                .update(&norm, &gestures_snapshot, dt_secs)
                        } else {
                            vision.custom_matcher.reset();
                            CustomMatchOutput::default()
                        }
                    } else {
                        vision.custom_matcher.reset();
                        CustomMatchOutput::default()
                    }
                } else {
                    vision.custom_matcher.reset();
                    CustomMatchOutput::default()
                };

                vision.custom_gesture_label = custom_match.active_name.clone();
                vision.custom_gesture_progress = custom_match.progress;
                vision.custom_gesture_score = custom_match.score;

                if custom_match.active_name.is_some() {
                    vision.processor.reset_open_palm();
                }

                if let Some(head) = delta.head_offset {
                    holo.camera_tracking_active = true;
                    holo.set_head_offset(head);
                }
                if let Some(rot) = delta.rotate_delta {
                    let mirror_sign = if holo.optics_mode == OpticsMode::PeppersGhost {
                        -1.0
                    } else {
                        1.0
                    };
                    holo.rotate_by(rot.x * mirror_sign, rot.y);
                }
                if let Some(explode) = delta.explode_target {
                    holo.set_explode(explode);
                }

                if let Some(triggered) = custom_match.triggered {
                    let reply =
                        execute_custom_gesture_command(triggered.command, &mut holo, &mut vision);
                    watson.push_log(
                        format!("GESTURE:{}", triggered.name),
                        reply.clone(),
                        LogTone::Tool,
                    );
                    audio.speak(&reply);
                } else if delta.reset_triggered && custom_match.active_name.is_none() {
                    holo.reset_pose();
                    let reply = "รีเซ็ตมุมมองกลับค่าเริ่มต้นแล้วครับ";
                    watson.push_log("VISION", reply, LogTone::Tool);
                    audio.speak(reply);
                }

                if let Some(gesture) = delta.gesture {
                    vision.gesture = gesture;
                }
                vision.open_palm_progress = if custom_match.active_name.is_some() {
                    0.0
                } else {
                    delta.open_palm_progress
                };
            }
            WorkerEvent::Error(reason) => {
                vision.stop_flag = None;
                vision.worker = None;
                vision.event_rx = None;
                vision.recorder = None;
                vision.recording_gesture_name = None;
                vision.recording_progress = 0.0;
                vision.custom_matcher.reset();
                vision.custom_gesture_label = None;
                holo.camera_tracking_active = false;
                vision.vision_fps = 0.0;
                vision.hands_overlay.clear();
                vision.face_overlay = None;
                vision.span_overlay = None;
                vision.status = VisionStatus::FallbackError(reason.clone());
                vision.detail = format!("{reason} Mouse Fallback remains active.");
            }
            WorkerEvent::Stopped => {
                vision.recorder = None;
                vision.recording_gesture_name = None;
                vision.recording_progress = 0.0;
                vision.custom_matcher.reset();
                vision.custom_gesture_label = None;
                holo.camera_tracking_active = false;
                vision.status = VisionStatus::Off;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand(dist: f32, center: Vec2, open_palm: bool) -> HandSample {
        let mut landmarks = [[center.x, center.y]; 21];
        let thumb = center - Vec2::new(dist * 0.5, 0.0);
        let index = center + Vec2::new(dist * 0.5, 0.0);
        landmarks[4] = [thumb.x, thumb.y];
        landmarks[8] = [index.x, index.y];
        HandSample {
            landmarks,
            thumb_tip: thumb,
            index_tip: index,
            open_palm,
        }
    }

    #[test]
    fn pinch_hysteresis_engages_below_004_and_releases_above_006() {
        let mut proc = GestureProcessor::default();

        let r0 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![hand(0.05, Vec2::new(0.5, 0.5), false)],
            },
            0.016,
            0.0,
            0.35,
        );
        assert_eq!(r0.gesture, Some(ActiveGesture::None));

        let r1 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![hand(0.035, Vec2::new(0.5, 0.5), false)],
            },
            0.016,
            0.0,
            0.35,
        );
        assert_eq!(r1.gesture, Some(ActiveGesture::OrbitPinch));

        let r2 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![hand(0.055, Vec2::new(0.54, 0.5), false)],
            },
            0.016,
            0.0,
            0.35,
        );
        assert_eq!(r2.gesture, Some(ActiveGesture::OrbitPinch));
        assert!(r2.rotate_delta.expect("expected orbit delta").x > 0.0);

        let r3 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![hand(0.065, Vec2::new(0.54, 0.5), false)],
            },
            0.016,
            0.0,
            0.35,
        );
        assert_eq!(r3.gesture, Some(ActiveGesture::None));
    }

    #[test]
    fn dual_pinch_span_drives_explode_factor() {
        let mut proc = GestureProcessor::default();
        let baseline = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![
                hand(0.02, Vec2::new(0.4, 0.5), false),
                hand(0.02, Vec2::new(0.6, 0.5), false),
            ],
        };
        let r0 = proc.update(&baseline, 0.016, 0.0, 0.30);
        assert_eq!(r0.gesture, Some(ActiveGesture::ExplodeDualPinch));
        assert!(r0.span_overlay.is_some());

        let pulled_apart = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![
                hand(0.02, Vec2::new(0.25, 0.5), false),
                hand(0.02, Vec2::new(0.75, 0.5), false),
            ],
        };
        let r1 = proc.update(&pulled_apart, 0.016, 0.0, 0.30);
        let explode = r1.explode_target.expect("expected explode target");
        assert!(explode > 0.15 && explode <= 1.0);
    }

    #[test]
    fn open_palm_held_one_second_triggers_reset() {
        let mut proc = GestureProcessor::default();
        let frame = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.15, Vec2::new(0.5, 0.5), true)],
        };

        let mid = proc.update(&frame, 0.5, 0.8, 0.30);
        assert_eq!(mid.gesture, Some(ActiveGesture::OpenPalmHold));
        assert!(!mid.reset_triggered);
        assert!((mid.open_palm_progress - 0.5).abs() < 1e-4);

        let done = proc.update(&frame, 0.55, 0.8, 0.30);
        assert_eq!(done.gesture, Some(ActiveGesture::ResetTriggered));
        assert!(done.reset_triggered);
    }

    #[test]
    fn recenter_head_zeroes_current_posture_bias() {
        let mut proc = GestureProcessor::default();
        let seated = Vec3::new(0.42, -0.18, 0.12);
        let f = LandmarkFrame {
            head_offset: Some(seated),
            face: None,
            hands: Vec::new(),
        };
        let _ = proc.update(&f, 0.016, 0.0, 0.5);
        proc.recenter_head();

        let after = proc.update(&f, 0.016, 0.0, 0.5);
        let centered = after.head_offset.expect("expected centered head offset");
        assert!(centered.length() < 1e-5);
    }

    #[test]
    fn yuyv_decoder_mirrors_horizontally_to_rgba() {
        // 2x1 YUYV row: left pixel bright (Y=235), right pixel dark (Y=16), neutral chroma (U=128, V=128).
        let src = [235u8, 128, 16, 128];
        let mut dst = Vec::new();
        assert!(decode_yuyv_mirrored_rgba(&src, 2, 1, &mut dst));
        assert_eq!(dst.len(), 8);
        // After horizontal mirror, pixel 0 should be dark and pixel 1 should be bright.
        assert!(dst[0] < 16);
        assert!(dst[4] > 240);
        assert_eq!(dst[3], 255);
        assert_eq!(dst[7], 255);
    }

    #[test]
    fn open_palm_reset_fires_once_until_hand_closes_or_drops() {
        let mut proc = GestureProcessor::default();
        let open_frame = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.15, Vec2::new(0.5, 0.5), true)],
        };
        let closed_frame = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.15, Vec2::new(0.5, 0.5), false)],
        };

        // Hold open palm for 5 seconds continuously: must trigger reset exactly once.
        let mut triggers = 0;
        for _ in 0..50 {
            let res = proc.update(&open_frame, 0.1, 0.5, 0.30);
            if res.reset_triggered {
                triggers += 1;
            }
        }
        assert_eq!(triggers, 1);

        // Closing the hand disarms the latch so a subsequent 1s open palm triggers once more.
        let _ = proc.update(&closed_frame, 0.1, 0.5, 0.30);
        let mut second_triggers = 0;
        for _ in 0..15 {
            let res = proc.update(&open_frame, 0.1, 0.5, 0.30);
            if res.reset_triggered {
                second_triggers += 1;
            }
        }
        assert_eq!(second_triggers, 1);
    }

    #[test]
    fn pinch_deadzone_suppresses_micro_jitter_and_passes_deliberate_drag() {
        let mut proc = GestureProcessor::default();
        let start = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.5, 0.5), false)],
        };
        let _ = proc.update(&start, 0.016, 0.0, 0.30);

        // Tiny tremor well within PINCH_DEADZONE produces zero rotation drift.
        let tremor = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.502, 0.501), false)],
        };
        let jitter_res = proc.update(&tremor, 0.016, 0.0, 0.30);
        assert_eq!(jitter_res.gesture, Some(ActiveGesture::OrbitPinch));
        assert!(jitter_res.rotate_delta.is_none());

        // Deliberate drag exceeds PINCH_DEADZONE and outputs smooth rotation delta.
        let drag = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.56, 0.5), false)],
        };
        let drag_res = proc.update(&drag, 0.016, 0.0, 0.30);
        assert!(drag_res.rotate_delta.expect("expected orbit delta").x > 0.0);
    }

    fn synthetic_hand_pose(spread: f32) -> [[f32; 2]; 21] {
        let mut lm = [[0.0f32; 2]; 21];
        lm[0] = [0.50, 0.80]; // wrist
        lm[9] = [0.50, 0.55]; // middle MCP (reference distance = 0.25)
        for i in 1..21 {
            if i == 9 {
                continue;
            }
            let finger = ((i - 1) / 4) as f32 - 2.0;
            let joint = (((i - 1) % 4) + 1) as f32;
            lm[i] = [0.50 + finger * 0.04 * spread, 0.80 - joint * 0.08];
        }
        lm
    }

    #[test]
    fn normalizes_21_landmarks_invariantly_under_translation_and_scale() {
        let base = synthetic_hand_pose(1.0);
        let mut transformed = [[0.0f32; 2]; 21];
        for i in 0..21 {
            transformed[i] = [base[i][0] * 1.85 - 0.27, base[i][1] * 1.85 + 0.14];
        }

        let v_base = normalize_hand_landmarks(&base).expect("base normalized");
        let v_trans = normalize_hand_landmarks(&transformed).expect("transformed normalized");

        assert!(v_base[0].abs() < 1e-6 && v_base[1].abs() < 1e-6);
        let ref_len = (v_base[18] * v_base[18] + v_base[19] * v_base[19]).sqrt();
        assert!((ref_len - 1.0).abs() < 1e-5);
        for i in 0..42 {
            assert!((v_base[i] - v_trans[i]).abs() < 1e-4);
        }
        assert!(cosine_similarity(&v_base, &v_trans) > 0.9999);
    }

    #[test]
    fn matches_custom_gesture_via_cosine_similarity_with_hold_and_oneshot_latch() {
        let peace_vec =
            normalize_hand_landmarks(&synthetic_hand_pose(1.6)).expect("peace pose vector");
        let mut opposite_lm = synthetic_hand_pose(0.2);
        // Curl fingers downward to create a distinct non-matching hand vector.
        for i in [4, 8, 12, 16, 20] {
            opposite_lm[i][1] = 0.95;
        }
        let fist_vec = normalize_hand_landmarks(&opposite_lm).expect("fist pose vector");
        assert!(cosine_similarity(&peace_vec, &fist_vec) < CUSTOM_GESTURE_SIMILARITY_THRESHOLD);

        let saved = vec![CustomGesture {
            name: "Peace".to_string(),
            command: GestureCommand::Explode,
            vector: peace_vec.to_vec(),
        }];

        let mut matcher = CustomGestureMatcher::default();
        let mut fires = 0;
        for step in 0..15 {
            let out = matcher.update(&peace_vec, &saved, 0.1);
            assert_eq!(out.active_name.as_deref(), Some("Peace"));
            if step < 5 {
                assert!(out.triggered.is_none());
            }
            if let Some(g) = out.triggered {
                assert_eq!(g.command, GestureCommand::Explode);
                fires += 1;
            }
        }
        // Holding continuously for 1.5s must fire exactly once due to one-shot latch.
        assert_eq!(fires, 1);

        // Changing to a non-matching hand disarms the latch cleanly.
        let cleared = matcher.update(&fist_vec, &saved, 0.1);
        assert!(cleared.active_name.is_none());

        let mut second_fires = 0;
        for _ in 0..8 {
            if matcher.update(&peace_vec, &saved, 0.1).triggered.is_some() {
                second_fires += 1;
            }
        }
        assert_eq!(second_fires, 1);
    }

    #[test]
    fn persists_custom_gestures_json_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "sherlock_gesture_test_{}",
            std::process::id()
        ));
        let path = dir.join("gestures.json");
        let vec42 = normalize_hand_landmarks(&synthetic_hand_pose(1.2)).expect("pose");
        let list = vec![CustomGesture {
            name: "Victory".to_string(),
            command: GestureCommand::ModePeppersGhost,
            vector: vec42.to_vec(),
        }];

        save_custom_gestures(&path, &list).expect("save gestures.json");
        let loaded = load_custom_gestures(&path);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "Victory");
        assert_eq!(loaded[0].command, GestureCommand::ModePeppersGhost);
        assert_eq!(loaded[0].vector.len(), 42);

        let _ = fs::remove_dir_all(&dir);
    }
}
