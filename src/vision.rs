use crate::audio::AudioState;
use crate::omnicron::OmnicronState;
use crate::onnx_vision::{
    average_finger_angles, compute_finger_joint_angles, compute_finger_joint_angles_from_vec42,
    evaluate_gesture_precision, is_fist_21, is_fist_hold_21, is_upright_hand_21, palm_scale_21,
    FaceOverlay, HandStabilityTracker, OnnxVisionPipeline, PRECISION_TRIGGER_THRESHOLD,
    STABILITY_TRIGGER_THRESHOLD,
};
use crate::optics::{HoloState, OpticsMode, ZOOM_MAX, ZOOM_MIN};
use crate::watson::{LogTone, WatsonState};
use bevy::prelude::*;
use linux_video::types::{
    BufferType, CapabilityFlag, CaptureParm, ContentType, FourCc, Fract, In, Mmap, PixFormat,
};
use linux_video::Device;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use zune_jpeg::JpegDecoder;

pub const PINCH_ENGAGE: f32 = 0.04;
pub const PINCH_RELEASE: f32 = 0.06;
pub const FIST_ORBIT_DEADZONE: f32 = 0.0032;
pub const PINCH_ZOOM_DEADZONE: f32 = 0.03;
pub const PINCH_ZOOM_GAIN: f32 = 2.6;
pub const SWIPE_COOLDOWN_SECS: f32 = 0.7;
pub const SWIPE_BANNER_SECS: f32 = 0.55;
pub const SWIPE_WINDOW_SECS: f32 = 0.32;
pub const SWIPE_DROPOUT_TOLERANCE_SECS: f32 = 0.15;
pub const SWIPE_MIN_DISPLACEMENT: f32 = 0.10;
pub const SWIPE_MIN_VELOCITY: f32 = 0.45;
pub const SWIPE_HORIZONTAL_RATIO: f32 = 1.35;

pub const CUSTOM_GESTURE_RECORD_SECS: f32 = 2.0;
pub const CUSTOM_GESTURE_HOLD_SECS: f32 = 0.35;

pub const FAST_SWIPE_W: usize = 160;
pub const FAST_SWIPE_H: usize = 90;
const FAST_SWIPE_BLOCK_COLS: usize = 16;
const FAST_SWIPE_BLOCK_ROWS: usize = 9;
const FAST_SWIPE_BLOCK_W: usize = FAST_SWIPE_W / FAST_SWIPE_BLOCK_COLS;
const FAST_SWIPE_BLOCK_H: usize = FAST_SWIPE_H / FAST_SWIPE_BLOCK_ROWS;
const FAST_SWIPE_BLOCK_DIFF_THRESH: u32 = 24;
const FAST_SWIPE_MIN_ACTIVE_BLOCKS: usize = 4;
const FAST_SWIPE_MAX_ACTIVE_BLOCKS: usize = 79;
const FAST_SWIPE_WINDOW_SECS: f32 = 0.25;
const FAST_SWIPE_MIN_DISPLACEMENT: f32 = 0.16;
const FAST_SWIPE_MIN_VELOCITY: f32 = 0.85;
const FAST_SWIPE_HORIZONTAL_RATIO: f32 = 1.65;
const FAST_SWIPE_DROPOUT_SECS: f32 = 0.12;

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finger_angles: Option<[f32; 5]>,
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

    pub fn effective_finger_angles(&self) -> Option<[f32; 5]> {
        if let Some(angles) = self.finger_angles {
            return Some(angles);
        }
        let arr = self.as_array42()?;
        Some(compute_finger_joint_angles_from_vec42(&arr))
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

#[cfg(test)]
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
    pub closest_name: Option<String>,
    pub score: f32,
    pub precision_pct: f32,
    pub stability_pct: f32,
    pub deviation_hint: Option<String>,
    pub progress: f32,
    pub triggered: Option<CustomGesture>,
}

#[derive(Debug, Clone, Default)]
pub struct CustomGestureMatcher {
    candidate_name: Option<String>,
    held_secs: f32,
    // Prevents repeated command firing while user keeps holding the same trained pose.
    latched: bool,
    stability: HandStabilityTracker,
}

impl CustomGestureMatcher {
    pub fn reset(&mut self) {
        self.candidate_name = None;
        self.held_secs = 0.0;
        self.latched = false;
        self.stability.reset();
    }

    fn clear_hold(&mut self) {
        self.candidate_name = None;
        self.held_secs = 0.0;
        self.latched = false;
    }

    pub fn update(
        &mut self,
        hand_vec: &[f32; 42],
        live_angles: &[f32; 5],
        wrist_pos: Vec2,
        gestures: &[CustomGesture],
        dt_secs: f32,
    ) -> CustomMatchOutput {
        let stability_pct = self.stability.push_and_score(*hand_vec, wrist_pos);
        if gestures.is_empty() {
            self.clear_hold();
            return CustomMatchOutput {
                stability_pct,
                ..Default::default()
            };
        }

        let mut best: Option<(&CustomGesture, crate::onnx_vision::GesturePrecisionMetrics)> = None;
        for g in gestures {
            let (Some(ref_vec), Some(ref_angles)) = (g.as_array42(), g.effective_finger_angles())
            else {
                continue;
            };
            let metrics = evaluate_gesture_precision(hand_vec, &ref_vec, live_angles, &ref_angles);
            if best
                .as_ref()
                .map(|(_, m)| metrics.precision_pct > m.precision_pct)
                .unwrap_or(true)
            {
                best = Some((g, metrics));
            }
        }

        let Some((matched, metrics)) = best else {
            self.clear_hold();
            return CustomMatchOutput {
                stability_pct,
                ..Default::default()
            };
        };

        let qualifies = metrics.precision_pct >= PRECISION_TRIGGER_THRESHOLD
            && stability_pct >= STABILITY_TRIGGER_THRESHOLD;

        if !qualifies {
            self.clear_hold();
            return CustomMatchOutput {
                active_name: None,
                closest_name: Some(matched.name.clone()),
                score: metrics.cosine,
                precision_pct: metrics.precision_pct,
                stability_pct,
                deviation_hint: metrics.deviation_hint,
                progress: 0.0,
                triggered: None,
            };
        }

        let same_candidate = self.candidate_name.as_deref() == Some(matched.name.as_str());
        if !same_candidate {
            self.candidate_name = Some(matched.name.clone());
            self.held_secs = 0.0;
            self.latched = false;
        }

        if self.latched {
            return CustomMatchOutput {
                active_name: Some(matched.name.clone()),
                closest_name: Some(matched.name.clone()),
                score: metrics.cosine,
                precision_pct: metrics.precision_pct,
                stability_pct,
                deviation_hint: metrics.deviation_hint,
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
                closest_name: Some(matched.name.clone()),
                score: metrics.cosine,
                precision_pct: metrics.precision_pct,
                stability_pct,
                deviation_hint: metrics.deviation_hint,
                progress: 1.0,
                triggered: Some(matched.clone()),
            }
        } else {
            CustomMatchOutput {
                active_name: Some(matched.name.clone()),
                closest_name: Some(matched.name.clone()),
                score: metrics.cosine,
                precision_pct: metrics.precision_pct,
                stability_pct,
                deviation_hint: metrics.deviation_hint,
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
    angle_samples: Vec<[f32; 5]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveGesture {
    None,
    PinchZoom,
    FistOrbit,
    ExplodeDualPinch,
    SwipeNext,
    SwipePrev,
}

impl ActiveGesture {
    pub fn hud_badge(self) -> &'static str {
        match self {
            Self::None => "IDLE",
            Self::PinchZoom => "SPATIAL: PINCH ZOOM",
            Self::FistOrbit => "SPATIAL: FIST ORBIT",
            Self::ExplodeDualPinch => "SPATIAL: 2-HAND EXPLODE",
            Self::SwipeNext => "SPATIAL: SWIPE NEXT",
            Self::SwipePrev => "SPATIAL: SWIPE PREV",
        }
    }

    pub fn blocks_custom_matcher(self) -> bool {
        matches!(
            self,
            Self::PinchZoom | Self::FistOrbit | Self::ExplodeDualPinch
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwipeDirection {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandSample {
    pub landmarks: [[f32; 2]; 21],
    pub wrist: Vec2,
    pub palm_center: Vec2,
    pub swipe_anchor: Vec2,
    pub palm_scale: f32,
    pub thumb_tip: Vec2,
    pub index_tip: Vec2,
    pub is_fist: bool,
    pub fist_hold: bool,
    pub is_upright: bool,
}

impl HandSample {
    pub fn from_landmarks_with_aspect(landmarks: [[f32; 2]; 21], aspect_ratio: f32) -> Self {
        let wrist = Vec2::from_array(landmarks[0]);
        let mid_mcp = Vec2::from_array(landmarks[9]);
        let middle_tip = Vec2::from_array(landmarks[12]);
        let palm_center = (wrist + mid_mcp) * 0.5;
        Self {
            wrist,
            palm_center,
            swipe_anchor: (palm_center + middle_tip) * 0.5,
            palm_scale: palm_scale_21(&landmarks, aspect_ratio),
            thumb_tip: Vec2::from_array(landmarks[4]),
            index_tip: Vec2::from_array(landmarks[8]),
            is_fist: is_fist_21(&landmarks, aspect_ratio),
            fist_hold: is_fist_hold_21(&landmarks, aspect_ratio),
            is_upright: is_upright_hand_21(&landmarks, aspect_ratio),
            landmarks,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HandOverlay {
    pub landmarks: [[f32; 2]; 21],
    pub pinched: bool,
    pub pinch_centroid: Vec2,
    pub is_fist: bool,
    pub palm_center: Vec2,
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
    pub zoom_target: Option<f32>,
    pub explode_target: Option<f32>,
    pub swipe: Option<SwipeDirection>,
    pub gesture: Option<ActiveGesture>,
    pub hands_overlay: Vec<HandOverlay>,
    pub span_overlay: Option<SpanOverlay>,
}

/// Pure-Rust adaptive Casiez One-Euro low-pass filter: steady at rest, low latency on fast motion.
#[derive(Debug, Clone, Copy)]
pub struct OneEuroFilter1D {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_hat: Option<f32>,
    dx_hat: f32,
}

impl OneEuroFilter1D {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff: min_cutoff.max(0.01),
            beta: beta.max(0.0),
            d_cutoff: d_cutoff.max(0.01),
            x_hat: None,
            dx_hat: 0.0,
        }
    }

    pub fn from_smoothing(smoothing: f32) -> Self {
        let s = smoothing.clamp(0.05, 0.85);
        Self::new(0.8 + s * 2.4, 1.5 + s * 18.0, 2.0)
    }

    pub fn set_smoothing(&mut self, smoothing: f32) {
        let s = smoothing.clamp(0.05, 0.85);
        self.min_cutoff = 0.8 + s * 2.4;
        self.beta = 1.5 + s * 18.0;
    }

    pub fn reset(&mut self) {
        self.x_hat = None;
        self.dx_hat = 0.0;
    }

    pub fn reset_to(&mut self, value: f32) {
        self.x_hat = Some(value);
        self.dx_hat = 0.0;
    }

    #[inline]
    fn alpha(dt: f32, cutoff: f32) -> f32 {
        let r = std::f32::consts::TAU * cutoff * dt;
        (r / (r + 1.0)).clamp(0.0, 1.0)
    }

    pub fn filter(&mut self, value: f32, dt_secs: f32) -> f32 {
        let dt = dt_secs.clamp(0.001, 0.5);
        let Some(prev_x) = self.x_hat else {
            self.x_hat = Some(value);
            self.dx_hat = 0.0;
            return value;
        };

        let dx = (value - prev_x) / dt;
        let a_d = Self::alpha(dt, self.d_cutoff);
        let edx = a_d * dx + (1.0 - a_d) * self.dx_hat;
        self.dx_hat = edx;

        let cutoff = self.min_cutoff + self.beta * edx.abs();
        let a = Self::alpha(dt, cutoff);
        let filtered = a * value + (1.0 - a) * prev_x;
        self.x_hat = Some(filtered);
        filtered
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OneEuroFilter2D {
    x: OneEuroFilter1D,
    y: OneEuroFilter1D,
}

impl OneEuroFilter2D {
    pub fn from_smoothing(smoothing: f32) -> Self {
        Self {
            x: OneEuroFilter1D::from_smoothing(smoothing),
            y: OneEuroFilter1D::from_smoothing(smoothing),
        }
    }

    pub fn set_smoothing(&mut self, smoothing: f32) {
        self.x.set_smoothing(smoothing);
        self.y.set_smoothing(smoothing);
    }

    pub fn reset(&mut self) {
        self.x.reset();
        self.y.reset();
    }

    pub fn reset_to(&mut self, value: Vec2) {
        self.x.reset_to(value.x);
        self.y.reset_to(value.y);
    }

    pub fn filter(&mut self, value: Vec2, dt_secs: f32) -> Vec2 {
        Vec2::new(
            self.x.filter(value.x, dt_secs),
            self.y.filter(value.y, dt_secs),
        )
    }
}

/// 30 FPS pure-Rust optical swipe fast-path running on `v4l2_capture_worker` via 160x90 grayscale
/// block-motion centroid tracking. Fires immediately on rapid slaps without ONNX blur dropouts.
#[derive(Debug, Clone)]
pub struct FastOpticalSwipeDetector {
    prev_luma: Vec<u8>,
    curr_luma: Vec<u8>,
    has_prev: bool,
    trail: VecDeque<(Vec2, f32)>,
    missing_secs: f32,
    cooldown_secs: f32,
}

impl Default for FastOpticalSwipeDetector {
    fn default() -> Self {
        Self {
            prev_luma: vec![0u8; FAST_SWIPE_W * FAST_SWIPE_H],
            curr_luma: vec![0u8; FAST_SWIPE_W * FAST_SWIPE_H],
            has_prev: false,
            trail: VecDeque::with_capacity(10),
            missing_secs: 0.0,
            cooldown_secs: 0.0,
        }
    }
}

impl FastOpticalSwipeDetector {
    pub fn reset(&mut self) {
        self.has_prev = false;
        self.trail.clear();
        self.missing_secs = 0.0;
    }

    pub fn tick_disarmed(&mut self, dt_secs: f32) {
        self.cooldown_secs = (self.cooldown_secs - dt_secs.max(0.0)).max(0.0);
        self.reset();
    }

    pub fn update_rgba(
        &mut self,
        rgba: &[u8],
        width: usize,
        height: usize,
        dt_secs: f32,
    ) -> Option<SwipeDirection> {
        if width == 0 || height == 0 || rgba.len() < width * height * 4 {
            return None;
        }
        let dt = dt_secs.clamp(0.004, 0.25);
        self.cooldown_secs = (self.cooldown_secs - dt).max(0.0);

        for y in 0..FAST_SWIPE_H {
            let sy = (y * height) / FAST_SWIPE_H;
            let row_src = sy * width * 4;
            let row_dst = y * FAST_SWIPE_W;
            for x in 0..FAST_SWIPE_W {
                let sx = (x * width) / FAST_SWIPE_W;
                let si = row_src + sx * 4;
                let r = rgba[si] as u32;
                let g = rgba[si + 1] as u32;
                let b = rgba[si + 2] as u32;
                self.curr_luma[row_dst + x] = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
            }
        }

        if !self.has_prev {
            std::mem::swap(&mut self.prev_luma, &mut self.curr_luma);
            self.has_prev = true;
            return None;
        }

        let mut active_blocks = 0usize;
        let mut sum_w = 0.0f32;
        let mut sum_wx = 0.0f32;
        let mut sum_wy = 0.0f32;
        let block_sad_thresh =
            FAST_SWIPE_BLOCK_DIFF_THRESH * (FAST_SWIPE_BLOCK_W * FAST_SWIPE_BLOCK_H) as u32;
        let block_area = (FAST_SWIPE_BLOCK_W * FAST_SWIPE_BLOCK_H) as f32;

        for by in 0..FAST_SWIPE_BLOCK_ROWS {
            let y0 = by * FAST_SWIPE_BLOCK_H;
            for bx in 0..FAST_SWIPE_BLOCK_COLS {
                let x0 = bx * FAST_SWIPE_BLOCK_W;
                let mut sad = 0u32;
                for dy in 0..FAST_SWIPE_BLOCK_H {
                    let row = (y0 + dy) * FAST_SWIPE_W + x0;
                    for dx in 0..FAST_SWIPE_BLOCK_W {
                        let i = row + dx;
                        sad += self.curr_luma[i].abs_diff(self.prev_luma[i]) as u32;
                    }
                }
                if sad >= block_sad_thresh {
                    active_blocks += 1;
                    let w = (sad - block_sad_thresh) as f32 / block_area + 1.0;
                    sum_w += w;
                    sum_wx += ((bx as f32 + 0.5) / FAST_SWIPE_BLOCK_COLS as f32) * w;
                    sum_wy += ((by as f32 + 0.5) / FAST_SWIPE_BLOCK_ROWS as f32) * w;
                }
            }
        }

        std::mem::swap(&mut self.prev_luma, &mut self.curr_luma);

        if self.cooldown_secs > 0.0 {
            self.trail.clear();
            self.missing_secs = 0.0;
            return None;
        }

        // Reject global exposure / lighting flashes (> 55% frame moving at once).
        if active_blocks > FAST_SWIPE_MAX_ACTIVE_BLOCKS {
            self.trail.clear();
            self.missing_secs = 0.0;
            return None;
        }

        // Ignore stationary scenes or tiny background noise (< 4 active blocks).
        if active_blocks < FAST_SWIPE_MIN_ACTIVE_BLOCKS || sum_w <= 1e-4 {
            if !self.trail.is_empty() {
                self.missing_secs += dt;
                if self.missing_secs > FAST_SWIPE_DROPOUT_SECS {
                    self.trail.clear();
                    self.missing_secs = 0.0;
                }
            }
            return None;
        }

        let centroid = Vec2::new(sum_wx / sum_w, sum_wy / sum_w);
        let interval_dt = (dt + self.missing_secs).max(0.008);
        self.missing_secs = 0.0;
        self.trail.push_back((centroid, interval_dt));

        while self.trail.len() > 2 {
            let total_window: f32 = self.trail.iter().skip(1).map(|(_, t)| *t).sum();
            if total_window > FAST_SWIPE_WINDOW_SECS || self.trail.len() > 10 {
                self.trail.pop_front();
            } else {
                break;
            }
        }

        if self.trail.len() < 3 {
            return None;
        }

        let end_idx = self.trail.len() - 1;
        let end_pos = self.trail[end_idx].0;
        let mut elapsed = 0.0f32;

        for idx in (0..end_idx).rev() {
            elapsed += self.trail[idx + 1].1;
            if elapsed > FAST_SWIPE_WINDOW_SECS {
                break;
            }
            // Require at least 2 intervals (3 centroids) to prevent single-frame appearance spikes.
            if end_idx - idx < 2 {
                continue;
            }
            let start_pos = self.trail[idx].0;
            let diff = end_pos - start_pos;
            let vx = diff.x / elapsed.max(0.016);
            let horizontal_dominant = diff.x.abs() > diff.y.abs() * FAST_SWIPE_HORIZONTAL_RATIO;

            if diff.x.abs() < FAST_SWIPE_MIN_DISPLACEMENT
                || vx.abs() < FAST_SWIPE_MIN_VELOCITY
                || !horizontal_dominant
            {
                continue;
            }

            // Require monotonic horizontal progress across the suffix (reject oscillating noise).
            let sign = diff.x.signum();
            let consistent = (idx..end_idx).all(|k| {
                let step_dx = self.trail[k + 1].0.x - self.trail[k].0.x;
                step_dx * sign >= -0.02
            });
            if consistent {
                self.cooldown_secs = SWIPE_COOLDOWN_SECS;
                self.trail.clear();
                self.missing_secs = 0.0;
                return Some(if diff.x < 0.0 {
                    SwipeDirection::Left
                } else {
                    SwipeDirection::Right
                });
            }
        }

        None
    }
}

#[derive(Debug, Clone)]
pub struct GestureProcessor {
    smoothed_head: Vec3,
    head_origin_bias: Vec3,
    last_raw_head: Option<Vec3>,
    pinch_states: [bool; 2],
    fist_engaged: bool,
    fist_orbit_pos: Option<Vec2>,
    fist_wrist_filter: OneEuroFilter2D,
    pinch_zoom_baseline_scale: Option<f32>,
    pinch_zoom_baseline_zoom: f32,
    pinch_scale_filter: OneEuroFilter1D,
    dual_span_baseline: Option<f32>,
    dual_explode_baseline: f32,
    smoothed_span: f32,
    swipe_trail: VecDeque<(Vec2, f32)>,
    swipe_missing_secs: f32,
    swipe_cooldown_secs: f32,
    swipe_banner_secs: f32,
    last_swipe_gesture: Option<ActiveGesture>,
}

impl Default for GestureProcessor {
    fn default() -> Self {
        Self {
            smoothed_head: Vec3::ZERO,
            head_origin_bias: Vec3::ZERO,
            last_raw_head: None,
            pinch_states: [false, false],
            fist_engaged: false,
            fist_orbit_pos: None,
            fist_wrist_filter: OneEuroFilter2D::from_smoothing(0.30),
            pinch_zoom_baseline_scale: None,
            pinch_zoom_baseline_zoom: 1.0,
            pinch_scale_filter: OneEuroFilter1D::from_smoothing(0.30),
            dual_span_baseline: None,
            dual_explode_baseline: 0.0,
            smoothed_span: 0.0,
            swipe_trail: VecDeque::with_capacity(10),
            swipe_missing_secs: 0.0,
            swipe_cooldown_secs: 0.0,
            swipe_banner_secs: 0.0,
            last_swipe_gesture: None,
        }
    }
}

impl GestureProcessor {
    pub fn reset(&mut self) {
        self.pinch_states = [false, false];
        self.fist_engaged = false;
        self.fist_orbit_pos = None;
        self.fist_wrist_filter.reset();
        self.pinch_zoom_baseline_scale = None;
        self.pinch_scale_filter.reset();
        self.dual_span_baseline = None;
        self.swipe_trail.clear();
        self.swipe_missing_secs = 0.0;
        self.swipe_cooldown_secs = 0.0;
        self.swipe_banner_secs = 0.0;
        self.last_swipe_gesture = None;
    }

    pub fn clear_spatial_motion(&mut self) {
        self.pinch_states = [false, false];
        self.fist_engaged = false;
        self.fist_orbit_pos = None;
        self.fist_wrist_filter.reset();
        self.pinch_zoom_baseline_scale = None;
        self.pinch_scale_filter.reset();
        self.dual_span_baseline = None;
        self.swipe_trail.clear();
        self.swipe_missing_secs = 0.0;
        self.swipe_banner_secs = 0.0;
        self.last_swipe_gesture = None;
    }

    pub fn is_swipe_on_cooldown(&self) -> bool {
        self.swipe_cooldown_secs > 0.0
    }

    pub fn notify_external_swipe(&mut self, dir: SwipeDirection) -> ActiveGesture {
        let gesture = match dir {
            SwipeDirection::Left => ActiveGesture::SwipeNext,
            SwipeDirection::Right => ActiveGesture::SwipePrev,
        };
        self.swipe_cooldown_secs = SWIPE_COOLDOWN_SECS;
        self.swipe_banner_secs = SWIPE_BANNER_SECS;
        self.last_swipe_gesture = Some(gesture);
        self.swipe_trail.clear();
        self.swipe_missing_secs = 0.0;
        gesture
    }

    fn note_swipe_dropout(&mut self, dt: f32) {
        if self.swipe_trail.is_empty() {
            self.swipe_missing_secs = 0.0;
            return;
        }
        self.swipe_missing_secs += dt;
        if self.swipe_missing_secs > SWIPE_DROPOUT_TOLERANCE_SECS {
            self.swipe_trail.clear();
            self.swipe_missing_secs = 0.0;
        }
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
        current_zoom: f32,
        smoothing: f32,
        has_hologram_cards: bool,
    ) -> GestureDelta {
        let mut out = GestureDelta::default();
        let dt = dt_secs.max(0.0);

        self.swipe_cooldown_secs = (self.swipe_cooldown_secs - dt).max(0.0);
        if self.swipe_banner_secs > 0.0 {
            self.swipe_banner_secs = (self.swipe_banner_secs - dt).max(0.0);
            if self.swipe_banner_secs <= 0.0 {
                self.last_swipe_gesture = None;
            }
        }

        let alpha = smoothing.clamp(0.05, 0.85);
        let head_alpha = (alpha * 0.8).clamp(0.05, 0.75);
        self.fist_wrist_filter.set_smoothing(alpha);
        self.pinch_scale_filter.set_smoothing(alpha);

        if let Some(raw_head) = frame.head_offset {
            self.last_raw_head = Some(raw_head);
            let centered = raw_head - self.head_origin_bias;
            self.smoothed_head = self.smoothed_head.lerp(centered, head_alpha);
            out.head_offset = Some(self.smoothed_head);
        }

        if frame.hands.is_empty() {
            self.pinch_states = [false, false];
            self.fist_engaged = false;
            self.fist_orbit_pos = None;
            self.fist_wrist_filter.reset();
            self.pinch_zoom_baseline_scale = None;
            self.pinch_scale_filter.reset();
            self.dual_span_baseline = None;
            // Preserve swipe_trail briefly across <= 150ms motion-blur dropouts during fast slaps.
            if has_hologram_cards && self.swipe_cooldown_secs <= 0.0 {
                self.note_swipe_dropout(dt);
            } else {
                self.swipe_trail.clear();
                self.swipe_missing_secs = 0.0;
            }
            out.gesture = Some(self.last_swipe_gesture.unwrap_or(ActiveGesture::None));
            return out;
        }

        let mut pinched_hands: Vec<(Vec2, f32)> = Vec::with_capacity(2);
        let mut primary_is_fist = false;

        for (idx, hand) in frame.hands.iter().take(2).enumerate() {
            let is_fist = if idx == 0 && self.fist_engaged {
                hand.fist_hold
            } else {
                hand.is_fist
            };
            if idx == 0 {
                primary_is_fist = is_fist;
            }

            // A closed fist suppresses thumb-index pinch so tight fists never misfire zoom.
            let pinched = if is_fist {
                self.pinch_states[idx] = false;
                false
            } else {
                let pinch_dist = hand.thumb_tip.distance(hand.index_tip);
                let mut state = self.pinch_states[idx];
                if !state && pinch_dist < PINCH_ENGAGE {
                    state = true;
                } else if state && pinch_dist > PINCH_RELEASE {
                    state = false;
                }
                self.pinch_states[idx] = state;
                state
            };

            let centroid = (hand.thumb_tip + hand.index_tip) * 0.5;
            out.hands_overlay.push(HandOverlay {
                landmarks: hand.landmarks,
                pinched,
                pinch_centroid: centroid,
                is_fist,
                palm_center: hand.palm_center,
            });

            if pinched {
                pinched_hands.push((centroid, hand.palm_scale));
            }
        }

        if frame.hands.len() < 2 {
            self.pinch_states[1] = false;
        }

        // Priority 1: Two-hand dual pinch span -> Explode Assembly.
        if pinched_hands.len() == 2 {
            self.fist_engaged = false;
            self.fist_orbit_pos = None;
            self.fist_wrist_filter.reset();
            self.pinch_zoom_baseline_scale = None;
            self.pinch_scale_filter.reset();
            self.swipe_trail.clear();
            self.swipe_missing_secs = 0.0;
            self.swipe_banner_secs = 0.0;
            self.last_swipe_gesture = None;

            let c0 = pinched_hands[0].0;
            let c1 = pinched_hands[1].0;
            let raw_span = c0.distance(c1);
            out.span_overlay = Some(SpanOverlay {
                points: [c0, c1],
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

        // Priority 2: Closed fist drag -> One-Euro adaptive 3D Fist Orbit from wrist motion.
        if primary_is_fist {
            self.fist_engaged = true;
            self.pinch_zoom_baseline_scale = None;
            self.pinch_scale_filter.reset();
            self.swipe_trail.clear();
            self.swipe_missing_secs = 0.0;
            self.swipe_banner_secs = 0.0;
            self.last_swipe_gesture = None;

            let target = frame.hands[0].wrist;
            match self.fist_orbit_pos {
                None => {
                    self.fist_orbit_pos = Some(target);
                    self.fist_wrist_filter.reset_to(target);
                }
                Some(prev) => {
                    let next = self.fist_wrist_filter.filter(target, dt);
                    let delta = next - prev;
                    let dist = delta.length();
                    if dist > FIST_ORBIT_DEADZONE {
                        self.fist_orbit_pos = Some(next);
                        // Subtract deadzone radius continuously so leaving rest feels seamless.
                        let effective = delta * ((dist - FIST_ORBIT_DEADZONE) / dist);
                        out.rotate_delta = Some(Vec2::new(effective.x * 6.0, effective.y * 4.5));
                    }
                }
            }
            out.gesture = Some(ActiveGesture::FistOrbit);
            return out;
        }

        self.fist_engaged = false;
        self.fist_orbit_pos = None;
        self.fist_wrist_filter.reset();

        // Priority 3: Single-hand pinch + depth push/pull -> One-Euro Pinch-to-Zoom (0.4x - 2.5x).
        if pinched_hands.len() == 1 {
            self.swipe_trail.clear();
            self.swipe_missing_secs = 0.0;
            self.swipe_banner_secs = 0.0;
            self.last_swipe_gesture = None;

            let raw_scale = pinched_hands[0].1.max(0.02);
            match self.pinch_zoom_baseline_scale {
                None => {
                    self.pinch_zoom_baseline_scale = Some(raw_scale);
                    self.pinch_scale_filter.reset_to(raw_scale);
                    self.pinch_zoom_baseline_zoom = current_zoom.clamp(ZOOM_MIN, ZOOM_MAX);
                }
                Some(baseline) => {
                    let filtered_scale = self.pinch_scale_filter.filter(raw_scale, dt);
                    let ratio_delta = (filtered_scale - baseline) / baseline;
                    if ratio_delta.abs() > PINCH_ZOOM_DEADZONE {
                        let effective =
                            ratio_delta.signum() * (ratio_delta.abs() - PINCH_ZOOM_DEADZONE);
                        let target_zoom = (self.pinch_zoom_baseline_zoom
                            + effective * PINCH_ZOOM_GAIN)
                            .clamp(ZOOM_MIN, ZOOM_MAX);
                        out.zoom_target = Some(target_zoom);
                    }
                }
            }
            out.gesture = Some(ActiveGesture::PinchZoom);
            return out;
        }

        self.pinch_zoom_baseline_scale = None;
        self.pinch_scale_filter.reset();

        // Priority 4: Vertical-Hand Slap Swipe when hologram cards are active.
        if has_hologram_cards && self.swipe_cooldown_secs <= 0.0 {
            let primary = &frame.hands[0];
            if primary.is_upright {
                let interval_dt = (dt + self.swipe_missing_secs).max(0.008);
                self.swipe_missing_secs = 0.0;
                self.swipe_trail.push_back((primary.swipe_anchor, interval_dt));

                while self.swipe_trail.len() > 2 {
                    let total_window: f32 =
                        self.swipe_trail.iter().skip(1).map(|(_, t)| *t).sum();
                    if total_window > SWIPE_WINDOW_SECS || self.swipe_trail.len() > 10 {
                        self.swipe_trail.pop_front();
                    } else {
                        break;
                    }
                }

                if self.swipe_trail.len() >= 2 {
                    let end_pos = self.swipe_trail[self.swipe_trail.len() - 1].0;
                    let mut elapsed = 0.0f32;
                    let mut detected_dir: Option<SwipeDirection> = None;

                    // Scan suffixes from newest back to oldest so preceding lifts/wind-ups do not cancel a flick.
                    for idx in (0..self.swipe_trail.len() - 1).rev() {
                        elapsed += self.swipe_trail[idx + 1].1;
                        if elapsed > SWIPE_WINDOW_SECS {
                            break;
                        }
                        let start_pos = self.swipe_trail[idx].0;
                        let diff = end_pos - start_pos;
                        let vx = diff.x / elapsed.max(0.016);
                        let horizontal_dominant =
                            diff.x.abs() > diff.y.abs() * SWIPE_HORIZONTAL_RATIO;

                        if diff.x.abs() >= SWIPE_MIN_DISPLACEMENT
                            && vx.abs() >= SWIPE_MIN_VELOCITY
                            && horizontal_dominant
                        {
                            detected_dir = Some(if diff.x < 0.0 {
                                SwipeDirection::Left
                            } else {
                                SwipeDirection::Right
                            });
                            break;
                        }
                    }

                    if let Some(dir) = detected_dir {
                        let gesture = match dir {
                            SwipeDirection::Left => ActiveGesture::SwipeNext,
                            SwipeDirection::Right => ActiveGesture::SwipePrev,
                        };
                        self.swipe_cooldown_secs = SWIPE_COOLDOWN_SECS;
                        self.swipe_banner_secs = SWIPE_BANNER_SECS;
                        self.last_swipe_gesture = Some(gesture);
                        self.swipe_trail.clear();
                        self.swipe_missing_secs = 0.0;
                        out.swipe = Some(dir);
                        out.gesture = Some(gesture);
                        return out;
                    }
                }
            } else {
                // Brief non-upright wobble during fast slap motion uses the same <= 150ms dropout window.
                self.note_swipe_dropout(dt);
            }
        } else {
            self.swipe_trail.clear();
            self.swipe_missing_secs = 0.0;
        }

        // Open / relaxed hand returns to IDLE immediately so CustomGestureMatcher has full control.
        out.gesture = Some(self.last_swipe_gesture.unwrap_or(ActiveGesture::None));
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
    },
    OnnxReady {
        onnx_hands: bool,
        onnx_face: bool,
        onnx_note: Option<String>,
    },
    FastSwipe(SwipeDirection),
    AiResult {
        landmarks: LandmarkFrame,
        dt_secs: f32,
        ai_fps: f32,
        frame_aspect: f32,
    },
    Error(String),
    Stopped,
}

struct SharedAiSlot {
    state: Mutex<(Option<Arc<PreviewFrame>>, bool)>,
    notify: Condvar,
}

impl SharedAiSlot {
    fn new() -> Self {
        Self {
            state: Mutex::new((None, false)),
            notify: Condvar::new(),
        }
    }

    fn publish(&self, frame: Arc<PreviewFrame>) {
        if let Ok(mut guard) = self.state.lock() {
            if !guard.1 {
                // Drop any unread older frame so ONNX always processes the newest sensor image.
                guard.0 = Some(frame);
                self.notify.notify_one();
            }
        }
    }

    fn take_blocking(&self, stop_flag: &AtomicBool) -> Option<Arc<PreviewFrame>> {
        let mut guard = self.state.lock().ok()?;
        while guard.0.is_none() {
            if guard.1 || stop_flag.load(Ordering::Acquire) {
                return None;
            }
            guard = self.notify.wait(guard).ok()?;
        }
        if guard.1 || stop_flag.load(Ordering::Acquire) {
            return None;
        }
        guard.0.take()
    }

    fn wake_all(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.1 = true;
            guard.0 = None;
            self.notify.notify_all();
        }
    }
}

#[derive(Resource)]
pub struct VisionState {
    pub status: VisionStatus,
    pub detail: String,
    pub gesture: ActiveGesture,
    pub spatial_control_enabled: bool,
    pub frames_captured: u64,
    pub cam_fps: f32,
    pub ai_fps: f32,
    pub frame_aspect: f32,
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
    pub closest_gesture_name: Option<String>,
    pub precision_pct: f32,
    pub stability_pct: f32,
    pub deviation_hint: Option<String>,
    pub recording_gesture_name: Option<String>,
    pub recording_progress: f32,
    pub trainer_status: Option<String>,
    processor: GestureProcessor,
    recorder: Option<GestureRecorder>,
    custom_matcher: CustomGestureMatcher,
    stop_flag: Option<Arc<AtomicBool>>,
    preview_upload_enabled: Arc<AtomicBool>,
    fast_swipe_armed: Arc<AtomicBool>,
    latest_preview: Arc<Mutex<Option<Arc<PreviewFrame>>>>,
    preview_seq: Arc<AtomicU64>,
    cam_fps_atomic: Arc<AtomicU32>,
    frames_captured_atomic: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
    event_rx: Option<Mutex<Receiver<WorkerEvent>>>,
}

impl Default for VisionState {
    fn default() -> Self {
        let gestures_path = default_gestures_path();
        let custom_gestures = load_custom_gestures(&gestures_path);
        Self {
            status: VisionStatus::Off,
            detail: "Camera off. Mouse Fallback active (drag orbit, wheel zoom, Shift+wheel explode, R reset, P Ghost, V Preview).".to_string(),
            gesture: ActiveGesture::None,
            spatial_control_enabled: true,
            frames_captured: 0,
            cam_fps: 0.0,
            ai_fps: 0.0,
            frame_aspect: 16.0 / 9.0,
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
            closest_gesture_name: None,
            precision_pct: 0.0,
            stability_pct: 0.0,
            deviation_hint: None,
            recording_gesture_name: None,
            recording_progress: 0.0,
            trainer_status: None,
            processor: GestureProcessor::default(),
            recorder: None,
            custom_matcher: CustomGestureMatcher::default(),
            stop_flag: None,
            preview_upload_enabled: Arc::new(AtomicBool::new(true)),
            fast_swipe_armed: Arc::new(AtomicBool::new(false)),
            latest_preview: Arc::new(Mutex::new(None)),
            preview_seq: Arc::new(AtomicU64::new(0)),
            cam_fps_atomic: Arc::new(AtomicU32::new(0)),
            frames_captured_atomic: Arc::new(AtomicU64::new(0)),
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

    pub fn reset_spatial_gesture(&mut self) {
        self.processor.clear_spatial_motion();
        self.gesture = ActiveGesture::None;
        self.span_overlay = None;
    }

    pub fn hud_gesture_badge(&self) -> String {
        if let Some(name) = &self.recording_gesture_name {
            let pct = (self.recording_progress * 100.0).round() as u32;
            return format!("RECORDING '{name}' {pct}%");
        }
        if let Some(name) = &self.custom_gesture_label {
            return name.clone();
        }
        if !self.spatial_control_enabled {
            return "SPATIAL OFF".to_string();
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
        self.processor.clear_spatial_motion();
        self.gesture = ActiveGesture::None;
        self.custom_matcher.reset();
        self.custom_gesture_label = None;
        self.custom_gesture_progress = 0.0;
        self.custom_gesture_score = 0.0;
        self.closest_gesture_name = None;
        self.precision_pct = 0.0;
        self.stability_pct = 0.0;
        self.deviation_hint = None;
        self.recording_gesture_name = Some(trimmed.to_string());
        self.recording_progress = 0.0;
        self.trainer_status = Some(format!("ค้างท่ามือ '{trimmed}' ไว้ 2 วินาที..."));
        self.recorder = Some(GestureRecorder {
            name: trimmed.to_string(),
            command,
            elapsed_secs: 0.0,
            samples: Vec::with_capacity(64),
            angle_samples: Vec::with_capacity(64),
        });
    }

    pub fn delete_custom_gesture(&mut self, index: usize) {
        if index >= self.custom_gestures.len() {
            return;
        }
        let removed = self.custom_gestures.remove(index);
        self.custom_matcher.reset();
        self.closest_gesture_name = None;
        self.precision_pct = 0.0;
        self.deviation_hint = None;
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

    pub fn take_latest_preview_frame(&self) -> Option<Arc<PreviewFrame>> {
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
        let fast_swipe_armed = Arc::clone(&self.fast_swipe_armed);
        let latest_preview = Arc::clone(&self.latest_preview);
        let preview_seq = Arc::clone(&self.preview_seq);
        let cam_fps_atomic = Arc::clone(&self.cam_fps_atomic);
        let frames_atomic = Arc::clone(&self.frames_captured_atomic);
        cam_fps_atomic.store(0, Ordering::Relaxed);
        frames_atomic.store(0, Ordering::Relaxed);

        let handle = thread::Builder::new()
            .name("sherlock-v4l2-capture".to_string())
            .spawn(move || {
                v4l2_capture_worker(
                    stop_clone,
                    preview_flag,
                    fast_swipe_armed,
                    latest_preview,
                    preview_seq,
                    cam_fps_atomic,
                    frames_atomic,
                    tx,
                )
            })
            .ok();

        if let Some(h) = handle {
            self.stop_flag = Some(stop_flag);
            self.worker = Some(h);
            self.event_rx = Some(Mutex::new(rx));
            self.detail = "Opening native Linux V4L2 camera at 1280x720 MJPG 30 FPS...".to_string();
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
        self.fast_swipe_armed.store(false, Ordering::Relaxed);
        self.event_rx = None;
        self.processor.reset();
        self.recorder = None;
        self.recording_gesture_name = None;
        self.recording_progress = 0.0;
        self.custom_matcher.reset();
        self.custom_gesture_label = None;
        self.custom_gesture_progress = 0.0;
        self.custom_gesture_score = 0.0;
        self.closest_gesture_name = None;
        self.precision_pct = 0.0;
        self.stability_pct = 0.0;
        self.deviation_hint = None;
        self.status = VisionStatus::Off;
        self.gesture = ActiveGesture::None;
        self.frames_captured = 0;
        self.cam_fps = 0.0;
        self.ai_fps = 0.0;
        self.frame_aspect = 16.0 / 9.0;
        self.cam_fps_atomic.store(0, Ordering::Relaxed);
        self.frames_captured_atomic.store(0, Ordering::Relaxed);
        self.hands_overlay.clear();
        self.face_overlay = None;
        self.span_overlay = None;
        if let Ok(mut slot) = self.latest_preview.lock() {
            *slot = None;
        }
        self.detail = "Camera off. Mouse Fallback active (drag orbit, wheel zoom, Shift+wheel explode, R reset, P Ghost, V Preview).".to_string();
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

fn request_v4l2_30fps(dev: &Device) {
    if let Ok(mut parm) = dev.param(BufferType::VideoCapture) {
        if let Some(cap) = parm.try_mut::<CaptureParm>() {
            let mut tpf = Fract::default();
            tpf.set_numerator(1);
            tpf.set_denominator(30);
            cap.set_time_per_frame(tpf);
        }
        let _ = dev.set_param(&mut parm);
    }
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
        let mut negotiated_h = 360u32;
        let mut encoding = PixelEncoding::Mjpg;

        if let Ok(mut fmt) = dev.format(BufferType::VideoCapture) {
            // Prioritize 16:9 MJPG @ 30 FPS (1280x720 -> 640x360) before YUYV or 4:3 fallbacks.
            let preferred_modes: [(u32, u32, FourCc, bool); 5] = [
                (1280, 720, FourCc::Mjpeg, true),
                (640, 360, FourCc::Mjpeg, true),
                (640, 360, FourCc::Yuyv, true),
                (640, 480, FourCc::Mjpeg, false),
                (640, 480, FourCc::Yuyv, false),
            ];

            for (req_w, req_h, req_fc, require_exact) in preferred_modes {
                if let Some(pix) = fmt.try_mut::<PixFormat>() {
                    pix.set_width(req_w);
                    pix.set_height(req_h);
                    pix.set_pixel_format(req_fc);
                }
                if dev.set_format(&mut fmt).is_ok() {
                    if let Some(pix) = fmt.try_ref::<PixFormat>() {
                        if let Some(enc) = PixelEncoding::from_fourcc(pix.pixel_format()) {
                            let exact_match = pix.width() == req_w
                                && pix.height() == req_h
                                && pix.pixel_format() == req_fc;
                            if exact_match || !require_exact {
                                negotiated_w = pix.width();
                                negotiated_h = pix.height();
                                encoding = enc;
                                break;
                            }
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

        request_v4l2_30fps(&dev);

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

pub fn mirror_downsample_2x_rgb_to_rgba(
    rgb: &[u8],
    w: usize,
    h: usize,
    dst: &mut Vec<u8>,
) -> Option<(usize, usize)> {
    if w < 2 || h < 2 || rgb.len() < w * h * 3 {
        return None;
    }
    let dw = w / 2;
    let dh = h / 2;
    dst.resize(dw * dh * 4, 255);
    let stride = w * 3;

    for dy in 0..dh {
        let sy0 = dy * 2;
        let row0 = sy0 * stride;
        let row1 = (sy0 + 1) * stride;
        let dst_row = dy * dw * 4;
        for dx in 0..dw {
            let sx0 = dx * 2;
            let i00 = row0 + sx0 * 3;
            let i10 = i00 + 3;
            let i01 = row1 + sx0 * 3;
            let i11 = i01 + 3;
            let di = dst_row + (dw - 1 - dx) * 4;
            dst[di] = ((rgb[i00] as u16 + rgb[i10] as u16 + rgb[i01] as u16 + rgb[i11] as u16) >> 2)
                as u8;
            dst[di + 1] = ((rgb[i00 + 1] as u16
                + rgb[i10 + 1] as u16
                + rgb[i01 + 1] as u16
                + rgb[i11 + 1] as u16)
                >> 2) as u8;
            dst[di + 2] = ((rgb[i00 + 2] as u16
                + rgb[i10 + 2] as u16
                + rgb[i01 + 2] as u16
                + rgb[i11 + 2] as u16)
                >> 2) as u8;
            dst[di + 3] = 255;
        }
    }
    Some((dw, dh))
}

fn decode_mjpg_mirrored_rgba(
    src: &[u8],
    fallback_w: usize,
    fallback_h: usize,
    dst: &mut Vec<u8>,
) -> Option<(usize, usize)> {
    let mut decoder = JpegDecoder::new(Cursor::new(src));
    let rgb = decoder.decode().ok()?;
    let (w, h) = decoder.dimensions().unwrap_or((fallback_w, fallback_h));
    if w == 0 || h == 0 {
        return None;
    }

    let channels = rgb.len() / (w * h);
    if channels == 3 {
        // Downsample 1280x720 -> 640x360 via 2x2 box average to preserve 16:9 FOV at 4x lower copy cost.
        if w >= 1280 && h >= 720 {
            return mirror_downsample_2x_rgb_to_rgba(&rgb, w, h, dst);
        }
        dst.resize(w * h * 4, 255);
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
        dst.resize(w * h * 4, 255);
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

fn onnx_inference_worker(
    stop_flag: Arc<AtomicBool>,
    ai_slot: Arc<SharedAiSlot>,
    tx: Sender<WorkerEvent>,
) {
    let mut pipeline = match OnnxVisionPipeline::try_load(&model_directory()) {
        Ok(pipe) => {
            let _ = tx.send(WorkerEvent::OnnxReady {
                onnx_hands: pipe.has_hands(),
                onnx_face: pipe.has_face(),
                onnx_note: None,
            });
            pipe
        }
        Err(note) => {
            let _ = tx.send(WorkerEvent::OnnxReady {
                onnx_hands: false,
                onnx_face: false,
                onnx_note: Some(note),
            });
            return;
        }
    };

    if !pipeline.has_hands() && !pipeline.has_face() {
        return;
    }

    let mut last_ai_tick = Instant::now();
    let mut ema_ai_fps = 0.0f32;

    while let Some(frame) = ai_slot.take_blocking(&stop_flag) {
        let inferred = pipeline.infer(&frame.rgba, frame.width, frame.height);
        let now = Instant::now();
        let dt = (now - last_ai_tick).as_secs_f32().clamp(0.005, 0.5);
        last_ai_tick = now;
        let inst_fps = 1.0 / dt;
        ema_ai_fps = if ema_ai_fps <= 0.1 {
            inst_fps
        } else {
            ema_ai_fps * 0.80 + inst_fps * 0.20
        };

        let frame_aspect = frame.width as f32 / frame.height.max(1) as f32;
        let landmarks = LandmarkFrame {
            face: inferred.face,
            head_offset: inferred.head_offset,
            hands: inferred
                .hands
                .into_iter()
                .map(|lm| HandSample::from_landmarks_with_aspect(lm, frame_aspect))
                .collect(),
        };

        if tx
            .send(WorkerEvent::AiResult {
                landmarks,
                dt_secs: dt,
                ai_fps: ema_ai_fps,
                frame_aspect,
            })
            .is_err()
        {
            break;
        }
    }
}

fn v4l2_capture_worker(
    stop_flag: Arc<AtomicBool>,
    preview_upload_enabled: Arc<AtomicBool>,
    fast_swipe_armed: Arc<AtomicBool>,
    latest_preview: Arc<Mutex<Option<Arc<PreviewFrame>>>>,
    preview_seq: Arc<AtomicU64>,
    cam_fps_atomic: Arc<AtomicU32>,
    frames_captured_atomic: Arc<AtomicU64>,
    tx: Sender<WorkerEvent>,
) {
    let (device_name, device, width, height, encoding) = match open_first_v4l2_camera() {
        Ok(opened) => opened,
        Err(reason) => {
            let _ = tx.send(WorkerEvent::Error(reason));
            return;
        }
    };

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
        })
        .is_err()
    {
        return;
    }

    let ai_slot = Arc::new(SharedAiSlot::new());
    let onnx_stop = Arc::clone(&stop_flag);
    let onnx_slot = Arc::clone(&ai_slot);
    let onnx_tx = tx.clone();
    let onnx_handle = thread::Builder::new()
        .name("sherlock-onnx-worker".to_string())
        .spawn(move || onnx_inference_worker(onnx_stop, onnx_slot, onnx_tx))
        .ok();

    let mut frame_count: u64 = 0;
    let mut last_tick = Instant::now();
    let mut ema_cam_fps = 0.0f32;
    let mut fast_swipe = FastOpticalSwipeDetector::default();

    while !stop_flag.load(Ordering::Relaxed) {
        match stream.next() {
            Ok(buffer) => {
                let mut rgba_buf = Vec::new();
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
                ema_cam_fps = if ema_cam_fps <= 0.1 {
                    inst_fps
                } else {
                    ema_cam_fps * 0.85 + inst_fps * 0.15
                };
                cam_fps_atomic.store(ema_cam_fps.to_bits(), Ordering::Relaxed);
                frames_captured_atomic.store(frame_count, Ordering::Relaxed);

                // Run 160x90 pure-Rust optical swipe fast-path at 30 FPS when hologram cards are active.
                if fast_swipe_armed.load(Ordering::Relaxed) {
                    if let Some(dir) = fast_swipe.update_rgba(&rgba_buf, fw, fh, dt) {
                        let _ = tx.send(WorkerEvent::FastSwipe(dir));
                    }
                } else {
                    fast_swipe.tick_disarmed(dt);
                }

                let frame = Arc::new(PreviewFrame {
                    width: fw,
                    height: fh,
                    rgba: rgba_buf,
                });

                // Publish live 30 FPS preview immediately without waiting for ONNX inference.
                if preview_upload_enabled.load(Ordering::Relaxed) {
                    if let Ok(mut slot) = latest_preview.lock() {
                        *slot = Some(Arc::clone(&frame));
                        preview_seq.fetch_add(1, Ordering::Release);
                    }
                }

                // Hand latest frame to ONNX worker, overwriting any stale frame in O(1).
                ai_slot.publish(frame);
            }
            Err(err) => {
                stop_flag.store(true, Ordering::SeqCst);
                ai_slot.wake_all();
                if let Some(h) = onnx_handle {
                    let _ = h.join();
                }
                let _ = tx.send(WorkerEvent::Error(format!("V4L2 capture read error: {err}")));
                return;
            }
        }
    }

    stop_flag.store(true, Ordering::SeqCst);
    ai_slot.wake_all();
    if let Some(h) = onnx_handle {
        let _ = h.join();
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
    mut omnicron: ResMut<OmnicronState>,
    mut watson: ResMut<WatsonState>,
    audio: Res<AudioState>,
) {
    if vision.is_active() {
        vision.cam_fps = f32::from_bits(vision.cam_fps_atomic.load(Ordering::Relaxed));
        vision.frames_captured = vision.frames_captured_atomic.load(Ordering::Relaxed);
    }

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
            } => {
                vision.frame_aspect = width as f32 / height.max(1) as f32;
                vision.status = VisionStatus::ActiveV4l2 {
                    device: device.clone(),
                    width,
                    height,
                    pixel_format: pixel_format.clone(),
                    onnx_hands: false,
                    onnx_face: false,
                };
                vision.detail = format!(
                    "V4L2 {device} ({width}x{height} {pixel_format} 30 FPS) live. Loading ONNX worker..."
                );
            }
            WorkerEvent::OnnxReady {
                onnx_hands,
                onnx_face,
                onnx_note,
            } => {
                if let VisionStatus::ActiveV4l2 {
                    device,
                    width,
                    height,
                    pixel_format,
                    onnx_hands: h_flag,
                    onnx_face: f_flag,
                } = &mut vision.status
                {
                    *h_flag = onnx_hands;
                    *f_flag = onnx_face;
                    holo.camera_tracking_active = onnx_face || onnx_hands;
                    vision.detail = if onnx_hands && onnx_face {
                        format!(
                            "V4L2 {device} ({width}x{height} {pixel_format} 30 FPS) + Hybrid ROI ONNX + Fast-Swipe active."
                        )
                    } else if let Some(note) = onnx_note {
                        format!(
                            "V4L2 {device} ({width}x{height} {pixel_format}) live. {note} Mouse Fallback active."
                        )
                    } else {
                        format!(
                            "V4L2 {device} ({width}x{height} {pixel_format}) partial ONNX loaded."
                        )
                    };
                }
            }
            WorkerEvent::FastSwipe(dir) => {
                let onnx_hands_running = matches!(
                    vision.status,
                    VisionStatus::ActiveV4l2 {
                        onnx_hands: true,
                        ..
                    }
                );
                let eligible = vision.spatial_control_enabled
                    && !omnicron.cards.is_empty()
                    && !vision.is_recording_gesture()
                    && !vision.gesture.blocks_custom_matcher()
                    && (!onnx_hands_running || !vision.processor.is_swipe_on_cooldown());
                if eligible {
                    let gesture = if onnx_hands_running {
                        vision.processor.notify_external_swipe(dir)
                    } else {
                        match dir {
                            SwipeDirection::Left => ActiveGesture::SwipeNext,
                            SwipeDirection::Right => ActiveGesture::SwipePrev,
                        }
                    };
                    vision.gesture = gesture;
                    vision.custom_matcher.reset();
                    let (tag, msg) = match dir {
                        SwipeDirection::Left => ("SPATIAL:SWIPE NEXT", omnicron.focus_next_card()),
                        SwipeDirection::Right => ("SPATIAL:SWIPE PREV", omnicron.focus_prev_card()),
                    };
                    if let Some(notice) = msg {
                        watson.push_log(tag, notice, LogTone::Tool);
                    }
                }
            }
            WorkerEvent::AiResult {
                landmarks,
                dt_secs,
                ai_fps,
                frame_aspect,
            } => {
                vision.ai_fps = ai_fps;
                vision.frame_aspect = frame_aspect;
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
                            is_fist: false,
                            palm_center: h.palm_center,
                        })
                        .collect();
                    vision.span_overlay = None;

                    rec.elapsed_secs += dt_secs.max(0.0);
                    if let Some(primary) = landmarks.hands.first() {
                        if let Some(norm) = normalize_hand_landmarks(&primary.landmarks) {
                            rec.samples.push(norm);
                            rec.angle_samples
                                .push(compute_finger_joint_angles(&primary.landmarks, frame_aspect));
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
                                    finger_angles: average_finger_angles(&rec.angle_samples),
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
                let current_zoom = holo.target_zoom;
                let smoothing = vision.gesture_smoothing;
                let has_hologram_cards = !omnicron.cards.is_empty();

                let delta = if vision.spatial_control_enabled {
                    vision.processor.update(
                        &landmarks,
                        dt_secs,
                        current_explode,
                        current_zoom,
                        smoothing,
                        has_hologram_cards,
                    )
                } else {
                    // Keep head parallax active while bypassing all dynamic hand spatial controls.
                    let head_only = LandmarkFrame {
                        head_offset: landmarks.head_offset,
                        face: landmarks.face,
                        hands: Vec::new(),
                    };
                    let mut d = vision.processor.update(
                        &head_only,
                        dt_secs,
                        current_explode,
                        current_zoom,
                        smoothing,
                        false,
                    );
                    d.hands_overlay = landmarks
                        .hands
                        .iter()
                        .take(2)
                        .map(|h| HandOverlay {
                            landmarks: h.landmarks,
                            pinched: false,
                            pinch_centroid: (h.thumb_tip + h.index_tip) * 0.5,
                            is_fist: false,
                            palm_center: h.palm_center,
                        })
                        .collect();
                    d.gesture = Some(ActiveGesture::None);
                    d
                };

                vision.hands_overlay = delta.hands_overlay;
                vision.span_overlay = delta.span_overlay;

                let dynamic_active = vision.spatial_control_enabled
                    && (delta
                        .gesture
                        .map(|g| g.blocks_custom_matcher())
                        .unwrap_or(false)
                        || delta.swipe.is_some());

                let custom_match = if !dynamic_active {
                    if let Some(primary) = landmarks.hands.first() {
                        if let Some(norm) = normalize_hand_landmarks(&primary.landmarks) {
                            let live_angles =
                                compute_finger_joint_angles(&primary.landmarks, frame_aspect);
                            let wrist = Vec2::from_array(primary.landmarks[0]);
                            let gestures_snapshot = vision.custom_gestures.clone();
                            vision.custom_matcher.update(
                                &norm,
                                &live_angles,
                                wrist,
                                &gestures_snapshot,
                                dt_secs,
                            )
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
                vision.closest_gesture_name = custom_match.closest_name;
                vision.precision_pct = custom_match.precision_pct;
                vision.stability_pct = custom_match.stability_pct;
                vision.deviation_hint = custom_match.deviation_hint;

                if let Some(head) = delta.head_offset {
                    holo.camera_tracking_active = true;
                    holo.set_head_offset(head);
                }

                if vision.spatial_control_enabled {
                    if let Some(rot) = delta.rotate_delta {
                        let mirror_sign = if holo.optics_mode == OpticsMode::PeppersGhost {
                            -1.0
                        } else {
                            1.0
                        };
                        holo.rotate_by(rot.x * mirror_sign, rot.y);
                    }
                    if let Some(zoom) = delta.zoom_target {
                        holo.set_zoom(zoom);
                    }
                    if let Some(explode) = delta.explode_target {
                        holo.set_explode(explode);
                    }
                    if let Some(swipe) = delta.swipe {
                        let (tag, msg) = match swipe {
                            SwipeDirection::Left => {
                                ("SPATIAL:SWIPE NEXT", omnicron.focus_next_card())
                            }
                            SwipeDirection::Right => {
                                ("SPATIAL:SWIPE PREV", omnicron.focus_prev_card())
                            }
                        };
                        if let Some(notice) = msg {
                            watson.push_log(tag, notice, LogTone::Tool);
                        }
                    }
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
                }

                if let Some(gesture) = delta.gesture {
                    vision.gesture = gesture;
                }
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
                vision.closest_gesture_name = None;
                vision.precision_pct = 0.0;
                vision.stability_pct = 0.0;
                vision.deviation_hint = None;
                holo.camera_tracking_active = false;
                vision.cam_fps = 0.0;
                vision.ai_fps = 0.0;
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
                vision.closest_gesture_name = None;
                vision.precision_pct = 0.0;
                vision.stability_pct = 0.0;
                vision.deviation_hint = None;
                vision.cam_fps = 0.0;
                vision.ai_fps = 0.0;
                holo.camera_tracking_active = false;
                vision.status = VisionStatus::Off;
            }
        }
    }

    let fast_armed = vision.is_active()
        && vision.spatial_control_enabled
        && !omnicron.cards.is_empty()
        && !vision.is_recording_gesture()
        && !vision.gesture.blocks_custom_matcher();
    vision.fast_swipe_armed.store(fast_armed, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand(dist: f32, center: Vec2, palm_scale: f32, is_fist: bool) -> HandSample {
        let mut landmarks = [[center.x, center.y]; 21];
        let thumb = center - Vec2::new(dist * 0.5, 0.0);
        let index = center + Vec2::new(dist * 0.5, 0.0);
        landmarks[4] = [thumb.x, thumb.y];
        landmarks[8] = [index.x, index.y];
        HandSample {
            landmarks,
            wrist: center,
            palm_center: center,
            swipe_anchor: center,
            palm_scale,
            thumb_tip: thumb,
            index_tip: index,
            is_fist,
            fist_hold: is_fist,
            is_upright: !is_fist,
        }
    }

    fn upright_slap_hand(cx: f32, cy: f32, sideways: bool) -> HandSample {
        let mut lm = [[cx, cy + 0.18]; 21];
        // Anatomically proportioned thumb (~55% finger height, ending near index PIP).
        let thumb_scale_x = if sideways { 0.45 } else { 1.0 };
        lm[1] = [cx - 0.03 * thumb_scale_x, cy + 0.13];
        lm[2] = [cx - 0.055 * thumb_scale_x, cy + 0.08];
        lm[3] = [cx - 0.075 * thumb_scale_x, cy + 0.03];
        lm[4] = [cx - 0.09 * thumb_scale_x, cy - 0.02];

        let x_offsets = if sideways {
            [-0.007, 0.0, 0.006, 0.012]
        } else {
            [-0.035, 0.0, 0.035, 0.07]
        };
        for (fi, &xo) in x_offsets.iter().enumerate() {
            let base = 5 + fi * 4;
            for j in 0..4 {
                lm[base + j] = [cx + xo, cy + 0.04 - j as f32 * 0.075];
            }
        }
        HandSample::from_landmarks_with_aspect(lm, 16.0 / 9.0)
    }

    #[test]
    fn pinch_hysteresis_engages_below_004_and_releases_above_006() {
        let mut proc = GestureProcessor::default();

        let r0 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![hand(0.05, Vec2::new(0.5, 0.5), 0.16, false)],
            },
            0.016,
            0.0,
            1.0,
            0.35,
            false,
        );
        assert_eq!(r0.gesture, Some(ActiveGesture::None));

        let r1 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![hand(0.035, Vec2::new(0.5, 0.5), 0.16, false)],
            },
            0.016,
            0.0,
            1.0,
            0.35,
            false,
        );
        assert_eq!(r1.gesture, Some(ActiveGesture::PinchZoom));

        let r2 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![hand(0.055, Vec2::new(0.5, 0.5), 0.24, false)],
            },
            0.016,
            0.0,
            1.0,
            0.50,
            false,
        );
        assert_eq!(r2.gesture, Some(ActiveGesture::PinchZoom));
        assert!(r2.zoom_target.expect("expected pinch zoom target") > 1.0);

        let r3 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![hand(0.065, Vec2::new(0.5, 0.5), 0.24, false)],
            },
            0.016,
            0.0,
            1.0,
            0.35,
            false,
        );
        assert_eq!(r3.gesture, Some(ActiveGesture::None));
    }

    #[test]
    fn pinch_to_zoom_scales_target_zoom_smoothly_with_deadzone_and_clamps() {
        let mut proc = GestureProcessor::default();
        let baseline = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.5, 0.5), 0.16, false)],
        };
        let r0 = proc.update(&baseline, 0.016, 0.0, 1.0, 0.50, false);
        assert_eq!(r0.gesture, Some(ActiveGesture::PinchZoom));
        assert!(r0.zoom_target.is_none());

        // Tiny palm-scale jitter within PINCH_ZOOM_DEADZONE yields no zoom drift.
        let jitter = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.5, 0.5), 0.163, false)],
        };
        let r_jit = proc.update(&jitter, 0.016, 0.0, 1.0, 0.50, false);
        assert_eq!(r_jit.gesture, Some(ActiveGesture::PinchZoom));
        assert!(r_jit.zoom_target.is_none());

        // Push hand closer to camera -> smoothly zooms in and clamps at ZOOM_MAX.
        let closer = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.5, 0.5), 0.26, false)],
        };
        let r_in = proc.update(&closer, 0.016, 0.0, 1.0, 0.50, false);
        let z_in = r_in.zoom_target.expect("expected zoom-in target");
        assert!(z_in > 1.2 && z_in <= ZOOM_MAX);

        let very_close = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.5, 0.5), 0.65, false)],
        };
        let r_max = proc.update(&very_close, 0.016, 0.0, 1.0, 0.85, false);
        assert!((r_max.zoom_target.expect("clamped zoom max") - ZOOM_MAX).abs() < 1e-4);

        // Pull hand far away -> zooms out and clamps at ZOOM_MIN.
        let very_far = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.5, 0.5), 0.05, false)],
        };
        let mut z_out = 1.0;
        for _ in 0..8 {
            if let Some(z) = proc.update(&very_far, 0.016, 0.0, 1.0, 0.70, false).zoom_target {
                z_out = z;
            }
        }
        assert!(z_out < 0.7 && z_out >= ZOOM_MIN);

        // Releasing pinch immediately returns IDLE so CustomGestureMatcher has control.
        let released = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.12, Vec2::new(0.5, 0.5), 0.16, false)],
        };
        let r_idle = proc.update(&released, 0.016, 0.0, z_out, 0.50, false);
        assert_eq!(r_idle.gesture, Some(ActiveGesture::None));
    }

    #[test]
    fn dual_pinch_span_drives_explode_factor() {
        let mut proc = GestureProcessor::default();
        let baseline = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![
                hand(0.02, Vec2::new(0.4, 0.5), 0.16, false),
                hand(0.02, Vec2::new(0.6, 0.5), 0.16, false),
            ],
        };
        let r0 = proc.update(&baseline, 0.016, 0.0, 1.0, 0.30, false);
        assert_eq!(r0.gesture, Some(ActiveGesture::ExplodeDualPinch));
        assert!(r0.span_overlay.is_some());

        let pulled_apart = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![
                hand(0.02, Vec2::new(0.25, 0.5), 0.16, false),
                hand(0.02, Vec2::new(0.75, 0.5), 0.16, false),
            ],
        };
        let r1 = proc.update(&pulled_apart, 0.016, 0.0, 1.0, 0.30, false);
        let explode = r1.explode_target.expect("expected explode target");
        assert!(explode > 0.15 && explode <= 1.0);
    }

    #[test]
    fn fist_orbit_drags_wrist_smoothly_with_deadzone_and_releases_to_idle() {
        let mut proc = GestureProcessor::default();
        // Tight fist has small thumb-index distance (0.02), yet must choose FistOrbit over PinchZoom.
        let start = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.50, 0.50), 0.16, true)],
        };
        let r0 = proc.update(&start, 0.016, 0.0, 1.0, 0.30, false);
        assert_eq!(r0.gesture, Some(ActiveGesture::FistOrbit));
        assert!(r0.rotate_delta.is_none());
        assert!(r0.zoom_target.is_none());

        // Micro-tremor inside FIST_ORBIT_DEADZONE produces zero rotation drift.
        let tremor = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.502, 0.501), 0.16, true)],
        };
        let r_jit = proc.update(&tremor, 0.016, 0.0, 1.0, 0.30, false);
        assert_eq!(r_jit.gesture, Some(ActiveGesture::FistOrbit));
        assert!(r_jit.rotate_delta.is_none());

        // Deliberate wrist drag emits smooth horizontal + vertical orbit delta.
        let drag = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.02, Vec2::new(0.58, 0.44), 0.16, true)],
        };
        let r_drag = proc.update(&drag, 0.016, 0.0, 1.0, 0.30, false);
        let rot = r_drag.rotate_delta.expect("expected fist orbit delta");
        assert!(rot.x > 0.0);
        assert!(rot.y < 0.0);

        // Opening the fist immediately returns to IDLE (no sticky state fighting CustomGestureMatcher).
        let open = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![hand(0.14, Vec2::new(0.58, 0.44), 0.16, false)],
        };
        let r_open = proc.update(&open, 0.016, 0.0, 1.0, 0.30, false);
        assert_eq!(r_open.gesture, Some(ActiveGesture::None));
        assert!(r_open.rotate_delta.is_none());
    }

    #[test]
    fn swipe_left_and_right_trigger_on_velocity_and_respect_cooldown() {
        let mut proc = GestureProcessor::default();

        // Fast horizontal flick when no hologram cards exist must NOT fire swipe.
        for x in [0.70f32, 0.58, 0.44] {
            let f = LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![upright_slap_hand(x, 0.55, false)],
            };
            let res = proc.update(&f, 0.04, 0.0, 1.0, 0.30, false);
            assert!(res.swipe.is_none());
        }

        // Fast vertical lift when hologram cards ARE active must NOT fire horizontal swipe.
        for y in [0.72f32, 0.55, 0.38] {
            let f = LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![upright_slap_hand(0.50, y, false)],
            };
            let res = proc.update(&f, 0.04, 0.0, 1.0, 0.30, true);
            assert!(res.swipe.is_none());
        }

        // Clear trail past the 150ms dropout window, then slow rightward wind-up (< 0.45/s) + fast Swipe Left.
        let _ = proc.update(&LandmarkFrame::default(), 0.20, 0.0, 1.0, 0.30, true);
        for x in [0.58f32, 0.63, 0.68] {
            let f = LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![upright_slap_hand(x, 0.55, true)],
            };
            let res = proc.update(&f, 0.20, 0.0, 1.0, 0.30, true);
            assert!(res.swipe.is_none(), "slow wind-up must not misfire swipe");
        }

        let mut triggered_left = false;
        for x in [0.60f32, 0.52] {
            let f = LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![upright_slap_hand(x, 0.55, true)],
            };
            let res = proc.update(&f, 0.04, 0.0, 1.0, 0.30, true);
            if res.swipe == Some(SwipeDirection::Left) {
                assert_eq!(res.gesture, Some(ActiveGesture::SwipeNext));
                triggered_left = true;
            }
        }
        assert!(triggered_left, "expected Vertical-Hand Swipe Left -> SwipeNext");

        // Immediate pull-back motion inside the 0.7s cooldown must be blocked and must not buffer a reverse swipe.
        for x in [0.42f32, 0.56, 0.70] {
            let f = LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![upright_slap_hand(x, 0.55, true)],
            };
            let res = proc.update(&f, 0.05, 0.0, 1.0, 0.30, true);
            assert!(
                res.swipe.is_none(),
                "return motion inside 0.7s cooldown must be suppressed"
            );
        }

        // Advance time beyond 0.7s cooldown, then Swipe Right (left-to-right) -> SwipePrev.
        let idle = LandmarkFrame::default();
        let _ = proc.update(&idle, SWIPE_COOLDOWN_SECS + 0.1, 0.0, 1.0, 0.30, true);

        let mut triggered_right = false;
        for x in [0.38f32, 0.46, 0.54] {
            let f = LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![upright_slap_hand(x, 0.55, true)],
            };
            let res = proc.update(&f, 0.04, 0.0, 1.0, 0.30, true);
            if res.swipe == Some(SwipeDirection::Right) {
                assert_eq!(res.gesture, Some(ActiveGesture::SwipePrev));
                triggered_right = true;
            }
        }
        assert!(
            triggered_right,
            "expected Vertical-Hand Swipe Right -> SwipePrev after cooldown"
        );
    }

    #[test]
    fn vertical_slap_swipe_survives_motion_blur_dropout_and_rejects_non_upright() {
        let mut proc = GestureProcessor::default();

        // Non-upright hand (e.g. downward resting hand) swiping horizontally must NOT fire.
        for x in [0.72f32, 0.58, 0.44] {
            let mut non_upright = hand(0.14, Vec2::new(x, 0.55), 0.16, false);
            non_upright.is_upright = false;
            let f = LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![non_upright],
            };
            let res = proc.update(&f, 0.04, 0.0, 1.0, 0.30, true);
            assert!(res.swipe.is_none(), "non-upright hand must not trigger swipe");
        }

        // Start a sideways vertical-hand slap at x = 0.64.
        let start = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![upright_slap_hand(0.64, 0.55, true)],
        };
        assert!(proc.update(&start, 0.035, 0.0, 1.0, 0.30, true).swipe.is_none());

        // Simulate 2 blurred frames where ONNX loses the hand (2 * 45ms = 90ms <= 150ms tolerance).
        let empty = LandmarkFrame::default();
        assert!(proc.update(&empty, 0.045, 0.0, 1.0, 0.30, true).swipe.is_none());
        assert!(proc.update(&empty, 0.045, 0.0, 1.0, 0.30, true).swipe.is_none());

        // Hand reappears post-slap at x = 0.48 (dx = -0.16 over ~125ms -> vx = -1.28/s): MUST bridge blur and trigger!
        let end = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![upright_slap_hand(0.48, 0.55, true)],
        };
        let bridged = proc.update(&end, 0.035, 0.0, 1.0, 0.30, true);
        assert_eq!(bridged.swipe, Some(SwipeDirection::Left));
        assert_eq!(bridged.gesture, Some(ActiveGesture::SwipeNext));

        // Clear cooldown, then verify a long dropout (> 150ms) DOES flush the trail so stale points never fire.
        let _ = proc.update(&empty, SWIPE_COOLDOWN_SECS + 0.1, 0.0, 1.0, 0.30, true);
        let pre_drop = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![upright_slap_hand(0.70, 0.55, false)],
        };
        let _ = proc.update(&pre_drop, 0.04, 0.0, 1.0, 0.30, true);
        // 200ms dropout > 150ms tolerance flushes swipe_trail.
        let _ = proc.update(&empty, 0.10, 0.0, 1.0, 0.30, true);
        let _ = proc.update(&empty, 0.10, 0.0, 1.0, 0.30, true);
        let after_long_drop = LandmarkFrame {
            head_offset: None,
            face: None,
            hands: vec![upright_slap_hand(0.45, 0.55, false)],
        };
        let stale = proc.update(&after_long_drop, 0.04, 0.0, 1.0, 0.30, true);
        assert!(
            stale.swipe.is_none(),
            "dropout > 150ms must clear stale swipe_trail"
        );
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
        let _ = proc.update(&f, 0.016, 0.0, 1.0, 0.5, false);
        proc.recenter_head();

        let after = proc.update(&f, 0.016, 0.0, 1.0, 0.5, false);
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
        let peace_lm = synthetic_hand_pose(1.6);
        let peace_vec = normalize_hand_landmarks(&peace_lm).expect("peace pose vector");
        let peace_angles = compute_finger_joint_angles(&peace_lm, 16.0 / 9.0);
        let wrist = Vec2::from_array(peace_lm[0]);

        let mut opposite_lm = synthetic_hand_pose(0.2);
        // Curl fingers downward to create a distinct non-matching hand vector.
        for i in [4, 8, 12, 16, 20] {
            opposite_lm[i][1] = 0.95;
        }
        let fist_vec = normalize_hand_landmarks(&opposite_lm).expect("fist pose vector");
        let fist_angles = compute_finger_joint_angles(&opposite_lm, 16.0 / 9.0);
        assert!(cosine_similarity(&peace_vec, &fist_vec) < 0.92);

        let saved = vec![CustomGesture {
            name: "Peace".to_string(),
            command: GestureCommand::Explode,
            vector: peace_vec.to_vec(),
            finger_angles: Some(peace_angles),
        }];

        let mut matcher = CustomGestureMatcher::default();
        // Fast sweeping hand across screen must not trigger even with identical finger pose.
        for step in 0..8 {
            let moving_wrist = Vec2::new(0.15 + step as f32 * 0.10, 0.80);
            let out = matcher.update(&peace_vec, &peace_angles, moving_wrist, &saved, 0.1);
            assert!(out.triggered.is_none());
            assert_eq!(out.closest_name.as_deref(), Some("Peace"));
        }

        matcher.reset();
        let mut fires = 0;
        let mut first_fire_step = None;
        for step in 0..16 {
            let out = matcher.update(&peace_vec, &peace_angles, wrist, &saved, 0.1);
            assert_eq!(out.closest_name.as_deref(), Some("Peace"));
            if step >= 1 {
                assert_eq!(out.active_name.as_deref(), Some("Peace"));
                assert!(out.precision_pct >= PRECISION_TRIGGER_THRESHOLD);
                assert!(out.stability_pct >= STABILITY_TRIGGER_THRESHOLD);
            }
            if step < 4 {
                assert!(out.triggered.is_none());
            }
            if let Some(g) = out.triggered {
                assert_eq!(g.command, GestureCommand::Explode);
                first_fire_step.get_or_insert(step);
                fires += 1;
            }
        }
        // step 0 builds 2-frame stability; steps 1..4 accumulate 0.4s >= 0.35s hold, firing once.
        assert_eq!(first_fire_step, Some(4));
        assert_eq!(fires, 1);

        // Changing to a non-matching hand disarms the latch cleanly and emits a deviation hint.
        let cleared = matcher.update(&fist_vec, &fist_angles, wrist, &saved, 0.1);
        assert!(cleared.active_name.is_none());
        assert!(cleared.deviation_hint.is_some());

        let mut second_fires = 0;
        for _ in 0..12 {
            if matcher
                .update(&peace_vec, &peace_angles, wrist, &saved, 0.1)
                .triggered
                .is_some()
            {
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
        let lm = synthetic_hand_pose(1.2);
        let vec42 = normalize_hand_landmarks(&lm).expect("pose");
        let angles = compute_finger_joint_angles(&lm, 16.0 / 9.0);
        let list = vec![CustomGesture {
            name: "Victory".to_string(),
            command: GestureCommand::ModePeppersGhost,
            vector: vec42.to_vec(),
            finger_angles: Some(angles),
        }];

        save_custom_gestures(&path, &list).expect("save gestures.json");
        let loaded = load_custom_gestures(&path);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "Victory");
        assert_eq!(loaded[0].command, GestureCommand::ModePeppersGhost);
        assert_eq!(loaded[0].vector.len(), 42);
        assert!(loaded[0].finger_angles.is_some());

        // Legacy entry without finger_angles must still derive valid 5-finger angles.
        let legacy = CustomGesture {
            name: "Legacy".to_string(),
            command: GestureCommand::Reset,
            vector: vec42.to_vec(),
            finger_angles: None,
        };
        assert!(legacy.effective_finger_angles().is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn downsamples_and_mirrors_16_9_rgb_2x() {
        // 4x2 RGB image: left 2x2 block is red (200,0,0), right 2x2 block is emerald (0,180,120).
        let mut rgb = vec![0u8; 4 * 2 * 3];
        for y in 0..2 {
            for x in 0..4 {
                let i = (y * 4 + x) * 3;
                if x < 2 {
                    rgb[i] = 200;
                } else {
                    rgb[i + 1] = 180;
                    rgb[i + 2] = 120;
                }
            }
        }
        let mut dst = Vec::new();
        let (dw, dh) = mirror_downsample_2x_rgb_to_rgba(&rgb, 4, 2, &mut dst)
            .expect("2x downsample succeeds");
        assert_eq!((dw, dh), (2, 1));
        // After mirroring, pixel 0 is emerald and pixel 1 is red.
        assert_eq!(&dst[0..4], &[0, 180, 120, 255]);
        assert_eq!(&dst[4..8], &[200, 0, 0, 255]);
    }

    #[test]
    fn shared_ai_slot_drops_oldest_and_wakes_on_shutdown() {
        let slot = Arc::new(SharedAiSlot::new());
        let stop = Arc::new(AtomicBool::new(false));

        let older = Arc::new(PreviewFrame {
            width: 640,
            height: 360,
            rgba: vec![1; 4],
        });
        let newer = Arc::new(PreviewFrame {
            width: 640,
            height: 360,
            rgba: vec![9; 4],
        });

        slot.publish(older);
        slot.publish(newer);

        let received = slot
            .take_blocking(&stop)
            .expect("latest frame must be returned");
        assert_eq!(received.rgba[0], 9, "older unread frame must be dropped");

        let slot_bg = Arc::clone(&slot);
        let stop_bg = Arc::clone(&stop);
        let waiter = thread::spawn(move || slot_bg.take_blocking(&stop_bg));
        thread::sleep(std::time::Duration::from_millis(15));
        slot.wake_all();
        assert!(
            waiter.join().expect("waiter thread joins cleanly").is_none(),
            "wake_all must unblock waiting worker and return None"
        );
    }

    fn render_hand_block_rgba(cx: i32, cy: i32, bg: u8, fg: u8) -> Vec<u8> {
        let mut rgba = vec![bg; FAST_SWIPE_W * FAST_SWIPE_H * 4];
        for y in 0..FAST_SWIPE_H {
            for x in 0..FAST_SWIPE_W {
                let i = (y * FAST_SWIPE_W + x) * 4;
                rgba[i + 3] = 255;
                if (x as i32 - cx).abs() <= 12 && (y as i32 - cy).abs() <= 22 {
                    rgba[i] = fg;
                    rgba[i + 1] = fg;
                    rgba[i + 2] = fg;
                }
            }
        }
        rgba
    }

    #[test]
    fn fast_optical_swipe_tracks_horizontal_motion_centroid_and_respects_cooldown() {
        let mut detector = FastOpticalSwipeDetector::default();

        // 1. Global lighting flash (> 55% frame changes simultaneously) must NOT trigger swipe.
        let dark = vec![20u8; FAST_SWIPE_W * FAST_SWIPE_H * 4];
        let bright = vec![220u8; FAST_SWIPE_W * FAST_SWIPE_H * 4];
        assert!(detector.update_rgba(&dark, FAST_SWIPE_W, FAST_SWIPE_H, 0.033).is_none());
        assert!(detector.update_rgba(&bright, FAST_SWIPE_W, FAST_SWIPE_H, 0.033).is_none());

        // 2. Rapid vertical hand lift must NOT trigger horizontal swipe.
        detector.reset();
        for cy in [72, 58, 44, 30, 18] {
            let frame = render_hand_block_rgba(80, cy, 20, 225);
            assert!(
                detector
                    .update_rgba(&frame, FAST_SWIPE_W, FAST_SWIPE_H, 0.033)
                    .is_none(),
                "vertical lift must not misfire horizontal swipe"
            );
        }

        // 3. Rapid right-to-left slap across 160x90 triggers SwipeDirection::Left.
        detector.reset();
        let mut fired_left = false;
        for cx in [132, 108, 84, 60, 36] {
            let frame = render_hand_block_rgba(cx, 45, 20, 230);
            if let Some(dir) = detector.update_rgba(&frame, FAST_SWIPE_W, FAST_SWIPE_H, 0.033) {
                assert_eq!(dir, SwipeDirection::Left);
                fired_left = true;
            }
        }
        assert!(fired_left, "expected fast right-to-left motion to fire SwipeDirection::Left");

        // 4. Immediate return motion inside 0.7s cooldown must be blocked.
        for cx in [44, 72, 100, 128] {
            let frame = render_hand_block_rgba(cx, 45, 20, 230);
            assert!(
                detector
                    .update_rgba(&frame, FAST_SWIPE_W, FAST_SWIPE_H, 0.033)
                    .is_none(),
                "return sweep during 0.7s cooldown must be suppressed"
            );
        }

        // 5. Advance beyond 0.7s cooldown, then left-to-right slap triggers SwipeDirection::Right.
        detector.tick_disarmed(SWIPE_COOLDOWN_SECS + 0.1);
        let mut fired_right = false;
        for cx in [28, 52, 76, 100, 124] {
            let frame = render_hand_block_rgba(cx, 45, 20, 230);
            if let Some(dir) = detector.update_rgba(&frame, FAST_SWIPE_W, FAST_SWIPE_H, 0.033) {
                assert_eq!(dir, SwipeDirection::Right);
                fired_right = true;
            }
        }
        assert!(
            fired_right,
            "expected left-to-right slap after cooldown to fire SwipeDirection::Right"
        );

        // 6. Single-authority cooldown in GestureProcessor suppresses ONNX swipe after FastSwipe.
        let mut proc = GestureProcessor::default();
        assert_eq!(
            proc.notify_external_swipe(SwipeDirection::Left),
            ActiveGesture::SwipeNext
        );
        assert!(proc.is_swipe_on_cooldown());
        for x in [0.68f32, 0.56, 0.44] {
            let f = LandmarkFrame {
                head_offset: None,
                face: None,
                hands: vec![upright_slap_hand(x, 0.55, true)],
            };
            assert!(
                proc.update(&f, 0.04, 0.0, 1.0, 0.30, true).swipe.is_none(),
                "ONNX swipe must be blocked while FastSwipe cooldown is active"
            );
        }
    }

    #[test]
    fn one_euro_filter_suppresses_tiny_jitter_and_tracks_fast_step_rapidly() {
        let mut euro = OneEuroFilter1D::from_smoothing(0.30);
        euro.reset_to(0.50);

        // 1. Stationary micro-tremor (+-0.002 at 60 Hz) must stay heavily damped (< 35% of input amplitude).
        let mut max_dev = 0.0f32;
        for step in 0..20 {
            let noisy = 0.50 + if step % 2 == 0 { 0.002 } else { -0.002 };
            let out = euro.filter(noisy, 0.016);
            max_dev = max_dev.max((out - 0.50).abs());
        }
        assert!(
            max_dev < 0.0007,
            "One-Euro should heavily damp stationary tremor, got max_dev={max_dev}"
        );

        // 2. Sudden fast step jump (0.50 -> 0.80) must converge far faster than static low-cutoff EMA.
        let mut static_ema = 0.50f32;
        let mut euro_val = 0.50f32;
        for _ in 0..4 {
            euro_val = euro.filter(0.80, 0.016);
            static_ema += (0.80 - static_ema) * 0.15;
        }
        assert!(
            euro_val > 0.72 && euro_val > static_ema + 0.08,
            "One-Euro must slash lag on fast motion: euro={euro_val}, static_ema={static_ema}"
        );
    }
}
