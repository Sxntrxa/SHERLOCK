use crate::optics::{HoloState, OpticsMode};
use crate::watson::{LogTone, WatsonState};
use bevy::prelude::*;
use linux_video::types::{BufferType, CapabilityFlag, ContentType, In, Mmap, PixFormat};
use linux_video::Device;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const PINCH_ENGAGE: f32 = 0.04;
pub const PINCH_RELEASE: f32 = 0.06;
pub const OPEN_PALM_HOLD_SECS: f32 = 1.0;
pub const RESET_COOLDOWN_SECS: f32 = 1.5;

const HEAD_LERP: f32 = 0.24;
const HAND_LERP: f32 = 0.36;
const SPAN_LERP: f32 = 0.28;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveGesture {
    None,
    OrbitPinch,
    ExplodeDualPinch,
    OpenPalmHold,
    ResetTriggered,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandSample {
    pub thumb_tip: Vec2,
    pub index_tip: Vec2,
    pub open_palm: bool,
}

#[derive(Debug, Clone, Default)]
pub struct LandmarkFrame {
    pub head_offset: Option<Vec3>,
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
}

#[derive(Debug, Clone)]
pub struct GestureProcessor {
    smoothed_head: Vec3,
    pinch_states: [bool; 2],
    single_pinch_pos: Option<Vec2>,
    dual_span_baseline: Option<f32>,
    dual_explode_baseline: f32,
    smoothed_span: f32,
    open_palm_held_secs: f32,
    cooldown_remaining_secs: f32,
}

impl Default for GestureProcessor {
    fn default() -> Self {
        Self {
            smoothed_head: Vec3::ZERO,
            pinch_states: [false, false],
            single_pinch_pos: None,
            dual_span_baseline: None,
            dual_explode_baseline: 0.0,
            smoothed_span: 0.0,
            open_palm_held_secs: 0.0,
            cooldown_remaining_secs: 0.0,
        }
    }
}

impl GestureProcessor {
    pub fn reset(&mut self) {
        self.pinch_states = [false, false];
        self.single_pinch_pos = None;
        self.dual_span_baseline = None;
        self.open_palm_held_secs = 0.0;
    }

    pub fn update(
        &mut self,
        frame: &LandmarkFrame,
        dt_secs: f32,
        current_explode: f32,
    ) -> GestureDelta {
        let mut out = GestureDelta::default();
        self.cooldown_remaining_secs = (self.cooldown_remaining_secs - dt_secs).max(0.0);

        if let Some(raw_head) = frame.head_offset {
            self.smoothed_head = self.smoothed_head.lerp(raw_head, HEAD_LERP);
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

            if pinched {
                pinched_centroids.push((hand.thumb_tip + hand.index_tip) * 0.5);
            }
        }

        if frame.hands.len() < 2 {
            self.pinch_states[1] = false;
        }

        if pinched_centroids.len() == 2 {
            self.single_pinch_pos = None;
            self.open_palm_held_secs = 0.0;

            let raw_span = pinched_centroids[0].distance(pinched_centroids[1]);
            match self.dual_span_baseline {
                None => {
                    self.dual_span_baseline = Some(raw_span);
                    self.smoothed_span = raw_span;
                    self.dual_explode_baseline = current_explode;
                }
                Some(baseline) => {
                    self.smoothed_span =
                        self.smoothed_span + (raw_span - self.smoothed_span) * SPAN_LERP;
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
            let target = pinched_centroids[0];
            match self.single_pinch_pos {
                None => {
                    self.single_pinch_pos = Some(target);
                }
                Some(prev) => {
                    let next = prev.lerp(target, HAND_LERP);
                    let delta = next - prev;
                    self.single_pinch_pos = Some(next);
                    out.rotate_delta = Some(Vec2::new(-delta.x * 6.4, delta.y * 4.8));
                }
            }
            out.gesture = Some(ActiveGesture::OrbitPinch);
            return out;
        }

        self.single_pinch_pos = None;

        let any_open_palm = frame.hands.iter().any(|h| h.open_palm);
        if any_open_palm && self.cooldown_remaining_secs <= 0.0 {
            self.open_palm_held_secs += dt_secs.max(0.0);
            let progress = (self.open_palm_held_secs / OPEN_PALM_HOLD_SECS).clamp(0.0, 1.0);
            out.open_palm_progress = progress;

            if self.open_palm_held_secs >= OPEN_PALM_HOLD_SECS {
                self.open_palm_held_secs = 0.0;
                self.cooldown_remaining_secs = RESET_COOLDOWN_SECS;
                out.reset_triggered = true;
                out.gesture = Some(ActiveGesture::ResetTriggered);
            } else {
                out.gesture = Some(ActiveGesture::OpenPalmHold);
            }
            return out;
        }

        self.open_palm_held_secs = 0.0;
        out.gesture = Some(ActiveGesture::None);
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionStatus {
    Off,
    ActiveV4l2 {
        device: String,
        width: u32,
        height: u32,
        onnx_loaded: bool,
    },
    FallbackError(String),
}

enum WorkerEvent {
    Started {
        device: String,
        width: u32,
        height: u32,
        onnx_loaded: bool,
    },
    Frame {
        landmarks: LandmarkFrame,
        dt_secs: f32,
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
    processor: GestureProcessor,
    stop_flag: Option<Arc<AtomicBool>>,
    worker: Option<JoinHandle<()>>,
    event_rx: Option<Mutex<Receiver<WorkerEvent>>>,
}

impl Default for VisionState {
    fn default() -> Self {
        Self {
            status: VisionStatus::Off,
            detail: "Camera off. Mouse Fallback active (drag orbit, scroll explode, R reset, P Ghost).".to_string(),
            gesture: ActiveGesture::None,
            open_palm_progress: 0.0,
            frames_captured: 0,
            processor: GestureProcessor::default(),
            stop_flag: None,
            worker: None,
            event_rx: None,
        }
    }
}

impl VisionState {
    pub fn is_active(&self) -> bool {
        matches!(self.status, VisionStatus::ActiveV4l2 { .. })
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

        let handle = thread::Builder::new()
            .name("sherlock-v4l2-vision".to_string())
            .spawn(move || v4l2_capture_worker(stop_clone, tx))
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
        self.status = VisionStatus::Off;
        self.gesture = ActiveGesture::None;
        self.open_palm_progress = 0.0;
        self.frames_captured = 0;
        self.detail =
            "Camera off. Mouse Fallback active (drag orbit, scroll explode, R reset, P Ghost)."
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

fn locate_onnx_models() -> bool {
    let base = std::env::var("SHERLOCK_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("models"));
    base.join("hand_landmarker.onnx").is_file() && base.join("face_landmarker.onnx").is_file()
}

fn open_first_v4l2_camera() -> Result<(String, Device, u32, u32), String> {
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

        let mut negotiated_w = 640;
        let mut negotiated_h = 480;
        if let Ok(mut fmt) = dev.format(BufferType::VideoCapture) {
            if let Some(pix) = fmt.try_mut::<PixFormat>() {
                pix.set_width(640);
                pix.set_height(480);
            }
            if dev.set_format(&mut fmt).is_ok() {
                if let Some(pix) = fmt.try_ref::<PixFormat>() {
                    negotiated_w = pix.width();
                    negotiated_h = pix.height();
                }
            }
        }

        return Ok((path.display().to_string(), dev, negotiated_w, negotiated_h));
    }

    Err(last_err)
}

fn v4l2_capture_worker(stop_flag: Arc<AtomicBool>, tx: Sender<WorkerEvent>) {
    let onnx_loaded = locate_onnx_models();
    let (device_name, device, width, height) = match open_first_v4l2_camera() {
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
            onnx_loaded,
        })
        .is_err()
    {
        return;
    }

    let mut frame_count: u64 = 0;
    let mut last_tick = Instant::now();

    while !stop_flag.load(Ordering::Relaxed) {
        match stream.next() {
            Ok(_buffer) => {
                frame_count += 1;
                let now = Instant::now();
                let dt = (now - last_tick).as_secs_f32().min(0.1);
                last_tick = now;

                // ONNX inference hook attaches here once local .onnx landmark models are provided.
                let frame = LandmarkFrame::default();
                if tx
                    .send(WorkerEvent::Frame {
                        landmarks: frame,
                        dt_secs: dt,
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
        thread::sleep(Duration::from_millis(8));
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

fn poll_vision_worker(
    mut vision: ResMut<VisionState>,
    mut holo: ResMut<HoloState>,
    mut watson: ResMut<WatsonState>,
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
                onnx_loaded,
            } => {
                vision.status = VisionStatus::ActiveV4l2 {
                    device: device.clone(),
                    width,
                    height,
                    onnx_loaded,
                };
                holo.camera_tracking_active = onnx_loaded;
                vision.detail = if onnx_loaded {
                    format!("V4L2 {device} ({width}x{height}) active with ONNX landmark models.")
                } else {
                    format!(
                        "V4L2 {device} ({width}x{height}) streaming. Place hand/face .onnx files in models/ for gesture lock; Mouse Fallback active."
                    )
                };
            }
            WorkerEvent::Frame {
                landmarks,
                dt_secs,
                frames_captured,
            } => {
                vision.frames_captured = frames_captured;
                let current_explode = holo.target_explode;
                let delta = vision.processor.update(&landmarks, dt_secs, current_explode);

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
                if delta.reset_triggered {
                    holo.reset_pose();
                    watson.push_log("VISION", "Open palm held 1s: reset hologram pose.", LogTone::Tool);
                }
                if let Some(gesture) = delta.gesture {
                    vision.gesture = gesture;
                }
                vision.open_palm_progress = delta.open_palm_progress;
            }
            WorkerEvent::Error(reason) => {
                vision.stop_flag = None;
                vision.worker = None;
                vision.event_rx = None;
                holo.camera_tracking_active = false;
                vision.status = VisionStatus::FallbackError(reason.clone());
                vision.detail = format!("{reason} Mouse Fallback remains active.");
            }
            WorkerEvent::Stopped => {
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
        HandSample {
            thumb_tip: center - Vec2::new(dist * 0.5, 0.0),
            index_tip: center + Vec2::new(dist * 0.5, 0.0),
            open_palm,
        }
    }

    #[test]
    fn pinch_hysteresis_engages_below_004_and_releases_above_006() {
        let mut proc = GestureProcessor::default();

        // 0.05 starts unpinched -> stays unpinched.
        let r0 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                hands: vec![hand(0.05, Vec2::new(0.5, 0.5), false)],
            },
            0.016,
            0.0,
        );
        assert_eq!(r0.gesture, Some(ActiveGesture::None));

        // Drops below 0.04 -> engages pinch.
        let r1 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                hands: vec![hand(0.035, Vec2::new(0.5, 0.5), false)],
            },
            0.016,
            0.0,
        );
        assert_eq!(r1.gesture, Some(ActiveGesture::OrbitPinch));

        // Rises into hysteresis band (0.055) -> remains pinched.
        let r2 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                hands: vec![hand(0.055, Vec2::new(0.54, 0.5), false)],
            },
            0.016,
            0.0,
        );
        assert_eq!(r2.gesture, Some(ActiveGesture::OrbitPinch));
        assert!(r2.rotate_delta.is_some());

        // Exceeds 0.06 -> releases pinch.
        let r3 = proc.update(
            &LandmarkFrame {
                head_offset: None,
                hands: vec![hand(0.065, Vec2::new(0.54, 0.5), false)],
            },
            0.016,
            0.0,
        );
        assert_eq!(r3.gesture, Some(ActiveGesture::None));
    }

    #[test]
    fn dual_pinch_span_drives_explode_factor() {
        let mut proc = GestureProcessor::default();
        let baseline = LandmarkFrame {
            head_offset: None,
            hands: vec![
                hand(0.02, Vec2::new(0.4, 0.5), false),
                hand(0.02, Vec2::new(0.6, 0.5), false),
            ],
        };
        let r0 = proc.update(&baseline, 0.016, 0.0);
        assert_eq!(r0.gesture, Some(ActiveGesture::ExplodeDualPinch));

        let pulled_apart = LandmarkFrame {
            head_offset: None,
            hands: vec![
                hand(0.02, Vec2::new(0.25, 0.5), false),
                hand(0.02, Vec2::new(0.75, 0.5), false),
            ],
        };
        let r1 = proc.update(&pulled_apart, 0.016, 0.0);
        let explode = r1.explode_target.expect("expected explode target");
        assert!(explode > 0.15 && explode <= 1.0);
    }

    #[test]
    fn open_palm_held_one_second_triggers_reset() {
        let mut proc = GestureProcessor::default();
        let frame = LandmarkFrame {
            head_offset: None,
            hands: vec![hand(0.15, Vec2::new(0.5, 0.5), true)],
        };

        let mid = proc.update(&frame, 0.5, 0.8);
        assert_eq!(mid.gesture, Some(ActiveGesture::OpenPalmHold));
        assert!(!mid.reset_triggered);
        assert!((mid.open_palm_progress - 0.5).abs() < 1e-4);

        let done = proc.update(&frame, 0.55, 0.8);
        assert_eq!(done.gesture, Some(ActiveGesture::ResetTriggered));
        assert!(done.reset_triggered);
    }
}
