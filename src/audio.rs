use crate::watson::{LogTone, WatsonAudioMessage, WatsonState, WatsonStatus};
use bevy::prelude::*;
use bevy::window::WindowFocused;
use bevy_egui::EguiContexts;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const ACK_PHRASES: [&str; 4] = [
    "รอสักครู่ครับ",
    "รับทราบครับ",
    "กำลังดูให้ครับ",
    "เช็กให้แป๊บครับ",
];

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
const MIN_RECORDING_SECS: f32 = 0.15;
pub const MAX_RECORDING_SECS: f32 = 30.0;
const MIC_TEST_SECS: f32 = 2.0;

pub const VAD_PRE_ROLL_SECS: f32 = 0.35;
pub const VAD_TRAILING_SILENCE_SECS: f32 = 1.2;
pub const VAD_MIN_SPEECH_SECS: f32 = 0.5;
pub const VAD_MAX_UTTERANCE_SECS: f32 = 30.0;
pub const VAD_DEFAULT_THRESHOLD: f32 = 0.028;
pub const VAD_POST_TTS_COOLDOWN_SECS: f32 = 0.5;
const VAD_TAIL_KEEP_SECS: f32 = 0.25;
const VAD_RESTART_DELAY_SECS: f32 = 0.12;

const NORMALIZE_TARGET_PEAK: f32 = 0.90;
const NORMALIZE_MAX_GAIN: f32 = 12.0;
const NOISE_GATE_RMS_THRESHOLD: f32 = 0.018;
const NOISE_GATE_FLOOR_GAIN: f32 = 0.15;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}_{}_{seq}.{ext}", std::process::id()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputDeviceInfo {
    pub name: String,
    pub display_label: String,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub is_default: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsBackend {
    EdgeTts,
    Piper,
    EspeakNg,
    SpdSay,
    None,
}

pub const EDGE_TTS_RATE: &str = "+15%";

impl TtsBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::EdgeTts => "edge-tts",
            Self::Piper => "piper",
            Self::EspeakNg => "espeak-ng",
            Self::SpdSay => "spd-say",
            Self::None => "unavailable",
        }
    }

    pub fn detail(self) -> &'static str {
        match self {
            Self::EdgeTts => "edge-tts (+15% / cached: th-TH-NiwatNeural, en-GB-RyanNeural)",
            Self::Piper => "piper (local neural TTS)",
            Self::EspeakNg => "espeak-ng (offline fallback)",
            Self::SpdSay => "spd-say (offline fallback)",
            Self::None => {
                "unavailable (install edge-tts + mpv/ffplay, piper, espeak-ng, or spd-say)"
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadPhase {
    Listening = 0,
    SpeechDetected = 1,
    Muted = 2,
}

impl VadPhase {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::SpeechDetected,
            2 => Self::Muted,
            _ => Self::Listening,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListenStatus {
    Standby,
    ListeningVad,
    SpeechDetected,
    MutedTts,
    RecordingPtt,
    TestingMic,
}

impl ListenStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Standby => "STANDBY",
            Self::ListeningVad => "LISTENING (VAD)",
            Self::SpeechDetected => "SPEECH DETECTED...",
            Self::MutedTts => "MUTED (TTS)",
            Self::RecordingPtt => "RECORDING...",
            Self::TestingMic => "MIC TEST...",
        }
    }
}

pub struct VadStateMachine {
    sample_rate: u32,
    pre_roll_cap: usize,
    pre_roll: VecDeque<f32>,
    utterance: Vec<f32>,
    in_speech: bool,
    pre_roll_added: usize,
    trailing_silence_samples: usize,
}

impl VadStateMachine {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(1);
        let pre_roll_cap = (sr as f32 * VAD_PRE_ROLL_SECS).round() as usize;
        Self {
            sample_rate: sr,
            pre_roll_cap: pre_roll_cap.max(1),
            pre_roll: VecDeque::with_capacity(pre_roll_cap + 1024),
            utterance: Vec::with_capacity(sr as usize * 4),
            in_speech: false,
            pre_roll_added: 0,
            trailing_silence_samples: 0,
        }
    }

    pub fn reset(&mut self) {
        self.pre_roll.clear();
        self.utterance.clear();
        self.in_speech = false;
        self.pre_roll_added = 0;
        self.trailing_silence_samples = 0;
    }

    pub fn process_chunk(
        &mut self,
        chunk: &[f32],
        threshold: f32,
        muted: bool,
    ) -> (VadPhase, Option<Vec<f32>>) {
        if muted {
            self.reset();
            return (VadPhase::Muted, None);
        }
        if chunk.is_empty() {
            let phase = if self.in_speech {
                VadPhase::SpeechDetected
            } else {
                VadPhase::Listening
            };
            return (phase, None);
        }

        let rms = compute_rms(chunk);
        let is_voiced = rms >= threshold.max(0.001);

        if !self.in_speech {
            if is_voiced {
                self.in_speech = true;
                self.utterance.clear();
                self.utterance.extend(self.pre_roll.drain(..));
                self.pre_roll_added = self.utterance.len();
                self.utterance.extend_from_slice(chunk);
                self.trailing_silence_samples = 0;
                return (VadPhase::SpeechDetected, None);
            }

            self.pre_roll.extend(chunk.iter().copied());
            if self.pre_roll.len() > self.pre_roll_cap {
                let excess = self.pre_roll.len() - self.pre_roll_cap;
                self.pre_roll.drain(0..excess);
            }
            return (VadPhase::Listening, None);
        }

        self.utterance.extend_from_slice(chunk);
        if is_voiced {
            self.trailing_silence_samples = 0;
        } else {
            self.trailing_silence_samples += chunk.len();
        }

        let sr = self.sample_rate as f32;
        let trailing_secs = self.trailing_silence_samples as f32 / sr;
        let total_secs = self.utterance.len() as f32 / sr;

        if trailing_secs >= VAD_TRAILING_SILENCE_SECS || total_secs >= VAD_MAX_UTTERANCE_SECS {
            let trailing = self.trailing_silence_samples;
            let pre_len = self.pre_roll_added;
            let mut captured = std::mem::take(&mut self.utterance);
            self.reset();

            let active_samples = captured.len().saturating_sub(pre_len + trailing);
            let active_secs = active_samples as f32 / sr;
            if active_secs < VAD_MIN_SPEECH_SECS {
                return (VadPhase::Listening, None);
            }

            let tail_keep = (sr * VAD_TAIL_KEEP_SECS).round() as usize;
            let trim_excess = trailing.saturating_sub(tail_keep);
            if trim_excess > 0 && trim_excess < captured.len() {
                captured.truncate(captured.len() - trim_excess);
            }
            return (VadPhase::Listening, Some(captured));
        }

        (VadPhase::SpeechDetected, None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureMode {
    VoiceCommand,
    MicTest,
    VadHandsFree,
}

enum CaptureEvent {
    Completed {
        session_id: u64,
        mode: CaptureMode,
        wav_bytes: Vec<u8>,
        duration_secs: f32,
        device_name: String,
        sample_rate: u32,
    },
    TooShort {
        session_id: u64,
    },
    Error {
        session_id: u64,
        mode: CaptureMode,
        reason: String,
    },
}

enum TtsJob {
    CachedAck(&'static str),
    Reply(String),
}

#[derive(Resource)]
pub struct AudioState {
    pub is_recording: bool,
    pub is_mic_test: bool,
    pub always_listen_enabled: bool,
    pub vad_threshold: f32,
    pub vad_speech_detected: bool,
    pub listen_status: ListenStatus,
    pub rms_level: f32,
    pub voice_output_enabled: bool,
    pub tts_backend: TtsBackend,
    pub mic_error: Option<String>,
    pub input_devices: Vec<InputDeviceInfo>,
    pub selected_device_name: Option<String>,
    pub active_sample_rate: Option<u32>,
    pub last_recording_wav: Option<Vec<u8>>,
    pub last_recording_secs: Option<f32>,
    key_ptt_held: bool,
    button_ptt_held: bool,
    session_id: u64,
    vad_session_id: u64,
    vad_fallback_used: bool,
    vad_restart_delay: f32,
    tts_cooldown_remaining: f32,
    ack_cursor: AtomicUsize,
    rms_atomic: Arc<AtomicU32>,
    vad_phase_atomic: Arc<AtomicU8>,
    vad_muted_atomic: Arc<AtomicBool>,
    vad_threshold_atomic: Arc<AtomicU32>,
    tts_pending: Arc<AtomicUsize>,
    playing_atomic: Arc<AtomicBool>,
    stop_flag: Option<Arc<AtomicBool>>,
    vad_stop_flag: Option<Arc<AtomicBool>>,
    capture_tx: Sender<CaptureEvent>,
    capture_rx: Mutex<Receiver<CaptureEvent>>,
    tts_tx: Option<Mutex<Sender<TtsJob>>>,
}

impl AudioState {
    pub fn new() -> Self {
        let tts_backend = detect_tts_backend();
        let tts_pending = Arc::new(AtomicUsize::new(0));
        let tts_tx = if tts_backend != TtsBackend::None {
            let (tx, rx) = mpsc::channel::<TtsJob>();
            let pending_clone = Arc::clone(&tts_pending);
            let _ = thread::Builder::new()
                .name("sherlock-watson-tts".to_string())
                .spawn(move || tts_worker_loop(tts_backend, rx, pending_clone));
            Some(Mutex::new(tx))
        } else {
            None
        };
        if tts_backend == TtsBackend::EdgeTts {
            let _ = thread::Builder::new()
                .name("sherlock-tts-prewarm".to_string())
                .spawn(prewarm_ack_cache);
        }
        let (capture_tx, capture_rx) = mpsc::channel::<CaptureEvent>();
        let ack_seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as usize)
            .unwrap_or(0);

        let mut state = Self {
            is_recording: false,
            is_mic_test: false,
            always_listen_enabled: false,
            vad_threshold: VAD_DEFAULT_THRESHOLD,
            vad_speech_detected: false,
            listen_status: ListenStatus::Standby,
            rms_level: 0.0,
            voice_output_enabled: tts_backend != TtsBackend::None,
            tts_backend,
            mic_error: None,
            input_devices: Vec::new(),
            selected_device_name: None,
            active_sample_rate: None,
            last_recording_wav: None,
            last_recording_secs: None,
            key_ptt_held: false,
            button_ptt_held: false,
            session_id: 0,
            vad_session_id: 0,
            vad_fallback_used: false,
            vad_restart_delay: 0.0,
            tts_cooldown_remaining: 0.0,
            ack_cursor: AtomicUsize::new(ack_seed),
            rms_atomic: Arc::new(AtomicU32::new(0)),
            vad_phase_atomic: Arc::new(AtomicU8::new(VadPhase::Listening as u8)),
            vad_muted_atomic: Arc::new(AtomicBool::new(false)),
            vad_threshold_atomic: Arc::new(AtomicU32::new(VAD_DEFAULT_THRESHOLD.to_bits())),
            tts_pending,
            playing_atomic: Arc::new(AtomicBool::new(false)),
            stop_flag: None,
            vad_stop_flag: None,
            capture_tx,
            capture_rx: Mutex::new(capture_rx),
            tts_tx,
        };
        state.refresh_input_devices();
        state
    }

    pub fn refresh_input_devices(&mut self) {
        self.vad_fallback_used = false;
        self.input_devices = scan_input_devices();
        let preserved = self
            .selected_device_name
            .as_ref()
            .and_then(|sel| self.input_devices.iter().find(|d| &d.name == sel));

        if let Some(dev) = preserved {
            self.active_sample_rate = dev.sample_rate;
            return;
        }

        // First entry is already ranked pipewire -> pulse -> default -> hardware.
        if let Some(best_dev) = self.input_devices.first() {
            self.selected_device_name = Some(best_dev.name.clone());
            self.active_sample_rate = best_dev.sample_rate;
        } else {
            self.selected_device_name = None;
            self.active_sample_rate = None;
        }
    }

    pub fn select_input_device(&mut self, name: String) {
        self.mic_error = None;
        self.vad_fallback_used = false;
        if let Some(dev) = self.input_devices.iter().find(|d| d.name == name) {
            self.active_sample_rate = dev.sample_rate;
        }
        self.selected_device_name = Some(name);
        if self.always_listen_enabled {
            self.stop_vad_stream();
            self.vad_restart_delay = VAD_RESTART_DELAY_SECS;
        }
    }

    pub fn selected_device_label(&self) -> String {
        if let Some(sel) = &self.selected_device_name {
            if let Some(dev) = self.input_devices.iter().find(|d| &d.name == sel) {
                return dev.display_label.clone();
            }
            return compact_device_name(sel);
        }
        "No microphone detected".to_string()
    }

    pub fn active_device_summary(&self) -> String {
        let name = self
            .selected_device_name
            .as_deref()
            .map(compact_device_name)
            .unwrap_or_else(|| "None".to_string());
        match self.active_sample_rate {
            Some(sr) => format!("{name} | {sr} Hz"),
            None => name,
        }
    }

    pub fn is_playing_back(&self) -> bool {
        self.playing_atomic.load(Ordering::Relaxed)
    }

    pub fn set_always_listen(&mut self, enabled: bool) {
        if self.always_listen_enabled == enabled {
            return;
        }
        self.mic_error = None;
        self.vad_fallback_used = false;
        self.always_listen_enabled = enabled;
        if enabled {
            if !self.is_recording {
                self.start_vad_stream();
            }
        } else {
            self.stop_vad_stream();
            self.vad_restart_delay = 0.0;
        }
    }

    pub fn set_button_ptt(&mut self, held: bool) {
        if self.button_ptt_held == held {
            return;
        }
        self.button_ptt_held = held;
        self.sync_recording_state();
    }

    pub fn set_key_ptt(&mut self, held: bool) {
        if self.key_ptt_held == held {
            return;
        }
        self.key_ptt_held = held;
        self.sync_recording_state();
    }

    pub fn release_all_ptt(&mut self) {
        if self.key_ptt_held || self.button_ptt_held {
            self.key_ptt_held = false;
            self.button_ptt_held = false;
            self.sync_recording_state();
        }
    }

    pub fn start_mic_test(&mut self) {
        if self.is_recording {
            return;
        }
        self.start_capture(CaptureMode::MicTest, Some(MIC_TEST_SECS));
    }

    pub fn play_last_recording(&mut self) {
        let Some(wav_bytes) = self.last_recording_wav.clone() else {
            return;
        };
        if self.playing_atomic.swap(true, Ordering::SeqCst) {
            return;
        }
        self.vad_muted_atomic.store(true, Ordering::SeqCst);
        let flag = Arc::clone(&self.playing_atomic);
        let spawned = thread::Builder::new()
            .name("sherlock-mic-playback".to_string())
            .spawn(move || {
                play_wav_bytes(&wav_bytes);
                flag.store(false, Ordering::SeqCst);
            });
        if spawned.is_err() {
            self.playing_atomic.store(false, Ordering::SeqCst);
            self.mic_error = Some("Failed to spawn playback thread.".to_string());
        }
    }

    fn sync_recording_state(&mut self) {
        if self.is_mic_test {
            return;
        }
        let should_record = self.key_ptt_held || self.button_ptt_held;
        if should_record && !self.is_recording {
            self.start_capture(CaptureMode::VoiceCommand, Some(MAX_RECORDING_SECS));
        } else if !should_record && self.is_recording {
            self.stop_recording();
        }
    }

    fn start_capture(&mut self, mode: CaptureMode, auto_stop_secs: Option<f32>) {
        // Release VAD capture stream first so ALSA never opens two streams on one device.
        if self.vad_stop_flag.is_some() {
            self.stop_vad_stream();
        }
        self.mic_error = None;
        self.session_id = self.session_id.wrapping_add(1);
        let session_id = self.session_id;
        self.rms_atomic.store(0, Ordering::Relaxed);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let rms_clone = Arc::clone(&self.rms_atomic);
        let tx = self.capture_tx.clone();
        let target_device = self.selected_device_name.clone();

        let spawned = thread::Builder::new()
            .name("sherlock-ptt-mic".to_string())
            .spawn(move || {
                mic_capture_worker(
                    session_id,
                    mode,
                    target_device,
                    auto_stop_secs,
                    stop_clone,
                    rms_clone,
                    tx,
                )
            });

        if spawned.is_ok() {
            self.is_recording = true;
            self.is_mic_test = mode == CaptureMode::MicTest;
            self.stop_flag = Some(stop_flag);
        } else {
            self.mic_error = Some("Failed to spawn microphone capture thread.".to_string());
        }
    }

    fn stop_recording(&mut self) {
        self.is_recording = false;
        self.is_mic_test = false;
        self.rms_atomic.store(0, Ordering::Relaxed);
        if let Some(flag) = self.stop_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
        if self.always_listen_enabled {
            self.vad_restart_delay = VAD_RESTART_DELAY_SECS;
        }
    }

    fn start_vad_stream(&mut self) {
        if self.vad_stop_flag.is_some() || self.is_recording {
            return;
        }
        self.vad_session_id = self.vad_session_id.wrapping_add(1);
        let session_id = self.vad_session_id;
        self.rms_atomic.store(0, Ordering::Relaxed);
        self.vad_phase_atomic
            .store(VadPhase::Listening as u8, Ordering::Relaxed);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let rms_clone = Arc::clone(&self.rms_atomic);
        let phase_clone = Arc::clone(&self.vad_phase_atomic);
        let muted_clone = Arc::clone(&self.vad_muted_atomic);
        let thresh_clone = Arc::clone(&self.vad_threshold_atomic);
        let tx = self.capture_tx.clone();
        let target_device = self.selected_device_name.clone();

        let spawned = thread::Builder::new()
            .name("sherlock-vad-mic".to_string())
            .spawn(move || {
                vad_capture_worker(
                    session_id,
                    target_device,
                    stop_clone,
                    rms_clone,
                    phase_clone,
                    muted_clone,
                    thresh_clone,
                    tx,
                )
            });

        if spawned.is_ok() {
            self.vad_stop_flag = Some(stop_flag);
        } else {
            self.always_listen_enabled = false;
            self.mic_error = Some("Failed to spawn Always Listen VAD thread.".to_string());
        }
    }

    fn stop_vad_stream(&mut self) {
        if let Some(flag) = self.vad_stop_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
        self.vad_speech_detected = false;
        self.vad_phase_atomic
            .store(VadPhase::Listening as u8, Ordering::Relaxed);
        if !self.is_recording {
            self.rms_atomic.store(0, Ordering::Relaxed);
        }
    }

    pub fn play_instant_ack(&self) {
        if !self.voice_output_enabled || self.tts_backend != TtsBackend::EdgeTts {
            return;
        }
        let start = self.ack_cursor.fetch_add(1, Ordering::Relaxed);
        let chosen = (0..ACK_PHRASES.len())
            .map(|offset| ACK_PHRASES[(start + offset) % ACK_PHRASES.len()])
            .find(|&phrase| is_edge_tts_cached(phrase));
        let Some(phrase) = chosen else {
            return;
        };
        if let Some(tx_lock) = &self.tts_tx {
            if let Ok(tx) = tx_lock.lock() {
                self.tts_pending.fetch_add(1, Ordering::SeqCst);
                self.vad_muted_atomic.store(true, Ordering::SeqCst);
                if tx.send(TtsJob::CachedAck(phrase)).is_err() {
                    self.tts_pending.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
    }

    pub fn speak(&self, text: &str) {
        if !self.voice_output_enabled || self.tts_backend == TtsBackend::None {
            return;
        }
        let cleaned = sanitize_tts_text(text);
        if cleaned.is_empty() {
            return;
        }
        if let Some(tx_lock) = &self.tts_tx {
            if let Ok(tx) = tx_lock.lock() {
                self.tts_pending.fetch_add(1, Ordering::SeqCst);
                self.vad_muted_atomic.store(true, Ordering::SeqCst);
                if tx.send(TtsJob::Reply(cleaned)).is_err() {
                    self.tts_pending.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
    }
}

impl Drop for AudioState {
    fn drop(&mut self) {
        if let Some(flag) = self.stop_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
        if let Some(flag) = self.vad_stop_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
    }
}

fn compact_device_name(raw_name: &str) -> String {
    let first_line = raw_name.lines().next().unwrap_or(raw_name).trim();
    if first_line.chars().count() > 36 {
        let clipped: String = first_line.chars().take(33).collect();
        format!("{clipped}...")
    } else {
        first_line.to_string()
    }
}

fn format_device_label(raw_name: &str, sample_rate: Option<u32>, is_default: bool) -> String {
    let short = compact_device_name(raw_name);
    match (sample_rate, is_default) {
        (Some(sr), true) => format!("{short} ({sr} Hz, Default)"),
        (Some(sr), false) => format!("{short} ({sr} Hz)"),
        (None, true) => format!("{short} (Default)"),
        (None, false) => short,
    }
}

pub fn device_priority_rank(raw_name: &str) -> u8 {
    let first = raw_name
        .lines()
        .next()
        .unwrap_or(raw_name)
        .trim()
        .to_ascii_lowercase();
    if first == "pipewire" || first.starts_with("pipewire:") {
        0
    } else if first == "pulse" || first.starts_with("pulse:") {
        1
    } else if first == "default" || first.starts_with("default:") {
        2
    } else if first == "sysdefault" || first.starts_with("sysdefault:") {
        3
    } else {
        4
    }
}

pub fn pick_fallback_device_name(
    devices: &[InputDeviceInfo],
    failed_device: Option<&str>,
) -> Option<String> {
    devices
        .iter()
        .filter(|d| device_priority_rank(&d.name) <= 2)
        .filter(|d| failed_device.map(|f| f != d.name.as_str()).unwrap_or(true))
        .min_by_key(|d| device_priority_rank(&d.name))
        .map(|d| d.name.clone())
}

pub fn scan_input_devices() -> Vec<InputDeviceInfo> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.description().ok())
        .map(|d| d.name().to_string());

    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };

    let mut seen = HashSet::new();
    let mut usable = Vec::new();
    let mut fallback = Vec::new();

    for dev in devices {
        let Ok(desc) = dev.description() else {
            continue;
        };
        let name = desc.name().to_string();
        if name.trim().is_empty() || !seen.insert(name.clone()) {
            continue;
        }
        let is_default = default_name.as_deref() == Some(name.as_str());
        if let Ok(cfg) = dev.default_input_config() {
            let sr = Some(cfg.sample_rate());
            let ch = Some(cfg.channels());
            usable.push(InputDeviceInfo {
                display_label: format_device_label(&name, sr, is_default),
                name,
                sample_rate: sr,
                channels: ch,
                is_default,
            });
        } else {
            fallback.push(InputDeviceInfo {
                display_label: format_device_label(&name, None, is_default),
                name,
                sample_rate: None,
                channels: None,
                is_default,
            });
        }
    }

    let mut out = if usable.is_empty() { fallback } else { usable };
    out.sort_by(|a, b| {
        device_priority_rank(&a.name)
            .cmp(&device_priority_rank(&b.name))
            .then_with(|| b.is_default.cmp(&a.is_default))
            .then_with(|| a.display_label.cmp(&b.display_label))
    });
    out
}

fn is_executable_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

fn find_executable(bin: &str) -> Option<PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(bin);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    // Check user-local and standard system bin paths for desktop-launcher environments.
    if let Ok(home) = std::env::var("HOME") {
        let local_bin = PathBuf::from(home).join(".local/bin").join(bin);
        if is_executable_file(&local_bin) {
            return Some(local_bin);
        }
    }
    for dir in ["/usr/local/bin", "/usr/bin", "/bin"] {
        let candidate = Path::new(dir).join(bin);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn piper_model_path() -> Option<String> {
    std::env::var("SHERLOCK_PIPER_MODEL")
        .ok()
        .filter(|p| Path::new(p).is_file())
}

fn find_mp3_player() -> Option<(&'static str, PathBuf)> {
    if let Some(mpv) = find_executable("mpv") {
        return Some(("mpv", mpv));
    }
    if let Some(ffplay) = find_executable("ffplay") {
        return Some(("ffplay", ffplay));
    }
    None
}

fn detect_offline_tts_backend() -> TtsBackend {
    if find_executable("piper").is_some()
        && piper_model_path().is_some()
        && (find_executable("aplay").is_some() || find_executable("paplay").is_some())
    {
        return TtsBackend::Piper;
    }
    if find_executable("espeak-ng").is_some() {
        return TtsBackend::EspeakNg;
    }
    if find_executable("spd-say").is_some() {
        return TtsBackend::SpdSay;
    }
    TtsBackend::None
}

pub fn detect_tts_backend() -> TtsBackend {
    if find_executable("edge-tts").is_some() && find_mp3_player().is_some() {
        return TtsBackend::EdgeTts;
    }
    detect_offline_tts_backend()
}

pub fn contains_thai(text: &str) -> bool {
    text.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
}

pub fn select_edge_tts_voice(text: &str) -> &'static str {
    if contains_thai(text) {
        "th-TH-NiwatNeural"
    } else {
        "en-GB-RyanNeural"
    }
}

fn sanitize_tts_text(text: &str) -> String {
    let mut cleaned_lines = Vec::new();
    for line in text.lines() {
        let stripped = line
            .trim()
            .trim_start_matches(['-', '*', '•'])
            .trim()
            .replace(['*', '`', '#', '_'], " ");
        let collapsed: String = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
        if !collapsed.is_empty() {
            cleaned_lines.push(collapsed);
        }
    }
    cleaned_lines.join(" ")
}

fn tts_worker_loop(backend: TtsBackend, rx: Receiver<TtsJob>, pending: Arc<AtomicUsize>) {
    while let Ok(mut latest) = rx.recv() {
        let mut drained = 1usize;
        // Skip older queued acks or replies if a newer reply arrived back-to-back.
        while let Ok(newer) = rx.try_recv() {
            latest = newer;
            drained += 1;
        }
        match latest {
            TtsJob::CachedAck(phrase) => {
                try_edge_tts_cached_only(phrase);
            }
            TtsJob::Reply(text) => {
                run_tts_utterance(backend, &text);
            }
        }
        pending.fetch_sub(drained, Ordering::SeqCst);
    }
}

fn fnv1a_64_salted(salt: u64, parts: &[&str]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64 ^ salt;
    for part in parts {
        for &b in part.as_bytes() {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash ^= 0x1fu64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub fn tts_cache_key(voice: &str, rate: &str, text: &str) -> String {
    let h1 = fnv1a_64_salted(0, &[voice, rate, text]);
    let h2 = fnv1a_64_salted(0x9e3779b97f4a7c15, &[text, rate, voice]);
    format!("{h1:016x}{h2:016x}")
}

pub fn tts_cache_dir() -> PathBuf {
    let base = std::env::var("XDG_CACHE_HOME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".cache"))
        })
        .unwrap_or_else(std::env::temp_dir);
    base.join("sherlock").join("tts")
}

fn edge_tts_cache_path(text: &str) -> PathBuf {
    let voice = select_edge_tts_voice(text);
    let key = tts_cache_key(voice, EDGE_TTS_RATE, text);
    tts_cache_dir().join(format!("{key}.mp3"))
}

fn is_edge_tts_cached(text: &str) -> bool {
    let path = edge_tts_cache_path(text);
    fs::metadata(&path).map(|m| m.len() > 128).unwrap_or(false)
}

fn play_mp3_file(player_kind: &str, player_bin: &Path, path: &Path) -> bool {
    let Some(path_str) = path.to_str() else {
        return false;
    };
    match player_kind {
        "mpv" => Command::new(player_bin)
            .args(["--no-video", "--really-quiet", path_str])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false),
        _ => Command::new(player_bin)
            .args(["-nodisp", "-autoexit", "-loglevel", "quiet", path_str])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false),
    }
}

fn synthesize_edge_tts_to_cache(text: &str) -> Option<(PathBuf, Option<TempFileGuard>)> {
    let edge_bin = find_executable("edge-tts")?;
    let voice = select_edge_tts_voice(text);
    let key = tts_cache_key(voice, EDGE_TTS_RATE, text);
    let cache_dir = tts_cache_dir();
    let cache_path = cache_dir.join(format!("{key}.mp3"));

    if fs::metadata(&cache_path)
        .map(|m| m.len() > 128)
        .unwrap_or(false)
    {
        return Some((cache_path, None));
    }

    let cache_ready = fs::create_dir_all(&cache_dir).is_ok();
    let tmp_path = if cache_ready {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        cache_dir.join(format!("{key}.{}_{seq}.tmp.mp3", std::process::id()))
    } else {
        unique_temp_path("sherlock_tts", "mp3")
    };
    let tmp_guard = TempFileGuard(tmp_path);
    let tmp_str = tmp_guard.0.to_str()?;

    let synth_ok = Command::new(&edge_bin)
        .args([
            "--voice",
            voice,
            &format!("--rate={EDGE_TTS_RATE}"),
            "--write-media",
            tmp_str,
            &format!("--text={text}"),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !synth_ok {
        return None;
    }

    let file_ok = fs::metadata(&tmp_guard.0)
        .map(|m| m.len() > 128)
        .unwrap_or(false);
    if !file_ok {
        return None;
    }

    if cache_ready && fs::rename(&tmp_guard.0, &cache_path).is_ok() {
        return Some((cache_path, None));
    }

    let fallback_path = tmp_guard.0.clone();
    Some((fallback_path, Some(tmp_guard)))
}

fn prewarm_ack_cache() {
    for phrase in ACK_PHRASES {
        if !is_edge_tts_cached(phrase) {
            let _ = synthesize_edge_tts_to_cache(phrase);
        }
    }
}

fn try_edge_tts_cached_only(text: &str) -> bool {
    let Some((player_kind, player_bin)) = find_mp3_player() else {
        return false;
    };
    let cache_path = edge_tts_cache_path(text);
    if fs::metadata(&cache_path)
        .map(|m| m.len() > 128)
        .unwrap_or(false)
    {
        return play_mp3_file(player_kind, &player_bin, &cache_path);
    }
    false
}

fn try_edge_tts(text: &str) -> bool {
    let Some((player_kind, player_bin)) = find_mp3_player() else {
        return false;
    };

    let cache_path = edge_tts_cache_path(text);
    // Serve cached TTS utterances immediately without network round-trips.
    if fs::metadata(&cache_path)
        .map(|m| m.len() > 128)
        .unwrap_or(false)
    {
        return play_mp3_file(player_kind, &player_bin, &cache_path);
    }

    let Some((ready_path, _tmp_guard)) = synthesize_edge_tts_to_cache(text) else {
        return false;
    };
    play_mp3_file(player_kind, &player_bin, &ready_path)
}

fn run_offline_tts(backend: TtsBackend, text: &str) {
    let is_thai = contains_thai(text);
    match backend {
        TtsBackend::Piper => {
            let Some(piper_bin) = find_executable("piper") else {
                return;
            };
            let Some(model) = piper_model_path() else {
                return;
            };
            let Ok(mut piper) = Command::new(&piper_bin)
                .args(["--model", &model, "--output-raw"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
            else {
                return;
            };
            if let Some(mut stdin) = piper.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
                let _ = stdin.write_all(b"\n");
            }
            if let Some(stdout) = piper.stdout.take() {
                if let Some(aplay) = find_executable("aplay") {
                    let _ = Command::new(aplay)
                        .args(["-r", "22050", "-f", "S16_LE", "-t", "raw", "-q"])
                        .stdin(stdout)
                        .stderr(Stdio::null())
                        .status();
                } else if let Some(paplay) = find_executable("paplay") {
                    let _ = Command::new(paplay)
                        .args(["--raw", "--rate=22050", "--format=s16le", "--channels=1"])
                        .stdin(stdout)
                        .stderr(Stdio::null())
                        .status();
                }
            }
            let _ = piper.wait();
        }
        TtsBackend::EspeakNg => {
            let Some(espeak) = find_executable("espeak-ng") else {
                return;
            };
            let voice = if is_thai { "th" } else { "en" };
            let _ = Command::new(espeak)
                .args(["-v", voice, "--", text])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        TtsBackend::SpdSay => {
            let Some(spd) = find_executable("spd-say") else {
                return;
            };
            let lang = if is_thai { "th" } else { "en" };
            let _ = Command::new(spd)
                .args(["-w", "-l", lang, "--", text])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        TtsBackend::EdgeTts | TtsBackend::None => {}
    }
}

fn run_tts_utterance(backend: TtsBackend, text: &str) {
    if backend == TtsBackend::EdgeTts {
        if try_edge_tts(text) {
            return;
        }
        // Offline or network failure falls back cleanly to local Linux TTS.
        let fallback = detect_offline_tts_backend();
        run_offline_tts(fallback, text);
        return;
    }
    run_offline_tts(backend, text);
}

fn play_wav_bytes(wav_bytes: &[u8]) {
    let tmp_guard = TempFileGuard(unique_temp_path("sherlock_mic_check", "wav"));
    if fs::write(&tmp_guard.0, wav_bytes).is_err() {
        return;
    }
    let Some(tmp_str) = tmp_guard.0.to_str() else {
        return;
    };

    if let Some(aplay) = find_executable("aplay") {
        let _ = Command::new(aplay)
            .args(["-q", tmp_str])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    } else if let Some(paplay) = find_executable("paplay") {
        let _ = Command::new(paplay)
            .arg(tmp_str)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    } else if let Some(ffplay) = find_executable("ffplay") {
        let _ = Command::new(ffplay)
            .args(["-nodisp", "-autoexit", "-loglevel", "quiet", tmp_str])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    } else if let Some(mpv) = find_executable("mpv") {
        let _ = Command::new(mpv)
            .args(["--no-video", "--really-quiet", tmp_str])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt().clamp(0.0, 1.0)
}

pub fn normalize_and_gate_audio(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }

    let mean = samples.iter().copied().sum::<f32>() / samples.len() as f32;
    let mut centered: Vec<f32> = samples.iter().map(|&s| s - mean).collect();

    let peak = centered.iter().fold(0.0f32, |acc, &s| acc.max(s.abs()));
    if peak < 1e-4 {
        return vec![0.0; samples.len()];
    }

    let gain = (NORMALIZE_TARGET_PEAK / peak).min(NORMALIZE_MAX_GAIN);
    for s in &mut centered {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }

    // Soft windowed noise gate preserves speech onset while attenuating steady background hum.
    let frame_len = (sample_rate / 100).max(1) as usize;
    let mut env_gain = 1.0f32;
    for chunk in centered.chunks_mut(frame_len) {
        let frame_rms = compute_rms(chunk);
        let target_gain = if frame_rms < NOISE_GATE_RMS_THRESHOLD {
            NOISE_GATE_FLOOR_GAIN
        } else {
            1.0
        };
        let alpha = if target_gain > env_gain { 0.65 } else { 0.25 };
        env_gain += (target_gain - env_gain) * alpha;
        for s in chunk.iter_mut() {
            *s *= env_gain;
        }
    }

    centered
}

pub fn resample_mono_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }
    let out_len = ((input.len() as u64 * dst_rate as u64) / src_rate as u64).max(1) as usize;
    let ratio = src_rate as f64 / dst_rate as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(input.len() - 1);
        let next = (idx + 1).min(input.len() - 1);
        let frac = (pos - idx as f64) as f32;
        out.push(input[idx] * (1.0 - frac) + input[next] * frac);
    }
    out
}

pub fn encode_pcm16_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);

    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");

    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // Mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // Block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample

    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let pcm = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    wav
}

fn push_interleaved_mono(
    mono_chunk: &[f32],
    samples_buf: &Arc<Mutex<Vec<f32>>>,
    max_samples: usize,
    rms_atomic: &Arc<AtomicU32>,
) {
    let rms = compute_rms(mono_chunk);
    // Boost typical speech RMS (~0.05..0.25) onto a clear 0..1 visual meter range.
    let display_rms = (rms * 4.0).clamp(0.0, 1.0);
    rms_atomic.store(display_rms.to_bits(), Ordering::Relaxed);

    if let Ok(mut guard) = samples_buf.lock() {
        let remaining = max_samples.saturating_sub(guard.len());
        if remaining > 0 {
            let take = remaining.min(mono_chunk.len());
            guard.extend_from_slice(&mono_chunk[..take]);
        }
    }
}

fn build_mono_input_stream<F, E>(
    device: &cpal::Device,
    config: &cpal::SupportedStreamConfig,
    channels: usize,
    mut on_mono: F,
    err_fn: E,
) -> Result<cpal::Stream, String>
where
    F: FnMut(&[f32]) + Send + 'static,
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    let stream_cfg: cpal::StreamConfig = config.clone().into();
    let res = match config.sample_format() {
        SampleFormat::F32 => device.build_input_stream(
            &stream_cfg,
            move |data: &[f32], _| {
                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|ch| ch.iter().copied().sum::<f32>() / ch.len() as f32)
                    .collect();
                on_mono(&mono);
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_input_stream(
            &stream_cfg,
            move |data: &[i16], _| {
                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|ch| {
                        ch.iter()
                            .map(|&s| s as f32 / i16::MAX as f32)
                            .sum::<f32>()
                            / ch.len() as f32
                    })
                    .collect();
                on_mono(&mono);
            },
            err_fn,
            None,
        ),
        SampleFormat::I32 => device.build_input_stream(
            &stream_cfg,
            move |data: &[i32], _| {
                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|ch| {
                        ch.iter()
                            .map(|&s| s as f32 / i32::MAX as f32)
                            .sum::<f32>()
                            / ch.len() as f32
                    })
                    .collect();
                on_mono(&mono);
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_input_stream(
            &stream_cfg,
            move |data: &[u16], _| {
                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|ch| {
                        ch.iter()
                            .map(|&s| (s as f32 - 32768.0) / 32768.0)
                            .sum::<f32>()
                            / ch.len() as f32
                    })
                    .collect();
                on_mono(&mono);
            },
            err_fn,
            None,
        ),
        other => {
            return Err(format!("Unsupported microphone sample format: {other:?}"));
        }
    };
    res.map_err(|err| format!("Failed to open microphone stream: {err}"))
}

fn resolve_input_device(
    host: &cpal::Host,
    target_name: Option<&str>,
) -> Option<(cpal::Device, String)> {
    if let Some(target) = target_name {
        if let Ok(devices) = host.input_devices() {
            for dev in devices {
                if let Ok(desc) = dev.description() {
                    if desc.name() == target {
                        return Some((dev, desc.name().to_string()));
                    }
                }
            }
        }
    }
    let dev = host.default_input_device()?;
    let name = dev
        .description()
        .ok()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|| "default".to_string());
    Some((dev, name))
}

fn mic_capture_worker(
    session_id: u64,
    mode: CaptureMode,
    target_device: Option<String>,
    auto_stop_secs: Option<f32>,
    stop_flag: Arc<AtomicBool>,
    rms_atomic: Arc<AtomicU32>,
    tx: Sender<CaptureEvent>,
) {
    let host = cpal::default_host();
    let Some((device, device_name)) = resolve_input_device(&host, target_device.as_deref()) else {
        let _ = tx.send(CaptureEvent::Error {
            session_id,
            mode,
            reason: "No microphone input device found on Linux audio host.".to_string(),
        });
        return;
    };

    let config = match device.default_input_config() {
        Ok(c) => c,
        Err(err) => {
            let _ = tx.send(CaptureEvent::Error {
                session_id,
                mode,
                reason: format!(
                    "Unable to query microphone '{}' config: {err}",
                    compact_device_name(&device_name)
                ),
            });
            return;
        }
    };

    let sample_rate = config.sample_rate();
    let channels = (config.channels() as usize).max(1);
    let max_secs = auto_stop_secs.unwrap_or(MAX_RECORDING_SECS);
    let max_samples = (sample_rate as f32 * max_secs) as usize;
    let recorded = Arc::new(Mutex::new(Vec::<f32>::with_capacity(
        (sample_rate as usize) * 4,
    )));

    // One-shot guard stops the stream on the first ALSA POLLERR without flooding HUD logs.
    let err_emitted = Arc::new(AtomicBool::new(false));
    let err_emitted_cb = Arc::clone(&err_emitted);
    let err_stop = Arc::clone(&stop_flag);
    let err_tx = tx.clone();
    let err_dev = compact_device_name(&device_name);
    let err_fn = move |err| {
        if !err_emitted_cb.swap(true, Ordering::SeqCst) {
            err_stop.store(true, Ordering::SeqCst);
            let _ = err_tx.send(CaptureEvent::Error {
                session_id,
                mode,
                reason: format!(
                    "Microphone stream error ({err_dev}): {err}. Try pipewire or default."
                ),
            });
        }
    };

    let buf_clone = Arc::clone(&recorded);
    let rms_clone = Arc::clone(&rms_atomic);
    let stream = match build_mono_input_stream(
        &device,
        &config,
        channels,
        move |mono| push_interleaved_mono(mono, &buf_clone, max_samples, &rms_clone),
        err_fn,
    ) {
        Ok(s) => s,
        Err(reason) => {
            let _ = tx.send(CaptureEvent::Error {
                session_id,
                mode,
                reason,
            });
            return;
        }
    };

    if let Err(err) = stream.play() {
        let _ = tx.send(CaptureEvent::Error {
            session_id,
            mode,
            reason: format!("Failed to start microphone capture: {err}"),
        });
        return;
    }

    let started = Instant::now();
    while !stop_flag.load(Ordering::Relaxed) {
        if let Some(limit) = auto_stop_secs {
            if started.elapsed().as_secs_f32() >= limit {
                break;
            }
        }
        thread::sleep(Duration::from_millis(6));
    }
    drop(stream);
    rms_atomic.store(0, Ordering::Relaxed);

    if err_emitted.load(Ordering::Acquire) {
        return;
    }

    let raw_samples = recorded.lock().map(|g| g.clone()).unwrap_or_default();
    let duration_secs = raw_samples.len() as f32 / sample_rate.max(1) as f32;

    if duration_secs < MIN_RECORDING_SECS {
        let _ = tx.send(CaptureEvent::TooShort { session_id });
        return;
    }

    let mono_16k = resample_mono_linear(&raw_samples, sample_rate, TARGET_SAMPLE_RATE);
    let cleaned = normalize_and_gate_audio(&mono_16k, TARGET_SAMPLE_RATE);
    let wav_bytes = encode_pcm16_wav(&cleaned, TARGET_SAMPLE_RATE);
    let _ = tx.send(CaptureEvent::Completed {
        session_id,
        mode,
        wav_bytes,
        duration_secs,
        device_name,
        sample_rate,
    });
}

#[allow(clippy::too_many_arguments)]
fn vad_capture_worker(
    session_id: u64,
    target_device: Option<String>,
    stop_flag: Arc<AtomicBool>,
    rms_atomic: Arc<AtomicU32>,
    phase_atomic: Arc<AtomicU8>,
    muted_atomic: Arc<AtomicBool>,
    threshold_atomic: Arc<AtomicU32>,
    tx: Sender<CaptureEvent>,
) {
    let host = cpal::default_host();
    let Some((device, device_name)) = resolve_input_device(&host, target_device.as_deref()) else {
        let _ = tx.send(CaptureEvent::Error {
            session_id,
            mode: CaptureMode::VadHandsFree,
            reason: "No microphone input device found for Always Listen.".to_string(),
        });
        return;
    };

    let config = match device.default_input_config() {
        Ok(c) => c,
        Err(err) => {
            let _ = tx.send(CaptureEvent::Error {
                session_id,
                mode: CaptureMode::VadHandsFree,
                reason: format!(
                    "Unable to query microphone '{}' config: {err}",
                    compact_device_name(&device_name)
                ),
            });
            return;
        }
    };

    let sample_rate = config.sample_rate();
    let channels = (config.channels() as usize).max(1);
    let (utt_tx, utt_rx) = mpsc::channel::<Vec<f32>>();
    let vad = Arc::new(Mutex::new(VadStateMachine::new(sample_rate)));

    let err_emitted = Arc::new(AtomicBool::new(false));
    let err_emitted_cb = Arc::clone(&err_emitted);
    let err_stop = Arc::clone(&stop_flag);
    let err_tx = tx.clone();
    let err_dev = compact_device_name(&device_name);
    let err_fn = move |err| {
        if !err_emitted_cb.swap(true, Ordering::SeqCst) {
            err_stop.store(true, Ordering::SeqCst);
            let _ = err_tx.send(CaptureEvent::Error {
                session_id,
                mode: CaptureMode::VadHandsFree,
                reason: format!(
                    "Always Listen stream error ({err_dev}): {err}. Try pipewire or default."
                ),
            });
        }
    };

    let vad_cb = Arc::clone(&vad);
    let rms_cb = Arc::clone(&rms_atomic);
    let phase_cb = Arc::clone(&phase_atomic);
    let muted_cb = Arc::clone(&muted_atomic);
    let thresh_cb = Arc::clone(&threshold_atomic);

    let stream = match build_mono_input_stream(
        &device,
        &config,
        channels,
        move |mono| {
            let muted = muted_cb.load(Ordering::Acquire);
            if muted {
                rms_cb.store(0, Ordering::Relaxed);
            } else {
                let display_rms = (compute_rms(mono) * 4.0).clamp(0.0, 1.0);
                rms_cb.store(display_rms.to_bits(), Ordering::Relaxed);
            }
            let threshold = f32::from_bits(thresh_cb.load(Ordering::Relaxed));
            if let Ok(mut guard) = vad_cb.lock() {
                let (phase, completed) = guard.process_chunk(mono, threshold, muted);
                phase_cb.store(phase as u8, Ordering::Relaxed);
                if let Some(samples) = completed {
                    let _ = utt_tx.send(samples);
                }
            }
        },
        err_fn,
    ) {
        Ok(s) => s,
        Err(reason) => {
            let _ = tx.send(CaptureEvent::Error {
                session_id,
                mode: CaptureMode::VadHandsFree,
                reason,
            });
            return;
        }
    };

    if let Err(err) = stream.play() {
        let _ = tx.send(CaptureEvent::Error {
            session_id,
            mode: CaptureMode::VadHandsFree,
            reason: format!("Failed to start Always Listen stream: {err}"),
        });
        return;
    }

    // Resample and encode completed VAD utterances off the real-time ALSA callback thread.
    while !stop_flag.load(Ordering::Relaxed) {
        match utt_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(raw_samples) => {
                if muted_atomic.load(Ordering::Acquire) || stop_flag.load(Ordering::Relaxed) {
                    continue;
                }
                let duration_secs = raw_samples.len() as f32 / sample_rate.max(1) as f32;
                let mono_16k = resample_mono_linear(&raw_samples, sample_rate, TARGET_SAMPLE_RATE);
                let cleaned = normalize_and_gate_audio(&mono_16k, TARGET_SAMPLE_RATE);
                let wav_bytes = encode_pcm16_wav(&cleaned, TARGET_SAMPLE_RATE);
                if tx
                    .send(CaptureEvent::Completed {
                        session_id,
                        mode: CaptureMode::VadHandsFree,
                        wav_bytes,
                        duration_secs,
                        device_name: device_name.clone(),
                        sample_rate,
                    })
                    .is_err()
                {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    drop(stream);
    rms_atomic.store(0, Ordering::Relaxed);
    phase_atomic.store(VadPhase::Listening as u8, Ordering::Relaxed);
}

pub struct AudioPlugin;

impl Plugin for AudioPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(AudioState::new())
            .add_systems(Update, (handle_ptt_hotkey, poll_audio_capture).chain());
    }
}

fn handle_ptt_hotkey(
    keys: Res<ButtonInput<KeyCode>>,
    mut focus_events: MessageReader<WindowFocused>,
    mut audio: ResMut<AudioState>,
    mut contexts: EguiContexts,
) {
    for ev in focus_events.read() {
        if !ev.focused {
            audio.release_all_ptt();
        }
    }

    let wants_keyboard = contexts
        .ctx_mut()
        .map(|ctx| ctx.egui_wants_keyboard_input())
        .unwrap_or(false);

    if wants_keyboard {
        if audio.key_ptt_held {
            audio.set_key_ptt(false);
        }
        return;
    }

    let held = keys.pressed(KeyCode::KeyT);
    if held != audio.key_ptt_held {
        audio.set_key_ptt(held);
    }
}

fn poll_audio_capture(
    time: Res<Time>,
    mut audio: ResMut<AudioState>,
    mut watson: ResMut<WatsonState>,
    mut audio_writer: MessageWriter<WatsonAudioMessage>,
) {
    let dt = time.delta_secs().min(0.05);

    let tts_busy = audio.tts_pending.load(Ordering::Acquire) > 0
        || audio.playing_atomic.load(Ordering::Acquire);
    if tts_busy {
        audio.tts_cooldown_remaining = VAD_POST_TTS_COOLDOWN_SECS;
    } else if audio.tts_cooldown_remaining > 0.0 {
        audio.tts_cooldown_remaining = (audio.tts_cooldown_remaining - dt).max(0.0);
    }

    let tts_or_cooldown = tts_busy || audio.tts_cooldown_remaining > 0.0;
    let gemini_busy = watson.is_awaiting_gemini();
    let vad_muted = tts_or_cooldown || gemini_busy || audio.is_recording;

    audio.vad_muted_atomic.store(vad_muted, Ordering::SeqCst);
    audio
        .vad_threshold_atomic
        .store(audio.vad_threshold.clamp(0.005, 0.15).to_bits(), Ordering::Relaxed);

    if audio.always_listen_enabled && !audio.is_recording && audio.vad_stop_flag.is_none() {
        if audio.vad_restart_delay > 0.0 {
            audio.vad_restart_delay = (audio.vad_restart_delay - dt).max(0.0);
        }
        if audio.vad_restart_delay <= 0.0 {
            audio.start_vad_stream();
        }
    }

    let vad_phase = VadPhase::from_u8(audio.vad_phase_atomic.load(Ordering::Relaxed));
    audio.vad_speech_detected = audio.always_listen_enabled
        && !audio.is_recording
        && !vad_muted
        && vad_phase == VadPhase::SpeechDetected;

    audio.listen_status = if audio.is_mic_test {
        ListenStatus::TestingMic
    } else if audio.is_recording {
        ListenStatus::RecordingPtt
    } else if !audio.always_listen_enabled {
        ListenStatus::Standby
    } else if tts_or_cooldown || gemini_busy {
        ListenStatus::MutedTts
    } else if vad_phase == VadPhase::SpeechDetected {
        ListenStatus::SpeechDetected
    } else {
        ListenStatus::ListeningVad
    };

    let target_rms = if audio.is_recording || (audio.always_listen_enabled && !vad_muted) {
        f32::from_bits(audio.rms_atomic.load(Ordering::Relaxed))
    } else {
        0.0
    };
    let smooth = 1.0 - (-18.0 * dt).exp();
    audio.rms_level = audio.rms_level.lerp(target_rms, smooth);

    if (audio.is_recording || audio.vad_speech_detected) && watson.status != WatsonStatus::Listening
    {
        watson.status = WatsonStatus::Listening;
    }

    let mut events = Vec::new();
    if let Ok(rx) = audio.capture_rx.lock() {
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
    }

    for ev in events {
        match ev {
            CaptureEvent::Completed {
                session_id,
                mode,
                wav_bytes,
                duration_secs,
                device_name,
                sample_rate,
            } => {
                audio.active_sample_rate = Some(sample_rate);
                audio.last_recording_wav = Some(wav_bytes.clone());
                audio.last_recording_secs = Some(duration_secs);

                if mode == CaptureMode::MicTest {
                    if session_id == audio.session_id {
                        audio.is_recording = false;
                        audio.is_mic_test = false;
                        audio.stop_flag = None;
                        watson.status = WatsonStatus::Idle;
                        if audio.always_listen_enabled {
                            audio.vad_restart_delay = VAD_RESTART_DELAY_SECS;
                        }
                    }
                    watson.push_log(
                        "MIC TEST",
                        format!(
                            "Recorded {:.1}s from {} ({} Hz). Playing back...",
                            duration_secs,
                            compact_device_name(&device_name),
                            sample_rate
                        ),
                        LogTone::Info,
                    );
                    audio.play_last_recording();
                } else {
                    if mode == CaptureMode::VoiceCommand && session_id == audio.session_id {
                        audio.is_recording = false;
                        audio.stop_flag = None;
                        if audio.always_listen_enabled {
                            audio.vad_restart_delay = VAD_RESTART_DELAY_SECS;
                        }
                    }
                    if mode == CaptureMode::VadHandsFree {
                        // Mute VAD immediately until Gemini replies and TTS finishes speaking.
                        audio.vad_muted_atomic.store(true, Ordering::SeqCst);
                    }
                    audio_writer.write(WatsonAudioMessage {
                        wav_bytes,
                        duration_secs,
                        device_name: compact_device_name(&device_name),
                        sample_rate,
                    });
                }
            }
            CaptureEvent::TooShort { session_id } => {
                if session_id == audio.session_id {
                    audio.is_recording = false;
                    audio.is_mic_test = false;
                    audio.stop_flag = None;
                    watson.status = WatsonStatus::Idle;
                    if audio.always_listen_enabled {
                        audio.vad_restart_delay = VAD_RESTART_DELAY_SECS;
                    }
                }
                watson.push_log(
                    "MIC",
                    "Recording too short. Hold T or Hold to Talk while speaking.",
                    LogTone::Info,
                );
            }
            CaptureEvent::Error {
                session_id,
                mode,
                reason,
            } => {
                if mode == CaptureMode::VadHandsFree {
                    if session_id == audio.vad_session_id {
                        let prev_name = audio
                            .selected_device_name
                            .as_deref()
                            .map(compact_device_name)
                            .unwrap_or_else(|| "default".to_string());
                        if !audio.vad_fallback_used {
                            audio.input_devices = scan_input_devices();
                            if let Some(fallback_name) = pick_fallback_device_name(
                                &audio.input_devices,
                                audio.selected_device_name.as_deref(),
                            ) {
                                audio.vad_fallback_used = true;
                                audio.stop_vad_stream();
                                audio.active_sample_rate = audio
                                    .input_devices
                                    .iter()
                                    .find(|d| d.name == fallback_name)
                                    .and_then(|d| d.sample_rate);
                                audio.selected_device_name = Some(fallback_name.clone());
                                audio.vad_restart_delay = 0.25;
                                audio.mic_error = None;
                                watson.push_log(
                                    "MIC",
                                    format!(
                                        "ไมค์ {} ขัดข้อง สลับไปใช้ {} อัตโนมัติแล้วครับ",
                                        prev_name,
                                        compact_device_name(&fallback_name)
                                    ),
                                    LogTone::Info,
                                );
                                continue;
                            }
                        }
                        audio.always_listen_enabled = false;
                        audio.stop_vad_stream();
                        audio.vad_restart_delay = 0.0;
                    }
                } else if session_id == audio.session_id {
                    audio.is_recording = false;
                    audio.is_mic_test = false;
                    audio.key_ptt_held = false;
                    audio.button_ptt_held = false;
                    audio.stop_flag = None;
                    watson.status = WatsonStatus::Idle;
                }
                audio.mic_error = Some(reason.clone());
                watson.push_log("MIC ERR", reason, LogTone::Error);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_16khz_mono_pcm16_wav() {
        let samples = [0.0f32, 0.5, -0.5, 1.0, -1.0];
        let wav = encode_pcm16_wav(&samples, TARGET_SAMPLE_RATE);

        assert_eq!(wav.len(), 44 + samples.len() * 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1); // PCM
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1); // Mono
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            16_000
        );
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16); // 16-bit
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]),
            (samples.len() * 2) as u32
        );
        let s3 = i16::from_le_bytes([wav[44 + 6], wav[44 + 7]]);
        let s4 = i16::from_le_bytes([wav[44 + 8], wav[44 + 9]]);
        assert_eq!(s3, i16::MAX);
        assert_eq!(s4, -i16::MAX);
    }

    #[test]
    fn resamples_48khz_to_16khz_linearly() {
        let src: Vec<f32> = (0..480).map(|i| i as f32 / 480.0).collect();
        let dst = resample_mono_linear(&src, 48_000, 16_000);
        assert_eq!(dst.len(), 160);
        assert!((dst[0] - 0.0).abs() < 1e-4);
        assert!((dst[80] - 0.5).abs() < 0.01);
    }

    #[test]
    fn normalizes_quiet_speech_and_attenuates_background_hiss() {
        let mut signal = vec![0.001f32; 640];
        for i in 160..480 {
            let phase = (i as f32 / 16.0) * std::f32::consts::TAU;
            signal[i] = 0.08 * phase.sin();
        }
        let processed = normalize_and_gate_audio(&signal, TARGET_SAMPLE_RATE);
        let speech_peak = processed[160..480]
            .iter()
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        let quiet_rms = compute_rms(&processed[0..160]);
        assert!(
            speech_peak > 0.80,
            "expected normalized speech peak > 0.80, got {speech_peak}"
        );
        assert!(
            quiet_rms < 0.01,
            "expected quiet floor attenuated, got {quiet_rms}"
        );
    }

    #[test]
    fn selects_natural_edge_tts_voices_for_thai_and_english() {
        assert_eq!(
            select_edge_tts_voice("แยกชิ้นส่วน Astrolabe แล้วครับ"),
            "th-TH-NiwatNeural"
        );
        assert_eq!(
            select_edge_tts_voice("Expanding astrolabe assembly to 75%."),
            "en-GB-RyanNeural"
        );
    }

    #[test]
    fn detects_thai_script_for_tts_language_selection() {
        assert!(contains_thai("แยกชิ้นส่วน Astrolabe แล้วครับ"));
        assert!(!contains_thai("Expanding astrolabe assembly to 75%."));
    }

    #[test]
    fn computes_rms_amplitude_accurately() {
        assert_eq!(compute_rms(&[]), 0.0);
        let constant = [0.5f32; 64];
        assert!((compute_rms(&constant) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn prioritizes_pipewire_pulse_and_default_above_raw_alsa_nodes() {
        assert!(device_priority_rank("pipewire") < device_priority_rank("pulse"));
        assert!(device_priority_rank("pulse") < device_priority_rank("default"));
        assert!(device_priority_rank("default") < device_priority_rank("hw:CARD=TNWK22,DEV=0"));
    }

    #[test]
    fn vad_triggers_on_speech_followed_by_trailing_silence_with_preroll() {
        let sr = 16_000u32;
        let chunk_len = 1_600usize; // 0.1s per chunk
        let silence = vec![0.002f32; chunk_len];
        let speech = vec![0.12f32; chunk_len];

        let mut vad = VadStateMachine::new(sr);

        // 0.5s leading silence fills the 0.35s pre-roll ring buffer.
        for _ in 0..5 {
            let (phase, out) = vad.process_chunk(&silence, VAD_DEFAULT_THRESHOLD, false);
            assert_eq!(phase, VadPhase::Listening);
            assert!(out.is_none());
        }

        // 0.8s speech triggers SpeechDetected without finalizing yet.
        for _ in 0..8 {
            let (phase, out) = vad.process_chunk(&speech, VAD_DEFAULT_THRESHOLD, false);
            assert_eq!(phase, VadPhase::SpeechDetected);
            assert!(out.is_none());
        }

        // 1.1s trailing silence is still below 1.2s threshold.
        for _ in 0..11 {
            let (phase, out) = vad.process_chunk(&silence, VAD_DEFAULT_THRESHOLD, false);
            assert_eq!(phase, VadPhase::SpeechDetected);
            assert!(out.is_none());
        }

        // 1.2s trailing silence emits finalized utterance including pre-roll samples.
        let (phase, emitted) = vad.process_chunk(&silence, VAD_DEFAULT_THRESHOLD, false);
        assert_eq!(phase, VadPhase::Listening);
        let audio = emitted.expect("expected finalized VAD utterance");
        let dur_secs = audio.len() as f32 / sr as f32;
        // 0.35s pre-roll + 0.8s speech + 0.25s tail keep = ~1.4s.
        assert!(
            dur_secs > 1.2 && dur_secs < 1.6,
            "expected ~1.4s utterance with pre-roll, got {dur_secs}s"
        );
    }

    #[test]
    fn vad_discards_short_clicks_and_respects_mute_guard() {
        let sr = 16_000u32;
        let chunk_len = 1_600usize; // 0.1s
        let silence = vec![0.001f32; chunk_len];
        let click = vec![0.15f32; chunk_len];

        let mut vad = VadStateMachine::new(sr);

        // 0.2s transient click (< 0.5s minimum speech) must be discarded cleanly.
        for _ in 0..2 {
            let (phase, out) = vad.process_chunk(&click, VAD_DEFAULT_THRESHOLD, false);
            assert_eq!(phase, VadPhase::SpeechDetected);
            assert!(out.is_none());
        }
        for _ in 0..13 {
            let (_, out) = vad.process_chunk(&silence, VAD_DEFAULT_THRESHOLD, false);
            assert!(out.is_none(), "short click should never trigger Gemini");
        }

        // While muted (TTS / AI thinking), loud speech must be ignored and state reset.
        let (muted_phase, muted_out) = vad.process_chunk(&click, VAD_DEFAULT_THRESHOLD, true);
        assert_eq!(muted_phase, VadPhase::Muted);
        assert!(muted_out.is_none());
    }

    #[test]
    fn scans_input_devices_without_panicking() {
        let devices = scan_input_devices();
        for dev in &devices {
            assert!(!dev.name.is_empty());
            assert!(!dev.display_label.is_empty());
        }
    }

    #[test]
    fn computes_deterministic_tts_cache_key_for_voice_rate_and_text() {
        let k1 = tts_cache_key("th-TH-NiwatNeural", EDGE_TTS_RATE, "รีเซ็ตมุมมองแล้วครับ");
        let k2 = tts_cache_key("th-TH-NiwatNeural", EDGE_TTS_RATE, "รีเซ็ตมุมมองแล้วครับ");
        let k_rate = tts_cache_key("th-TH-NiwatNeural", "+0%", "รีเซ็ตมุมมองแล้วครับ");
        let k_voice = tts_cache_key("en-GB-RyanNeural", EDGE_TTS_RATE, "รีเซ็ตมุมมองแล้วครับ");
        let k_text = tts_cache_key("th-TH-NiwatNeural", EDGE_TTS_RATE, "แยกชิ้นส่วนแล้วครับ");

        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 32);
        assert!(k1.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(k1, k_rate);
        assert_ne!(k1, k_voice);
        assert_ne!(k1, k_text);
    }

    #[test]
    fn picks_pipewire_or_default_fallback_when_usb_node_fails() {
        let mk = |name: &str| InputDeviceInfo {
            name: name.to_string(),
            display_label: name.to_string(),
            sample_rate: Some(48_000),
            channels: Some(1),
            is_default: name == "default",
        };
        let devices = vec![
            mk("pipewire"),
            mk("default"),
            mk("hw:CARD=TNWK22,DEV=0"),
        ];
        assert_eq!(
            pick_fallback_device_name(&devices, Some("hw:CARD=TNWK22,DEV=0")).as_deref(),
            Some("pipewire")
        );
        assert_eq!(
            pick_fallback_device_name(&devices, Some("pipewire")).as_deref(),
            Some("default")
        );
        let only_hw = vec![mk("hw:CARD=TNWK22,DEV=0")];
        assert_eq!(
            pick_fallback_device_name(&only_hw, Some("hw:CARD=TNWK22,DEV=0")),
            None
        );

        let keys: HashSet<String> = ACK_PHRASES
            .iter()
            .map(|p| tts_cache_key("th-TH-NiwatNeural", EDGE_TTS_RATE, p))
            .collect();
        assert_eq!(keys.len(), ACK_PHRASES.len());
    }
}
