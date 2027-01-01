use crate::astrolabe::SceneInspectorState;
use crate::audio::AudioState;
use crate::memory::MemoryState;
use crate::omnicron::{HologramFocusContext, OmnicronState, MAX_HOLOGRAM_CARDS};
use crate::optics::{HoloState, OpticsMode, ZOOM_MAX, ZOOM_MIN};
use crate::vision::VisionState;
use base64::Engine;
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

pub const DEFAULT_GEMINI_MODEL: &str = "gemini-3.5-flash-lite";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatsonStatus {
    #[default]
    Idle,
    Listening,
    Speaking,
}

impl WatsonStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::Listening => "LISTENING",
            Self::Speaking => "SPEAKING",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum WatsonToolCall {
    Explode { factor: f32 },
    Collapse,
    Reset,
    SetOpticsMode { mode: OpticsMode },
    SetMotionPause { paused: bool },
    TogglePreview { visible: bool },
    RecenterHead,
    RememberFact { fact: String },
    ForgetFact { keyword: String },
    SummonVaultItems {
        query: Option<String>,
        limit: Option<usize>,
    },
    FocusHologram { index: usize },
    ClearHolograms,
    SaveVaultNote {
        title: String,
        content: String,
        tags: Vec<String>,
    },
    SetZoom { level: f32 },
    SetLayerVisibility { layer: String, visible: bool },
    InspectPart { part_name: String },
    LaunchApp { app_name: String },
    SetSystemVolume {
        percent: Option<u8>,
        mute: Option<bool>,
    },
    SwitchWorkspace { target: String },
    SetState { state: WatsonStatus },
    Help,
    Unknown { raw: String },
}

#[derive(Message, Debug, Clone)]
pub struct WatsonPromptMessage {
    pub text: String,
}

#[derive(Message, Debug, Clone)]
pub struct WatsonAudioMessage {
    pub wav_bytes: Vec<u8>,
    pub duration_secs: f32,
    pub device_name: String,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogTone {
    Info,
    User,
    Tool,
    Error,
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub tag: String,
    pub text: String,
    pub tone: LogTone,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeminiConfig {
    pub api_key: String,
    pub model: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GeminiParsedReply {
    pub text: Option<String>,
    pub tool_calls: Vec<WatsonToolCall>,
}

enum GeminiInput {
    Text(String),
    Audio {
        wav_bytes: Vec<u8>,
        duration_secs: f32,
    },
}

struct GeminiWorkerRequest {
    input: GeminiInput,
    history: Vec<(String, String)>,
    system_instruction: String,
    hologram_context: Option<HologramFocusContext>,
}

struct GeminiWorkerResponse {
    original_prompt: String,
    allow_local_fallback: bool,
    result: Result<GeminiParsedReply, String>,
}

pub const MAX_CONVERSATION_TURNS: usize = 10;

#[derive(Resource)]
pub struct WatsonState {
    pub status: WatsonStatus,
    pub last_tool: Option<String>,
    pub log: Vec<LogEntry>,
    pub gemini_model: Option<String>,
    idle_countdown: Option<Timer>,
    history: Vec<(String, String)>,
    pending_requests: usize,
    worker_tx: Option<Mutex<Sender<GeminiWorkerRequest>>>,
    worker_rx: Option<Mutex<Receiver<GeminiWorkerResponse>>>,
}

impl Default for WatsonState {
    fn default() -> Self {
        Self {
            status: WatsonStatus::Idle,
            last_tool: None,
            log: Vec::new(),
            gemini_model: None,
            idle_countdown: None,
            history: Vec::new(),
            pending_requests: 0,
            worker_tx: None,
            worker_rx: None,
        }
    }
}

impl WatsonState {
    pub fn is_gemini_enabled(&self) -> bool {
        self.worker_tx.is_some()
    }

    pub fn is_awaiting_gemini(&self) -> bool {
        self.pending_requests > 0
    }

    pub fn history_turns(&self) -> usize {
        self.history.len()
    }

    pub fn clear_chat(&mut self) {
        self.history.clear();
        self.log.clear();
        self.last_tool = None;
    }

    pub fn backend_mode_label(&self) -> &'static str {
        if self.is_gemini_enabled() {
            "WATSON: GEMINI"
        } else {
            "WATSON: LOCAL"
        }
    }

    pub fn push_log(&mut self, tag: impl Into<String>, text: impl Into<String>, tone: LogTone) {
        self.log.push(LogEntry {
            tag: tag.into(),
            text: text.into(),
            tone,
        });
        if self.log.len() > 48 {
            let drain_count = self.log.len() - 48;
            self.log.drain(0..drain_count);
        }
    }

    pub fn record_turn(&mut self, user: String, model: String) {
        self.history.push((user, model));
        if self.history.len() > MAX_CONVERSATION_TURNS {
            let drop_n = self.history.len() - MAX_CONVERSATION_TURNS;
            self.history.drain(0..drop_n);
        }
    }
}

fn parse_dotenv_content(content: &str) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((k, v)) = body.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = v.trim();
        if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            val = &val[1..val.len() - 1];
        }
        pairs.push((key.to_string(), val.to_string()));
    }
    pairs
}

fn read_dotenv_var(path: &Path, target_key: &str) -> Option<String> {
    let content = fs::read_to_string(path).ok()?;
    parse_dotenv_content(&content)
        .into_iter()
        .rev()
        .find(|(k, v)| k == target_key && !v.trim().is_empty())
        .map(|(_, v)| v)
}

pub fn read_env_or_dotenv(target_key: &str) -> Option<String> {
    std::env::var(target_key)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| read_dotenv_var(Path::new(".env"), target_key))
}

pub fn load_gemini_config() -> Option<GeminiConfig> {
    let api_key = read_env_or_dotenv("GEMINI_API_KEY")?;
    let model = read_env_or_dotenv("GEMINI_MODEL")
        .unwrap_or_else(|| DEFAULT_GEMINI_MODEL.to_string());
    Some(GeminiConfig { api_key, model })
}

pub fn parse_command(input: &str) -> WatsonToolCall {
    let trimmed = input.trim();
    let lower = trimmed.to_ascii_lowercase();

    if lower.is_empty() {
        return WatsonToolCall::Help;
    }

    if let Some(rest) = lower.strip_prefix("explode") {
        let factor = rest
            .trim_start_matches([':', '=', ' '])
            .parse::<f32>()
            .ok()
            .map(|v| v.clamp(0.0, 1.0))
            .unwrap_or(1.0);
        return WatsonToolCall::Explode { factor };
    }

    if let Some(rest) = lower.strip_prefix("zoom") {
        let level = rest
            .trim_start_matches([':', '=', ' '])
            .trim_end_matches('x')
            .parse::<f32>()
            .ok()
            .map(|v| v.clamp(ZOOM_MIN, ZOOM_MAX))
            .unwrap_or(1.0);
        return WatsonToolCall::SetZoom { level };
    }

    if lower == "summon" || lower.starts_with("summon ") || lower.starts_with("summon:") {
        let rest = trimmed["summon".len()..].trim_start_matches([':', ' ']).trim();
        let query = if rest.is_empty() {
            None
        } else {
            Some(rest.to_string())
        };
        return WatsonToolCall::SummonVaultItems { query, limit: None };
    }

    if let Some(rest) = lower.strip_prefix("focus") {
        let arg = rest.trim_start_matches([':', '=', ' ', '#']).trim();
        if arg.is_empty() || arg == "none" || arg == "off" {
            return WatsonToolCall::FocusHologram { index: 0 };
        }
        if let Ok(index) = arg.parse::<usize>() {
            return WatsonToolCall::FocusHologram { index };
        }
    }

    if lower.starts_with("layer ") || lower.starts_with("layer:") {
        let rest = trimmed["layer".len()..].trim_start_matches([':', ' ']).trim();
        let parts: Vec<&str> = rest
            .split(|c: char| c.is_whitespace() || c == ':')
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() >= 2 {
            let last = parts[parts.len() - 1].to_ascii_lowercase();
            let visible = match last.as_str() {
                "on" | "show" | "true" | "1" => Some(true),
                "off" | "hide" | "false" | "0" => Some(false),
                _ => None,
            };
            if let Some(vis) = visible {
                let layer = parts[..parts.len() - 1].join("_");
                return WatsonToolCall::SetLayerVisibility {
                    layer,
                    visible: vis,
                };
            }
        }
    }

    if lower.starts_with("inspect ") || lower.starts_with("inspect:") {
        let part_name = trimmed["inspect".len()..]
            .trim_start_matches([':', ' '])
            .trim();
        if !part_name.is_empty() {
            return WatsonToolCall::InspectPart {
                part_name: part_name.to_string(),
            };
        }
    }

    if lower.starts_with("remember ") || lower.starts_with("remember:") {
        let fact = trimmed["remember".len()..]
            .trim_start_matches([':', ' '])
            .trim();
        if !fact.is_empty() {
            return WatsonToolCall::RememberFact {
                fact: fact.to_string(),
            };
        }
    }

    if lower.starts_with("forget ") || lower.starts_with("forget:") {
        let kw = trimmed["forget".len()..]
            .trim_start_matches([':', ' '])
            .trim();
        if !kw.is_empty() {
            return WatsonToolCall::ForgetFact {
                keyword: kw.to_string(),
            };
        }
    }

    if lower.starts_with("save_note ") || lower.starts_with("save_note:") {
        let rest = trimmed["save_note".len()..]
            .trim_start_matches([':', ' '])
            .trim();
        if let Some((t, c)) = rest.split_once('|') {
            let title = t.trim().to_string();
            let content = c.trim().to_string();
            if !title.is_empty() && !content.is_empty() {
                return WatsonToolCall::SaveVaultNote {
                    title,
                    content,
                    tags: Vec::new(),
                };
            }
        }
    }

    if lower.starts_with("launch ") || lower.starts_with("open ") {
        let prefix_len = if lower.starts_with("launch ") { 7 } else { 5 };
        let app_name = trimmed[prefix_len..].trim();
        if !app_name.is_empty() {
            return WatsonToolCall::LaunchApp {
                app_name: app_name.to_string(),
            };
        }
    }

    if lower.starts_with("volume ") || lower.starts_with("vol ") {
        let prefix_len = if lower.starts_with("volume ") { 7 } else { 4 };
        let arg = lower[prefix_len..].trim();
        if arg == "mute" || arg == "off" {
            return WatsonToolCall::SetSystemVolume {
                percent: None,
                mute: Some(true),
            };
        }
        if arg == "unmute" || arg == "on" {
            return WatsonToolCall::SetSystemVolume {
                percent: None,
                mute: Some(false),
            };
        }
        let cleaned = arg.trim_end_matches('%');
        if let Ok(val) = cleaned.parse::<f32>() {
            return WatsonToolCall::SetSystemVolume {
                percent: Some(val.round().clamp(0.0, 100.0) as u8),
                mute: None,
            };
        }
    }

    if lower.starts_with("workspace ") || lower.starts_with("ws ") {
        let prefix_len = if lower.starts_with("workspace ") { 10 } else { 3 };
        let target = lower[prefix_len..].trim();
        if !target.is_empty() {
            return WatsonToolCall::SwitchWorkspace {
                target: target.to_string(),
            };
        }
    }

    match lower.as_str() {
        "collapse" | "assemble" | "close" => WatsonToolCall::Collapse,
        "reset" | "center" | "home" => WatsonToolCall::Reset,
        "unfocus" => WatsonToolCall::FocusHologram { index: 0 },
        "clear_holo" | "clear_holograms" | "clearholo" => WatsonToolCall::ClearHolograms,
        "mode:peppers_ghost" | "mode:ghost" | "peppers_ghost" | "ghost" => {
            WatsonToolCall::SetOpticsMode {
                mode: OpticsMode::PeppersGhost,
            }
        }
        "mode:monitor" | "monitor" => WatsonToolCall::SetOpticsMode {
            mode: OpticsMode::Monitor,
        },
        "pause" | "motion:pause" | "pause_motion" => WatsonToolCall::SetMotionPause { paused: true },
        "resume" | "motion:resume" => WatsonToolCall::SetMotionPause { paused: false },
        "preview:on" => WatsonToolCall::TogglePreview { visible: true },
        "preview:off" => WatsonToolCall::TogglePreview { visible: false },
        "recenter" | "recenter_head" => WatsonToolCall::RecenterHead,
        "state:idle" | "idle" => WatsonToolCall::SetState {
            state: WatsonStatus::Idle,
        },
        "state:listening" | "listening" => WatsonToolCall::SetState {
            state: WatsonStatus::Listening,
        },
        "state:speaking" | "speaking" => WatsonToolCall::SetState {
            state: WatsonStatus::Speaking,
        },
        "help" | "?" | "commands" => WatsonToolCall::Help,
        _ => WatsonToolCall::Unknown {
            raw: trimmed.to_string(),
        },
    }
}

fn gemini_tools_declaration() -> Value {
    json!([{
        "functionDeclarations": [
            {
                "name": "set_explode",
                "description": "Expand or collapse the 3D SHERLOCK Astrolabe shells. Use 0.0 for assembled, 1.0 for fully exploded.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "factor": {
                            "type": "NUMBER",
                            "description": "Explode amount from 0.0 (collapsed) to 1.0 (fully exploded)."
                        }
                    },
                    "required": ["factor"]
                }
            },
            {
                "name": "reset_view",
                "description": "Reset the 3D Astrolabe rotation, explode factor, zoom, scale, and projection origin to default.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "set_optics_mode",
                "description": "Switch SHERLOCK display optics between normal monitor view and Pepper's Ghost beamsplitter reflection mode.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "mode": {
                            "type": "STRING",
                            "enum": ["monitor", "peppers_ghost"],
                            "description": "Target optics mode."
                        }
                    },
                    "required": ["mode"]
                }
            },
            {
                "name": "set_motion_pause",
                "description": "Pause or resume continuous ambient Astrolabe rotation and WATSON Core pulse animation.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "paused": {
                            "type": "BOOLEAN",
                            "description": "True to pause motion, false to resume."
                        }
                    },
                    "required": ["paused"]
                }
            },
            {
                "name": "toggle_preview",
                "description": "Show or hide the V4L2 camera Vision Preview panel in the HUD.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "visible": {
                            "type": "BOOLEAN",
                            "description": "True to show camera preview, false to hide it."
                        }
                    },
                    "required": ["visible"]
                }
            },
            {
                "name": "recenter_head",
                "description": "Recenter the Off-Axis head parallax origin to the operator's current seated position.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "remember_fact",
                "description": "Save a persistent fact, preference, or operator instruction into WATSON long-term local memory.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "fact": {
                            "type": "STRING",
                            "description": "Concise fact or preference to remember."
                        }
                    },
                    "required": ["fact"]
                }
            },
            {
                "name": "forget_fact",
                "description": "Delete matching saved memories from WATSON long-term local memory using a keyword.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "keyword": {
                            "type": "STRING",
                            "description": "Keyword or phrase to match memories to remove."
                        }
                    },
                    "required": ["keyword"]
                }
            },
            {
                "name": "summon_vault_items",
                "description": "Fetch images, PDFs, or notes from 01 OMNICRON (:3005) or Local Vault and float them as 3D hologram cards orbiting the Astrolabe (up to 6 cards).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {
                            "type": "STRING",
                            "description": "Optional search keyword to filter vault items by title, tag, domain, or summary."
                        },
                        "limit": {
                            "type": "INTEGER",
                            "description": "Optional maximum number of hologram cards to summon (1 to 6)."
                        }
                    }
                }
            },
            {
                "name": "focus_hologram",
                "description": "Bring a specific summoned 3D hologram card to the front-center of the camera for close inspection, or pass 0 to unfocus.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "index": {
                            "type": "INTEGER",
                            "description": "1-based hologram card index (1 to 6), or 0 to return all cards to orbit."
                        }
                    },
                    "required": ["index"]
                }
            },
            {
                "name": "clear_holograms",
                "description": "Dismiss and clear all floating 3D hologram cards around the Astrolabe.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "set_zoom",
                "description": "Smoothly zoom the 3D hologram camera in or out between 0.4x (wide) and 2.5x (close-up).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "level": {
                            "type": "NUMBER",
                            "description": "Target zoom multiplier from 0.4 to 2.5 (1.0 is default)."
                        }
                    },
                    "required": ["level"]
                }
            },
            {
                "name": "set_layer_visibility",
                "description": "Show or hide a 3D Astrolabe scene layer (outer_rings, inner_gears, watson_core, hologram_cards, or all).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "layer": {
                            "type": "STRING",
                            "description": "Target layer name: outer_rings, inner_gears, watson_core, hologram_cards, or all."
                        },
                        "visible": {
                            "type": "BOOLEAN",
                            "description": "True to show the layer, false to hide it."
                        }
                    },
                    "required": ["layer", "visible"]
                }
            },
            {
                "name": "inspect_part",
                "description": "Highlight a specific 3D Astrolabe mechanical part in gold/emerald while dimming other parts. Pass 'none' to clear selection.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "part_name": {
                            "type": "STRING",
                            "description": "Part id or name (meridian_ring, ecliptic_ring, equatorial_ring, upper_dome, lower_dome, caliper_array, watson_core) or 'none'."
                        }
                    },
                    "required": ["part_name"]
                }
            },
            {
                "name": "save_vault_note",
                "description": "Create and save a new Markdown note into 01 OMNICRON (:3005) or the Local Vault fallback when the user dictates or asks to record a note.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "title": {
                            "type": "STRING",
                            "description": "Concise title for the note."
                        },
                        "content": {
                            "type": "STRING",
                            "description": "Body content of the note."
                        },
                        "tags": {
                            "type": "ARRAY",
                            "items": { "type": "STRING" },
                            "description": "Optional list of short tags."
                        }
                    },
                    "required": ["title", "content"]
                }
            },
            {
                "name": "launch_app",
                "description": "Launch an approved desktop application from the strict SHERLOCK whitelist (code, firefox, google-chrome, nemo, guake, gnome-terminal, spotify).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "app_name": {
                            "type": "STRING",
                            "description": "Allowed app name: code, firefox, google-chrome, nemo, guake, gnome-terminal, or spotify."
                        }
                    },
                    "required": ["app_name"]
                }
            },
            {
                "name": "set_system_volume",
                "description": "Adjust the Linux desktop audio output volume (0 to 100 percent) or toggle mute.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "percent": {
                            "type": "INTEGER",
                            "description": "Optional target volume percentage from 0 to 100."
                        },
                        "mute": {
                            "type": "BOOLEAN",
                            "description": "Optional mute flag (true to mute, false to unmute)."
                        }
                    }
                }
            },
            {
                "name": "switch_workspace",
                "description": "Switch the Linux desktop workspace to next, prev, or workspace index 1 through 4.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {
                            "type": "STRING",
                            "description": "Workspace target: 'next', 'prev', or '1', '2', '3', '4'."
                        }
                    },
                    "required": ["target"]
                }
            }
        ]
    }])
}

fn history_to_contents(history: &[(String, String)]) -> Vec<Value> {
    let mut contents = Vec::with_capacity(history.len() * 2 + 1);
    for (u, m) in history {
        contents.push(json!({
            "role": "user",
            "parts": [{ "text": u }]
        }));
        contents.push(json!({
            "role": "model",
            "parts": [{ "text": m }]
        }));
    }
    contents
}

pub fn build_hologram_context_parts(ctx: &HologramFocusContext) -> Vec<Value> {
    let mut parts = Vec::with_capacity(2);
    let body = if ctx.text_body.trim().is_empty() {
        "(visual hologram item; inspect attached image if present)".to_string()
    } else {
        ctx.text_body.clone()
    };
    let header = format!(
        "[FOCUSED HOLOGRAM #{} | {} | Title: \"{}\" | Source: {}]\n{}",
        ctx.index,
        ctx.kind.tag(),
        ctx.title,
        ctx.source_label,
        body
    );
    parts.push(json!({ "text": header }));

    if let Some(media) = &ctx.inline_media {
        if !media.bytes.is_empty() {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&media.bytes);
            parts.push(json!({
                "inlineData": {
                    "mimeType": media.mime_type,
                    "data": b64
                }
            }));
        }
    }
    parts
}

fn wrap_gemini_request(contents: Vec<Value>, system_instruction: &str) -> Value {
    json!({
        "systemInstruction": {
            "parts": [{
                "text": system_instruction
            }]
        },
        "contents": contents,
        "tools": gemini_tools_declaration(),
        "generationConfig": {
            "temperature": 0.35,
            "maxOutputTokens": 480
        }
    })
}

pub fn build_gemini_payload(
    prompt: &str,
    history: &[(String, String)],
    system_instruction: &str,
    hologram_ctx: Option<&HologramFocusContext>,
) -> Value {
    let mut contents = history_to_contents(history);
    let mut parts = Vec::with_capacity(3);
    if let Some(ctx) = hologram_ctx {
        parts.extend(build_hologram_context_parts(ctx));
    }
    parts.push(json!({ "text": prompt }));
    contents.push(json!({
        "role": "user",
        "parts": parts
    }));
    wrap_gemini_request(contents, system_instruction)
}

pub fn build_gemini_audio_payload(
    wav_bytes: &[u8],
    history: &[(String, String)],
    system_instruction: &str,
    hologram_ctx: Option<&HologramFocusContext>,
) -> Value {
    let mut contents = history_to_contents(history);
    let encoded_wav = base64::engine::general_purpose::STANDARD.encode(wav_bytes);
    let mut parts = Vec::with_capacity(4);
    if let Some(ctx) = hologram_ctx {
        parts.extend(build_hologram_context_parts(ctx));
    }
    parts.push(json!({
        "inlineData": {
            "mimeType": "audio/wav",
            "data": encoded_wav
        }
    }));
    parts.push(json!({
        "text": "Listen to the user's speech. If a FOCUSED HOLOGRAM is attached above, use its text or image to answer directly. Call tool function(s) only when requested to control SHERLOCK, desktop apps/volume/workspace, vault notes, or memory. Answer concisely with zero chatbot filler."
    }));
    contents.push(json!({
        "role": "user",
        "parts": parts
    }));
    wrap_gemini_request(contents, system_instruction)
}

const TRAILING_THAI_FLUFF: &[&str] = &[
    "มีเรื่องอะไรให้ผมช่วยดูแลเพิ่มเติมไหมครับ",
    "มีเรื่องอะไรให้ผมช่วยดูแลเพิ่มเติมไหม",
    "มีเรื่องอะไรให้ช่วยดูแลเพิ่มเติมไหมครับ",
    "มีเรื่องอะไรให้ช่วยเพิ่มเติมไหมครับ",
    "มีอะไรให้ผมช่วยดูแลเพิ่มเติมไหมครับ",
    "มีอะไรให้ผมช่วยเพิ่มเติมไหมครับ",
    "มีอะไรให้ผมช่วยเพิ่มเติมไหม",
    "มีอะไรให้ช่วยเพิ่มเติมไหมครับ",
    "มีอะไรให้ช่วยเพิ่มเติมไหม",
    "มีอะไรให้ผมช่วยอีกไหมครับ",
    "มีอะไรให้ช่วยอีกไหมครับ",
    "มีคำถามหรือเรื่องอะไรให้ช่วยเพิ่มเติมไหมครับ",
    "มีคำถามอะไรเพิ่มเติมไหมครับ",
    "หากมีคำถามหรือสงสัยอะไรถามได้เลยครับ",
    "หากมีคำถามเพิ่มเติมถามได้เลยครับ",
    "หากมีอะไรให้ผมช่วยบอกได้เลยครับ",
    "หากมีอะไรให้ช่วยบอกได้เลยครับ",
    "หากสงสัยถามได้เลยครับ",
    "ถ้ามีอะไรให้ผมช่วยบอกได้เลยครับ",
    "ถ้ามีอะไรให้ช่วยบอกได้เลยครับ",
    "ถ้าสงสัยถามได้เลยครับ",
    "ถามผมได้เลยนะครับ",
    "ถามได้เลยนะครับ",
    "ถามได้เลยครับ",
    "ยินดีให้บริการครับ",
    "ยินดีมากครับ",
    "ยินดีครับ",
];

const TRAILING_EN_FLUFF: &[&str] = &[
    "is there anything else i can help you with",
    "is there anything else i can assist you with",
    "let me know if you need anything else",
    "let me know if you have any other questions",
    "feel free to ask if you have any questions",
    "how else can i help you",
    "anything else i can help with",
];

pub fn trim_chatbot_fluff(text: &str) -> String {
    let original = text.trim();
    if original.is_empty() {
        return String::new();
    }

    let mut current = original;
    loop {
        let stripped_tail = current.trim_end_matches(|c: char| {
            c.is_whitespace() || matches!(c, '.' | '?' | '!' | '？' | '！' | '"' | '\'' | '”' | '’')
        });
        let mut next: Option<&str> = None;

        for phrase in TRAILING_THAI_FLUFF {
            if let Some(prefix) = stripped_tail.strip_suffix(phrase) {
                next = Some(prefix);
                break;
            }
        }

        if next.is_none() {
            for phrase in TRAILING_EN_FLUFF {
                let len = phrase.len();
                if stripped_tail.len() >= len {
                    let split_at = stripped_tail.len() - len;
                    if stripped_tail.is_char_boundary(split_at)
                        && stripped_tail[split_at..].eq_ignore_ascii_case(phrase)
                    {
                        next = Some(&stripped_tail[..split_at]);
                        break;
                    }
                }
            }
        }

        let Some(candidate_raw) = next else {
            break;
        };
        let candidate = candidate_raw.trim_end_matches(|c: char| {
            c.is_whitespace() || matches!(c, ',' | ';' | ':' | '-')
        });
        if candidate.is_empty() {
            break;
        }
        current = candidate;
    }

    current.trim().to_string()
}

pub fn parse_gemini_response(body: &Value) -> Result<GeminiParsedReply, String> {
    if let Some(err_obj) = body.get("error") {
        let msg = err_obj
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("Gemini API returned an error.");
        return Err(msg.to_string());
    }

    let parts = body
        .get("candidates")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
        .ok_or_else(|| "Gemini response contained no candidate parts.".to_string())?;

    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();

    for part in parts {
        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                texts.push(trimmed.to_string());
            }
        }
        if let Some(fc) = part.get("functionCall") {
            if let Some(call) = parse_function_call(fc) {
                tool_calls.push(call);
            }
        }
    }

    let text = if texts.is_empty() {
        None
    } else {
        Some(texts.join(" "))
    };

    Ok(GeminiParsedReply { text, tool_calls })
}

fn parse_function_call(fc: &Value) -> Option<WatsonToolCall> {
    let name = fc.get("name")?.as_str()?;
    let args = fc.get("args");

    match name {
        "set_explode" => {
            let factor = args
                .and_then(|a| a.get("factor"))
                .and_then(|v| v.as_f64())
                .map(|v| (v as f32).clamp(0.0, 1.0))
                .unwrap_or(1.0);
            Some(WatsonToolCall::Explode { factor })
        }
        "reset_view" => Some(WatsonToolCall::Reset),
        "set_optics_mode" => {
            let mode_str = args
                .and_then(|a| a.get("mode"))
                .and_then(|v| v.as_str())
                .unwrap_or("monitor");
            let mode = match mode_str {
                "peppers_ghost" => OpticsMode::PeppersGhost,
                _ => OpticsMode::Monitor,
            };
            Some(WatsonToolCall::SetOpticsMode { mode })
        }
        "set_motion_pause" => {
            let paused = args
                .and_then(|a| a.get("paused"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            Some(WatsonToolCall::SetMotionPause { paused })
        }
        "toggle_preview" => {
            let visible = args
                .and_then(|a| a.get("visible"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            Some(WatsonToolCall::TogglePreview { visible })
        }
        "recenter_head" => Some(WatsonToolCall::RecenterHead),
        "remember_fact" => {
            let fact = args
                .and_then(|a| a.get("fact"))
                .and_then(|v| v.as_str())?
                .trim()
                .to_string();
            if fact.is_empty() {
                None
            } else {
                Some(WatsonToolCall::RememberFact { fact })
            }
        }
        "forget_fact" => {
            let keyword = args
                .and_then(|a| a.get("keyword"))
                .and_then(|v| v.as_str())?
                .trim()
                .to_string();
            if keyword.is_empty() {
                None
            } else {
                Some(WatsonToolCall::ForgetFact { keyword })
            }
        }
        "summon_vault_items" => {
            let query = args
                .and_then(|a| a.get("query"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let limit = args
                .and_then(|a| a.get("limit"))
                .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.round().max(1.0) as u64)))
                .map(|n| (n as usize).clamp(1, MAX_HOLOGRAM_CARDS));
            Some(WatsonToolCall::SummonVaultItems { query, limit })
        }
        "focus_hologram" => {
            let index = args
                .and_then(|a| a.get("index"))
                .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.round().max(0.0) as u64)))
                .unwrap_or(1) as usize;
            Some(WatsonToolCall::FocusHologram { index })
        }
        "clear_holograms" => Some(WatsonToolCall::ClearHolograms),
        "set_zoom" => {
            let level = args
                .and_then(|a| a.get("level"))
                .and_then(|v| v.as_f64())
                .map(|v| (v as f32).clamp(ZOOM_MIN, ZOOM_MAX))
                .unwrap_or(1.0);
            Some(WatsonToolCall::SetZoom { level })
        }
        "set_layer_visibility" => {
            let layer = args
                .and_then(|a| a.get("layer"))
                .and_then(|v| v.as_str())?
                .trim()
                .to_string();
            if layer.is_empty() {
                return None;
            }
            let visible = args
                .and_then(|a| a.get("visible"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            Some(WatsonToolCall::SetLayerVisibility { layer, visible })
        }
        "inspect_part" => {
            let part_name = args
                .and_then(|a| a.get("part_name"))
                .and_then(|v| v.as_str())
                .unwrap_or("none")
                .trim()
                .to_string();
            Some(WatsonToolCall::InspectPart { part_name })
        }
        "save_vault_note" => {
            let title = args
                .and_then(|a| a.get("title"))
                .and_then(|v| v.as_str())?
                .trim()
                .to_string();
            let content = args
                .and_then(|a| a.get("content"))
                .and_then(|v| v.as_str())?
                .trim()
                .to_string();
            if title.is_empty() || content.is_empty() {
                return None;
            }
            let tags = args
                .and_then(|a| a.get("tags"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| t.as_str())
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            Some(WatsonToolCall::SaveVaultNote {
                title,
                content,
                tags,
            })
        }
        "launch_app" => {
            let app_name = args
                .and_then(|a| a.get("app_name"))
                .and_then(|v| v.as_str())?
                .trim()
                .to_string();
            if app_name.is_empty() {
                None
            } else {
                Some(WatsonToolCall::LaunchApp { app_name })
            }
        }
        "set_system_volume" => {
            let percent = args
                .and_then(|a| a.get("percent"))
                .and_then(|v| v.as_f64())
                .map(|v| v.round().clamp(0.0, 100.0) as u8);
            let mute = args.and_then(|a| a.get("mute")).and_then(|v| v.as_bool());
            if percent.is_none() && mute.is_none() {
                None
            } else {
                Some(WatsonToolCall::SetSystemVolume { percent, mute })
            }
        }
        "switch_workspace" => {
            let target = args
                .and_then(|a| a.get("target"))
                .and_then(|v| {
                    v.as_str()
                        .map(|s| s.trim().to_string())
                        .or_else(|| v.as_u64().map(|n| n.to_string()))
                })?;
            if target.is_empty() {
                None
            } else {
                Some(WatsonToolCall::SwitchWorkspace { target })
            }
        }
        _ => None,
    }
}

/// Strictly resolves an app name against the approved SHERLOCK desktop whitelist.
/// Returns (binary_name, display_name) only for compile-time static allowlisted entries.
pub fn resolve_whitelisted_app(raw: &str) -> Option<(&'static str, &'static str)> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(';')
        || trimmed.contains('|')
        || trimmed.contains('&')
        || trimmed.contains('$')
        || trimmed.contains('`')
    {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "code" | "vscode" | "vs code" => Some(("code", "VS Code")),
        "firefox" => Some(("firefox", "Firefox")),
        "google-chrome" | "chrome" => Some(("google-chrome", "Google Chrome")),
        "nemo" | "files" | "file manager" => Some(("nemo", "Nemo")),
        "guake" => Some(("guake", "Guake")),
        "gnome-terminal" | "terminal" => Some(("gnome-terminal", "Terminal")),
        "spotify" => Some(("spotify", "Spotify")),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceTarget {
    Next,
    Prev,
    Index(u8),
}

pub fn parse_workspace_target(raw: &str) -> Option<WorkspaceTarget> {
    let lower = raw.trim().to_ascii_lowercase();
    let cleaned = lower
        .strip_prefix("workspace ")
        .or_else(|| lower.strip_prefix("desktop "))
        .unwrap_or(&lower)
        .trim();
    match cleaned {
        "next" | "right" => Some(WorkspaceTarget::Next),
        "prev" | "previous" | "left" => Some(WorkspaceTarget::Prev),
        "1" => Some(WorkspaceTarget::Index(1)),
        "2" => Some(WorkspaceTarget::Index(2)),
        "3" => Some(WorkspaceTarget::Index(3)),
        "4" => Some(WorkspaceTarget::Index(4)),
        _ => None,
    }
}

fn run_desktop_cmd_ok(bin: &str, args: &[&str]) -> bool {
    Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn execute_launch_app(app_name: &str) -> Result<String, String> {
    let Some((bin, display)) = resolve_whitelisted_app(app_name) else {
        return Err(format!(
            "ไม่อนุญาตให้เปิดแอป '{}' (อยู่นอก Whitelist ครับ)",
            app_name.trim()
        ));
    };

    match Command::new(bin)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(_) => Ok(format!("เปิด {display} ให้แล้วครับ")),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Err(format!("ไม่พบแอป {display} ({bin}) ในเครื่องครับ"))
        }
        Err(err) => Err(format!("เปิด {display} ไม่สำเร็จ: {err}")),
    }
}

fn execute_system_volume(percent: Option<u8>, mute: Option<bool>) -> Result<String, String> {
    let mut actions = Vec::new();

    if let Some(is_mute) = mute {
        let flag = if is_mute { "1" } else { "0" };
        let ok = run_desktop_cmd_ok("pactl", &["set-sink-mute", "@DEFAULT_SINK@", flag])
            || run_desktop_cmd_ok("wpctl", &["set-mute", "@DEFAULT_AUDIO_SINK@", flag]);
        if !ok {
            return Err("ไม่สามารถควบคุมการปิดเสียงผ่าน pactl หรือ wpctl ได้ครับ".to_string());
        }
        actions.push(if is_mute {
            "ปิดเสียงระบบ".to_string()
        } else {
            "เปิดเสียงระบบ".to_string()
        });
    }

    if let Some(pct) = percent {
        let clamped = pct.min(100);
        let pct_arg = format!("{clamped}%");
        let ok = run_desktop_cmd_ok("pactl", &["set-sink-volume", "@DEFAULT_SINK@", &pct_arg])
            || run_desktop_cmd_ok("wpctl", &["set-volume", "@DEFAULT_AUDIO_SINK@", &pct_arg]);
        if !ok {
            return Err("ไม่สามารถปรับระดับเสียงผ่าน pactl หรือ wpctl ได้ครับ".to_string());
        }
        actions.push(format!("ปรับระดับเสียงเป็น {clamped} เปอร์เซ็นต์"));
    }

    if actions.is_empty() {
        Err("กรุณาระบุระดับเสียง (0-100) หรือสั่งปิดเสียงครับ".to_string())
    } else {
        Ok(format!("{}แล้วครับ", actions.join("และ")))
    }
}

fn query_wmctrl_workspace_state() -> Option<(usize, usize)> {
    let output = Command::new("wmctrl")
        .arg("-d")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut count = 0usize;
    let mut active = 0usize;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(idx_str) = parts.next() else {
            continue;
        };
        let Some(marker) = parts.next() else {
            continue;
        };
        if let Ok(idx) = idx_str.parse::<usize>() {
            count += 1;
            if marker == "*" {
                active = idx;
            }
        }
    }
    (count > 0).then_some((active, count))
}

fn execute_switch_workspace(target_raw: &str) -> Result<String, String> {
    let Some(target) = parse_workspace_target(target_raw) else {
        return Err(format!(
            "เป้าหมาย Workspace '{}' ไม่ถูกต้อง (ใช้ได้เฉพาะ next, prev หรือ 1 ถึง 4 ครับ)",
            target_raw.trim()
        ));
    };

    let (ok, reply) = match target {
        WorkspaceTarget::Index(n) => {
            let idx = (n - 1).to_string();
            let ok = run_desktop_cmd_ok("wmctrl", &["-s", &idx])
                || run_desktop_cmd_ok("xdotool", &["set_desktop", &idx]);
            (ok, format!("สลับไป Workspace {n} แล้วครับ"))
        }
        WorkspaceTarget::Next => {
            let ok = if let Some((active, count)) = query_wmctrl_workspace_state() {
                let next = ((active + 1) % count).to_string();
                run_desktop_cmd_ok("wmctrl", &["-s", &next])
            } else {
                run_desktop_cmd_ok("xdotool", &["set_desktop", "--relative", "--", "1"])
            };
            (ok, "สลับไป Workspace ถัดไปแล้วครับ".to_string())
        }
        WorkspaceTarget::Prev => {
            let ok = if let Some((active, count)) = query_wmctrl_workspace_state() {
                let prev = ((active + count - 1) % count).to_string();
                run_desktop_cmd_ok("wmctrl", &["-s", &prev])
            } else {
                run_desktop_cmd_ok("xdotool", &["set_desktop", "--relative", "--", "-1"])
            };
            (ok, "สลับไป Workspace ก่อนหน้าแล้วครับ".to_string())
        }
    };

    if ok {
        Ok(reply)
    } else {
        Err("ไม่สามารถสลับ Workspace ผ่าน wmctrl หรือ xdotool ได้ครับ".to_string())
    }
}

fn describe_worker_input(input: &GeminiInput) -> (String, bool) {
    match input {
        GeminiInput::Text(text) => (text.clone(), true),
        GeminiInput::Audio { duration_secs, .. } => (format!("[Voice {duration_secs:.1}s]"), false),
    }
}

fn gemini_worker_loop(
    config: GeminiConfig,
    req_rx: Receiver<GeminiWorkerRequest>,
    res_tx: Sender<GeminiWorkerResponse>,
) {
    let client = match reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            while let Ok(req) = req_rx.recv() {
                let (original_prompt, allow_local_fallback) = describe_worker_input(&req.input);
                let _ = res_tx.send(GeminiWorkerResponse {
                    original_prompt,
                    allow_local_fallback,
                    result: Err(format!("HTTPS client initialization failed: {err}")),
                });
            }
            return;
        }
    };

    let endpoint = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
        config.model
    );

    while let Ok(req) = req_rx.recv() {
        let (original_prompt, allow_local_fallback) = describe_worker_input(&req.input);
        let payload = match &req.input {
            GeminiInput::Text(prompt) => build_gemini_payload(
                prompt,
                &req.history,
                &req.system_instruction,
                req.hologram_context.as_ref(),
            ),
            GeminiInput::Audio { wav_bytes, .. } => build_gemini_audio_payload(
                wav_bytes,
                &req.history,
                &req.system_instruction,
                req.hologram_context.as_ref(),
            ),
        };
        // Pass API key in x-goog-api-key header so URL error logs never expose secrets.
        let outcome = client
            .post(&endpoint)
            .header("x-goog-api-key", &config.api_key)
            .json(&payload)
            .send()
            .map_err(|e| format!("Network request failed: {e}"))
            .and_then(|resp| {
                let status = resp.status();
                let json: Value = resp
                    .json()
                    .map_err(|e| format!("Invalid JSON response (HTTP {status}): {e}"))?;
                if !status.is_success() {
                    let msg = json
                        .get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(|m| m.as_str())
                        .unwrap_or("Gemini HTTP request rejected.");
                    return Err(format!("HTTP {}: {msg}", status.as_u16()));
                }
                parse_gemini_response(&json)
            });

        if res_tx
            .send(GeminiWorkerResponse {
                original_prompt,
                allow_local_fallback,
                result: outcome,
            })
            .is_err()
        {
            break;
        }
    }
}

fn execute_tool_call(
    call: WatsonToolCall,
    holo: &mut HoloState,
    vision: &mut VisionState,
    watson: &mut WatsonState,
    memory: &mut MemoryState,
    omnicron: &mut OmnicronState,
    inspector: &mut SceneInspectorState,
) -> (String, String, LogTone, bool) {
    match call {
        WatsonToolCall::Explode { factor } => {
            holo.set_explode(factor);
            let pct = (factor * 100.0).round() as u32;
            let reply = if pct == 0 {
                "ประกอบชิ้นส่วนกลับแล้วครับ".to_string()
            } else {
                format!("แยกชิ้นส่วน {pct} เปอร์เซ็นต์ครับ")
            };
            ("holo.explode".to_string(), reply, LogTone::Tool, false)
        }
        WatsonToolCall::Collapse => {
            holo.set_explode(0.0);
            (
                "holo.collapse".to_string(),
                "ประกอบชิ้นส่วนกลับแล้วครับ".to_string(),
                LogTone::Tool,
                false,
            )
        }
        WatsonToolCall::Reset => {
            holo.reset_pose();
            omnicron.unfocus_card();
            inspector.clear_selection();
            (
                "holo.reset".to_string(),
                "รีเซ็ตมุมมองกลับค่าเริ่มต้นแล้วครับ".to_string(),
                LogTone::Tool,
                false,
            )
        }
        WatsonToolCall::SetOpticsMode { mode } => {
            holo.optics_mode = mode;
            let (tool, reply) = match mode {
                OpticsMode::Monitor => ("optics.monitor", "สลับเป็นโหมดจอมอนิเตอร์แล้วครับ"),
                OpticsMode::PeppersGhost => {
                    ("optics.peppers_ghost", "สลับเป็นโหมดเพปเปอร์โกสต์แล้วครับ")
                }
            };
            (tool.to_string(), reply.to_string(), LogTone::Tool, false)
        }
        WatsonToolCall::SetMotionPause { paused } => {
            holo.motion_paused = paused;
            if paused {
                holo.angular_velocity = Vec2::ZERO;
            }
            let reply = if paused {
                "หยุดการหมุนโฮโลแกรมชั่วคราวแล้วครับ"
            } else {
                "เปิดการหมุนโฮโลแกรมต่อแล้วครับ"
            };
            (
                "holo.motion".to_string(),
                reply.to_string(),
                LogTone::Tool,
                false,
            )
        }
        WatsonToolCall::TogglePreview { visible } => {
            vision.preview_visible = visible;
            let reply = if visible {
                "เปิดหน้าต่างภาพกล้องแล้วครับ"
            } else {
                "ปิดหน้าต่างภาพกล้องแล้วครับ"
            };
            (
                "vision.preview".to_string(),
                reply.to_string(),
                LogTone::Tool,
                false,
            )
        }
        WatsonToolCall::RecenterHead => {
            vision.recenter_head();
            holo.set_head_offset(Vec3::ZERO);
            (
                "vision.recenter".to_string(),
                "ตั้งศูนย์ตำแหน่งศีรษะใหม่แล้วครับ".to_string(),
                LogTone::Tool,
                false,
            )
        }
        WatsonToolCall::RememberFact { fact } => match memory.remember(&fact) {
            Ok(Some(_)) => (
                "memory.remember".to_string(),
                format!("บันทึกความจำไว้แล้วครับ: {fact}"),
                LogTone::Tool,
                false,
            ),
            Ok(None) => (
                "memory.remember".to_string(),
                "ความจำนี้ถูกบันทึกไว้อยู่แล้วครับ".to_string(),
                LogTone::Info,
                false,
            ),
            Err(err) => (
                "memory.error".to_string(),
                format!("บันทึกความจำไม่สำเร็จ: {err}"),
                LogTone::Error,
                false,
            ),
        },
        WatsonToolCall::ForgetFact { keyword } => match memory.forget_by_keyword(&keyword) {
            Ok(0) => (
                "memory.forget".to_string(),
                format!("ไม่พบความจำที่เกี่ยวกับ {keyword} ครับ"),
                LogTone::Info,
                false,
            ),
            Ok(n) => (
                "memory.forget".to_string(),
                format!("ลบความจำที่เกี่ยวกับ {keyword} ออก {n} รายการครับ"),
                LogTone::Tool,
                false,
            ),
            Err(err) => (
                "memory.error".to_string(),
                format!("ลบความจำไม่สำเร็จ: {err}"),
                LogTone::Error,
                false,
            ),
        },
        WatsonToolCall::SummonVaultItems { query, limit } => {
            omnicron.request_summon(query.clone(), limit);
            let reply = match &query {
                Some(q) => format!("กำลังดึงไฟล์ที่เกี่ยวกับ {q} จากคลังขึ้นมาแสดงครับ"),
                None => "กำลังเรียกแผ่นโฮโลแกรมจากคลังขึ้นมาแสดงครับ".to_string(),
            };
            ("vault.summon".to_string(), reply, LogTone::Tool, false)
        }
        WatsonToolCall::FocusHologram { index } => match omnicron.focus_card(index) {
            Ok(msg) => ("vault.focus".to_string(), msg, LogTone::Tool, false),
            Err(msg) => ("vault.focus".to_string(), msg, LogTone::Info, false),
        },
        WatsonToolCall::ClearHolograms => {
            omnicron.clear_holograms();
            (
                "vault.clear".to_string(),
                "เก็บแผ่นโฮโลแกรมทั้งหมดแล้วครับ".to_string(),
                LogTone::Tool,
                false,
            )
        }
        WatsonToolCall::SaveVaultNote {
            title,
            content,
            tags,
        } => {
            if omnicron.request_save_note(title.clone(), content, tags) {
                (
                    "vault.save_note".to_string(),
                    format!("กำลังบันทึกโน้ต '{}' ลงคลังให้ครับ", title),
                    LogTone::Tool,
                    false,
                )
            } else {
                (
                    "vault.save_note".to_string(),
                    "ไม่สามารถส่งคำสั่งบันทึกโน้ตไปยังคลังได้ครับ".to_string(),
                    LogTone::Error,
                    false,
                )
            }
        }
        WatsonToolCall::SetZoom { level } => {
            let clamped = level.clamp(ZOOM_MIN, ZOOM_MAX);
            holo.set_zoom(clamped);
            (
                "holo.zoom".to_string(),
                format!("ปรับระยะซูมเป็น {:.2} เท่าแล้วครับ", clamped),
                LogTone::Tool,
                false,
            )
        }
        WatsonToolCall::SetLayerVisibility { layer, visible } => {
            match inspector.set_layer_by_name(&layer, visible) {
                Ok(msg) => ("scene.layer".to_string(), msg, LogTone::Tool, false),
                Err(msg) => ("scene.layer".to_string(), msg, LogTone::Error, false),
            }
        }
        WatsonToolCall::InspectPart { part_name } => {
            match inspector.inspect_part_by_name(&part_name) {
                Ok(msg) => ("scene.part".to_string(), msg, LogTone::Tool, false),
                Err(msg) => ("scene.part".to_string(), msg, LogTone::Error, false),
            }
        }
        WatsonToolCall::LaunchApp { app_name } => match execute_launch_app(&app_name) {
            Ok(msg) => ("desktop.launch".to_string(), msg, LogTone::Tool, false),
            Err(msg) => ("desktop.launch".to_string(), msg, LogTone::Error, false),
        },
        WatsonToolCall::SetSystemVolume { percent, mute } => {
            match execute_system_volume(percent, mute) {
                Ok(msg) => ("desktop.volume".to_string(), msg, LogTone::Tool, false),
                Err(msg) => ("desktop.volume".to_string(), msg, LogTone::Error, false),
            }
        }
        WatsonToolCall::SwitchWorkspace { target } => match execute_switch_workspace(&target) {
            Ok(msg) => ("desktop.workspace".to_string(), msg, LogTone::Tool, false),
            Err(msg) => ("desktop.workspace".to_string(), msg, LogTone::Error, false),
        },
        WatsonToolCall::SetState { state } => {
            watson.status = state;
            (
                "watson.state".to_string(),
                format!("ตั้งสถานะ WATSON เป็น {} แล้วครับ", state.label()),
                LogTone::Tool,
                true,
            )
        }
        WatsonToolCall::Help => (
            "watson.help".to_string(),
            "Local commands: explode [0..1], collapse, reset, zoom <0.4..2.5>, summon [query], focus <1..6|0>, clear_holo, save_note <title> | <content>, layer <name|all> on|off, inspect <part|none>, launch <app>, volume <0..100|mute|unmute>, workspace <next|prev|1..4>, mode:peppers_ghost, mode:monitor, pause, resume, preview:on|off, recenter, remember <fact>, forget <keyword>.".to_string(),
            LogTone::Info,
            false,
        ),
        WatsonToolCall::Unknown { raw } => (
            "watson.unrecognized".to_string(),
            format!(
                "ไม่รู้จักคำสั่ง '{}' ลองใช้ explode, zoom, summon, save_note, launch, volume, workspace, reset หรือตั้ง GEMINI_API_KEY",
                raw
            ),
            LogTone::Error,
            false,
        ),
    }
}

pub struct WatsonPlugin;

impl Plugin for WatsonPlugin {
    fn build(&self, app: &mut App) {
        let mut state = WatsonState::default();

        if let Some(config) = load_gemini_config() {
            let model_name = config.model.clone();
            let (req_tx, req_rx) = mpsc::channel::<GeminiWorkerRequest>();
            let (res_tx, res_rx) = mpsc::channel::<GeminiWorkerResponse>();

            if thread::Builder::new()
                .name("sherlock-watson-gemini".to_string())
                .spawn(move || gemini_worker_loop(config, req_rx, res_tx))
                .is_ok()
            {
                state.gemini_model = Some(model_name);
                state.worker_tx = Some(Mutex::new(req_tx));
                state.worker_rx = Some(Mutex::new(res_rx));
            }
        }

        app.insert_resource(state)
            .add_message::<WatsonPromptMessage>()
            .add_message::<WatsonAudioMessage>()
            .add_systems(
                Update,
                (
                    process_watson_prompts,
                    process_watson_audio,
                    poll_gemini_responses,
                    tick_watson_idle_timer,
                )
                    .chain(),
            );
    }
}

#[allow(clippy::too_many_arguments)]
fn process_watson_prompts(
    mut prompts: MessageReader<WatsonPromptMessage>,
    mut watson: ResMut<WatsonState>,
    mut holo: ResMut<HoloState>,
    mut vision: ResMut<VisionState>,
    mut memory: ResMut<MemoryState>,
    mut omnicron: ResMut<OmnicronState>,
    mut inspector: ResMut<SceneInspectorState>,
    audio: Res<AudioState>,
) {
    for prompt in prompts.read() {
        let raw = prompt.text.trim();
        if raw.is_empty() {
            continue;
        }

        watson.push_log("YOU", raw.to_string(), LogTone::User);

        let sent_to_gemini = if let Some(tx_lock) = &watson.worker_tx {
            let req = GeminiWorkerRequest {
                input: GeminiInput::Text(raw.to_string()),
                history: watson.history.clone(),
                system_instruction: memory.build_system_instruction(),
                hologram_context: omnicron.focused_context(),
            };
            tx_lock
                .lock()
                .ok()
                .map(|tx| tx.send(req).is_ok())
                .unwrap_or(false)
        } else {
            false
        };

        if sent_to_gemini {
            watson.pending_requests += 1;
            watson.status = WatsonStatus::Listening;
            watson.idle_countdown = None;
            continue;
        }

        dispatch_local_command(
            raw,
            &mut watson,
            &mut holo,
            &mut vision,
            &mut memory,
            &mut omnicron,
            &mut inspector,
            &audio,
        );
    }
}

fn process_watson_audio(
    mut audio_msgs: MessageReader<WatsonAudioMessage>,
    mut watson: ResMut<WatsonState>,
    memory: Res<MemoryState>,
    omnicron: Res<OmnicronState>,
    audio: Res<AudioState>,
) {
    for msg in audio_msgs.read() {
        if msg.wav_bytes.is_empty() {
            continue;
        }

        watson.push_log(
            "YOU",
            format!(
                "[Voice {:.1}s | {} @ {} Hz]",
                msg.duration_secs, msg.device_name, msg.sample_rate
            ),
            LogTone::User,
        );

        let sent_to_gemini = if let Some(tx_lock) = &watson.worker_tx {
            let req = GeminiWorkerRequest {
                input: GeminiInput::Audio {
                    wav_bytes: msg.wav_bytes.clone(),
                    duration_secs: msg.duration_secs,
                },
                history: watson.history.clone(),
                system_instruction: memory.build_system_instruction(),
                hologram_context: omnicron.focused_context(),
            };
            tx_lock
                .lock()
                .ok()
                .map(|tx| tx.send(req).is_ok())
                .unwrap_or(false)
        } else {
            false
        };

        if sent_to_gemini {
            watson.pending_requests += 1;
            watson.status = WatsonStatus::Listening;
            watson.idle_countdown = None;
            audio.play_instant_ack();
        } else {
            watson.status = WatsonStatus::Idle;
            watson.idle_countdown = None;
            watson.push_log(
                "VOICE",
                "Voice input requires GEMINI_API_KEY in .env (currently WATSON: LOCAL).",
                LogTone::Error,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_local_command(
    raw: &str,
    watson: &mut WatsonState,
    holo: &mut HoloState,
    vision: &mut VisionState,
    memory: &mut MemoryState,
    omnicron: &mut OmnicronState,
    inspector: &mut SceneInspectorState,
    audio: &AudioState,
) {
    let call = parse_command(raw);
    let is_unknown = matches!(call, WatsonToolCall::Unknown { .. });
    let (tool, reply, tone, hold_state) =
        execute_tool_call(call, holo, vision, watson, memory, omnicron, inspector);

    watson.last_tool = Some(tool.clone());
    if hold_state {
        watson.idle_countdown = None;
    } else {
        watson.status = if is_unknown {
            WatsonStatus::Listening
        } else {
            WatsonStatus::Speaking
        };
        watson.idle_countdown = Some(Timer::from_seconds(1.8, TimerMode::Once));
    }
    if tone != LogTone::Error {
        audio.speak(&reply);
    }
    watson.push_log(format!("WATSON:{tool}"), reply, tone);
}

#[allow(clippy::too_many_arguments)]
fn poll_gemini_responses(
    mut watson: ResMut<WatsonState>,
    mut holo: ResMut<HoloState>,
    mut vision: ResMut<VisionState>,
    mut memory: ResMut<MemoryState>,
    mut omnicron: ResMut<OmnicronState>,
    mut inspector: ResMut<SceneInspectorState>,
    audio: Res<AudioState>,
) {
    let mut responses = Vec::new();
    if let Some(rx_lock) = &watson.worker_rx {
        if let Ok(rx) = rx_lock.lock() {
            while let Ok(resp) = rx.try_recv() {
                responses.push(resp);
            }
        }
    }

    for resp in responses {
        watson.pending_requests = watson.pending_requests.saturating_sub(1);
        match resp.result {
            Ok(parsed) => {
                let mut tool_summaries = Vec::new();
                for call in parsed.tool_calls {
                    let (tool, summary, tone, _) = execute_tool_call(
                        call,
                        &mut holo,
                        &mut vision,
                        &mut watson,
                        &mut memory,
                        &mut omnicron,
                        &mut inspector,
                    );
                    watson.last_tool = Some(tool.clone());
                    watson.push_log(format!("TOOL:{tool}"), summary.clone(), tone);
                    tool_summaries.push(summary);
                }

                let cleaned_model_text = parsed
                    .text
                    .map(|t| trim_chatbot_fluff(&t))
                    .filter(|t| !t.is_empty());
                let has_model_text = cleaned_model_text.is_some();
                let reply_text = cleaned_model_text.unwrap_or_else(|| {
                    if tool_summaries.is_empty() {
                        "รับทราบครับ".to_string()
                    } else {
                        tool_summaries.join(" ")
                    }
                });

                if tool_summaries.is_empty() || has_model_text {
                    watson.push_log("WATSON", reply_text.clone(), LogTone::Info);
                }
                audio.speak(&reply_text);
                watson.record_turn(resp.original_prompt, reply_text);
                watson.status = WatsonStatus::Speaking;
                watson.idle_countdown = Some(Timer::from_seconds(2.0, TimerMode::Once));
            }
            Err(err) => {
                watson.push_log("GEMINI ERR", err, LogTone::Error);
                // If Gemini is offline and the text matches a local command, run local fallback.
                if resp.allow_local_fallback {
                    let fallback_call = parse_command(&resp.original_prompt);
                    if !matches!(fallback_call, WatsonToolCall::Unknown { .. }) {
                        dispatch_local_command(
                            &resp.original_prompt,
                            &mut watson,
                            &mut holo,
                            &mut vision,
                            &mut memory,
                            &mut omnicron,
                            &mut inspector,
                            &audio,
                        );
                        continue;
                    }
                }
                watson.status = WatsonStatus::Idle;
                watson.idle_countdown = None;
            }
        }
    }
}

fn tick_watson_idle_timer(time: Res<Time>, mut watson: ResMut<WatsonState>) {
    let finished = match watson.idle_countdown.as_mut() {
        Some(timer) => {
            timer.tick(time.delta());
            timer.is_finished()
        }
        None => false,
    };

    if finished {
        watson.idle_countdown = None;
        watson.status = WatsonStatus::Idle;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::DEFAULT_PERSONA_TEXT;

    #[test]
    fn parses_core_holo_commands() {
        assert_eq!(
            parse_command("explode"),
            WatsonToolCall::Explode { factor: 1.0 }
        );
        assert_eq!(
            parse_command("explode 0.65"),
            WatsonToolCall::Explode { factor: 0.65 }
        );
        assert_eq!(parse_command("collapse"), WatsonToolCall::Collapse);
        assert_eq!(parse_command("RESET"), WatsonToolCall::Reset);
        assert_eq!(
            parse_command("mode:peppers_ghost"),
            WatsonToolCall::SetOpticsMode {
                mode: OpticsMode::PeppersGhost
            }
        );
        assert_eq!(
            parse_command("mode:monitor"),
            WatsonToolCall::SetOpticsMode {
                mode: OpticsMode::Monitor
            }
        );
        assert_eq!(
            parse_command("remember ชอบสีทอง"),
            WatsonToolCall::RememberFact {
                fact: "ชอบสีทอง".to_string()
            }
        );
        assert_eq!(
            parse_command("forget สีทอง"),
            WatsonToolCall::ForgetFact {
                keyword: "สีทอง".to_string()
            }
        );
    }

    #[test]
    fn clamps_explode_factor() {
        assert_eq!(
            parse_command("explode 3.5"),
            WatsonToolCall::Explode { factor: 1.0 }
        );
        assert_eq!(
            parse_command("explode:-0.25"),
            WatsonToolCall::Explode { factor: 0.0 }
        );
    }

    #[test]
    fn parses_dotenv_lines_with_quotes_and_comments() {
        assert_eq!(DEFAULT_GEMINI_MODEL, "gemini-3.5-flash-lite");
        let sample = r#"
            # Comment line
            GEMINI_API_KEY="AIzaTestKey123"
            export GEMINI_MODEL='gemini-3.5-flash-lite'
        "#;
        let parsed = parse_dotenv_content(sample);
        assert_eq!(
            parsed,
            vec![
                ("GEMINI_API_KEY".to_string(), "AIzaTestKey123".to_string()),
                (
                    "GEMINI_MODEL".to_string(),
                    "gemini-3.5-flash-lite".to_string()
                ),
            ]
        );
    }

    #[test]
    fn builds_gemini_audio_inline_data_payload_with_base64_wav() {
        let normalized = crate::audio::normalize_and_gate_audio(
            &[0.0, 0.05, -0.05, 0.1],
            crate::audio::TARGET_SAMPLE_RATE,
        );
        let wav = crate::audio::encode_pcm16_wav(&normalized, crate::audio::TARGET_SAMPLE_RATE);
        let history = vec![("hello".to_string(), "ready".to_string())];
        let payload = build_gemini_audio_payload(&wav, &history, DEFAULT_PERSONA_TEXT, None);

        let contents = payload["contents"]
            .as_array()
            .expect("contents must be an array");
        assert_eq!(contents.len(), 3);

        let sys_text = payload["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .expect("systemInstruction text");
        assert!(sys_text.contains("WATSON"));

        let audio_part = &contents[2]["parts"][0]["inlineData"];
        assert_eq!(audio_part["mimeType"].as_str(), Some("audio/wav"));
        let b64 = audio_part["data"]
            .as_str()
            .expect("inlineData.data must be base64 string");
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("valid base64");
        assert_eq!(decoded, wav);
        assert_eq!(&decoded[0..4], b"RIFF");
        assert_eq!(&decoded[8..12], b"WAVE");

        let decls = payload["tools"][0]["functionDeclarations"]
            .as_array()
            .expect("functionDeclarations array");
        assert_eq!(decls.len(), 18);
    }

    #[test]
    fn builds_hologram_context_payload_for_note_and_inline_image() {
        let note_ctx = HologramFocusContext {
            index: 2,
            title: "Architecture Spec".to_string(),
            kind: crate::omnicron::VaultItemKind::Note,
            source_label: "LOCAL VAULT".to_string(),
            text_body: "SHERLOCK uses pure native Rust with Bevy.".to_string(),
            inline_media: None,
        };
        let text_payload = build_gemini_payload(
            "สรุปเอกสารนี้ให้หน่อย",
            &[],
            DEFAULT_PERSONA_TEXT,
            Some(&note_ctx),
        );
        let parts = text_payload["contents"][0]["parts"]
            .as_array()
            .expect("user parts");
        assert_eq!(parts.len(), 2);
        let ctx_text = parts[0]["text"].as_str().expect("context text part");
        assert!(ctx_text.contains("FOCUSED HOLOGRAM #2"));
        assert!(ctx_text.contains("Architecture Spec"));
        assert!(ctx_text.contains("pure native Rust"));
        assert_eq!(parts[1]["text"].as_str(), Some("สรุปเอกสารนี้ให้หน่อย"));

        let fake_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x01, 0x02];
        let img_ctx = HologramFocusContext {
            index: 1,
            title: "Diagram.png".to_string(),
            kind: crate::omnicron::VaultItemKind::Image,
            source_label: "01 OMNICRON (:3005)".to_string(),
            text_body: String::new(),
            inline_media: Some(crate::omnicron::HologramInlineMedia {
                mime_type: "image/png".to_string(),
                bytes: fake_png.clone(),
            }),
        };
        let img_payload = build_gemini_payload(
            "ในรูปนี้มีอะไรบ้าง",
            &[],
            DEFAULT_PERSONA_TEXT,
            Some(&img_ctx),
        );
        let img_parts = img_payload["contents"][0]["parts"]
            .as_array()
            .expect("multimodal parts");
        assert_eq!(img_parts.len(), 3);
        assert_eq!(
            img_parts[1]["inlineData"]["mimeType"].as_str(),
            Some("image/png")
        );
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(img_parts[1]["inlineData"]["data"].as_str().unwrap())
            .expect("valid base64 image");
        assert_eq!(decoded, fake_png);

        // Voice payload also carries both focused image inlineData and audio/wav inlineData.
        let audio_payload =
            build_gemini_audio_payload(b"RIFFtestWAVE", &[], DEFAULT_PERSONA_TEXT, Some(&img_ctx));
        let audio_parts = audio_payload["contents"][0]["parts"]
            .as_array()
            .expect("audio multimodal parts");
        assert_eq!(audio_parts.len(), 4);
        assert_eq!(
            audio_parts[1]["inlineData"]["mimeType"].as_str(),
            Some("image/png")
        );
        assert_eq!(
            audio_parts[2]["inlineData"]["mimeType"].as_str(),
            Some("audio/wav")
        );
    }

    #[test]
    fn launch_app_whitelist_allows_known_apps_and_blocks_shell_injection() {
        for (input, expected_bin) in [
            ("code", "code"),
            ("VSCode", "code"),
            ("firefox", "firefox"),
            ("google-chrome", "google-chrome"),
            ("chrome", "google-chrome"),
            ("nemo", "nemo"),
            ("guake", "guake"),
            ("gnome-terminal", "gnome-terminal"),
            ("spotify", "spotify"),
        ] {
            let resolved = resolve_whitelisted_app(input)
                .unwrap_or_else(|| panic!("expected whitelist to allow {input}"));
            assert_eq!(resolved.0, expected_bin);
        }

        for blocked in [
            "",
            "sh",
            "bash",
            "/bin/sh",
            "rm -rf /",
            "code; ls",
            "firefox && id",
            "code | cat",
            "$(whoami)",
            "../code",
            "curl",
            "python3",
        ] {
            assert!(
                resolve_whitelisted_app(blocked).is_none(),
                "whitelist must reject '{blocked}'"
            );
            assert!(
                execute_launch_app(blocked).is_err(),
                "execute_launch_app must reject '{blocked}'"
            );
        }
    }

    #[test]
    fn parses_new_phase_4_tools_and_workspace_targets() {
        let sample = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "save_vault_note",
                                "args": {
                                    "title": "ไอเดีย SHERLOCK",
                                    "content": "เพิ่มระบบ Telemetry บนแกนกลาง",
                                    "tags": ["sherlock", "v4"]
                                }
                            }
                        },
                        { "functionCall": { "name": "launch_app", "args": { "app_name": "code" } } },
                        { "functionCall": { "name": "set_system_volume", "args": { "percent": 135, "mute": false } } },
                        { "functionCall": { "name": "switch_workspace", "args": { "target": "next" } } }
                    ]
                }
            }]
        });

        let parsed = parse_gemini_response(&sample).expect("parse phase 4.2/4.3 tools");
        assert_eq!(
            parsed.tool_calls,
            vec![
                WatsonToolCall::SaveVaultNote {
                    title: "ไอเดีย SHERLOCK".to_string(),
                    content: "เพิ่มระบบ Telemetry บนแกนกลาง".to_string(),
                    tags: vec!["sherlock".to_string(), "v4".to_string()],
                },
                WatsonToolCall::LaunchApp {
                    app_name: "code".to_string(),
                },
                WatsonToolCall::SetSystemVolume {
                    percent: Some(100),
                    mute: Some(false),
                },
                WatsonToolCall::SwitchWorkspace {
                    target: "next".to_string(),
                },
            ]
        );

        assert_eq!(parse_workspace_target("next"), Some(WorkspaceTarget::Next));
        assert_eq!(parse_workspace_target("prev"), Some(WorkspaceTarget::Prev));
        assert_eq!(parse_workspace_target("1"), Some(WorkspaceTarget::Index(1)));
        assert_eq!(parse_workspace_target("4"), Some(WorkspaceTarget::Index(4)));
        assert_eq!(parse_workspace_target("0"), None);
        assert_eq!(parse_workspace_target("5"), None);
        assert_eq!(parse_workspace_target("1; rm -rf /"), None);

        assert_eq!(
            parse_command("launch firefox"),
            WatsonToolCall::LaunchApp {
                app_name: "firefox".to_string(),
            }
        );
        assert_eq!(
            parse_command("volume 65%"),
            WatsonToolCall::SetSystemVolume {
                percent: Some(65),
                mute: None,
            }
        );
        assert_eq!(
            parse_command("volume mute"),
            WatsonToolCall::SetSystemVolume {
                percent: None,
                mute: Some(true),
            }
        );
        assert_eq!(
            parse_command("workspace 2"),
            WatsonToolCall::SwitchWorkspace {
                target: "2".to_string(),
            }
        );
    }

    #[test]
    fn parses_gemini_function_calls_and_reply_text() {
        let sample = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "functionCall": { "name": "set_explode", "args": { "factor": 0.75 } } },
                        { "functionCall": { "name": "set_optics_mode", "args": { "mode": "peppers_ghost" } } },
                        { "functionCall": { "name": "set_motion_pause", "args": { "paused": true } } },
                        { "functionCall": { "name": "toggle_preview", "args": { "visible": false } } },
                        { "functionCall": { "name": "recenter_head", "args": {} } },
                        { "functionCall": { "name": "reset_view", "args": {} } },
                        { "functionCall": { "name": "remember_fact", "args": { "fact": "ชื่อผู้ใช้งานคือ Sintrea" } } },
                        { "functionCall": { "name": "forget_fact", "args": { "keyword": "ชั่วคราว" } } },
                        { "functionCall": { "name": "summon_vault_items", "args": { "query": "บทที่ 5", "limit": 4 } } },
                        { "functionCall": { "name": "focus_hologram", "args": { "index": 2 } } },
                        { "functionCall": { "name": "clear_holograms", "args": {} } },
                        { "functionCall": { "name": "set_zoom", "args": { "level": 1.85 } } },
                        { "functionCall": { "name": "set_layer_visibility", "args": { "layer": "outer_rings", "visible": false } } },
                        { "functionCall": { "name": "inspect_part", "args": { "part_name": "caliper_array" } } },
                        { "text": "แยกชิ้นส่วน Astrolabe 75% และบันทึกความจำให้แล้วครับ" }
                    ]
                }
            }]
        });

        let parsed = parse_gemini_response(&sample).expect("expected valid Gemini reply");
        assert_eq!(
            parsed.text.as_deref(),
            Some("แยกชิ้นส่วน Astrolabe 75% และบันทึกความจำให้แล้วครับ")
        );
        assert_eq!(
            parsed.tool_calls,
            vec![
                WatsonToolCall::Explode { factor: 0.75 },
                WatsonToolCall::SetOpticsMode {
                    mode: OpticsMode::PeppersGhost
                },
                WatsonToolCall::SetMotionPause { paused: true },
                WatsonToolCall::TogglePreview { visible: false },
                WatsonToolCall::RecenterHead,
                WatsonToolCall::Reset,
                WatsonToolCall::RememberFact {
                    fact: "ชื่อผู้ใช้งานคือ Sintrea".to_string()
                },
                WatsonToolCall::ForgetFact {
                    keyword: "ชั่วคราว".to_string()
                },
                WatsonToolCall::SummonVaultItems {
                    query: Some("บทที่ 5".to_string()),
                    limit: Some(4),
                },
                WatsonToolCall::FocusHologram { index: 2 },
                WatsonToolCall::ClearHolograms,
                WatsonToolCall::SetZoom { level: 1.85 },
                WatsonToolCall::SetLayerVisibility {
                    layer: "outer_rings".to_string(),
                    visible: false,
                },
                WatsonToolCall::InspectPart {
                    part_name: "caliper_array".to_string(),
                },
            ]
        );

        assert_eq!(parse_command("zoom 2.0"), WatsonToolCall::SetZoom { level: 2.0 });
        assert_eq!(
            parse_command("summon pascal"),
            WatsonToolCall::SummonVaultItems {
                query: Some("pascal".to_string()),
                limit: None,
            }
        );
        assert_eq!(parse_command("focus 3"), WatsonToolCall::FocusHologram { index: 3 });
        assert_eq!(parse_command("clear_holo"), WatsonToolCall::ClearHolograms);
        assert_eq!(
            parse_command("layer outer_rings off"),
            WatsonToolCall::SetLayerVisibility {
                layer: "outer_rings".to_string(),
                visible: false,
            }
        );
        assert_eq!(
            parse_command("inspect watson_core"),
            WatsonToolCall::InspectPart {
                part_name: "watson_core".to_string(),
            }
        );
    }

    #[test]
    fn handles_gemini_api_error_payload_cleanly() {
        let err_json = json!({
            "error": {
                "code": 401,
                "message": "API key not valid."
            }
        });
        let err = parse_gemini_response(&err_json).expect_err("expected API error");
        assert_eq!(err, "API key not valid.");
    }

    #[test]
    fn builds_multi_turn_contents_payload_preserving_order_and_roles() {
        let mut state = WatsonState::default();
        for i in 1..=12 {
            state.record_turn(format!("คำถาม {i}"), format!("คำตอบ {i}"));
        }
        assert_eq!(state.history_turns(), MAX_CONVERSATION_TURNS);
        assert_eq!(state.history[0].0, "คำถาม 3");
        assert_eq!(state.history[9].0, "คำถาม 12");

        let payload =
            build_gemini_payload("คำถามต่อเนื่อง", &state.history, DEFAULT_PERSONA_TEXT, None);
        let contents = payload["contents"]
            .as_array()
            .expect("contents must be an array");
        assert_eq!(contents.len(), MAX_CONVERSATION_TURNS * 2 + 1);
        assert_eq!(contents[0]["role"].as_str(), Some("user"));
        assert_eq!(contents[0]["parts"][0]["text"].as_str(), Some("คำถาม 3"));
        assert_eq!(contents[1]["role"].as_str(), Some("model"));
        assert_eq!(contents[1]["parts"][0]["text"].as_str(), Some("คำตอบ 3"));
        assert_eq!(contents[20]["role"].as_str(), Some("user"));
        assert_eq!(
            contents[20]["parts"][0]["text"].as_str(),
            Some("คำถามต่อเนื่อง")
        );

        state.clear_chat();
        assert_eq!(state.history_turns(), 0);
        assert!(state.log.is_empty());
    }

    #[test]
    fn strips_trailing_chatbot_fluff_phrases() {
        assert_eq!(
            trim_chatbot_fluff(
                "แยกชิ้นส่วน 70 เปอร์เซ็นต์ครับ มีเรื่องอะไรให้ผมช่วยดูแลเพิ่มเติมไหมครับ?"
            ),
            "แยกชิ้นส่วน 70 เปอร์เซ็นต์ครับ"
        );
        assert_eq!(
            trim_chatbot_fluff(
                "Rust ใช้ระบบ Ownership จัดการหน่วยความจำโดยไม่ต้องใช้ GC ครับ หากสงสัยถามได้เลยครับ ยินดีครับ"
            ),
            "Rust ใช้ระบบ Ownership จัดการหน่วยความจำโดยไม่ต้องใช้ GC ครับ"
        );
        assert_eq!(
            trim_chatbot_fluff("Exploded to 70%. Let me know if you need anything else!"),
            "Exploded to 70%."
        );
        // Never collapse a standalone short reply to an empty string.
        assert_eq!(trim_chatbot_fluff("ยินดีครับ"), "ยินดีครับ");
    }
}
