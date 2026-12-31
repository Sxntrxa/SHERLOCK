use crate::optics::{HoloState, OpticsMode};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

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
    SetState { state: WatsonStatus },
    Help,
    Unknown { raw: String },
}

#[derive(Message, Debug, Clone)]
pub struct WatsonPromptMessage {
    pub text: String,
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

#[derive(Resource, Debug)]
pub struct WatsonState {
    pub status: WatsonStatus,
    pub last_tool: Option<String>,
    pub log: Vec<LogEntry>,
    idle_countdown: Option<Timer>,
}

impl Default for WatsonState {
    fn default() -> Self {
        Self {
            status: WatsonStatus::Idle,
            last_tool: None,
            log: Vec::new(),
            idle_countdown: None,
        }
    }
}

impl WatsonState {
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

    match lower.as_str() {
        "collapse" | "assemble" | "close" => WatsonToolCall::Collapse,
        "reset" | "center" | "home" => WatsonToolCall::Reset,
        "mode:peppers_ghost" | "mode:ghost" | "peppers_ghost" | "ghost" => {
            WatsonToolCall::SetOpticsMode {
                mode: OpticsMode::PeppersGhost,
            }
        }
        "mode:monitor" | "monitor" => WatsonToolCall::SetOpticsMode {
            mode: OpticsMode::Monitor,
        },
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

pub struct WatsonPlugin;

impl Plugin for WatsonPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WatsonState>()
            .add_message::<WatsonPromptMessage>()
            .add_systems(Update, (process_watson_prompts, tick_watson_idle_timer).chain());
    }
}

fn process_watson_prompts(
    mut prompts: MessageReader<WatsonPromptMessage>,
    mut watson: ResMut<WatsonState>,
    mut holo: ResMut<HoloState>,
) {
    for prompt in prompts.read() {
        let raw = prompt.text.trim();
        if raw.is_empty() {
            continue;
        }

        watson.push_log("YOU", raw.to_string(), LogTone::User);
        let call = parse_command(raw);

        match call {
            WatsonToolCall::Explode { factor } => {
                holo.set_explode(factor);
                watson.last_tool = Some("holo.explode".to_string());
                watson.status = WatsonStatus::Speaking;
                watson.idle_countdown = Some(Timer::from_seconds(1.8, TimerMode::Once));
                watson.push_log(
                    "WATSON:holo.explode",
                    format!(
                        "Expanding astrolabe assembly to {}%.",
                        (factor * 100.0).round() as u32
                    ),
                    LogTone::Tool,
                );
            }
            WatsonToolCall::Collapse => {
                holo.set_explode(0.0);
                watson.last_tool = Some("holo.collapse".to_string());
                watson.status = WatsonStatus::Speaking;
                watson.idle_countdown = Some(Timer::from_seconds(1.8, TimerMode::Once));
                watson.push_log(
                    "WATSON:holo.collapse",
                    "Reassembling astrolabe shells to nominal geometry.",
                    LogTone::Tool,
                );
            }
            WatsonToolCall::Reset => {
                holo.reset_pose();
                watson.last_tool = Some("holo.reset".to_string());
                watson.status = WatsonStatus::Speaking;
                watson.idle_countdown = Some(Timer::from_seconds(1.8, TimerMode::Once));
                watson.push_log(
                    "WATSON:holo.reset",
                    "Resetting rotation, explode factor, and projection origin.",
                    LogTone::Tool,
                );
            }
            WatsonToolCall::SetOpticsMode { mode } => {
                holo.optics_mode = mode;
                let (tool, reply) = match mode {
                    OpticsMode::Monitor => ("optics.monitor", "Switched optics to Monitor Mode."),
                    OpticsMode::PeppersGhost => (
                        "optics.peppers_ghost",
                        "Switched optics to Pepper's Ghost Mode (press Esc or P to exit).",
                    ),
                };
                watson.last_tool = Some(tool.to_string());
                watson.status = WatsonStatus::Speaking;
                watson.idle_countdown = Some(Timer::from_seconds(1.8, TimerMode::Once));
                watson.push_log(format!("WATSON:{tool}"), reply, LogTone::Tool);
            }
            WatsonToolCall::SetState { state } => {
                watson.status = state;
                watson.last_tool = Some("watson.state".to_string());
                watson.idle_countdown = None;
                watson.push_log(
                    "WATSON:state",
                    format!("WATSON core state locked to {}.", state.label()),
                    LogTone::Tool,
                );
            }
            WatsonToolCall::Help => {
                watson.last_tool = Some("watson.help".to_string());
                watson.status = WatsonStatus::Speaking;
                watson.idle_countdown = Some(Timer::from_seconds(1.8, TimerMode::Once));
                watson.push_log(
                    "WATSON:help",
                    "Commands: explode [0..1], collapse, reset, mode:peppers_ghost, mode:monitor, state:idle|listening|speaking.",
                    LogTone::Info,
                );
            }
            WatsonToolCall::Unknown { raw } => {
                watson.last_tool = Some("watson.unrecognized".to_string());
                watson.status = WatsonStatus::Listening;
                watson.idle_countdown = Some(Timer::from_seconds(1.5, TimerMode::Once));
                watson.push_log(
                    "WATSON",
                    format!(
                        "Unrecognized command '{}'. Try: explode, collapse, reset, mode:peppers_ghost, mode:monitor.",
                        raw
                    ),
                    LogTone::Error,
                );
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
}
