use crate::health::{OmnicronHealth, OmnicronLinkStatus};
use crate::optics::{HoloState, OpticsMode};
use crate::vision::{ActiveGesture, VisionState, VisionStatus};
use crate::watson::{LogTone, WatsonPromptMessage, WatsonState, WatsonStatus};
use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts, EguiPrimaryContextPass};

const SURFACE: egui::Color32 = egui::Color32::from_rgb(0x0f, 0x10, 0x16);
const GROUND: egui::Color32 = egui::Color32::from_rgb(0x05, 0x05, 0x08);
const SURFACE_HOVER: egui::Color32 = egui::Color32::from_rgb(0x18, 0x1a, 0x24);
const BORDER: egui::Color32 = egui::Color32::from_rgb(0x5e, 0x64, 0x75);
const TEXT_PRIMARY: egui::Color32 = egui::Color32::from_rgb(0xf4, 0xf1, 0xea);
const TEXT_SECONDARY: egui::Color32 = egui::Color32::from_rgb(0xb0, 0xb5, 0xc0);
const ACCENT_GOLD: egui::Color32 = egui::Color32::from_rgb(0xc5, 0xa0, 0x59);
const ACCENT_CYAN: egui::Color32 = egui::Color32::from_rgb(0x7c, 0xc7, 0xe8);
const STATUS_OK: egui::Color32 = egui::Color32::from_rgb(0x6e, 0xe7, 0xb7);
const STATUS_WARN: egui::Color32 = egui::Color32::from_rgb(0xf0, 0xc6, 0x74);
const STATUS_ERR: egui::Color32 = egui::Color32::from_rgb(0xf5, 0x8c, 0x8c);

#[derive(Resource, Default)]
struct HudFormState {
    command_input: String,
    validation_error: Option<String>,
    visuals_configured: bool,
}

pub struct HudPlugin;

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HudFormState>()
            .add_systems(EguiPrimaryContextPass, render_hud_system);
    }
}

fn panel_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(SURFACE)
        .stroke(egui::Stroke::new(1.0, BORDER))
        .corner_radius(egui::CornerRadius::same(2))
        .inner_margin(egui::Margin::same(12))
}

fn configure_egui_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = SURFACE;
    visuals.panel_fill = SURFACE;
    visuals.extreme_bg_color = GROUND;
    visuals.window_stroke = egui::Stroke::new(1.0, BORDER);
    visuals.window_shadow = egui::Shadow::NONE;
    visuals.popup_shadow = egui::Shadow::NONE;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.selection.bg_fill = ACCENT_GOLD;
    visuals.selection.stroke = egui::Stroke::new(1.0, GROUND);

    visuals.widgets.noninteractive.bg_fill = SURFACE;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, BORDER);
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, TEXT_PRIMARY);

    visuals.widgets.inactive.bg_fill = SURFACE;
    visuals.widgets.inactive.weak_bg_fill = SURFACE;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, BORDER);
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(2);

    visuals.widgets.hovered.bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.weak_bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, ACCENT_GOLD);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(2);

    visuals.widgets.active.bg_fill = ACCENT_GOLD;
    visuals.widgets.active.weak_bg_fill = ACCENT_GOLD;
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, ACCENT_GOLD);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0, GROUND);
    visuals.widgets.active.corner_radius = egui::CornerRadius::same(2);

    ctx.set_visuals(visuals);
}

fn control_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let text = egui::RichText::new(label)
        .monospace()
        .size(12.5)
        .color(if active { GROUND } else { TEXT_PRIMARY });
    let btn = egui::Button::new(text)
        .fill(if active { ACCENT_GOLD } else { SURFACE })
        .stroke(egui::Stroke::new(1.0, if active { ACCENT_GOLD } else { BORDER }))
        .corner_radius(egui::CornerRadius::same(2))
        .min_size(egui::vec2(0.0, 32.0));
    ui.add(btn)
}

fn status_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    color: egui::Color32,
    hover: Option<&str>,
) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).monospace().size(12.0).color(TEXT_SECONDARY));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let resp =
                ui.label(egui::RichText::new(value).monospace().strong().size(12.0).color(color));
            if let Some(tip) = hover {
                resp.on_hover_text(tip);
            }
        });
    });
}

fn render_hud_system(
    mut contexts: EguiContexts,
    mut holo: ResMut<HoloState>,
    mut health: ResMut<OmnicronHealth>,
    mut vision: ResMut<VisionState>,
    watson: Res<WatsonState>,
    mut form: ResMut<HudFormState>,
    mut prompt_writer: MessageWriter<WatsonPromptMessage>,
) -> Result {
    let ctx = contexts.ctx_mut()?;
    if !form.visuals_configured {
        configure_egui_theme(ctx);
        form.visuals_configured = true;
    }

    // Pepper's Ghost hides all HUD chrome for pure #000000 optical beamsplitter projection.
    if holo.optics_mode == OpticsMode::PeppersGhost {
        return Ok(());
    }

    egui::Area::new(egui::Id::new("sherlock_brand"))
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(18.0, 16.0))
        .show(ctx, |ui| {
            panel_frame().show(ui, |ui| {
                ui.label(
                    egui::RichText::new("S H E R L O C K")
                        .size(18.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.label(
                    egui::RichText::new("Native 3D Astrolabe / WATSON Core")
                        .monospace()
                        .size(11.5)
                        .color(TEXT_SECONDARY),
                );
            });
        });

    egui::Area::new(egui::Id::new("sherlock_controls"))
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-18.0, 16.0))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                if control_button(ui, "Monitor", holo.optics_mode == OpticsMode::Monitor).clicked()
                {
                    holo.optics_mode = OpticsMode::Monitor;
                }
                if control_button(
                    ui,
                    "Pepper's Ghost (P)",
                    holo.optics_mode == OpticsMode::PeppersGhost,
                )
                .clicked()
                {
                    holo.optics_mode = OpticsMode::PeppersGhost;
                }

                let cam_label = if vision.is_active() {
                    "Camera: On"
                } else {
                    "Camera: Off"
                };
                if control_button(ui, cam_label, vision.is_active()).clicked() {
                    vision.toggle_camera();
                    if !vision.is_active() {
                        holo.camera_tracking_active = false;
                    }
                }

                let motion_label = if holo.motion_paused {
                    "Resume Motion"
                } else {
                    "Pause Motion"
                };
                if control_button(ui, motion_label, holo.motion_paused).clicked() {
                    holo.motion_paused = !holo.motion_paused;
                }

                if control_button(ui, "Reset (R)", false).clicked() {
                    holo.reset_pose();
                }
            });
        });

    egui::Area::new(egui::Id::new("sherlock_telemetry"))
        .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(18.0, -18.0))
        .show(ctx, |ui| {
            panel_frame().show(ui, |ui| {
                ui.set_width(330.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("SYSTEM LINK")
                            .strong()
                            .size(13.0)
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let refresh = egui::Button::new(
                            egui::RichText::new("Check Health")
                                .monospace()
                                .size(11.5)
                                .color(ACCENT_GOLD),
                        )
                        .fill(GROUND)
                        .stroke(egui::Stroke::new(1.0, BORDER))
                        .corner_radius(egui::CornerRadius::same(2));
                        if ui.add(refresh).clicked() {
                            health.request_probe();
                        }
                    });
                });
                ui.separator();

                let (omni_text, omni_color, omni_tip) = match &health.status {
                    OmnicronLinkStatus::Checking => {
                        ("CHECKING...".to_string(), STATUS_WARN, None)
                    }
                    OmnicronLinkStatus::Online {
                        http_status,
                        latency_ms,
                    } => (
                        format!("ONLINE (HTTP {http_status} / {latency_ms}ms)"),
                        STATUS_OK,
                        Some("01 OMNICRON (S.I.N.T.R.E.A.) reachable at http://127.0.0.1:3005"),
                    ),
                    OmnicronLinkStatus::Offline { reason } => (
                        "OFFLINE (:3005)".to_string(),
                        STATUS_WARN,
                        Some(reason.as_str()),
                    ),
                };
                status_row(ui, "01 OMNICRON (:3005)", &omni_text, omni_color, omni_tip);

                let watson_color = match watson.status {
                    WatsonStatus::Idle => ACCENT_CYAN,
                    WatsonStatus::Listening => STATUS_OK,
                    WatsonStatus::Speaking => ACCENT_GOLD,
                };
                status_row(ui, "WATSON Core", watson.status.label(), watson_color, None);

                let (vision_text, vision_color) = match &vision.status {
                    VisionStatus::Off => ("MOUSE FALLBACK".to_string(), TEXT_SECONDARY),
                    VisionStatus::FallbackError(_) => {
                        ("CAMERA ERROR (MOUSE)".to_string(), STATUS_ERR)
                    }
                    VisionStatus::ActiveV4l2 {
                        width,
                        height,
                        onnx_loaded,
                        ..
                    } => match vision.gesture {
                        ActiveGesture::OrbitPinch => ("ORBIT PINCH".to_string(), ACCENT_GOLD),
                        ActiveGesture::ExplodeDualPinch => {
                            ("EXPLODE DUAL PINCH".to_string(), ACCENT_GOLD)
                        }
                        ActiveGesture::OpenPalmHold => (
                            format!("HOLD RESET {}%", (vision.open_palm_progress * 100.0).round() as u32),
                            ACCENT_CYAN,
                        ),
                        ActiveGesture::ResetTriggered => ("POSE RESET".to_string(), STATUS_OK),
                        ActiveGesture::None => {
                            if *onnx_loaded {
                                (format!("V4L2 {width}x{height} LOCK"), STATUS_OK)
                            } else {
                                (format!("V4L2 {width}x{height} (NO ONNX)"), STATUS_WARN)
                            }
                        }
                    },
                };
                status_row(ui, "Input Tracking", &vision_text, vision_color, None);

                ui.add_space(6.0);
                ui.separator();

                let mut explode_pct = (holo.target_explode * 100.0).round() as i32;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Explode Assembly")
                            .monospace()
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{explode_pct}%"))
                                .monospace()
                                .strong()
                                .size(12.0)
                                .color(ACCENT_GOLD),
                        );
                    });
                });
                let slider = egui::Slider::new(&mut explode_pct, 0..=100).show_value(false);
                if ui.add_sized([330.0, 22.0], slider).changed() {
                    holo.set_explode(explode_pct as f32 / 100.0);
                }

                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(&vision.detail)
                        .monospace()
                        .size(11.0)
                        .color(TEXT_SECONDARY),
                );
            });
        });

    egui::Area::new(egui::Id::new("sherlock_watson"))
        .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-18.0, -18.0))
        .show(ctx, |ui| {
            panel_frame().show(ui, |ui| {
                ui.set_width(420.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("WATSON COMMAND")
                            .strong()
                            .size(13.0)
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new("NATIVE IN-PROCESS")
                                .monospace()
                                .size(11.0)
                                .color(TEXT_SECONDARY),
                        );
                    });
                });
                ui.separator();

                egui::Frame::NONE
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(1.0, BORDER))
                    .corner_radius(egui::CornerRadius::same(2))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(104.0)
                            .min_scrolled_height(104.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                ui.set_width(402.0);
                                if watson.log.is_empty() {
                                    ui.label(
                                        egui::RichText::new(
                                            "No commands sent yet. Type a command or pick a preset below.",
                                        )
                                        .monospace()
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                    );
                                } else {
                                    for entry in &watson.log {
                                        let color = match entry.tone {
                                            LogTone::Info => TEXT_PRIMARY,
                                            LogTone::User => ACCENT_GOLD,
                                            LogTone::Tool => ACCENT_CYAN,
                                            LogTone::Error => STATUS_ERR,
                                        };
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "[{}] {}",
                                                entry.tag, entry.text
                                            ))
                                            .monospace()
                                            .size(11.5)
                                            .color(color),
                                        );
                                    }
                                }
                            });
                    });

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
                    for cmd in [
                        "explode",
                        "collapse",
                        "reset",
                        "mode:peppers_ghost",
                        "mode:monitor",
                    ] {
                        let chip = egui::Button::new(
                            egui::RichText::new(cmd)
                                .monospace()
                                .size(11.5)
                                .color(TEXT_PRIMARY),
                        )
                        .fill(GROUND)
                        .stroke(egui::Stroke::new(1.0, BORDER))
                        .corner_radius(egui::CornerRadius::same(2))
                        .min_size(egui::vec2(0.0, 28.0));
                        if ui.add(chip).clicked() {
                            form.validation_error = None;
                            prompt_writer.write(WatsonPromptMessage {
                                text: cmd.to_string(),
                            });
                        }
                    }
                });

                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new("Command")
                        .monospace()
                        .size(11.5)
                        .color(TEXT_SECONDARY),
                );

                let mut submit = false;
                ui.horizontal(|ui| {
                    let edit = egui::TextEdit::singleline(&mut form.command_input)
                        .font(egui::TextStyle::Monospace)
                        .hint_text("explode, collapse, reset, mode:peppers_ghost")
                        .desired_width(336.0);
                    let resp = ui.add(edit);
                    if resp.changed() {
                        form.validation_error = None;
                    }
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        submit = true;
                        resp.request_focus();
                    }

                    let send_btn = egui::Button::new(
                        egui::RichText::new("Send")
                            .monospace()
                            .strong()
                            .size(12.5)
                            .color(GROUND),
                    )
                    .fill(ACCENT_GOLD)
                    .stroke(egui::Stroke::new(1.0, ACCENT_GOLD))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(72.0, 30.0));
                    if ui.add(send_btn).clicked() {
                        submit = true;
                    }
                });

                if submit {
                    let trimmed = form.command_input.trim().to_string();
                    if trimmed.is_empty() {
                        form.validation_error = Some(
                            "Enter a WATSON command such as explode, reset, or mode:peppers_ghost."
                                .to_string(),
                        );
                    } else {
                        form.validation_error = None;
                        form.command_input.clear();
                        prompt_writer.write(WatsonPromptMessage { text: trimmed });
                    }
                }

                if let Some(err) = &form.validation_error {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(err)
                            .monospace()
                            .size(11.5)
                            .color(STATUS_ERR),
                    );
                }
            });
        });

    Ok(())
}
