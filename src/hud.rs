use crate::astrolabe::{SceneInspectorState, SceneLayer, ASTROLABE_PARTS};
use crate::audio::{AudioState, ListenStatus, TtsBackend};
use crate::memory::MemoryState;
use crate::omnicron::{OmnicronLinkStatus, OmnicronState};
use crate::onnx_vision::{
    HAND_CONNECTIONS, PRECISION_TRIGGER_THRESHOLD, STABILITY_TRIGGER_THRESHOLD,
};
use crate::optics::{HoloState, OpticsMode, ZOOM_MAX, ZOOM_MIN};
use crate::telemetry::{SystemTelemetry, TelemetrySeverity};
use crate::vision::{ActiveGesture, GestureCommand, VisionState, VisionStatus};
use crate::watson::{LogTone, WatsonPromptMessage, WatsonState, WatsonStatus};
use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts, EguiPrimaryContextPass};
use std::fs;
use std::sync::Arc;

const THAI_FONT_CANDIDATES: [&str; 4] = [
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/tlwg/Loma.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "/usr/share/fonts/truetype/tlwg/Waree.ttf",
];

const SURFACE: egui::Color32 = egui::Color32::from_rgb(0x0f, 0x10, 0x16);
const GROUND: egui::Color32 = egui::Color32::from_rgb(0x05, 0x05, 0x08);
const SURFACE_HOVER: egui::Color32 = egui::Color32::from_rgb(0x18, 0x1a, 0x24);
const BORDER: egui::Color32 = egui::Color32::from_rgb(0x5e, 0x64, 0x75);
const TEXT_PRIMARY: egui::Color32 = egui::Color32::from_rgb(0xf4, 0xf1, 0xea);
const TEXT_SECONDARY: egui::Color32 = egui::Color32::from_rgb(0xb0, 0xb5, 0xc0);
const ACCENT_GOLD: egui::Color32 = egui::Color32::from_rgb(0xc5, 0xa0, 0x59);
const ACCENT_EMERALD: egui::Color32 = egui::Color32::from_rgb(0x10, 0xb9, 0x81);
const ACCENT_CRIMSON: egui::Color32 = egui::Color32::from_rgb(0x9e, 0x1b, 0x32);
const ACCENT_CYAN: egui::Color32 = egui::Color32::from_rgb(0x7c, 0xc7, 0xe8);
const STATUS_OK: egui::Color32 = egui::Color32::from_rgb(0x6e, 0xe7, 0xb7);
const STATUS_WARN: egui::Color32 = egui::Color32::from_rgb(0xf0, 0xc6, 0x74);
const STATUS_ERR: egui::Color32 = egui::Color32::from_rgb(0xf5, 0x8c, 0x8c);

#[derive(Resource)]
struct HudFormState {
    command_input: String,
    validation_error: Option<String>,
    visuals_configured: bool,
    preview_texture: Option<egui::TextureHandle>,
    last_preview_seq: u64,
    memory_drawer_open: bool,
    gesture_trainer_open: bool,
    inspector_open: bool,
    gesture_name_input: String,
    gesture_command_choice: GestureCommand,
}

impl Default for HudFormState {
    fn default() -> Self {
        Self {
            command_input: String::new(),
            validation_error: None,
            visuals_configured: false,
            preview_texture: None,
            last_preview_seq: 0,
            memory_drawer_open: false,
            gesture_trainer_open: false,
            inspector_open: true,
            gesture_name_input: String::new(),
            gesture_command_choice: GestureCommand::Explode,
        }
    }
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

fn configure_egui_fonts(ctx: &egui::Context) {
    let Some(font_bytes) = THAI_FONT_CANDIDATES
        .iter()
        .find_map(|path| fs::read(path).ok())
    else {
        return;
    };

    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "thai_fallback".to_owned(),
        Arc::new(egui::FontData::from_owned(font_bytes)),
    );
    if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        family.push("thai_fallback".to_owned());
    }
    if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
        family.push("thai_fallback".to_owned());
    }
    ctx.set_fonts(fonts);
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
        .stroke(egui::Stroke::new(
            1.0,
            if active { ACCENT_GOLD } else { BORDER },
        ))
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
        ui.label(
            egui::RichText::new(label)
                .monospace()
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let resp =
                ui.label(egui::RichText::new(value).monospace().strong().size(12.0).color(color));
            if let Some(tip) = hover {
                resp.on_hover_text(tip);
            }
        });
    });
}

fn to_screen_pos(rect: egui::Rect, norm: [f32; 2]) -> egui::Pos2 {
    egui::pos2(
        rect.left() + norm[0].clamp(0.0, 1.0) * rect.width(),
        rect.top() + norm[1].clamp(0.0, 1.0) * rect.height(),
    )
}

fn paint_vision_overlays(
    painter: &egui::Painter,
    rect: egui::Rect,
    vision: &VisionState,
    explode_pct: u32,
) {
    // Face/head reference reticle for Off-Axis Parallax.
    if let Some(face) = &vision.face_overlay {
        let nose = to_screen_pos(rect, [face.nose.x, face.nose.y]);
        let le = to_screen_pos(rect, [face.left_eye.x, face.left_eye.y]);
        let re = to_screen_pos(rect, [face.right_eye.x, face.right_eye.y]);

        let box_min = to_screen_pos(rect, [face.bbox[0], face.bbox[1]]);
        let box_max = to_screen_pos(rect, [face.bbox[0] + face.bbox[2], face.bbox[1] + face.bbox[3]]);
        let face_rect = egui::Rect::from_min_max(box_min, box_max);
        painter.rect_stroke(
            face_rect,
            0.0,
            egui::Stroke::new(1.0, ACCENT_CYAN),
            egui::StrokeKind::Inside,
        );

        painter.line_segment([le, re], egui::Stroke::new(1.0, ACCENT_CYAN));
        painter.circle_filled(le, 2.5, ACCENT_CYAN);
        painter.circle_filled(re, 2.5, ACCENT_CYAN);

        let r = 6.0;
        let diamond = vec![
            egui::pos2(nose.x, nose.y - r),
            egui::pos2(nose.x + r, nose.y),
            egui::pos2(nose.x, nose.y + r),
            egui::pos2(nose.x - r, nose.y),
        ];
        painter.add(egui::Shape::closed_line(
            diamond,
            egui::Stroke::new(1.5, ACCENT_CYAN),
        ));
        painter.circle_filled(nose, 2.0, TEXT_PRIMARY);
    }

    // 21-point hand skeleton bones and joints per detected hand.
    for hand in &vision.hands_overlay {
        let bone_color = if hand.is_fist {
            ACCENT_CYAN
        } else if hand.pinched {
            ACCENT_GOLD
        } else {
            STATUS_OK
        };
        let joint_color = if hand.is_fist || hand.pinched {
            TEXT_PRIMARY
        } else {
            STATUS_OK
        };

        for &(a, b) in &HAND_CONNECTIONS {
            let pa = to_screen_pos(rect, hand.landmarks[a]);
            let pb = to_screen_pos(rect, hand.landmarks[b]);
            painter.line_segment([pa, pb], egui::Stroke::new(1.8, bone_color));
        }

        for (idx, lm) in hand.landmarks.iter().enumerate() {
            let p = to_screen_pos(rect, *lm);
            let is_tip = matches!(idx, 4 | 8 | 12 | 16 | 20);
            let radius = if is_tip { 3.8 } else { 2.4 };
            painter.circle_filled(p, radius, joint_color);
        }

        if hand.is_fist {
            let palm = to_screen_pos(rect, [hand.palm_center.x, hand.palm_center.y]);
            painter.circle_stroke(palm, 11.0, egui::Stroke::new(2.0, ACCENT_CYAN));
        } else if hand.pinched {
            let center = to_screen_pos(rect, [hand.pinch_centroid.x, hand.pinch_centroid.y]);
            painter.circle_stroke(center, 9.0, egui::Stroke::new(2.0, ACCENT_GOLD));
        }
    }

    // Two-hand Span Line with live distance and explode percentage readout.
    if let Some(span) = &vision.span_overlay {
        let p0 = to_screen_pos(rect, [span.points[0].x, span.points[0].y]);
        let p1 = to_screen_pos(rect, [span.points[1].x, span.points[1].y]);
        painter.line_segment([p0, p1], egui::Stroke::new(2.2, ACCENT_GOLD));
        painter.circle_filled(p0, 4.5, ACCENT_GOLD);
        painter.circle_filled(p1, 4.5, ACCENT_GOLD);

        let mid = egui::pos2((p0.x + p1.x) * 0.5, (p0.y + p1.y) * 0.5);
        let label = format!("SPAN {:.2} | {}%", span.distance, explode_pct);
        let galley = painter.layout_no_wrap(label, egui::FontId::monospace(11.0), ACCENT_GOLD);
        let bg = egui::Rect::from_center_size(mid, galley.size() + egui::vec2(10.0, 6.0));
        painter.rect_filled(bg, 2.0, GROUND);
        painter.rect_stroke(
            bg,
            2.0,
            egui::Stroke::new(1.0, ACCENT_GOLD),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            egui::pos2(bg.left() + 5.0, bg.top() + 3.0),
            galley,
            ACCENT_GOLD,
        );
    }
}

fn render_telemetry_bar_row(
    ui: &mut egui::Ui,
    label: &str,
    value_pct: f32,
    threshold_pct: f32,
    active: bool,
    fill_color: egui::Color32,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.add_sized(
            [68.0, 14.0],
            egui::Label::new(
                egui::RichText::new(label)
                    .monospace()
                    .size(10.5)
                    .color(TEXT_SECONDARY),
            ),
        );

        let bar_w = (ui.available_width() - 42.0).max(80.0);
        let (bar_rect, _) =
            ui.allocate_exact_size(egui::vec2(bar_w, 8.0), egui::Sense::hover());
        let p = ui.painter();
        p.rect_filled(bar_rect, 1.0, SURFACE);
        p.rect_stroke(
            bar_rect,
            1.0,
            egui::Stroke::new(1.0, BORDER),
            egui::StrokeKind::Inside,
        );

        if active {
            let clamped = (value_pct / 100.0).clamp(0.0, 1.0);
            let inner = bar_rect.shrink(1.0);
            if clamped > 0.0 {
                let fill_rect = egui::Rect::from_min_size(
                    inner.min,
                    egui::vec2(inner.width() * clamped, inner.height()),
                );
                p.rect_filled(fill_rect, 0.0, fill_color);
            }
        }

        // Threshold tick mark so the operator sees the exact lock line.
        let tick_x = bar_rect.left() + bar_rect.width() * (threshold_pct / 100.0).clamp(0.0, 1.0);
        p.line_segment(
            [
                egui::pos2(tick_x, bar_rect.top()),
                egui::pos2(tick_x, bar_rect.bottom()),
            ],
            egui::Stroke::new(1.0, TEXT_PRIMARY),
        );

        let value_text = if active {
            format!("{:3.0}%", value_pct.clamp(0.0, 100.0))
        } else {
            " --%".to_string()
        };
        let value_color = if active { fill_color } else { TEXT_SECONDARY };
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(value_text)
                    .monospace()
                    .strong()
                    .size(10.5)
                    .color(value_color),
            );
        });
    });
}

fn render_vision_preview_panel(
    ctx: &egui::Context,
    vision: &VisionState,
    holo: &HoloState,
    form: &mut HudFormState,
) {
    let seq = vision.preview_sequence();
    if vision.is_active() && seq != form.last_preview_seq {
        if let Some(frame) = vision.take_latest_preview_frame() {
            let color_image =
                egui::ColorImage::from_rgba_unmultiplied([frame.width, frame.height], &frame.rgba);
            match &mut form.preview_texture {
                Some(handle) => handle.set(color_image, egui::TextureOptions::LINEAR),
                None => {
                    form.preview_texture = Some(ctx.load_texture(
                        "sherlock_v4l2_preview",
                        color_image,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
            form.last_preview_seq = seq;
        }
    } else if !vision.is_active() && form.preview_texture.is_some() {
        form.preview_texture = None;
        form.last_preview_seq = 0;
    }

    let screen_h = ctx.content_rect().height().max(480.0);
    let aspect = vision.frame_aspect.clamp(1.2, 2.0);
    let max_preview_h = (screen_h * 0.24).clamp(124.0, 186.0);
    let preview_w = (max_preview_h * aspect).min(330.0);
    let preview_h = preview_w / aspect;

    egui::Area::new(egui::Id::new("sherlock_vision_preview"))
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(18.0, 84.0))
        .show(ctx, |ui| {
            panel_frame().show(ui, |ui| {
                ui.set_width(330.0);

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("VISION // 16:9 LIVE")
                            .monospace()
                            .strong()
                            .size(11.5)
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let fps_label = if vision.is_active() {
                            format!("CAM: {:2.0} FPS | AI: {:2.0} FPS", vision.cam_fps, vision.ai_fps)
                        } else {
                            "STANDBY".to_string()
                        };
                        let fps_color = if vision.is_active() {
                            STATUS_OK
                        } else {
                            TEXT_SECONDARY
                        };
                        ui.label(
                            egui::RichText::new(fps_label)
                                .monospace()
                                .strong()
                                .size(10.5)
                                .color(fps_color),
                        );
                    });
                });

                ui.horizontal(|ui| {
                    let gesture_color = if vision.is_recording_gesture() {
                        ACCENT_GOLD
                    } else if vision.custom_gesture_label.is_some() {
                        ACCENT_EMERALD
                    } else if !vision.spatial_control_enabled {
                        TEXT_SECONDARY
                    } else {
                        match vision.gesture {
                            ActiveGesture::None => TEXT_SECONDARY,
                            ActiveGesture::PinchZoom | ActiveGesture::ExplodeDualPinch => {
                                ACCENT_GOLD
                            }
                            ActiveGesture::FistOrbit => ACCENT_CYAN,
                            ActiveGesture::SwipeNext | ActiveGesture::SwipePrev => ACCENT_EMERALD,
                        }
                    };
                    ui.label(
                        egui::RichText::new(format!("GESTURE: {}", vision.hud_gesture_badge()))
                            .monospace()
                            .size(11.0)
                            .color(gesture_color),
                    );

                    if vision.is_recording_gesture() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let pct = (vision.recording_progress * 100.0).round() as u32;
                            ui.label(
                                egui::RichText::new(format!("{pct}%"))
                                    .monospace()
                                    .strong()
                                    .size(11.0)
                                    .color(ACCENT_GOLD),
                            );
                        });
                    } else if vision.custom_gesture_label.is_some() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let pct = (vision.custom_gesture_progress * 100.0).round() as u32;
                            ui.label(
                                egui::RichText::new(format!(
                                    "{:.0}% | {pct}%",
                                    vision.precision_pct
                                ))
                                .monospace()
                                .strong()
                                .size(11.0)
                                .color(ACCENT_EMERALD),
                            );
                        });
                    } else if vision.spatial_control_enabled
                        && vision.gesture == ActiveGesture::PinchZoom
                    {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(format!("{:.2}x", holo.target_zoom))
                                    .monospace()
                                    .strong()
                                    .size(11.0)
                                    .color(ACCENT_GOLD),
                            );
                        });
                    }
                });

                let bar_info = if vision.is_recording_gesture() {
                    Some((vision.recording_progress, ACCENT_GOLD))
                } else if vision.custom_gesture_label.is_some() {
                    Some((vision.custom_gesture_progress, ACCENT_EMERALD))
                } else {
                    None
                };

                if let Some((progress, bar_color)) = bar_info {
                    let (bar_rect, _) =
                        ui.allocate_exact_size(egui::vec2(330.0, 6.0), egui::Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(bar_rect, 1.0, GROUND);
                    let fill_w = bar_rect.width() * progress.clamp(0.0, 1.0);
                    let fill_rect = egui::Rect::from_min_size(
                        bar_rect.min,
                        egui::vec2(fill_w, bar_rect.height()),
                    );
                    p.rect_filled(fill_rect, 1.0, bar_color);
                }

                ui.add_space(6.0);

                let (slot_rect, _) = ui.allocate_exact_size(
                    egui::vec2(330.0, preview_h),
                    egui::Sense::hover(),
                );
                let img_rect = egui::Rect::from_center_size(
                    slot_rect.center(),
                    egui::vec2(preview_w, preview_h),
                );
                let painter = ui.painter_at(img_rect);
                painter.rect_filled(img_rect, 2.0, GROUND);
                painter.rect_stroke(
                    img_rect,
                    2.0,
                    egui::Stroke::new(1.0, BORDER),
                    egui::StrokeKind::Inside,
                );

                if let Some(tex) = &form.preview_texture {
                    painter.image(
                        tex.id(),
                        img_rect.shrink(1.0),
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                    let explode_pct = (holo.target_explode * 100.0).round() as u32;
                    paint_vision_overlays(&painter, img_rect.shrink(1.0), vision, explode_pct);

                    if let VisionStatus::ActiveV4l2 {
                        onnx_hands,
                        onnx_face,
                        ..
                    } = &vision.status
                    {
                        if !*onnx_hands && !*onnx_face {
                            let strip = egui::Rect::from_min_max(
                                egui::pos2(img_rect.left() + 1.0, img_rect.bottom() - 22.0),
                                egui::pos2(img_rect.right() - 1.0, img_rect.bottom() - 1.0),
                            );
                            painter.rect_filled(strip, 0.0, GROUND);
                            painter.text(
                                strip.center(),
                                egui::Align2::CENTER_CENTER,
                                "ONNX missing: run ./scripts/download_models.sh",
                                egui::FontId::monospace(10.5),
                                STATUS_WARN,
                            );
                        }
                    }
                } else {
                    let msg = match &vision.status {
                        VisionStatus::Off => "Camera off. Click 'Camera: Off' to start V4L2 16:9.",
                        VisionStatus::FallbackError(err) => err.as_str(),
                        VisionStatus::ActiveV4l2 { .. } => "Waiting for first V4L2 16:9 frame...",
                    };
                    let color = match &vision.status {
                        VisionStatus::FallbackError(_) => STATUS_ERR,
                        _ => TEXT_SECONDARY,
                    };
                    painter.text(
                        img_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        msg,
                        egui::FontId::monospace(11.0),
                        color,
                    );
                }

                ui.add_space(6.0);

                // Geometric Precision Engine readout: closest custom gesture, finger deviation hint,
                // Precision (0-100%) and Stability (0-100%) meters.
                egui::Frame::NONE
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(1.0, BORDER))
                    .corner_radius(egui::CornerRadius::same(2))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.set_width(314.0);
                        let hand_live = vision.is_active() && !vision.hands_overlay.is_empty();
                        let has_gestures = !vision.custom_gestures.is_empty();
                        let precision_live = hand_live && has_gestures;
                        let is_locked = precision_live
                            && vision.precision_pct >= PRECISION_TRIGGER_THRESHOLD
                            && vision.stability_pct >= STABILITY_TRIGGER_THRESHOLD;

                        ui.horizontal(|ui| {
                            let (target_label, target_color) = if !has_gestures {
                                ("TARGET: NO SAVED GESTURE".to_string(), TEXT_SECONDARY)
                            } else if let Some(closest) = &vision.closest_gesture_name {
                                (
                                    format!("TARGET: {closest}"),
                                    if is_locked {
                                        ACCENT_EMERALD
                                    } else {
                                        TEXT_PRIMARY
                                    },
                                )
                            } else {
                                ("TARGET: --".to_string(), TEXT_SECONDARY)
                            };
                            ui.label(
                                egui::RichText::new(target_label)
                                    .monospace()
                                    .strong()
                                    .size(10.5)
                                    .color(target_color),
                            );

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let (hint_text, hint_color) = if !precision_live {
                                        ("--".to_string(), TEXT_SECONDARY)
                                    } else if let Some(hint) = &vision.deviation_hint {
                                        if hint == "LOCKED" {
                                            ("LOCKED".to_string(), ACCENT_EMERALD)
                                        } else {
                                            (hint.clone(), ACCENT_GOLD)
                                        }
                                    } else {
                                        ("TRACKING".to_string(), TEXT_SECONDARY)
                                    };
                                    ui.label(
                                        egui::RichText::new(hint_text)
                                            .monospace()
                                            .strong()
                                            .size(10.5)
                                            .color(hint_color),
                                    );
                                },
                            );
                        });

                        ui.add_space(4.0);

                        let precision_color =
                            if vision.precision_pct >= PRECISION_TRIGGER_THRESHOLD {
                                ACCENT_EMERALD
                            } else if vision.precision_pct >= 65.0 {
                                ACCENT_GOLD
                            } else {
                                TEXT_SECONDARY
                            };
                        render_telemetry_bar_row(
                            ui,
                            "PRECISION",
                            vision.precision_pct,
                            PRECISION_TRIGGER_THRESHOLD,
                            precision_live,
                            precision_color,
                        );

                        ui.add_space(3.0);

                        let stability_color =
                            if vision.stability_pct >= STABILITY_TRIGGER_THRESHOLD {
                                ACCENT_EMERALD
                            } else if vision.stability_pct >= 40.0 {
                                ACCENT_GOLD
                            } else {
                                STATUS_WARN
                            };
                        render_telemetry_bar_row(
                            ui,
                            "STABILITY",
                            vision.stability_pct,
                            STABILITY_TRIGGER_THRESHOLD,
                            hand_live,
                            stability_color,
                        );
                    });
            });
        });
}

fn render_inspector_panel(
    ctx: &egui::Context,
    inspector: &mut SceneInspectorState,
    omnicron: &OmnicronState,
) {
    let screen_h = ctx.content_rect().height().max(540.0);
    let max_body_h = (screen_h - 460.0).clamp(180.0, 340.0);

    egui::Area::new(egui::Id::new("sherlock_inspector"))
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-18.0, 58.0))
        .show(ctx, |ui| {
            panel_frame().show(ui, |ui| {
                ui.set_width(300.0);

                egui::ScrollArea::vertical()
                    .id_salt("sherlock_inspector_scroll")
                    .max_height(max_body_h)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("LAYERS")
                                    .strong()
                                    .size(12.5)
                                    .color(TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let show_all = egui::Button::new(
                                        egui::RichText::new("Show All")
                                            .monospace()
                                            .size(10.5)
                                            .color(ACCENT_EMERALD),
                                    )
                                    .fill(GROUND)
                                    .stroke(egui::Stroke::new(1.0, BORDER))
                                    .corner_radius(egui::CornerRadius::same(2))
                                    .min_size(egui::vec2(64.0, 20.0));
                                    if ui.add(show_all).clicked() {
                                        inspector.show_all_layers();
                                    }
                                },
                            );
                        });
                        ui.separator();

                        for layer in SceneLayer::ALL {
                            let visible = inspector.is_layer_visible(layer);
                            let solo = inspector.is_layer_solo(layer);
                            ui.horizontal(|ui| {
                                let label = if layer == SceneLayer::HologramCards
                                    && !omnicron.cards.is_empty()
                                {
                                    format!("{} ({})", layer.label(), omnicron.cards.len())
                                } else {
                                    layer.label().to_string()
                                };
                                let toggle_btn = egui::Button::new(
                                    egui::RichText::new(if visible {
                                        format!("ON  {label}")
                                    } else {
                                        format!("OFF {label}")
                                    })
                                    .monospace()
                                    .size(11.0)
                                    .color(if visible { TEXT_PRIMARY } else { TEXT_SECONDARY }),
                                )
                                .fill(if visible { SURFACE_HOVER } else { GROUND })
                                .stroke(egui::Stroke::new(
                                    1.0,
                                    if visible { ACCENT_EMERALD } else { BORDER },
                                ))
                                .corner_radius(egui::CornerRadius::same(2))
                                .min_size(egui::vec2(236.0, 22.0));
                                if ui
                                    .add(toggle_btn)
                                    .on_hover_text(format!("{} ({})", layer.thai_label(), layer.id()))
                                    .clicked()
                                {
                                    inspector.toggle_layer(layer);
                                }

                                let solo_btn = egui::Button::new(
                                    egui::RichText::new("Solo")
                                        .monospace()
                                        .strong()
                                        .size(10.5)
                                        .color(if solo { GROUND } else { ACCENT_GOLD }),
                                )
                                .fill(if solo { ACCENT_GOLD } else { GROUND })
                                .stroke(egui::Stroke::new(
                                    1.0,
                                    if solo { ACCENT_GOLD } else { BORDER },
                                ))
                                .corner_radius(egui::CornerRadius::same(2))
                                .min_size(egui::vec2(48.0, 22.0));
                                if ui
                                    .add(solo_btn)
                                    .on_hover_text("แสดงเฉพาะ Layer นี้ (กดซ้ำเพื่อแสดงทั้งหมด)")
                                    .clicked()
                                {
                                    inspector.solo_layer(layer);
                                }
                            });
                        }

                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("PARTS")
                                    .strong()
                                    .size(12.5)
                                    .color(TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let has_sel = inspector.selected_part_id.is_some();
                                    let clear_btn = egui::Button::new(
                                        egui::RichText::new("Clear Selection")
                                            .monospace()
                                            .size(10.5)
                                            .color(if has_sel {
                                                ACCENT_GOLD
                                            } else {
                                                TEXT_SECONDARY
                                            }),
                                    )
                                    .fill(GROUND)
                                    .stroke(egui::Stroke::new(
                                        1.0,
                                        if has_sel { ACCENT_GOLD } else { BORDER },
                                    ))
                                    .corner_radius(egui::CornerRadius::same(2))
                                    .min_size(egui::vec2(104.0, 20.0));
                                    if ui.add_enabled(has_sel, clear_btn).clicked() {
                                        inspector.clear_selection();
                                    }
                                },
                            );
                        });
                        ui.separator();

                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
                            for part in &ASTROLABE_PARTS {
                                let selected = inspector.selected_part_id == Some(part.id);
                                let part_btn = egui::Button::new(
                                    egui::RichText::new(part.name)
                                        .monospace()
                                        .size(10.5)
                                        .color(if selected { GROUND } else { TEXT_PRIMARY }),
                                )
                                .fill(if selected { ACCENT_GOLD } else { GROUND })
                                .stroke(egui::Stroke::new(
                                    1.0,
                                    if selected { ACCENT_GOLD } else { BORDER },
                                ))
                                .corner_radius(egui::CornerRadius::same(2))
                                .min_size(egui::vec2(0.0, 22.0));
                                if ui
                                    .add(part_btn)
                                    .on_hover_text(part.description)
                                    .clicked()
                                {
                                    inspector.toggle_part(part.id);
                                }
                            }
                        });

                        if let Some(part) = inspector.selected_part() {
                            ui.add_space(6.0);
                            egui::Frame::NONE
                                .fill(GROUND)
                                .stroke(egui::Stroke::new(1.0, ACCENT_EMERALD))
                                .corner_radius(egui::CornerRadius::same(2))
                                .inner_margin(egui::Margin::same(8))
                                .show(ui, |ui| {
                                    ui.set_width(282.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(part.name)
                                                .monospace()
                                                .strong()
                                                .size(11.5)
                                                .color(ACCENT_GOLD),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    egui::RichText::new(part.layer.label())
                                                        .monospace()
                                                        .size(10.0)
                                                        .color(ACCENT_EMERALD),
                                                );
                                            },
                                        );
                                    });
                                    ui.label(
                                        egui::RichText::new(part.description)
                                            .size(11.5)
                                            .color(TEXT_PRIMARY),
                                    );
                                });
                        }
                    });
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn render_hud_system(
    mut contexts: EguiContexts,
    mut holo: ResMut<HoloState>,
    mut omnicron: ResMut<OmnicronState>,
    mut inspector: ResMut<SceneInspectorState>,
    mut vision: ResMut<VisionState>,
    mut watson: ResMut<WatsonState>,
    mut memory: ResMut<MemoryState>,
    mut audio: ResMut<AudioState>,
    telemetry: Res<SystemTelemetry>,
    mut form: ResMut<HudFormState>,
    mut prompt_writer: MessageWriter<WatsonPromptMessage>,
) -> Result {
    let ctx = contexts.ctx_mut()?;
    if !form.visuals_configured {
        configure_egui_fonts(ctx);
        configure_egui_theme(ctx);
        form.visuals_configured = true;
    }

    // Stop RGBA texture uploads when Preview is off or Pepper's Ghost hides HUD; keep tracking active.
    let upload_preview = vision.preview_visible && holo.optics_mode == OpticsMode::Monitor;
    vision.set_preview_upload_enabled(upload_preview);

    // Pepper's Ghost hides all HUD chrome for pure #000000 optical beamsplitter projection.
    if holo.optics_mode == OpticsMode::PeppersGhost {
        audio.set_button_ptt(false);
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

                let preview_label = if vision.preview_visible {
                    "Preview: On (V)"
                } else {
                    "Preview: Off (V)"
                };
                if control_button(ui, preview_label, vision.preview_visible).clicked() {
                    vision.preview_visible = !vision.preview_visible;
                }

                if control_button(ui, "Inspector", form.inspector_open).clicked() {
                    form.inspector_open = !form.inspector_open;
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
                    omnicron.unfocus_card();
                    inspector.clear_selection();
                }
            });
        });

    if form.inspector_open {
        render_inspector_panel(ctx, &mut inspector, &omnicron);
    }

    if vision.preview_visible {
        render_vision_preview_panel(ctx, &vision, &holo, &mut form);
    }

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
                            omnicron.request_probe();
                        }
                    });
                });
                ui.separator();

                let (omni_text, omni_color, omni_tip): (String, egui::Color32, Option<String>) =
                    match &omnicron.status {
                        OmnicronLinkStatus::Checking => {
                            ("CHECKING...".to_string(), STATUS_WARN, None)
                        }
                        OmnicronLinkStatus::Online {
                            latency_ms,
                            item_count,
                        } => (
                            "ONLINE (:3005)".to_string(),
                            STATUS_OK,
                            Some(format!(
                                "01 OMNICRON live at http://127.0.0.1:3005 ({latency_ms}ms, {item_count} items)"
                            )),
                        ),
                        OmnicronLinkStatus::LocalVault {
                            dir_label,
                            dir_path,
                            item_count,
                        } => (
                            "LOCAL VAULT".to_string(),
                            ACCENT_CYAN,
                            Some(format!(
                                "Local Vault fallback ({dir_label}: {item_count} items) at {dir_path}"
                            )),
                        ),
                        OmnicronLinkStatus::Offline { reason } => (
                            "OFFLINE".to_string(),
                            STATUS_WARN,
                            Some(reason.clone()),
                        ),
                    };
                status_row(
                    ui,
                    "01 OMNICRON (:3005)",
                    &omni_text,
                    omni_color,
                    omni_tip.as_deref(),
                );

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
                        onnx_hands,
                        onnx_face,
                        ..
                    } => {
                        if !vision.spatial_control_enabled {
                            ("SPATIAL HAND OFF".to_string(), TEXT_SECONDARY)
                        } else {
                            match vision.gesture {
                                ActiveGesture::PinchZoom => {
                                    ("SPATIAL: PINCH ZOOM".to_string(), ACCENT_GOLD)
                                }
                                ActiveGesture::FistOrbit => {
                                    ("SPATIAL: FIST ORBIT".to_string(), ACCENT_CYAN)
                                }
                                ActiveGesture::ExplodeDualPinch => {
                                    ("SPATIAL: 2-HAND EXPLODE".to_string(), ACCENT_GOLD)
                                }
                                ActiveGesture::SwipeNext => {
                                    ("SPATIAL: SWIPE NEXT".to_string(), ACCENT_EMERALD)
                                }
                                ActiveGesture::SwipePrev => {
                                    ("SPATIAL: SWIPE PREV".to_string(), ACCENT_EMERALD)
                                }
                                ActiveGesture::None => {
                                    if *onnx_hands && *onnx_face {
                                        (format!("ONNX {width}x{height} LIVE"), STATUS_OK)
                                    } else {
                                        (
                                            format!("V4L2 {width}x{height} (NO ONNX)"),
                                            STATUS_WARN,
                                        )
                                    }
                                }
                            }
                        }
                    }
                };
                status_row(ui, "Input Tracking", &vision_text, vision_color, None);

                ui.add_space(4.0);
                let (telem_border, telem_text_color, telem_badge) = match telemetry.severity() {
                    TelemetrySeverity::Normal => (ACCENT_EMERALD, STATUS_OK, "NOMINAL"),
                    TelemetrySeverity::HighLoad => (ACCENT_GOLD, ACCENT_GOLD, "LOAD"),
                    TelemetrySeverity::CriticalHeat => (ACCENT_CRIMSON, STATUS_ERR, "HOT"),
                };
                egui::Frame::NONE
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(1.0, telem_border))
                    .corner_radius(egui::CornerRadius::same(2))
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.set_width(314.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(telemetry.compact_hud_label())
                                    .monospace()
                                    .strong()
                                    .size(11.0)
                                    .color(telem_text_color),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new(telem_badge)
                                            .monospace()
                                            .strong()
                                            .size(10.0)
                                            .color(telem_text_color),
                                    );
                                },
                            );
                        });
                    });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let summon_label = if omnicron.is_loading {
                        "Summoning...".to_string()
                    } else if omnicron.cards.is_empty() {
                        "Summon Vault".to_string()
                    } else {
                        format!("Summon Vault ({})", omnicron.cards.len())
                    };
                    let summon_btn = egui::Button::new(
                        egui::RichText::new(summon_label)
                            .monospace()
                            .strong()
                            .size(11.5)
                            .color(GROUND),
                    )
                    .fill(ACCENT_GOLD)
                    .stroke(egui::Stroke::new(1.0, ACCENT_GOLD))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(178.0, 26.0));
                    if ui
                        .add_enabled(!omnicron.is_loading, summon_btn)
                        .on_hover_text("ดึงรูปภาพ/โน้ตจาก 01 OMNICRON หรือ Local Vault มาลอยรอบ Astrolabe")
                        .clicked()
                    {
                        omnicron.request_summon(None, None);
                    }

                    let has_cards = !omnicron.cards.is_empty();
                    let clear_btn = egui::Button::new(
                        egui::RichText::new("Clear Holo")
                            .monospace()
                            .size(11.5)
                            .color(if has_cards {
                                TEXT_PRIMARY
                            } else {
                                TEXT_SECONDARY
                            }),
                    )
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(
                        1.0,
                        if has_cards { ACCENT_EMERALD } else { BORDER },
                    ))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(144.0, 26.0));
                    if ui.add_enabled(has_cards, clear_btn).clicked() {
                        omnicron.clear_holograms();
                    }
                });

                if !omnicron.cards.is_empty() {
                    ui.add_space(4.0);
                    let card_refs: Vec<(usize, String)> = omnicron
                        .cards
                        .iter()
                        .map(|c| {
                            let snippet: String = c.summary.chars().take(120).collect();
                            let tip = if snippet.is_empty() {
                                format!("[{}] {} ({})", c.id, c.title, c.source_label)
                            } else {
                                format!("[{}] {} ({})\n{}", c.id, c.title, c.source_label, snippet)
                            };
                            (c.index, tip)
                        })
                        .collect();
                    let mut focus_click: Option<usize> = None;
                    let mut unfocus_click = false;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label(
                            egui::RichText::new("Focus")
                                .monospace()
                                .size(10.5)
                                .color(TEXT_SECONDARY),
                        );
                        for (idx, tip) in &card_refs {
                            let is_focused = omnicron.focused_index == Some(*idx);
                            let btn = egui::Button::new(
                                egui::RichText::new(format!("#{idx}"))
                                    .monospace()
                                    .strong()
                                    .size(10.5)
                                    .color(if is_focused { GROUND } else { TEXT_PRIMARY }),
                            )
                            .fill(if is_focused { ACCENT_EMERALD } else { GROUND })
                            .stroke(egui::Stroke::new(
                                1.0,
                                if is_focused { ACCENT_EMERALD } else { BORDER },
                            ))
                            .corner_radius(egui::CornerRadius::same(2))
                            .min_size(egui::vec2(30.0, 20.0));
                            if ui.add(btn).on_hover_text(tip).clicked() {
                                if is_focused {
                                    unfocus_click = true;
                                } else {
                                    focus_click = Some(*idx);
                                }
                            }
                        }
                        if omnicron.focused_index.is_some() {
                            let orbit_btn = egui::Button::new(
                                egui::RichText::new("Orbit")
                                    .monospace()
                                    .size(10.5)
                                    .color(ACCENT_GOLD),
                            )
                            .fill(GROUND)
                            .stroke(egui::Stroke::new(1.0, BORDER))
                            .corner_radius(egui::CornerRadius::same(2))
                            .min_size(egui::vec2(44.0, 20.0));
                            if ui.add(orbit_btn).clicked() {
                                unfocus_click = true;
                            }
                        }
                    });
                    if unfocus_click {
                        omnicron.unfocus_card();
                    } else if let Some(idx) = focus_click {
                        let _ = omnicron.focus_card(idx);
                    }
                }

                ui.add_space(6.0);
                ui.separator();

                let mut zoom_val = holo.target_zoom;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Zoom (Wheel / + -)")
                            .monospace()
                            .size(11.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{zoom_val:.2}x"))
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(ACCENT_EMERALD),
                        );
                    });
                });
                let zoom_slider =
                    egui::Slider::new(&mut zoom_val, ZOOM_MIN..=ZOOM_MAX).show_value(false);
                if ui.add_sized([330.0, 18.0], zoom_slider).changed() {
                    holo.set_zoom(zoom_val);
                }

                let mut explode_pct = (holo.target_explode * 100.0).round() as i32;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Explode (Shift+Wheel)")
                            .monospace()
                            .size(11.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{explode_pct}%"))
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(ACCENT_GOLD),
                        );
                    });
                });
                let slider = egui::Slider::new(&mut explode_pct, 0..=100).show_value(false);
                if ui.add_sized([330.0, 18.0], slider).changed() {
                    holo.set_explode(explode_pct as f32 / 100.0);
                }

                ui.add_space(6.0);
                ui.separator();

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("VISION CALIBRATION")
                            .monospace()
                            .strong()
                            .size(11.5)
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let recenter = egui::Button::new(
                            egui::RichText::new("Recenter Head")
                                .monospace()
                                .size(11.5)
                                .color(ACCENT_CYAN),
                        )
                        .fill(GROUND)
                        .stroke(egui::Stroke::new(1.0, BORDER))
                        .corner_radius(egui::CornerRadius::same(2));
                        if ui.add(recenter).clicked() {
                            vision.recenter_head();
                            holo.set_head_offset(Vec3::ZERO);
                        }
                    });
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("3D Hand Control")
                            .monospace()
                            .size(11.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let enabled = vision.spatial_control_enabled;
                        let label = if enabled {
                            "Spatial Hand: On"
                        } else {
                            "Spatial Hand: Off"
                        };
                        let btn = egui::Button::new(
                            egui::RichText::new(label)
                                .monospace()
                                .strong()
                                .size(11.0)
                                .color(if enabled { GROUND } else { TEXT_SECONDARY }),
                        )
                        .fill(if enabled { ACCENT_EMERALD } else { GROUND })
                        .stroke(egui::Stroke::new(
                            1.0,
                            if enabled { ACCENT_EMERALD } else { BORDER },
                        ))
                        .corner_radius(egui::CornerRadius::same(2))
                        .min_size(egui::vec2(138.0, 22.0));
                        let resp = ui.add(btn).on_hover_text(
                            "Fist drag = Orbit | Pinch in/out = Zoom | Swipe = Next/Prev Holo",
                        );
                        if resp.clicked() {
                            vision.spatial_control_enabled = !vision.spatial_control_enabled;
                            if !vision.spatial_control_enabled {
                                vision.reset_spatial_gesture();
                            }
                        }
                    });
                });
                ui.add_space(2.0);

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Parallax Strength")
                            .monospace()
                            .size(11.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{:.2}x", holo.parallax_strength))
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(ACCENT_GOLD),
                        );
                    });
                });
                let p_slider =
                    egui::Slider::new(&mut holo.parallax_strength, 0.0..=2.5).show_value(false);
                ui.add_sized([330.0, 18.0], p_slider);

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Gesture Smoothing")
                            .monospace()
                            .size(11.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{:.2}", vision.gesture_smoothing))
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(ACCENT_GOLD),
                        );
                    });
                });
                let s_slider =
                    egui::Slider::new(&mut vision.gesture_smoothing, 0.05..=0.85).show_value(false);
                ui.add_sized([330.0, 18.0], s_slider);

                ui.add_space(6.0);
                ui.separator();

                ui.horizontal(|ui| {
                    let trainer_label = format!(
                        "Gesture Trainer ({})",
                        vision.custom_gestures.len()
                    );
                    let toggle_btn = egui::Button::new(
                        egui::RichText::new(trainer_label)
                            .monospace()
                            .strong()
                            .size(11.0)
                            .color(if form.gesture_trainer_open {
                                GROUND
                            } else {
                                ACCENT_CYAN
                            }),
                    )
                    .fill(if form.gesture_trainer_open {
                        ACCENT_CYAN
                    } else {
                        GROUND
                    })
                    .stroke(egui::Stroke::new(
                        1.0,
                        if form.gesture_trainer_open {
                            ACCENT_CYAN
                        } else {
                            BORDER
                        },
                    ))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(0.0, 24.0));
                    if ui.add(toggle_btn).clicked() {
                        form.gesture_trainer_open = !form.gesture_trainer_open;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let status_hint = if vision.is_recording_gesture() {
                            format!(
                                "REC {}%",
                                (vision.recording_progress * 100.0).round() as u32
                            )
                        } else if let Some(name) = &vision.custom_gesture_label {
                            format!("MATCH: {name}")
                        } else {
                            format!("Precision >= {:.0}%", PRECISION_TRIGGER_THRESHOLD)
                        };
                        let hint_color = if vision.is_recording_gesture() {
                            ACCENT_GOLD
                        } else if vision.custom_gesture_label.is_some() {
                            STATUS_OK
                        } else {
                            TEXT_SECONDARY
                        };
                        ui.label(
                            egui::RichText::new(status_hint)
                                .monospace()
                                .size(10.5)
                                .color(hint_color),
                        );
                    });
                });

                if form.gesture_trainer_open {
                    ui.add_space(4.0);
                    egui::Frame::NONE
                        .fill(GROUND)
                        .stroke(egui::Stroke::new(1.0, BORDER))
                        .corner_radius(egui::CornerRadius::same(2))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(312.0);
                            ui.horizontal(|ui| {
                                let name_edit =
                                    egui::TextEdit::singleline(&mut form.gesture_name_input)
                                        .font(egui::TextStyle::Monospace)
                                        .hint_text("ชื่อท่ามือ (เช่น Peace)")
                                        .desired_width(142.0);
                                ui.add(name_edit);

                                egui::ComboBox::from_id_salt("sherlock_gesture_cmd")
                                    .width(156.0)
                                    .selected_text(
                                        egui::RichText::new(form.gesture_command_choice.label())
                                            .monospace()
                                            .size(11.0)
                                            .color(TEXT_PRIMARY),
                                    )
                                    .show_ui(ui, |ui| {
                                        for cmd in GestureCommand::ALL {
                                            let selected = form.gesture_command_choice == cmd;
                                            if ui
                                                .selectable_label(
                                                    selected,
                                                    egui::RichText::new(cmd.label())
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(if selected {
                                                            ACCENT_GOLD
                                                        } else {
                                                            TEXT_PRIMARY
                                                        }),
                                                )
                                                .clicked()
                                            {
                                                form.gesture_command_choice = cmd;
                                            }
                                        }
                                    });
                            });

                            ui.add_space(4.0);
                            let recording = vision.is_recording_gesture();
                            let rec_label = if recording {
                                format!(
                                    "Recording 2s... {}%",
                                    (vision.recording_progress * 100.0).round() as u32
                                )
                            } else {
                                "Record Gesture (2s)".to_string()
                            };
                            let rec_btn = egui::Button::new(
                                egui::RichText::new(rec_label)
                                    .monospace()
                                    .strong()
                                    .size(11.5)
                                    .color(if recording { GROUND } else { GROUND }),
                            )
                            .fill(if recording { STATUS_ERR } else { ACCENT_GOLD })
                            .stroke(egui::Stroke::new(
                                1.0,
                                if recording { STATUS_ERR } else { ACCENT_GOLD },
                            ))
                            .corner_radius(egui::CornerRadius::same(2))
                            .min_size(egui::vec2(312.0, 26.0));
                            if ui.add_enabled(!recording, rec_btn).clicked() {
                                vision.start_gesture_recording(
                                    &form.gesture_name_input,
                                    form.gesture_command_choice,
                                );
                            }

                            if let Some(note) = &vision.trainer_status {
                                ui.add_space(3.0);
                                ui.label(
                                    egui::RichText::new(note)
                                        .monospace()
                                        .size(10.5)
                                        .color(ACCENT_CYAN),
                                );
                            }

                            ui.add_space(4.0);
                            if vision.custom_gestures.is_empty() {
                                ui.label(
                                    egui::RichText::new(
                                        "ยังไม่มีท่ามือที่สอนไว้ (เปิดกล้องแล้วกด Record Gesture)",
                                    )
                                    .monospace()
                                    .size(10.5)
                                    .color(TEXT_SECONDARY),
                                );
                            } else {
                                let mut delete_idx: Option<usize> = None;
                                egui::ScrollArea::vertical()
                                    .id_salt("sherlock_gestures_list")
                                    .max_height(84.0)
                                    .show(ui, |ui| {
                                        for (idx, g) in vision.custom_gestures.iter().enumerate() {
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} -> {}",
                                                        g.name,
                                                        g.command.label()
                                                    ))
                                                    .monospace()
                                                    .size(11.0)
                                                    .color(TEXT_PRIMARY),
                                                );
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        let del = egui::Button::new(
                                                            egui::RichText::new("Del")
                                                                .monospace()
                                                                .size(10.5)
                                                                .color(STATUS_ERR),
                                                        )
                                                        .fill(SURFACE)
                                                        .stroke(egui::Stroke::new(1.0, BORDER))
                                                        .corner_radius(egui::CornerRadius::same(2))
                                                        .min_size(egui::vec2(34.0, 20.0));
                                                        if ui.add(del).clicked() {
                                                            delete_idx = Some(idx);
                                                        }
                                                    },
                                                );
                                            });
                                        }
                                    });
                                if let Some(idx) = delete_idx {
                                    vision.delete_custom_gesture(idx);
                                }
                            }
                        });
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
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let mode_color = if watson.is_gemini_enabled() {
                            ACCENT_CYAN
                        } else {
                            TEXT_SECONDARY
                        };
                        let badge = ui.label(
                            egui::RichText::new(watson.backend_mode_label())
                                .monospace()
                                .strong()
                                .size(11.0)
                                .color(mode_color),
                        );
                        if let Some(model) = &watson.gemini_model {
                            badge.on_hover_text(format!("Gemini tool calling active ({model})"));
                        } else {
                            badge.on_hover_text(
                                "Local parser active. Set GEMINI_API_KEY in .env to enable Gemini.",
                            );
                        }

                        let voice_active =
                            audio.voice_output_enabled && audio.tts_backend != TtsBackend::None;
                        let voice_label = if voice_active {
                            "Voice: On"
                        } else {
                            "Voice: Off"
                        };
                        let voice_btn = egui::Button::new(
                            egui::RichText::new(voice_label)
                                .monospace()
                                .strong()
                                .size(11.0)
                                .color(if voice_active { GROUND } else { TEXT_PRIMARY }),
                        )
                        .fill(if voice_active { ACCENT_GOLD } else { GROUND })
                        .stroke(egui::Stroke::new(
                            1.0,
                            if voice_active { ACCENT_GOLD } else { BORDER },
                        ))
                        .corner_radius(egui::CornerRadius::same(2))
                        .min_size(egui::vec2(0.0, 24.0));
                        let voice_tip = format!("TTS backend: {}", audio.tts_backend.detail());
                        let voice_resp = ui.add(voice_btn).on_hover_text(voice_tip);
                        if voice_resp.clicked() && audio.tts_backend != TtsBackend::None {
                            audio.voice_output_enabled = !audio.voice_output_enabled;
                        }
                    });
                });
                ui.separator();

                ui.horizontal(|ui| {
                    let mem_label = format!("MEM: {}", memory.entries.len());
                    let mem_btn = egui::Button::new(
                        egui::RichText::new(mem_label)
                            .monospace()
                            .strong()
                            .size(11.0)
                            .color(if form.memory_drawer_open {
                                GROUND
                            } else {
                                ACCENT_CYAN
                            }),
                    )
                    .fill(if form.memory_drawer_open {
                        ACCENT_CYAN
                    } else {
                        GROUND
                    })
                    .stroke(egui::Stroke::new(
                        1.0,
                        if form.memory_drawer_open {
                            ACCENT_CYAN
                        } else {
                            BORDER
                        },
                    ))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(72.0, 24.0));
                    if ui
                        .add(mem_btn)
                        .on_hover_text(format!(
                            "ดูหรือลบความจำถาวร ({})",
                            memory.memory_path.display()
                        ))
                        .clicked()
                    {
                        form.memory_drawer_open = !form.memory_drawer_open;
                    }

                    let reload_btn = egui::Button::new(
                        egui::RichText::new("Reload Persona")
                            .monospace()
                            .size(11.0)
                            .color(ACCENT_GOLD),
                    )
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(1.0, BORDER))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(114.0, 24.0));
                    if ui
                        .add(reload_btn)
                        .on_hover_text(format!(
                            "โหลดบุคลิก WATSON ใหม่จาก {}",
                            memory.persona_path.display()
                        ))
                        .clicked()
                    {
                        match memory.reload_persona() {
                            Ok(()) => {
                                watson.push_log(
                                    "PERSONA",
                                    format!(
                                        "โหลด Persona ใหม่จาก {} แล้วครับ",
                                        memory.persona_path.display()
                                    ),
                                    LogTone::Info,
                                );
                            }
                            Err(err) => {
                                watson.push_log("PERSONA ERR", err, LogTone::Error);
                            }
                        }
                    }

                    let clear_btn = egui::Button::new(
                        egui::RichText::new("Clear Chat")
                            .monospace()
                            .size(11.0)
                            .color(TEXT_PRIMARY),
                    )
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(1.0, BORDER))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(82.0, 24.0));
                    if ui
                        .add(clear_btn)
                        .on_hover_text(format!(
                            "ล้างประวัติสนทนาระยะสั้น ({} เทิร์น) และ log",
                            watson.history_turns()
                        ))
                        .clicked()
                    {
                        watson.clear_chat();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let right_note = if watson.history_turns() > 0 {
                            format!("CHAT: {}t", watson.history_turns())
                        } else {
                            memory
                                .last_notice
                                .clone()
                                .unwrap_or_else(|| "persona.txt".to_string())
                        };
                        ui.label(
                            egui::RichText::new(right_note)
                                .monospace()
                                .size(10.5)
                                .color(TEXT_SECONDARY),
                        );
                    });
                });

                if let Some(ctx_card) = omnicron.focused_context() {
                    ui.add_space(4.0);
                    let mut short_title: String = ctx_card.title.chars().take(34).collect();
                    if ctx_card.title.chars().count() > 34 {
                        short_title.push_str("...");
                    }
                    let mode_tag = if ctx_card.inline_media.is_some() {
                        format!("{} + IMG", ctx_card.kind.tag())
                    } else {
                        ctx_card.kind.tag().to_string()
                    };
                    egui::Frame::NONE
                        .fill(GROUND)
                        .stroke(egui::Stroke::new(1.0, ACCENT_EMERALD))
                        .corner_radius(egui::CornerRadius::same(2))
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.set_width(402.0);
                            ui.horizontal(|ui| {
                                let label = ui
                                    .label(
                                        egui::RichText::new(format!(
                                            "CTX: #{} {}",
                                            ctx_card.index, short_title
                                        ))
                                        .monospace()
                                        .strong()
                                        .size(10.5)
                                        .color(ACCENT_EMERALD),
                                    )
                                    .on_hover_text(format!(
                                        "WATSON กำลังอ้างอิงโฮโลแกรม #{} '{}' ({}) โดยอัตโนมัติ",
                                        ctx_card.index, ctx_card.title, mode_tag
                                    ));
                                let _ = label;

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let clear_ctx = egui::Button::new(
                                            egui::RichText::new("x")
                                                .monospace()
                                                .strong()
                                                .size(10.5)
                                                .color(TEXT_SECONDARY),
                                        )
                                        .fill(SURFACE)
                                        .stroke(egui::Stroke::new(1.0, BORDER))
                                        .corner_radius(egui::CornerRadius::same(2))
                                        .min_size(egui::vec2(18.0, 18.0));
                                        if ui
                                            .add(clear_ctx)
                                            .on_hover_text("ยกเลิกการโฟกัสแผ่นโฮโลแกรม")
                                            .clicked()
                                        {
                                            omnicron.unfocus_card();
                                        }
                                        ui.label(
                                            egui::RichText::new(mode_tag)
                                                .monospace()
                                                .size(10.0)
                                                .color(TEXT_SECONDARY),
                                        );
                                    },
                                );
                            });
                        });
                }

                if form.memory_drawer_open {
                    ui.add_space(4.0);
                    egui::Frame::NONE
                        .fill(GROUND)
                        .stroke(egui::Stroke::new(1.0, ACCENT_CYAN))
                        .corner_radius(egui::CornerRadius::same(2))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(402.0);
                            if memory.entries.is_empty() {
                                ui.label(
                                    egui::RichText::new(
                                        "ยังไม่มีความจำที่บันทึกไว้ ลองสั่ง WATSON ว่า 'จำไว้ว่า...' หรือพิมพ์ remember <fact>",
                                    )
                                    .monospace()
                                    .size(11.0)
                                    .color(TEXT_SECONDARY),
                                );
                            } else {
                                let mut delete_id: Option<u64> = None;
                                egui::ScrollArea::vertical()
                                    .id_salt("sherlock_memory_list")
                                    .max_height(88.0)
                                    .show(ui, |ui| {
                                        for entry in &memory.entries {
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "#{} {}",
                                                        entry.id, entry.fact
                                                    ))
                                                    .monospace()
                                                    .size(11.0)
                                                    .color(TEXT_PRIMARY),
                                                );
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        let del = egui::Button::new(
                                                            egui::RichText::new("Del")
                                                                .monospace()
                                                                .size(10.5)
                                                                .color(STATUS_ERR),
                                                        )
                                                        .fill(SURFACE)
                                                        .stroke(egui::Stroke::new(1.0, BORDER))
                                                        .corner_radius(egui::CornerRadius::same(2))
                                                        .min_size(egui::vec2(34.0, 20.0));
                                                        if ui.add(del).clicked() {
                                                            delete_id = Some(entry.id);
                                                        }
                                                    },
                                                );
                                            });
                                        }
                                    });
                                if let Some(id) = delete_id {
                                    if let Ok(true) = memory.delete_by_id(id) {
                                        watson.push_log(
                                            "MEMORY",
                                            format!("ลบความจำหมายเลข #{id} แล้วครับ"),
                                            LogTone::Info,
                                        );
                                    }
                                }
                            }
                        });
                }

                ui.add_space(4.0);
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
                                            "No commands sent yet. Type a command, pick a preset, or hold T to speak.",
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
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Microphone")
                            .monospace()
                            .size(11.0)
                            .color(TEXT_SECONDARY),
                    );
                    let mut chosen_device: Option<String> = None;
                    let selected_label = audio.selected_device_label();
                    egui::ComboBox::from_id_salt("sherlock_mic_select")
                        .width(268.0)
                        .selected_text(
                            egui::RichText::new(selected_label)
                                .monospace()
                                .size(11.0)
                                .color(TEXT_PRIMARY),
                        )
                        .show_ui(ui, |ui| {
                            if audio.input_devices.is_empty() {
                                ui.label(
                                    egui::RichText::new("No Linux audio input devices found")
                                        .monospace()
                                        .size(11.0)
                                        .color(STATUS_WARN),
                                );
                            } else {
                                for dev in &audio.input_devices {
                                    let is_selected = audio.selected_device_name.as_deref()
                                        == Some(dev.name.as_str());
                                    if ui
                                        .selectable_label(
                                            is_selected,
                                            egui::RichText::new(&dev.display_label)
                                                .monospace()
                                                .size(11.0)
                                                .color(if is_selected {
                                                    ACCENT_GOLD
                                                } else {
                                                    TEXT_PRIMARY
                                                }),
                                        )
                                        .clicked()
                                    {
                                        chosen_device = Some(dev.name.clone());
                                    }
                                }
                            }
                        });
                    if let Some(name) = chosen_device {
                        audio.select_input_device(name);
                    }

                    let refresh_btn = egui::Button::new(
                        egui::RichText::new("Refresh")
                            .monospace()
                            .size(11.0)
                            .color(ACCENT_GOLD),
                    )
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(1.0, BORDER))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(64.0, 24.0));
                    if ui
                        .add(refresh_btn)
                        .on_hover_text("Rescan Linux microphone input devices")
                        .clicked()
                    {
                        audio.refresh_input_devices();
                    }
                });

                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("Active: {}", audio.active_device_summary()))
                            .monospace()
                            .size(10.5)
                            .color(if audio.selected_device_name.is_some() {
                                TEXT_SECONDARY
                            } else {
                                STATUS_WARN
                            }),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("TTS: {}", audio.tts_backend.label()))
                                .monospace()
                                .size(10.5)
                                .color(if audio.tts_backend == TtsBackend::EdgeTts {
                                    STATUS_OK
                                } else {
                                    TEXT_SECONDARY
                                }),
                        )
                        .on_hover_text(audio.tts_backend.detail());
                    });
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let vad_on = audio.always_listen_enabled;
                    let vad_label = if vad_on {
                        "Always Listen: On"
                    } else {
                        "Always Listen: Off"
                    };
                    let vad_btn = egui::Button::new(
                        egui::RichText::new(vad_label)
                            .monospace()
                            .strong()
                            .size(11.0)
                            .color(if vad_on { GROUND } else { TEXT_PRIMARY }),
                    )
                    .fill(if vad_on { STATUS_OK } else { GROUND })
                    .stroke(egui::Stroke::new(
                        1.0,
                        if vad_on { STATUS_OK } else { BORDER },
                    ))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(146.0, 26.0));
                    if ui
                        .add(vad_btn)
                        .on_hover_text(
                            "เปิดฟังเสียงตลอดเวลาแบบ Hands-Free (VAD พร้อมกันเสียงสะท้อน TTS)",
                        )
                        .clicked()
                    {
                        audio.set_always_listen(!vad_on);
                    }

                    ui.label(
                        egui::RichText::new("VAD")
                            .monospace()
                            .size(10.5)
                            .color(TEXT_SECONDARY),
                    );
                    let vad_slider =
                        egui::Slider::new(&mut audio.vad_threshold, 0.005..=0.12)
                            .show_value(false);
                    ui.add_sized([172.0, 18.0], vad_slider)
                        .on_hover_text("เกณฑ์ความดัง RMS สำหรับเริ่มจับเสียงพูด (VAD Threshold)");
                    ui.label(
                        egui::RichText::new(format!("{:.3}", audio.vad_threshold))
                            .monospace()
                            .size(10.5)
                            .color(ACCENT_GOLD),
                    );
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let recording = audio.is_recording;
                    let testing = audio.is_mic_test;
                    let ptt_label = if testing {
                        "TESTING MIC (2s)..."
                    } else if recording {
                        "RECORDING... (Release)"
                    } else {
                        "Hold to Talk (T)"
                    };
                    let ptt_fill = if testing {
                        ACCENT_GOLD
                    } else if recording {
                        STATUS_ERR
                    } else {
                        GROUND
                    };
                    let ptt_fg = if recording { GROUND } else { ACCENT_CYAN };
                    let ptt_stroke = if testing {
                        ACCENT_GOLD
                    } else if recording {
                        STATUS_ERR
                    } else {
                        ACCENT_CYAN
                    };
                    let ptt_btn = egui::Button::new(
                        egui::RichText::new(ptt_label)
                            .monospace()
                            .strong()
                            .size(12.0)
                            .color(ptt_fg),
                    )
                    .fill(ptt_fill)
                    .stroke(egui::Stroke::new(1.0, ptt_stroke))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(176.0, 32.0))
                    .sense(egui::Sense::click_and_drag());

                    let ptt_resp = ui.add(ptt_btn);
                    audio.set_button_ptt(ptt_resp.is_pointer_button_down_on());

                    ui.vertical(|ui| {
                        let meter_w = ui.available_width().max(80.0);
                        ui.horizontal(|ui| {
                            let status_text = audio.listen_status.label();
                            let status_color = match audio.listen_status {
                                ListenStatus::Standby => TEXT_SECONDARY,
                                ListenStatus::ListeningVad => ACCENT_CYAN,
                                ListenStatus::SpeechDetected => STATUS_OK,
                                ListenStatus::MutedTts => STATUS_WARN,
                                ListenStatus::RecordingPtt => STATUS_ERR,
                                ListenStatus::TestingMic => ACCENT_GOLD,
                            };
                            ui.label(
                                egui::RichText::new(status_text)
                                    .monospace()
                                    .strong()
                                    .size(10.5)
                                    .color(status_color),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let rms_pct =
                                        (audio.rms_level.clamp(0.0, 1.0) * 100.0).round() as u32;
                                    ui.label(
                                        egui::RichText::new(format!("RMS {rms_pct}%"))
                                            .monospace()
                                            .size(10.5)
                                            .color(
                                                if audio.is_recording || audio.vad_speech_detected {
                                                    ACCENT_GOLD
                                                } else {
                                                    TEXT_SECONDARY
                                                },
                                            ),
                                    );
                                },
                            );
                        });
                        let (bar_rect, _) = ui
                            .allocate_exact_size(egui::vec2(meter_w, 10.0), egui::Sense::hover());
                        let p = ui.painter();
                        p.rect_filled(bar_rect, 2.0, GROUND);
                        p.rect_stroke(
                            bar_rect,
                            2.0,
                            egui::Stroke::new(1.0, BORDER),
                            egui::StrokeKind::Inside,
                        );
                        let inner = bar_rect.shrink(1.0);
                        let level = audio.rms_level.clamp(0.0, 1.0);
                        if level > 0.01 {
                            let fill_rect = egui::Rect::from_min_size(
                                inner.min,
                                egui::vec2(inner.width() * level, inner.height()),
                            );
                            let fill_color = if level > 0.78 {
                                STATUS_ERR
                            } else if audio.vad_speech_detected {
                                STATUS_OK
                            } else if level > 0.45 {
                                ACCENT_GOLD
                            } else {
                                ACCENT_CYAN
                            };
                            p.rect_filled(fill_rect, 1.0, fill_color);
                        }
                        if audio.always_listen_enabled {
                            // Draw VAD threshold marker on the same 4x visual RMS scale.
                            let mark_frac = (audio.vad_threshold * 4.0).clamp(0.02, 0.98);
                            let x = inner.left() + inner.width() * mark_frac;
                            p.line_segment(
                                [egui::pos2(x, bar_rect.top()), egui::pos2(x, bar_rect.bottom())],
                                egui::Stroke::new(1.5, ACCENT_GOLD),
                            );
                        }
                    });
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let can_test = !audio.is_recording && !audio.input_devices.is_empty();
                    let test_btn = egui::Button::new(
                        egui::RichText::new(if audio.is_mic_test {
                            "Recording 2s..."
                        } else {
                            "Test Mic (2s)"
                        })
                        .monospace()
                        .size(11.0)
                        .color(if can_test { TEXT_PRIMARY } else { TEXT_SECONDARY }),
                    )
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(1.0, BORDER))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(124.0, 26.0));
                    if ui
                        .add_enabled(can_test, test_btn)
                        .on_hover_text(
                            "Record 2 seconds from the selected microphone and play back through speakers",
                        )
                        .clicked()
                    {
                        audio.start_mic_test();
                    }

                    let has_last = audio.last_recording_wav.is_some();
                    let playing = audio.is_playing_back();
                    let play_label = if playing {
                        "Playing...".to_string()
                    } else if let Some(secs) = audio.last_recording_secs {
                        format!("Play Last ({secs:.1}s)")
                    } else {
                        "Play Last".to_string()
                    };
                    let play_btn = egui::Button::new(
                        egui::RichText::new(play_label)
                            .monospace()
                            .size(11.0)
                            .color(if has_last && !playing {
                                ACCENT_CYAN
                            } else {
                                TEXT_SECONDARY
                            }),
                    )
                    .fill(GROUND)
                    .stroke(egui::Stroke::new(
                        1.0,
                        if has_last && !playing {
                            ACCENT_CYAN
                        } else {
                            BORDER
                        },
                    ))
                    .corner_radius(egui::CornerRadius::same(2))
                    .min_size(egui::vec2(138.0, 26.0));
                    if ui
                        .add_enabled(has_last && !playing, play_btn)
                        .on_hover_text("Play back the last normalized 16 kHz mic recording")
                        .on_disabled_hover_text(
                            "Record once with Test Mic (2s) or Hold to Talk (T) first",
                        )
                        .clicked()
                    {
                        audio.play_last_recording();
                    }
                });

                if let Some(mic_err) = &audio.mic_error {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(mic_err)
                            .monospace()
                            .size(11.0)
                            .color(STATUS_ERR),
                    );
                }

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
                        .hint_text("Type Thai/English command or hold T to talk")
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
