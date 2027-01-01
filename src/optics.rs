use crate::vision::VisionState;
use bevy::camera::primitives::Frustum;
use bevy::camera::{CameraProjection, Projection, SubCameraView};
use bevy::input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel};
use bevy::math::Vec3A;
use bevy::prelude::*;
use bevy_egui::EguiContexts;
use serde::{Deserialize, Serialize};

pub const BG_MONITOR: Color = Color::srgb(0.0196, 0.0196, 0.0314); // #050508
pub const BG_PEPPERS_GHOST: Color = Color::BLACK; // #000000
pub const ZOOM_MIN: f32 = 0.4;
pub const ZOOM_MAX: f32 = 2.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpticsMode {
    #[default]
    Monitor,
    PeppersGhost,
}

#[derive(Resource, Debug, Clone)]
pub struct HoloState {
    pub optics_mode: OpticsMode,
    pub motion_paused: bool,
    pub parallax_strength: f32,
    pub target_rot_x: f32,
    pub target_rot_y: f32,
    pub current_rot_x: f32,
    pub current_rot_y: f32,
    pub angular_velocity: Vec2,
    pub target_explode: f32,
    pub current_explode: f32,
    pub target_scale: f32,
    pub current_scale: f32,
    pub target_zoom: f32,
    pub current_zoom: f32,
    pub target_head: Vec3,
    pub current_head: Vec3,
    pub camera_tracking_active: bool,
}

impl Default for HoloState {
    fn default() -> Self {
        Self {
            optics_mode: OpticsMode::Monitor,
            motion_paused: false,
            parallax_strength: 1.0,
            target_rot_x: 0.16,
            target_rot_y: -0.32,
            current_rot_x: 0.16,
            current_rot_y: -0.32,
            angular_velocity: Vec2::ZERO,
            target_explode: 0.0,
            current_explode: 0.0,
            target_scale: 1.0,
            current_scale: 1.0,
            target_zoom: 1.0,
            current_zoom: 1.0,
            target_head: Vec3::ZERO,
            current_head: Vec3::ZERO,
            camera_tracking_active: false,
        }
    }
}

impl HoloState {
    pub fn rotate_by(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.target_rot_y += delta_yaw;
        self.target_rot_x = (self.target_rot_x + delta_pitch).clamp(-1.48, 1.48);
        // Feed a capped velocity pulse so quick gestures coast smoothly into rest.
        let impulse = Vec2::new(delta_yaw * 9.0, delta_pitch * 7.5);
        self.angular_velocity = self
            .angular_velocity
            .lerp(impulse, 0.42)
            .clamp_length_max(4.2);
    }

    pub fn set_explode(&mut self, factor: f32) {
        self.target_explode = factor.clamp(0.0, 1.0);
        self.target_scale = (1.0 + self.target_explode * 0.16).clamp(0.65, 1.65);
    }

    pub fn set_zoom(&mut self, level: f32) {
        self.target_zoom = level.clamp(ZOOM_MIN, ZOOM_MAX);
    }

    pub fn zoom_by(&mut self, delta: f32) {
        self.set_zoom(self.target_zoom + delta);
    }

    pub fn set_head_offset(&mut self, offset: Vec3) {
        self.target_head = Vec3::new(
            offset.x.clamp(-1.2, 1.2),
            offset.y.clamp(-1.0, 1.0),
            offset.z.clamp(-0.75, 0.9),
        );
    }

    pub fn reset_pose(&mut self) {
        self.target_rot_x = 0.16;
        self.target_rot_y = -0.32;
        self.angular_velocity = Vec2::ZERO;
        self.target_explode = 0.0;
        self.target_scale = 1.0;
        self.target_zoom = 1.0;
        if !self.camera_tracking_active {
            self.target_head = Vec3::ZERO;
        }
    }
}

#[derive(Component)]
pub struct HoloCamera;

#[derive(Debug, Clone)]
pub struct OffAxisProjection {
    pub aspect: f32,
    pub min_half_extent: f32,
    pub zoom: f32,
    pub near: f32,
    pub far: f32,
    pub eye_offset: Vec3,
    pub mirror_x: bool,
}

impl Default for OffAxisProjection {
    fn default() -> Self {
        Self {
            aspect: 16.0 / 9.0,
            min_half_extent: 1.9,
            zoom: 1.0,
            near: 0.1,
            far: 60.0,
            eye_offset: Vec3::new(0.0, 0.0, 6.6),
            mirror_x: false,
        }
    }
}

impl OffAxisProjection {
    pub fn frustum_bounds(&self) -> (f32, f32, f32, f32) {
        let aspect = self.aspect.max(0.25);
        let effective_extent = self.min_half_extent / self.zoom.clamp(ZOOM_MIN, ZOOM_MAX);
        // Keep both screen axes >= effective_extent so portrait windows never clip the outer ring.
        let half_h = if aspect < 1.0 {
            effective_extent / aspect
        } else {
            effective_extent
        };
        let half_w = half_h * aspect;

        let eye_z = self.eye_offset.z.clamp(2.8, 11.0);
        let scale = self.near / eye_z;

        let left = (-half_w - self.eye_offset.x) * scale;
        let right = (half_w - self.eye_offset.x) * scale;
        let top = (half_h - self.eye_offset.y) * scale;
        let bottom = (-half_h - self.eye_offset.y) * scale;
        (left, right, bottom, top)
    }

    fn build_matrix(&self, left: f32, right: f32, bottom: f32, top: f32, mirror_x: bool) -> Mat4 {
        let x = (2.0 * self.near) / (right - left);
        let y = (2.0 * self.near) / (top - bottom);
        let a = (right + left) / (right - left);
        let b = (top + bottom) / (top - bottom);
        let mx = if mirror_x { -1.0 } else { 1.0 };

        // Infinite reverse-Z clip space matching Bevy's built-in PerspectiveProjection.
        Mat4::from_cols(
            Vec4::new(x * mx, 0.0, 0.0, 0.0),
            Vec4::new(0.0, y, 0.0, 0.0),
            Vec4::new(a * mx, b, 0.0, -1.0),
            Vec4::new(0.0, 0.0, self.near, 0.0),
        )
    }
}

impl CameraProjection for OffAxisProjection {
    fn get_clip_from_view(&self) -> Mat4 {
        let (left, right, bottom, top) = self.frustum_bounds();
        self.build_matrix(left, right, bottom, top, self.mirror_x)
    }

    fn get_clip_from_view_for_sub(&self, sub_view: &SubCameraView) -> Mat4 {
        let (left, right, bottom, top) = self.frustum_bounds();
        let full_w = sub_view.full_size.x.max(1) as f32;
        let full_h = sub_view.full_size.y.max(1) as f32;
        let sub_w = sub_view.size.x.max(1) as f32;
        let sub_h = sub_view.size.y.max(1) as f32;
        let offset_x = sub_view.offset.x;
        let offset_y = full_h - (sub_view.offset.y + sub_h);

        let w = right - left;
        let h = top - bottom;
        let l = left + (w * offset_x) / full_w;
        let r = left + (w * (offset_x + sub_w)) / full_w;
        let b = bottom + (h * offset_y) / full_h;
        let t = bottom + (h * (offset_y + sub_h)) / full_h;

        self.build_matrix(l, r, b, t, self.mirror_x)
    }

    fn update(&mut self, width: f32, height: f32) {
        if width > 0.0 && height > 0.0 {
            self.aspect = (width / height).max(0.25);
        }
    }

    fn far(&self) -> f32 {
        self.far
    }

    fn get_frustum_corners(&self, z_near: f32, z_far: f32) -> [Vec3A; 8] {
        let (left, right, bottom, top) = self.frustum_bounds();
        let near_ratio = z_near.abs() / self.near;
        let far_ratio = z_far.abs() / self.near;
        [
            Vec3A::new(right * near_ratio, bottom * near_ratio, z_near),
            Vec3A::new(right * near_ratio, top * near_ratio, z_near),
            Vec3A::new(left * near_ratio, top * near_ratio, z_near),
            Vec3A::new(left * near_ratio, bottom * near_ratio, z_near),
            Vec3A::new(right * far_ratio, bottom * far_ratio, z_far),
            Vec3A::new(right * far_ratio, top * far_ratio, z_far),
            Vec3A::new(left * far_ratio, top * far_ratio, z_far),
            Vec3A::new(left * far_ratio, bottom * far_ratio, z_far),
        ]
    }

    fn compute_frustum(&self, camera_transform: &GlobalTransform) -> Frustum {
        // Compute culling frustum without negative-determinant mirror so planes keep outward normals.
        let (left, right, bottom, top) = self.frustum_bounds();
        let clip_from_world = self.build_matrix(left, right, bottom, top, false)
            * camera_transform.affine().inverse();
        Frustum(bevy::shape::ViewFrustum::from_clip_from_world_custom_far(
            &clip_from_world,
            &camera_transform.translation(),
            &camera_transform.back(),
            self.far(),
        ))
    }
}

pub struct OpticsPlugin;

impl Plugin for OpticsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HoloState>()
            .insert_resource(ClearColor(BG_MONITOR))
            .add_systems(Startup, spawn_holo_camera)
            .add_systems(
                Update,
                (
                    handle_keyboard_shortcuts,
                    handle_mouse_fallback,
                    step_holo_smoothing,
                    sync_off_axis_camera,
                )
                    .chain(),
            );
    }
}

fn spawn_holo_camera(mut commands: Commands) {
    let proj = OffAxisProjection::default();
    commands.spawn((
        Camera3d::default(),
        Projection::custom(proj.clone()),
        Transform::from_translation(proj.eye_offset),
        HoloCamera,
    ));
}

fn handle_keyboard_shortcuts(
    keys: Res<ButtonInput<KeyCode>>,
    mut holo: ResMut<HoloState>,
    mut vision: ResMut<VisionState>,
    mut contexts: EguiContexts,
) {
    let wants_keyboard = contexts
        .ctx_mut()
        .map(|ctx| ctx.egui_wants_keyboard_input())
        .unwrap_or(false);

    if keys.just_pressed(KeyCode::Escape) && holo.optics_mode == OpticsMode::PeppersGhost {
        holo.optics_mode = OpticsMode::Monitor;
        return;
    }

    if wants_keyboard {
        return;
    }

    if keys.just_pressed(KeyCode::KeyP) {
        holo.optics_mode = match holo.optics_mode {
            OpticsMode::Monitor => OpticsMode::PeppersGhost,
            OpticsMode::PeppersGhost => OpticsMode::Monitor,
        };
    }

    if keys.just_pressed(KeyCode::KeyV) && holo.optics_mode == OpticsMode::Monitor {
        vision.preview_visible = !vision.preview_visible;
    }

    if keys.just_pressed(KeyCode::KeyR) {
        holo.reset_pose();
    }

    if keys.just_pressed(KeyCode::Space) {
        holo.motion_paused = !holo.motion_paused;
    }

    if keys.just_pressed(KeyCode::Equal) || keys.just_pressed(KeyCode::NumpadAdd) {
        holo.zoom_by(0.15);
    }

    if keys.just_pressed(KeyCode::Minus) || keys.just_pressed(KeyCode::NumpadSubtract) {
        holo.zoom_by(-0.15);
    }
}

fn handle_mouse_fallback(
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut motion_reader: MessageReader<MouseMotion>,
    mut wheel_reader: MessageReader<MouseWheel>,
    windows: Query<&Window>,
    mut holo: ResMut<HoloState>,
    mut contexts: EguiContexts,
) {
    let pointer_over_ui = contexts
        .ctx_mut()
        .map(|ctx| ctx.egui_wants_pointer_input() || ctx.is_pointer_over_egui())
        .unwrap_or(false);

    if pointer_over_ui {
        motion_reader.clear();
        wheel_reader.clear();
        return;
    }

    let dragging = buttons.pressed(MouseButton::Left);
    let mirror_sign = if holo.optics_mode == OpticsMode::PeppersGhost {
        -1.0
    } else {
        1.0
    };

    if dragging {
        let mut delta = Vec2::ZERO;
        for ev in motion_reader.read() {
            delta += ev.delta;
        }
        if delta != Vec2::ZERO {
            holo.rotate_by(delta.x * 0.0085 * mirror_sign, delta.y * 0.0085);
        }
    } else {
        motion_reader.clear();
        if !holo.camera_tracking_active && !holo.motion_paused {
            if let Ok(window) = windows.single() {
                if let Some(pos) = window.cursor_position() {
                    let w = window.width().max(1.0);
                    let h = window.height().max(1.0);
                    let nx = (pos.x / w - 0.5) * 2.0;
                    let ny = -(pos.y / h - 0.5) * 2.0;
                    holo.set_head_offset(Vec3::new(nx * 0.35, ny * 0.25, 0.0));
                }
            }
        }
    }

    let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    for wheel in wheel_reader.read() {
        let step = match wheel.unit {
            MouseScrollUnit::Line => wheel.y * 0.08,
            MouseScrollUnit::Pixel => wheel.y * 0.002,
        };
        if shift {
            let next_explode = holo.target_explode + step;
            holo.set_explode(next_explode);
        } else {
            holo.zoom_by(step * 1.4);
        }
    }
}

fn step_holo_smoothing(
    time: Res<Time>,
    buttons: Res<ButtonInput<MouseButton>>,
    mut holo: ResMut<HoloState>,
) {
    let dt = time.delta_secs().min(0.05);
    let rot_smooth = 1.0 - (-8.5 * dt).exp();
    let geom_smooth = 1.0 - (-10.0 * dt).exp();
    let head_smooth = 1.0 - (-12.0 * dt).exp();

    if holo.motion_paused {
        holo.angular_velocity = Vec2::ZERO;
    } else if !buttons.pressed(MouseButton::Left) {
        if holo.angular_velocity.length_squared() > 1e-5 {
            holo.target_rot_y += holo.angular_velocity.x * dt;
            holo.target_rot_x =
                (holo.target_rot_x + holo.angular_velocity.y * dt).clamp(-1.48, 1.48);
            let decay = (-6.5 * dt).exp();
            holo.angular_velocity *= decay;
            if holo.angular_velocity.length() < 0.01 {
                holo.angular_velocity = Vec2::ZERO;
            }
        }
        holo.target_rot_y += 0.14 * dt;
    }

    holo.current_rot_x = holo.current_rot_x.lerp(holo.target_rot_x, rot_smooth);
    holo.current_rot_y = holo.current_rot_y.lerp(holo.target_rot_y, rot_smooth);
    holo.current_explode = holo.current_explode.lerp(holo.target_explode, geom_smooth);
    holo.current_scale = holo.current_scale.lerp(holo.target_scale, geom_smooth);
    holo.current_zoom = holo.current_zoom.lerp(holo.target_zoom, geom_smooth);
    holo.current_head = holo.current_head.lerp(holo.target_head, head_smooth);
}

fn sync_off_axis_camera(
    holo: Res<HoloState>,
    mut clear_color: ResMut<ClearColor>,
    mut query: Query<(&mut Transform, &mut Projection), With<HoloCamera>>,
) {
    let is_ghost = holo.optics_mode == OpticsMode::PeppersGhost;
    clear_color.0 = if is_ghost {
        BG_PEPPERS_GHOST
    } else {
        BG_MONITOR
    };

    let Ok((mut transform, mut projection)) = query.single_mut() else {
        return;
    };

    // Pepper's Ghost reflection inverts horizontal parallax relative to the viewer.
    let x_sign = if is_ghost { -1.0 } else { 1.0 };
    let strength = holo.parallax_strength.clamp(0.0, 2.5);
    let eye = Vec3::new(
        holo.current_head.x * 1.75 * x_sign * strength,
        holo.current_head.y * 1.25 * strength,
        (6.6 + holo.current_head.z * 1.5 * strength).clamp(3.0, 10.5),
    );

    transform.translation = eye;
    transform.rotation = Quat::IDENTITY;

    if let Projection::Custom(ref mut custom) = *projection {
        if let Some(off_axis) = custom.get_mut::<OffAxisProjection>() {
            off_axis.eye_offset = eye;
            off_axis.mirror_x = is_ghost;
            off_axis.zoom = holo.current_zoom;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_axis_mirror_negates_clip_x_only() {
        let mut proj = OffAxisProjection {
            aspect: 16.0 / 9.0,
            eye_offset: Vec3::new(0.4, -0.2, 6.6),
            mirror_x: false,
            ..Default::default()
        };
        let normal = proj.get_clip_from_view();
        proj.mirror_x = true;
        let mirrored = proj.get_clip_from_view();

        let pt = Vec4::new(0.7, 0.3, -4.0, 1.0);
        let c_norm = normal * pt;
        let c_mirr = mirrored * pt;

        assert!((c_norm.x + c_mirr.x).abs() < 1e-5);
        assert!((c_norm.y - c_mirr.y).abs() < 1e-5);
        assert!((c_norm.z - c_mirr.z).abs() < 1e-5);
        assert!((c_norm.w - c_mirr.w).abs() < 1e-5);
    }

    #[test]
    fn portrait_aspect_preserves_minimum_horizontal_extent() {
        let proj = OffAxisProjection {
            aspect: 0.6,
            min_half_extent: 1.9,
            near: 0.1,
            eye_offset: Vec3::new(0.0, 0.0, 6.6),
            ..Default::default()
        };
        let (left, right, bottom, top) = proj.frustum_bounds();
        let half_w_at_screen = right * (6.6 / 0.1);
        let half_h_at_screen = top * (6.6 / 0.1);
        assert!((left + right).abs() < 1e-6);
        assert!((bottom + top).abs() < 1e-6);
        assert!((half_w_at_screen - 1.9).abs() < 1e-4);
        assert!(half_h_at_screen > 3.1);
    }

    #[test]
    fn zoom_clamps_to_bounds_and_scales_frustum_inversely() {
        let mut holo = HoloState::default();
        assert!((holo.target_zoom - 1.0).abs() < 1e-6);

        holo.set_zoom(9.9);
        assert!((holo.target_zoom - ZOOM_MAX).abs() < 1e-6);

        holo.set_zoom(0.05);
        assert!((holo.target_zoom - ZOOM_MIN).abs() < 1e-6);

        holo.zoom_by(0.6);
        assert!((holo.target_zoom - 1.0).abs() < 1e-5);

        holo.set_zoom(2.0);
        holo.reset_pose();
        assert!((holo.target_zoom - 1.0).abs() < 1e-6);

        let proj_1x = OffAxisProjection {
            zoom: 1.0,
            ..Default::default()
        };
        let proj_2x = OffAxisProjection {
            zoom: 2.0,
            ..Default::default()
        };
        let (_, r1, _, t1) = proj_1x.frustum_bounds();
        let (_, r2, _, t2) = proj_2x.frustum_bounds();
        assert!((r1 / r2 - 2.0).abs() < 1e-5);
        assert!((t1 / t2 - 2.0).abs() < 1e-5);
    }
}
