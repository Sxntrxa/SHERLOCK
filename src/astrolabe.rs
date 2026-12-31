use crate::audio::AudioState;
use crate::optics::HoloState;
use crate::watson::{WatsonState, WatsonStatus};
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::PrimitiveTopology;
use bevy::prelude::*;
use std::collections::HashSet;
use std::f32::consts::TAU;

const IVORY: Color = Color::srgb(0.9569, 0.9451, 0.9176); // #F4F1EA
const BRASS: Color = Color::srgb(0.7725, 0.6275, 0.3490); // #C5A059
const CYAN: Color = Color::srgb(0.4863, 0.7804, 0.9098); // #7CC7E8
const INDIGO: Color = Color::srgb(0.2941, 0.4549, 0.8392); // #4B74D6
const BRIGHT_CYAN: Color = Color::srgb(0.5569, 0.8863, 1.0); // #8EE2FF

#[derive(Component)]
pub struct AstrolabeRoot;

#[derive(Component)]
struct ExplodablePart {
    rest_position: Vec3,
    explode_offset: Vec3,
    explode_scale_boost: f32,
    spin_speed: Vec3,
}

#[derive(Component)]
struct WatsonCoreRoot;

#[derive(Component)]
struct WatsonCoreRing {
    spin_axis: Vec3,
    speed_scale: f32,
}

#[derive(Resource)]
struct CoreMaterials {
    outer: Handle<StandardMaterial>,
    inner: Handle<StandardMaterial>,
    halo: Handle<StandardMaterial>,
}

#[derive(Resource, Default)]
struct AstrolabeClock {
    elapsed: f32,
}

fn line_list_mesh(segments: Vec<[f32; 3]>) -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::LineList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, segments);
    mesh
}

fn push_ring_segments(out: &mut Vec<[f32; 3]>, radius: f32, steps: usize) {
    for i in 0..steps {
        let a0 = (i as f32 / steps as f32) * TAU;
        let a1 = ((i + 1) as f32 / steps as f32) * TAU;
        out.push([a0.cos() * radius, a0.sin() * radius, 0.0]);
        out.push([a1.cos() * radius, a1.sin() * radius, 0.0]);
    }
}

fn push_radial_ticks(
    out: &mut Vec<[f32; 3]>,
    inner_r: f32,
    outer_r: f32,
    count: usize,
    major_every: usize,
) {
    for i in 0..count {
        let a = (i as f32 / count as f32) * TAU;
        let is_major = i % major_every == 0;
        let r0 = if is_major { inner_r - 0.045 } else { inner_r };
        let r1 = if is_major { outer_r + 0.035 } else { outer_r };
        out.push([a.cos() * r0, a.sin() * r0, 0.0]);
        out.push([a.cos() * r1, a.sin() * r1, 0.0]);
    }
}

fn push_octahedron_edges(out: &mut Vec<[f32; 3]>, center: Vec3, scale: Vec3) {
    let verts = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    let edges = [
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (2, 4),
        (4, 3),
        (3, 5),
        (5, 2),
    ];
    for (a, b) in edges {
        let pa = center + verts[a] * scale;
        let pb = center + verts[b] * scale;
        out.push(pa.to_array());
        out.push(pb.to_array());
    }
}

fn icosahedron_vertices_and_edges(radius: f32, subdivisions: usize) -> (Vec<Vec3>, Vec<(usize, usize)>) {
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let raw_verts = [
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ];
    let mut verts: Vec<Vec3> = raw_verts.iter().map(|v| v.normalize() * radius).collect();
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdivisions {
        let mut next_faces = Vec::with_capacity(faces.len() * 4);
        let mut midpoints = std::collections::HashMap::<(usize, usize), usize>::new();

        let mut midpoint = |a: usize, b: usize, verts: &mut Vec<Vec3>| -> usize {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = midpoints.get(&key) {
                return idx;
            }
            let mid = (verts[a] + verts[b]).normalize() * radius;
            let idx = verts.len();
            verts.push(mid);
            midpoints.insert(key, idx);
            idx
        };

        for [a, b, c] in faces {
            let ab = midpoint(a, b, &mut verts);
            let bc = midpoint(b, c, &mut verts);
            let ca = midpoint(c, a, &mut verts);
            next_faces.push([a, ab, ca]);
            next_faces.push([b, bc, ab]);
            next_faces.push([c, ca, bc]);
            next_faces.push([ab, bc, ca]);
        }
        faces = next_faces;
    }

    let mut edge_set = HashSet::new();
    for [a, b, c] in faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_set.insert(key);
        }
    }

    (verts, edge_set.into_iter().collect())
}

fn hemisphere_wireframe_mesh(radius: f32, upper: bool) -> Mesh {
    let (verts, edges) = icosahedron_vertices_and_edges(radius, 1);
    let mut segs = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        let a = verts[u];
        let b = verts[v];
        let mid_y = (a.y + b.y) * 0.5;
        if (upper && mid_y >= -0.02) || (!upper && mid_y <= 0.02) {
            segs.push(a.to_array());
            segs.push(b.to_array());
        }
    }
    line_list_mesh(segs)
}

fn icosahedron_wireframe_mesh(radius: f32) -> Mesh {
    let (verts, edges) = icosahedron_vertices_and_edges(radius, 0);
    let mut segs = Vec::with_capacity(edges.len() * 2);
    for (u, v) in edges {
        segs.push(verts[u].to_array());
        segs.push(verts[v].to_array());
    }
    line_list_mesh(segs)
}

fn unlit_wire_material(color: Color) -> StandardMaterial {
    StandardMaterial {
        base_color: color,
        unlit: true,
        cull_mode: None,
        ..default()
    }
}

pub struct AstrolabePlugin;

impl Plugin for AstrolabePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AstrolabeClock>()
            .add_systems(Startup, spawn_astrolabe)
            .add_systems(Update, animate_astrolabe);
    }
}

fn spawn_astrolabe(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mat_ivory = materials.add(unlit_wire_material(IVORY));
    let mat_brass = materials.add(unlit_wire_material(BRASS));
    let mat_cyan = materials.add(unlit_wire_material(CYAN));
    let mat_indigo = materials.add(unlit_wire_material(INDIGO));

    let mat_core_outer = materials.add(unlit_wire_material(CYAN));
    let mat_core_inner = materials.add(unlit_wire_material(BRASS));
    let mat_core_halo = materials.add(unlit_wire_material(IVORY));

    commands.insert_resource(CoreMaterials {
        outer: mat_core_outer.clone(),
        inner: mat_core_inner.clone(),
        halo: mat_core_halo.clone(),
    });

    let mut meridian_segs = Vec::new();
    push_ring_segments(&mut meridian_segs, 1.46, 96);
    push_ring_segments(&mut meridian_segs, 1.37, 96);
    push_radial_ticks(&mut meridian_segs, 1.37, 1.46, 48, 4);
    let meridian_mesh = meshes.add(line_list_mesh(meridian_segs));

    let mut ecliptic_segs = Vec::new();
    push_ring_segments(&mut ecliptic_segs, 1.24, 84);
    push_ring_segments(&mut ecliptic_segs, 1.16, 84);
    push_radial_ticks(&mut ecliptic_segs, 1.16, 1.24, 36, 3);
    for i in 0..4 {
        let theta = (i as f32 / 4.0) * TAU;
        push_octahedron_edges(
            &mut ecliptic_segs,
            Vec3::new(theta.cos() * 1.2, theta.sin() * 1.2, 0.0),
            Vec3::splat(0.055),
        );
    }
    let ecliptic_mesh = meshes.add(line_list_mesh(ecliptic_segs));

    let mut eq_cyan_segs = Vec::new();
    push_ring_segments(&mut eq_cyan_segs, 1.10, 80);
    push_radial_ticks(&mut eq_cyan_segs, 1.02, 1.10, 60, 5);
    let eq_cyan_mesh = meshes.add(line_list_mesh(eq_cyan_segs));

    let mut eq_indigo_segs = Vec::new();
    push_ring_segments(&mut eq_indigo_segs, 1.02, 80);
    let eq_indigo_mesh = meshes.add(line_list_mesh(eq_indigo_segs));

    let upper_shell_mesh = meshes.add(hemisphere_wireframe_mesh(0.84, true));
    let lower_shell_mesh = meshes.add(hemisphere_wireframe_mesh(0.84, false));

    let mut rim_segs = Vec::new();
    push_ring_segments(&mut rim_segs, 0.84, 48);
    let rim_mesh = meshes.add(line_list_mesh(rim_segs));

    let mut caliper_segs = Vec::new();
    push_octahedron_edges(&mut caliper_segs, Vec3::ZERO, Vec3::new(0.24, 0.09, 0.09));
    caliper_segs.push([-0.26, 0.0, 0.0]);
    caliper_segs.push([0.28, 0.0, 0.0]);
    let caliper_mesh = meshes.add(line_list_mesh(caliper_segs));

    let mut core_outer_segs = Vec::new();
    push_octahedron_edges(&mut core_outer_segs, Vec3::ZERO, Vec3::splat(0.42));
    let core_outer_mesh = meshes.add(line_list_mesh(core_outer_segs));
    let core_inner_mesh = meshes.add(icosahedron_wireframe_mesh(0.25));

    let mut halo_a_segs = Vec::new();
    push_ring_segments(&mut halo_a_segs, 0.54, 64);
    let halo_a_mesh = meshes.add(line_list_mesh(halo_a_segs));

    let mut halo_b_segs = Vec::new();
    push_ring_segments(&mut halo_b_segs, 0.58, 64);
    let halo_b_mesh = meshes.add(line_list_mesh(halo_b_segs));

    commands
        .spawn((Transform::default(), Visibility::default(), AstrolabeRoot))
        .with_children(|root| {
            root.spawn((
                Mesh3d(meridian_mesh),
                MeshMaterial3d(mat_ivory.clone()),
                Transform::default(),
                NoFrustumCulling,
                ExplodablePart {
                    rest_position: Vec3::ZERO,
                    explode_offset: Vec3::new(0.0, 0.0, 0.68),
                    explode_scale_boost: 0.14,
                    spin_speed: Vec3::new(0.0, 0.0, 0.08),
                },
            ));

            root.spawn((
                Mesh3d(ecliptic_mesh),
                MeshMaterial3d(mat_brass.clone()),
                Transform::from_rotation(Quat::from_euler(
                    EulerRot::XYZ,
                    std::f32::consts::PI * 0.34,
                    std::f32::consts::PI * 0.12,
                    0.0,
                )),
                NoFrustumCulling,
                ExplodablePart {
                    rest_position: Vec3::ZERO,
                    explode_offset: Vec3::new(0.0, 0.52, -0.36),
                    explode_scale_boost: 0.10,
                    spin_speed: Vec3::new(0.05, 0.14, 0.0),
                },
            ));

            root.spawn((
                Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                Visibility::default(),
                ExplodablePart {
                    rest_position: Vec3::ZERO,
                    explode_offset: Vec3::new(0.0, -0.52, -0.36),
                    explode_scale_boost: 0.10,
                    spin_speed: Vec3::new(0.0, -0.18, 0.04),
                },
            ))
            .with_children(|eq| {
                eq.spawn((
                    Mesh3d(eq_cyan_mesh),
                    MeshMaterial3d(mat_cyan.clone()),
                    NoFrustumCulling,
                ));
                eq.spawn((
                    Mesh3d(eq_indigo_mesh),
                    MeshMaterial3d(mat_indigo),
                    NoFrustumCulling,
                ));
            });

            root.spawn((
                Transform::default(),
                Visibility::default(),
                ExplodablePart {
                    rest_position: Vec3::ZERO,
                    explode_offset: Vec3::new(0.0, 0.82, 0.0),
                    explode_scale_boost: 0.08,
                    spin_speed: Vec3::new(0.0, 0.12, 0.0),
                },
            ))
            .with_children(|upper| {
                upper.spawn((
                    Mesh3d(upper_shell_mesh),
                    MeshMaterial3d(mat_ivory.clone()),
                    NoFrustumCulling,
                ));
                upper.spawn((
                    Mesh3d(rim_mesh.clone()),
                    MeshMaterial3d(mat_brass.clone()),
                    Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                    NoFrustumCulling,
                ));
            });

            root.spawn((
                Transform::default(),
                Visibility::default(),
                ExplodablePart {
                    rest_position: Vec3::ZERO,
                    explode_offset: Vec3::new(0.0, -0.82, 0.0),
                    explode_scale_boost: 0.08,
                    spin_speed: Vec3::new(0.0, -0.12, 0.0),
                },
            ))
            .with_children(|lower| {
                lower.spawn((
                    Mesh3d(lower_shell_mesh),
                    MeshMaterial3d(mat_cyan.clone()),
                    NoFrustumCulling,
                ));
                lower.spawn((
                    Mesh3d(rim_mesh),
                    MeshMaterial3d(mat_brass.clone()),
                    Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                    NoFrustumCulling,
                ));
            });

            for i in 0..4 {
                let angle = (i as f32 / 4.0) * TAU + std::f32::consts::FRAC_PI_4;
                let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
                let rest = dir * 0.96;
                root.spawn((
                    Mesh3d(caliper_mesh.clone()),
                    MeshMaterial3d(mat_brass.clone()),
                    Transform::from_translation(rest).with_rotation(Quat::from_rotation_y(-angle)),
                    NoFrustumCulling,
                    ExplodablePart {
                        rest_position: rest,
                        explode_offset: dir * 0.88,
                        explode_scale_boost: 0.12,
                        spin_speed: Vec3::new(0.24, 0.0, 0.0),
                    },
                ));
            }

            root.spawn((Transform::default(), Visibility::default(), WatsonCoreRoot))
                .with_children(|core| {
                    core.spawn((
                        Mesh3d(core_outer_mesh),
                        MeshMaterial3d(mat_core_outer),
                        NoFrustumCulling,
                        WatsonCoreRing {
                            spin_axis: Vec3::new(0.45, 1.0, 0.0).normalize(),
                            speed_scale: 1.0,
                        },
                    ));
                    core.spawn((
                        Mesh3d(core_inner_mesh),
                        MeshMaterial3d(mat_core_inner),
                        NoFrustumCulling,
                        WatsonCoreRing {
                            spin_axis: Vec3::new(0.0, -1.0, 0.6).normalize(),
                            speed_scale: 1.65,
                        },
                    ));
                    core.spawn((
                        Mesh3d(halo_a_mesh),
                        MeshMaterial3d(mat_core_halo),
                        Transform::from_rotation(Quat::from_rotation_x(
                            std::f32::consts::PI * 0.42,
                        )),
                        NoFrustumCulling,
                        WatsonCoreRing {
                            spin_axis: Vec3::Z,
                            speed_scale: 0.9,
                        },
                    ));
                    core.spawn((
                        Mesh3d(halo_b_mesh),
                        MeshMaterial3d(mat_cyan),
                        Transform::from_rotation(Quat::from_rotation_y(
                            std::f32::consts::PI * 0.48,
                        )),
                        NoFrustumCulling,
                        WatsonCoreRing {
                            spin_axis: Vec3::NEG_X,
                            speed_scale: 0.75,
                        },
                    ));
                });
        });
}

fn animate_astrolabe(
    time: Res<Time>,
    holo: Res<HoloState>,
    watson: Res<WatsonState>,
    audio: Res<AudioState>,
    core_mats: Res<CoreMaterials>,
    mut clock: ResMut<AstrolabeClock>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut root_q: Query<&mut Transform, (With<AstrolabeRoot>, Without<ExplodablePart>, Without<WatsonCoreRoot>, Without<WatsonCoreRing>)>,
    mut parts_q: Query<(&ExplodablePart, &mut Transform), (Without<AstrolabeRoot>, Without<WatsonCoreRoot>, Without<WatsonCoreRing>)>,
    mut core_root_q: Query<&mut Transform, (With<WatsonCoreRoot>, Without<AstrolabeRoot>, Without<ExplodablePart>, Without<WatsonCoreRing>)>,
    mut core_rings_q: Query<(&WatsonCoreRing, &mut Transform), (Without<AstrolabeRoot>, Without<ExplodablePart>, Without<WatsonCoreRoot>)>,
) {
    let dt = if holo.motion_paused {
        0.0
    } else {
        time.delta_secs().min(0.05)
    };
    clock.elapsed += dt;

    if let Ok(mut root_tf) = root_q.single_mut() {
        root_tf.rotation = Quat::from_euler(EulerRot::YXZ, holo.current_rot_y, holo.current_rot_x, 0.0);
        root_tf.scale = Vec3::splat(holo.current_scale);
    }

    let explode = holo.current_explode;
    for (part, mut tf) in &mut parts_q {
        tf.translation = part.rest_position + part.explode_offset * explode;
        tf.scale = Vec3::splat(1.0 + part.explode_scale_boost * explode);
        if !holo.motion_paused {
            let delta_rot = Quat::from_euler(
                EulerRot::XYZ,
                part.spin_speed.x * dt,
                part.spin_speed.y * dt,
                part.spin_speed.z * dt,
            );
            tf.rotation = tf.rotation * delta_rot;
        }
    }

    let t = clock.elapsed;
    let voice_rms = audio.rms_level.clamp(0.0, 1.0);
    let core_status = if audio.is_recording || audio.vad_speech_detected {
        WatsonStatus::Listening
    } else {
        watson.status
    };
    let (pulse, base_spin, outer_col, inner_col, halo_col) = match core_status {
        WatsonStatus::Idle => (
            if holo.motion_paused {
                1.0
            } else {
                1.0 + (t * 2.2).sin() * 0.045
            },
            0.28,
            CYAN,
            BRASS,
            IVORY,
        ),
        WatsonStatus::Listening => (
            if holo.motion_paused {
                1.08
            } else {
                1.06 + (t * 8.4).sin() * 0.08 + voice_rms * 0.38
            },
            0.85 + voice_rms * 2.4,
            BRIGHT_CYAN,
            IVORY,
            CYAN,
        ),
        WatsonStatus::Speaking => {
            let cadence =
                (t * 11.5).sin() * 0.55 + (t * 19.3).sin() * 0.28 + (t * 5.2).sin() * 0.17;
            (
                if holo.motion_paused {
                    1.10
                } else {
                    1.08 + cadence * 0.14
                },
                1.15,
                BRASS,
                IVORY,
                BRASS,
            )
        }
    };

    if let Some(mut m) = materials.get_mut(&core_mats.outer) {
        m.base_color = outer_col;
    }
    if let Some(mut m) = materials.get_mut(&core_mats.inner) {
        m.base_color = inner_col;
    }
    if let Some(mut m) = materials.get_mut(&core_mats.halo) {
        m.base_color = halo_col;
    }

    if let Ok(mut core_tf) = core_root_q.single_mut() {
        core_tf.scale = Vec3::splat(pulse * (1.0 + explode * 0.18));
    }

    if !holo.motion_paused {
        for (ring, mut tf) in &mut core_rings_q {
            tf.rotation = tf.rotation * Quat::from_axis_angle(ring.spin_axis, base_spin * ring.speed_scale * dt);
        }
    }
}
