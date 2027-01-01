use crate::audio::AudioState;
use crate::omnicron::{OmnicronState, VaultItemKind};
use crate::optics::HoloState;
use crate::telemetry::{SystemTelemetry, TelemetrySeverity};
use crate::watson::{WatsonState, WatsonStatus};
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::PrimitiveTopology;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;

const IVORY: Color = Color::srgb(0.9569, 0.9451, 0.9176); // #F4F1EA
const BRASS: Color = Color::srgb(0.7725, 0.6275, 0.3490); // #C5A059
const EMERALD: Color = Color::srgb(0.0627, 0.7255, 0.5059); // #10B981
const CRIMSON: Color = Color::srgb(0.6196, 0.1059, 0.1961); // #9E1B32
const CYAN: Color = Color::srgb(0.4863, 0.7804, 0.9098); // #7CC7E8
const INDIGO: Color = Color::srgb(0.2941, 0.4549, 0.8392); // #4B74D6
const BRIGHT_CYAN: Color = Color::srgb(0.5569, 0.8863, 1.0); // #8EE2FF

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SceneLayer {
    OuterRings,
    InnerGears,
    WatsonCore,
    HologramCards,
}

impl SceneLayer {
    pub const ALL: [Self; 4] = [
        Self::OuterRings,
        Self::InnerGears,
        Self::WatsonCore,
        Self::HologramCards,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::OuterRings => "outer_rings",
            Self::InnerGears => "inner_gears",
            Self::WatsonCore => "watson_core",
            Self::HologramCards => "hologram_cards",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::OuterRings => "Outer Rings",
            Self::InnerGears => "Inner Gears",
            Self::WatsonCore => "WATSON Core",
            Self::HologramCards => "Hologram Cards",
        }
    }

    pub fn thai_label(self) -> &'static str {
        match self {
            Self::OuterRings => "วงแหวนรอบนอก",
            Self::InnerGears => "กลไกด้านใน",
            Self::WatsonCore => "แกนกลาง WATSON",
            Self::HologramCards => "แผ่นโฮโลแกรม",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_lowercase();
        if norm.is_empty() {
            return None;
        }
        if matches!(
            norm.as_str(),
            "outer_rings" | "outer" | "rings" | "outer rings"
        ) || norm.contains("วงแหวน")
            || norm.contains("รอบนอก")
        {
            return Some(Self::OuterRings);
        }
        if matches!(
            norm.as_str(),
            "inner_gears" | "inner" | "gears" | "mechanisms" | "inner gears"
        ) || norm.contains("กลไก")
            || norm.contains("เฟือง")
            || norm.contains("ด้านใน")
        {
            return Some(Self::InnerGears);
        }
        if matches!(
            norm.as_str(),
            "watson_core" | "core" | "watson" | "watson core"
        ) || norm.contains("แกนกลาง")
            || norm.contains("แกน")
        {
            return Some(Self::WatsonCore);
        }
        if matches!(
            norm.as_str(),
            "hologram_cards" | "hologram" | "holograms" | "cards" | "vault" | "hologram cards"
        ) || norm.contains("โฮโลแกรม")
            || norm.contains("การ์ด")
            || norm.contains("แผ่น")
        {
            return Some(Self::HologramCards);
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartDescriptor {
    pub id: &'static str,
    pub name: &'static str,
    pub layer: SceneLayer,
    pub description: &'static str,
    pub aliases: &'static [&'static str],
}

pub const ASTROLABE_PARTS: [PartDescriptor; 7] = [
    PartDescriptor {
        id: "meridian_ring",
        name: "Meridian Ring",
        layer: SceneLayer::OuterRings,
        description: "วงแหวนเมอริเดียนรอบนอก 48 สเกลองศาสำหรับอ้างอิงแนวตั้ง",
        aliases: &["meridian", "เมอริเดียน", "วงแหวนนอก"],
    },
    PartDescriptor {
        id: "ecliptic_ring",
        name: "Ecliptic Ring",
        layer: SceneLayer::OuterRings,
        description: "วงแหวนสุริยวิถีทองเหลืองเอียงแกนพร้อมหมุดทิศหลัก 4 จุด",
        aliases: &["ecliptic", "สุริยวิถี", "วงแหวนทอง"],
    },
    PartDescriptor {
        id: "equatorial_ring",
        name: "Equatorial Ring",
        layer: SceneLayer::OuterRings,
        description: "วงแหวนศูนย์สูตรคู่สีฟ้า-คราม 60 ขีดสเกลวัดมุมราบ",
        aliases: &["equatorial", "ศูนย์สูตร", "วงแหวนฟ้า"],
    },
    PartDescriptor {
        id: "upper_dome",
        name: "Upper Geodesic Dome",
        layer: SceneLayer::InnerGears,
        description: "โครงโดมจีโอเดสิกซีกบนพร้อมขอบทองเหลืองแยกชั้นได้",
        aliases: &["upper", "upper dome", "โดมบน", "ซีกบน"],
    },
    PartDescriptor {
        id: "lower_dome",
        name: "Lower Geodesic Dome",
        layer: SceneLayer::InnerGears,
        description: "โครงโดมจีโอเดสิกซีกล่างหมุนสวนทางเพื่อถ่วงสมดุล",
        aliases: &["lower", "lower dome", "โดมล่าง", "ซีกล่าง"],
    },
    PartDescriptor {
        id: "caliper_array",
        name: "Caliper Gear Array",
        layer: SceneLayer::InnerGears,
        description: "ชุดคาลิเปอร์และกลไกเฟืองปรับสมดุล 4 แกนรอบจุดศูนย์กลาง",
        aliases: &["caliper", "gear", "gears", "คาลิเปอร์", "เฟือง", "กลไก"],
    },
    PartDescriptor {
        id: "watson_core",
        name: "WATSON Core",
        layer: SceneLayer::WatsonCore,
        description: "แกนกลาง WATSON (Octahedron + Icosahedron + Dual Halos) เต้นตามเสียง",
        aliases: &["core", "watson", "แกนกลาง", "แกน", "วัตสัน"],
    },
];

pub fn find_part_descriptor(query: &str) -> Option<&'static PartDescriptor> {
    let norm = query.trim().to_lowercase();
    if norm.is_empty() {
        return None;
    }
    ASTROLABE_PARTS.iter().find(|p| {
        p.id == norm
            || p.name.to_lowercase() == norm
            || p.name.to_lowercase().contains(&norm)
            || norm.contains(p.id)
            || p.aliases
                .iter()
                .any(|a| norm == *a || norm.contains(*a) || a.contains(norm.as_str()))
    })
}

#[derive(Resource, Debug, Clone)]
pub struct SceneInspectorState {
    pub outer_rings: bool,
    pub inner_gears: bool,
    pub watson_core: bool,
    pub hologram_cards: bool,
    pub selected_part_id: Option<&'static str>,
}

impl Default for SceneInspectorState {
    fn default() -> Self {
        Self {
            outer_rings: true,
            inner_gears: true,
            watson_core: true,
            hologram_cards: true,
            selected_part_id: None,
        }
    }
}

impl SceneInspectorState {
    pub fn is_layer_visible(&self, layer: SceneLayer) -> bool {
        match layer {
            SceneLayer::OuterRings => self.outer_rings,
            SceneLayer::InnerGears => self.inner_gears,
            SceneLayer::WatsonCore => self.watson_core,
            SceneLayer::HologramCards => self.hologram_cards,
        }
    }

    pub fn set_layer_visible(&mut self, layer: SceneLayer, visible: bool) {
        match layer {
            SceneLayer::OuterRings => self.outer_rings = visible,
            SceneLayer::InnerGears => self.inner_gears = visible,
            SceneLayer::WatsonCore => self.watson_core = visible,
            SceneLayer::HologramCards => self.hologram_cards = visible,
        }
    }

    pub fn toggle_layer(&mut self, layer: SceneLayer) {
        let next = !self.is_layer_visible(layer);
        self.set_layer_visible(layer, next);
    }

    pub fn is_layer_solo(&self, layer: SceneLayer) -> bool {
        SceneLayer::ALL
            .iter()
            .all(|&l| self.is_layer_visible(l) == (l == layer))
    }

    pub fn solo_layer(&mut self, layer: SceneLayer) {
        if self.is_layer_solo(layer) {
            self.show_all_layers();
            return;
        }
        for l in SceneLayer::ALL {
            self.set_layer_visible(l, l == layer);
        }
    }

    pub fn show_all_layers(&mut self) {
        self.outer_rings = true;
        self.inner_gears = true;
        self.watson_core = true;
        self.hologram_cards = true;
    }

    pub fn set_layer_by_name(&mut self, name: &str, visible: bool) -> Result<String, String> {
        let norm = name.trim().to_lowercase();
        if matches!(norm.as_str(), "all" | "ทั้งหมด" | "ทุกเลเยอร์") {
            for l in SceneLayer::ALL {
                self.set_layer_visible(l, visible);
            }
            return Ok(if visible {
                "เปิดการแสดงผลครบทุก Layer แล้วครับ".to_string()
            } else {
                "ซ่อนทุก Layer แล้วครับ".to_string()
            });
        }
        let Some(layer) = SceneLayer::from_name(&norm) else {
            return Err(format!("ไม่พบ Layer ชื่อ '{name}' ครับ"));
        };
        self.set_layer_visible(layer, visible);
        let action = if visible { "เปิด" } else { "ปิด" };
        Ok(format!("{action} Layer {} แล้วครับ", layer.thai_label()))
    }

    pub fn selected_part(&self) -> Option<&'static PartDescriptor> {
        let id = self.selected_part_id?;
        ASTROLABE_PARTS.iter().find(|p| p.id == id)
    }

    pub fn toggle_part(&mut self, part_id: &'static str) {
        if self.selected_part_id == Some(part_id) {
            self.selected_part_id = None;
            return;
        }
        if let Some(desc) = ASTROLABE_PARTS.iter().find(|p| p.id == part_id) {
            self.set_layer_visible(desc.layer, true);
            self.selected_part_id = Some(desc.id);
        }
    }

    pub fn clear_selection(&mut self) {
        self.selected_part_id = None;
    }

    pub fn inspect_part_by_name(&mut self, raw: &str) -> Result<String, String> {
        let norm = raw.trim().to_lowercase();
        if norm.is_empty()
            || matches!(
                norm.as_str(),
                "none" | "clear" | "reset" | "off" | "ยกเลิก" | "ปกติ" | "ทั้งหมด"
            )
        {
            self.clear_selection();
            return Ok("ยกเลิกการไฮไลต์ชิ้นส่วนแล้วครับ".to_string());
        }
        let Some(desc) = find_part_descriptor(&norm) else {
            return Err(format!("ไม่พบชิ้นส่วน '{raw}' ใน Astrolabe ครับ"));
        };
        self.set_layer_visible(desc.layer, true);
        self.selected_part_id = Some(desc.id);
        Ok(format!("ไฮไลต์ชิ้นส่วน {} แล้วครับ: {}", desc.name, desc.description))
    }
}

#[derive(Component)]
pub struct AstrolabeRoot;

#[derive(Component, Debug, Clone, Copy)]
pub struct LayerMember(pub SceneLayer);

#[derive(Component, Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct AstrolabePart {
    pub id: &'static str,
    pub name: &'static str,
    pub layer: SceneLayer,
    pub description: &'static str,
}

impl AstrolabePart {
    fn from_desc(desc: &PartDescriptor) -> Self {
        Self {
            id: desc.id,
            name: desc.name,
            layer: desc.layer,
            description: desc.description,
        }
    }
}

#[derive(Component)]
struct PartTintTarget {
    part_id: &'static str,
    base_color: Color,
    highlight_color: Color,
    material: Handle<StandardMaterial>,
    is_core_dynamic: bool,
}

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

#[derive(Component)]
struct HologramCard {
    index: usize,
    base_angle: f32,
    kind: VaultItemKind,
    quad_material: Handle<StandardMaterial>,
    frame_material: Handle<StandardMaterial>,
    texture: Handle<Image>,
}

#[derive(Resource)]
struct CoreMaterials {
    outer: Handle<StandardMaterial>,
    inner: Handle<StandardMaterial>,
    halo_a: Handle<StandardMaterial>,
    halo_b: Handle<StandardMaterial>,
}

#[derive(Resource, Default)]
struct AstrolabeClock {
    elapsed: f32,
}

fn dim_color(color: Color, factor: f32) -> Color {
    let s = color.to_srgba();
    Color::srgba(s.red * factor, s.green * factor, s.blue * factor, s.alpha)
}

fn line_list_mesh(segments: Vec<[f32; 3]>) -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::LineList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, segments);
    mesh
}

fn card_frame_mesh(w: f32, h: f32) -> Mesh {
    let hw = w * 0.5 + 0.014;
    let hh = h * 0.5 + 0.014;
    let b = 0.12_f32.min(w * 0.18).min(h * 0.18);
    let mut segs = Vec::with_capacity(48);

    for z in [0.008_f32, -0.008_f32] {
        // Perimeter hairline rectangle.
        segs.push([-hw, -hh, z]);
        segs.push([hw, -hh, z]);
        segs.push([hw, -hh, z]);
        segs.push([hw, hh, z]);
        segs.push([hw, hh, z]);
        segs.push([-hw, hh, z]);
        segs.push([-hw, hh, z]);
        segs.push([-hw, -hh, z]);

        // Slightly outset corner brackets for holographic framing depth.
        let ow = hw + 0.022;
        let oh = hh + 0.022;
        for (sx, sy) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            segs.push([sx * ow, sy * oh, z]);
            segs.push([sx * (ow - b), sy * oh, z]);
            segs.push([sx * ow, sy * oh, z]);
            segs.push([sx * ow, sy * (oh - b), z]);
        }
    }

    line_list_mesh(segs)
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

fn icosahedron_vertices_and_edges(
    radius: f32,
    subdivisions: usize,
) -> (Vec<Vec3>, Vec<(usize, usize)>) {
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
        let mut midpoints = HashMap::<(usize, usize), usize>::new();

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
            .init_resource::<SceneInspectorState>()
            .add_systems(Startup, spawn_astrolabe)
            .add_systems(
                Update,
                (
                    sync_hologram_cards,
                    animate_astrolabe,
                    animate_hologram_cards,
                    sync_layers_and_part_highlights,
                )
                    .chain(),
            );
    }
}

fn spawn_astrolabe(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // Dedicated per-part material instances allow isolated Gold/Emerald highlighting and dimming.
    let mat_meridian = materials.add(unlit_wire_material(IVORY));
    let mat_ecliptic = materials.add(unlit_wire_material(BRASS));
    let mat_eq_cyan = materials.add(unlit_wire_material(CYAN));
    let mat_eq_indigo = materials.add(unlit_wire_material(INDIGO));
    let mat_upper_shell = materials.add(unlit_wire_material(IVORY));
    let mat_upper_rim = materials.add(unlit_wire_material(BRASS));
    let mat_lower_shell = materials.add(unlit_wire_material(CYAN));
    let mat_lower_rim = materials.add(unlit_wire_material(BRASS));
    let mat_caliper = materials.add(unlit_wire_material(BRASS));

    let mat_core_outer = materials.add(unlit_wire_material(CYAN));
    let mat_core_inner = materials.add(unlit_wire_material(BRASS));
    let mat_core_halo_a = materials.add(unlit_wire_material(IVORY));
    let mat_core_halo_b = materials.add(unlit_wire_material(CYAN));

    commands.insert_resource(CoreMaterials {
        outer: mat_core_outer.clone(),
        inner: mat_core_inner.clone(),
        halo_a: mat_core_halo_a.clone(),
        halo_b: mat_core_halo_b.clone(),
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

    let p_meridian = &ASTROLABE_PARTS[0];
    let p_ecliptic = &ASTROLABE_PARTS[1];
    let p_equatorial = &ASTROLABE_PARTS[2];
    let p_upper = &ASTROLABE_PARTS[3];
    let p_lower = &ASTROLABE_PARTS[4];
    let p_caliper = &ASTROLABE_PARTS[5];
    let p_core = &ASTROLABE_PARTS[6];

    commands
        .spawn((Transform::default(), Visibility::default(), AstrolabeRoot))
        .with_children(|root| {
            root.spawn((
                Mesh3d(meridian_mesh),
                MeshMaterial3d(mat_meridian.clone()),
                Transform::default(),
                Visibility::default(),
                NoFrustumCulling,
                LayerMember(p_meridian.layer),
                AstrolabePart::from_desc(p_meridian),
                PartTintTarget {
                    part_id: p_meridian.id,
                    base_color: IVORY,
                    highlight_color: BRASS,
                    material: mat_meridian,
                    is_core_dynamic: false,
                },
                ExplodablePart {
                    rest_position: Vec3::ZERO,
                    explode_offset: Vec3::new(0.0, 0.0, 0.68),
                    explode_scale_boost: 0.14,
                    spin_speed: Vec3::new(0.0, 0.0, 0.08),
                },
            ));

            root.spawn((
                Mesh3d(ecliptic_mesh),
                MeshMaterial3d(mat_ecliptic.clone()),
                Transform::from_rotation(Quat::from_euler(
                    EulerRot::XYZ,
                    std::f32::consts::PI * 0.34,
                    std::f32::consts::PI * 0.12,
                    0.0,
                )),
                Visibility::default(),
                NoFrustumCulling,
                LayerMember(p_ecliptic.layer),
                AstrolabePart::from_desc(p_ecliptic),
                PartTintTarget {
                    part_id: p_ecliptic.id,
                    base_color: BRASS,
                    highlight_color: EMERALD,
                    material: mat_ecliptic,
                    is_core_dynamic: false,
                },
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
                LayerMember(p_equatorial.layer),
                AstrolabePart::from_desc(p_equatorial),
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
                    MeshMaterial3d(mat_eq_cyan.clone()),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_equatorial.id,
                        base_color: CYAN,
                        highlight_color: BRASS,
                        material: mat_eq_cyan,
                        is_core_dynamic: false,
                    },
                ));
                eq.spawn((
                    Mesh3d(eq_indigo_mesh),
                    MeshMaterial3d(mat_eq_indigo.clone()),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_equatorial.id,
                        base_color: INDIGO,
                        highlight_color: EMERALD,
                        material: mat_eq_indigo,
                        is_core_dynamic: false,
                    },
                ));
            });

            root.spawn((
                Transform::default(),
                Visibility::default(),
                LayerMember(p_upper.layer),
                AstrolabePart::from_desc(p_upper),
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
                    MeshMaterial3d(mat_upper_shell.clone()),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_upper.id,
                        base_color: IVORY,
                        highlight_color: BRASS,
                        material: mat_upper_shell,
                        is_core_dynamic: false,
                    },
                ));
                upper.spawn((
                    Mesh3d(rim_mesh.clone()),
                    MeshMaterial3d(mat_upper_rim.clone()),
                    Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_upper.id,
                        base_color: BRASS,
                        highlight_color: EMERALD,
                        material: mat_upper_rim,
                        is_core_dynamic: false,
                    },
                ));
            });

            root.spawn((
                Transform::default(),
                Visibility::default(),
                LayerMember(p_lower.layer),
                AstrolabePart::from_desc(p_lower),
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
                    MeshMaterial3d(mat_lower_shell.clone()),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_lower.id,
                        base_color: CYAN,
                        highlight_color: BRASS,
                        material: mat_lower_shell,
                        is_core_dynamic: false,
                    },
                ));
                lower.spawn((
                    Mesh3d(rim_mesh),
                    MeshMaterial3d(mat_lower_rim.clone()),
                    Transform::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_lower.id,
                        base_color: BRASS,
                        highlight_color: EMERALD,
                        material: mat_lower_rim,
                        is_core_dynamic: false,
                    },
                ));
            });

            root.spawn((
                Transform::default(),
                Visibility::default(),
                LayerMember(p_caliper.layer),
                AstrolabePart::from_desc(p_caliper),
            ))
            .with_children(|calipers| {
                for i in 0..4 {
                    let angle = (i as f32 / 4.0) * TAU + std::f32::consts::FRAC_PI_4;
                    let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
                    let rest = dir * 0.96;
                    calipers.spawn((
                        Mesh3d(caliper_mesh.clone()),
                        MeshMaterial3d(mat_caliper.clone()),
                        Transform::from_translation(rest)
                            .with_rotation(Quat::from_rotation_y(-angle)),
                        NoFrustumCulling,
                        PartTintTarget {
                            part_id: p_caliper.id,
                            base_color: BRASS,
                            highlight_color: EMERALD,
                            material: mat_caliper.clone(),
                            is_core_dynamic: false,
                        },
                        ExplodablePart {
                            rest_position: rest,
                            explode_offset: dir * 0.88,
                            explode_scale_boost: 0.12,
                            spin_speed: Vec3::new(0.24, 0.0, 0.0),
                        },
                    ));
                }
            });

            root.spawn((
                Transform::default(),
                Visibility::default(),
                WatsonCoreRoot,
                LayerMember(p_core.layer),
                AstrolabePart::from_desc(p_core),
            ))
            .with_children(|core| {
                core.spawn((
                    Mesh3d(core_outer_mesh),
                    MeshMaterial3d(mat_core_outer.clone()),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_core.id,
                        base_color: CYAN,
                        highlight_color: EMERALD,
                        material: mat_core_outer,
                        is_core_dynamic: true,
                    },
                    WatsonCoreRing {
                        spin_axis: Vec3::new(0.45, 1.0, 0.0).normalize(),
                        speed_scale: 1.0,
                    },
                ));
                core.spawn((
                    Mesh3d(core_inner_mesh),
                    MeshMaterial3d(mat_core_inner.clone()),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_core.id,
                        base_color: BRASS,
                        highlight_color: BRASS,
                        material: mat_core_inner,
                        is_core_dynamic: true,
                    },
                    WatsonCoreRing {
                        spin_axis: Vec3::new(0.0, -1.0, 0.6).normalize(),
                        speed_scale: 1.65,
                    },
                ));
                core.spawn((
                    Mesh3d(halo_a_mesh),
                    MeshMaterial3d(mat_core_halo_a.clone()),
                    Transform::from_rotation(Quat::from_rotation_x(
                        std::f32::consts::PI * 0.42,
                    )),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_core.id,
                        base_color: IVORY,
                        highlight_color: BRASS,
                        material: mat_core_halo_a,
                        is_core_dynamic: true,
                    },
                    WatsonCoreRing {
                        spin_axis: Vec3::Z,
                        speed_scale: 0.9,
                    },
                ));
                core.spawn((
                    Mesh3d(halo_b_mesh),
                    MeshMaterial3d(mat_core_halo_b.clone()),
                    Transform::from_rotation(Quat::from_rotation_y(
                        std::f32::consts::PI * 0.48,
                    )),
                    NoFrustumCulling,
                    PartTintTarget {
                        part_id: p_core.id,
                        base_color: CYAN,
                        highlight_color: EMERALD,
                        material: mat_core_halo_b,
                        is_core_dynamic: true,
                    },
                    WatsonCoreRing {
                        spin_axis: Vec3::NEG_X,
                        speed_scale: 0.75,
                    },
                ));
            });
        });
}

fn sync_hologram_cards(
    mut commands: Commands,
    mut omnicron: ResMut<OmnicronState>,
    mut inspector: ResMut<SceneInspectorState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    existing_q: Query<(Entity, &HologramCard)>,
) {
    let Some(pending) = omnicron.take_pending_textures() else {
        return;
    };

    for (entity, card) in &existing_q {
        images.remove(&card.texture);
        materials.remove(&card.quad_material);
        materials.remove(&card.frame_material);
        commands.entity(entity).despawn();
    }

    if pending.is_empty() {
        return;
    }

    // Ensure the Hologram Cards layer is visible whenever the operator summons vault items.
    inspector.hologram_cards = true;
    let total = pending.len();

    for (i, item) in pending.into_iter().enumerate() {
        let tex_image = Image::new(
            Extent3d {
                width: item.width,
                height: item.height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            item.rgba,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::RENDER_WORLD,
        );
        let tex_handle = images.add(tex_image);

        let aspect = (item.height as f32 / item.width.max(1) as f32).clamp(0.55, 1.15);
        let card_w = 1.18_f32;
        let card_h = card_w * aspect;
        let quad_mesh = meshes.add(Rectangle::new(card_w, card_h));
        let frame_mesh = meshes.add(card_frame_mesh(card_w, card_h));

        let quad_material = materials.add(StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(tex_handle.clone()),
            unlit: true,
            alpha_mode: AlphaMode::Blend,
            cull_mode: None,
            ..default()
        });

        let frame_color = match item.card.kind {
            VaultItemKind::Image | VaultItemKind::Pdf => BRASS,
            VaultItemKind::Note => EMERALD,
        };
        let frame_material = materials.add(unlit_wire_material(frame_color));

        let base_angle = (i as f32 / total as f32) * TAU;
        let start_pos = Vec3::new(base_angle.sin() * 2.1, 0.0, base_angle.cos() * 2.1);

        commands
            .spawn((
                Mesh3d(quad_mesh),
                MeshMaterial3d(quad_material.clone()),
                Transform::from_translation(start_pos).with_scale(Vec3::splat(0.15)),
                Visibility::default(),
                NoFrustumCulling,
                LayerMember(SceneLayer::HologramCards),
                HologramCard {
                    index: item.card.index,
                    base_angle,
                    kind: item.card.kind,
                    quad_material,
                    frame_material: frame_material.clone(),
                    texture: tex_handle,
                },
            ))
            .with_children(|parent| {
                parent.spawn((
                    Mesh3d(frame_mesh),
                    MeshMaterial3d(frame_material),
                    Transform::default(),
                    NoFrustumCulling,
                ));
            });
    }
}

#[allow(clippy::too_many_arguments)]
fn animate_astrolabe(
    time: Res<Time>,
    holo: Res<HoloState>,
    watson: Res<WatsonState>,
    audio: Res<AudioState>,
    telemetry: Res<SystemTelemetry>,
    core_mats: Res<CoreMaterials>,
    mut clock: ResMut<AstrolabeClock>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut root_q: Query<
        &mut Transform,
        (
            With<AstrolabeRoot>,
            Without<ExplodablePart>,
            Without<WatsonCoreRoot>,
            Without<WatsonCoreRing>,
        ),
    >,
    mut parts_q: Query<
        (&ExplodablePart, &mut Transform),
        (
            Without<AstrolabeRoot>,
            Without<WatsonCoreRoot>,
            Without<WatsonCoreRing>,
        ),
    >,
    mut core_root_q: Query<
        &mut Transform,
        (
            With<WatsonCoreRoot>,
            Without<AstrolabeRoot>,
            Without<ExplodablePart>,
            Without<WatsonCoreRing>,
        ),
    >,
    mut core_rings_q: Query<
        (&WatsonCoreRing, &mut Transform),
        (
            Without<AstrolabeRoot>,
            Without<ExplodablePart>,
            Without<WatsonCoreRoot>,
        ),
    >,
) {
    let dt = if holo.motion_paused {
        0.0
    } else {
        time.delta_secs().min(0.05)
    };
    clock.elapsed += dt;

    if let Ok(mut root_tf) = root_q.single_mut() {
        root_tf.rotation =
            Quat::from_euler(EulerRot::YXZ, holo.current_rot_y, holo.current_rot_x, 0.0);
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
    let load = telemetry.load_factor();
    let severity = telemetry.severity();
    let core_status = if audio.is_recording || audio.vad_speech_detected {
        WatsonStatus::Listening
    } else {
        watson.status
    };

    let (pulse, base_spin, outer_col, inner_col, halo_a_col, halo_b_col) = match core_status {
        WatsonStatus::Idle => {
            let pulse_freq = 2.2 + load * 3.6;
            let pulse_amp = match severity {
                TelemetrySeverity::Normal => 0.045 + load * 0.025,
                TelemetrySeverity::HighLoad => 0.065 + load * 0.03,
                TelemetrySeverity::CriticalHeat => 0.095,
            };
            let idle_pulse = if holo.motion_paused {
                1.0
            } else {
                1.0 + (t * pulse_freq).sin() * pulse_amp
            };
            let spin = 0.28 + load * 0.65;
            match severity {
                TelemetrySeverity::Normal => (idle_pulse, spin, EMERALD, BRASS, IVORY, EMERALD),
                TelemetrySeverity::HighLoad => (idle_pulse, spin, BRASS, IVORY, BRASS, CYAN),
                TelemetrySeverity::CriticalHeat => {
                    (idle_pulse, spin + 0.35, CRIMSON, BRASS, CRIMSON, IVORY)
                }
            }
        }
        WatsonStatus::Listening => {
            let thermal_halo = if severity == TelemetrySeverity::CriticalHeat {
                CRIMSON
            } else {
                BRIGHT_CYAN
            };
            (
                if holo.motion_paused {
                    1.08
                } else {
                    1.06 + (t * 8.4).sin() * 0.08 + voice_rms * 0.38
                },
                0.85 + voice_rms * 2.4,
                BRIGHT_CYAN,
                IVORY,
                CYAN,
                thermal_halo,
            )
        }
        WatsonStatus::Speaking => {
            let cadence =
                (t * 11.5).sin() * 0.55 + (t * 19.3).sin() * 0.28 + (t * 5.2).sin() * 0.17;
            let thermal_halo = match severity {
                TelemetrySeverity::Normal => EMERALD,
                TelemetrySeverity::HighLoad => BRASS,
                TelemetrySeverity::CriticalHeat => CRIMSON,
            };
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
                thermal_halo,
            )
        }
    };

    if let Some(mut m) = materials.get_mut(&core_mats.outer) {
        m.base_color = outer_col;
    }
    if let Some(mut m) = materials.get_mut(&core_mats.inner) {
        m.base_color = inner_col;
    }
    if let Some(mut m) = materials.get_mut(&core_mats.halo_a) {
        m.base_color = halo_a_col;
    }
    if let Some(mut m) = materials.get_mut(&core_mats.halo_b) {
        m.base_color = halo_b_col;
    }

    if let Ok(mut core_tf) = core_root_q.single_mut() {
        core_tf.scale = Vec3::splat(pulse * (1.0 + explode * 0.18));
    }

    if !holo.motion_paused {
        for (ring, mut tf) in &mut core_rings_q {
            tf.rotation = tf.rotation
                * Quat::from_axis_angle(ring.spin_axis, base_spin * ring.speed_scale * dt);
        }
    }
}

fn animate_hologram_cards(
    time: Res<Time>,
    holo: Res<HoloState>,
    omnicron: Res<OmnicronState>,
    clock: Res<AstrolabeClock>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cards_q: Query<(&HologramCard, &mut Transform)>,
) {
    let dt = time.delta_secs().min(0.05);
    let smooth = 1.0 - (-9.5 * dt).exp();
    let any_focused = omnicron.focused_index.is_some();
    let orbit_radius = 1.98 + holo.current_explode * 0.92;

    for (card, mut tf) in &mut cards_q {
        let is_focused = omnicron.focused_index == Some(card.index);
        let (target_pos, target_scale, target_rot, quad_tint, frame_col) = if is_focused {
            (
                Vec3::new(0.0, 0.0, 2.35),
                Vec3::splat(1.62),
                Quat::IDENTITY,
                Color::WHITE,
                EMERALD,
            )
        } else {
            let angle = card.base_angle + holo.current_rot_y * 0.55 + clock.elapsed * 0.16;
            let r = if any_focused {
                orbit_radius + 0.48
            } else {
                orbit_radius
            };
            let z_shift = if any_focused { -0.65 } else { 0.0 };
            let bob_y = (clock.elapsed * 1.1 + card.base_angle).sin() * 0.14;
            let pos = Vec3::new(angle.sin() * r, bob_y, angle.cos() * r * 0.62 + z_shift);
            let gentle_yaw = (angle.sin() * -0.18).clamp(-0.22, 0.22);
            let rot = Quat::from_rotation_y(gentle_yaw);
            let tint = if any_focused {
                Color::srgba(0.45, 0.48, 0.55, 0.72)
            } else {
                Color::srgba(0.96, 0.97, 1.0, 0.96)
            };
            let base_frame = match card.kind {
                VaultItemKind::Image | VaultItemKind::Pdf => BRASS,
                VaultItemKind::Note => EMERALD,
            };
            let f_col = if any_focused {
                dim_color(base_frame, 0.45)
            } else {
                base_frame
            };
            (pos, Vec3::splat(1.0), rot, tint, f_col)
        };

        tf.translation = tf.translation.lerp(target_pos, smooth);
        tf.scale = tf.scale.lerp(target_scale, smooth);
        tf.rotation = tf.rotation.slerp(target_rot, smooth);

        if let Some(mut mat) = materials.get_mut(&card.quad_material) {
            mat.base_color = quad_tint;
        }
        if let Some(mut fmat) = materials.get_mut(&card.frame_material) {
            fmat.base_color = frame_col;
        }
    }
}

fn sync_layers_and_part_highlights(
    inspector: Res<SceneInspectorState>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut layer_q: Query<(&LayerMember, &mut Visibility)>,
    tint_q: Query<&PartTintTarget>,
) {
    for (member, mut vis) in &mut layer_q {
        let desired = if inspector.is_layer_visible(member.0) {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *vis != desired {
            *vis = desired;
        }
    }

    let selected = inspector.selected_part_id;
    for target in &tint_q {
        let Some(mut mat) = materials.get_mut(&target.material) else {
            continue;
        };
        match selected {
            Some(sel_id) if sel_id == target.part_id => {
                mat.base_color = target.highlight_color;
            }
            Some(_) => {
                let source_col = if target.is_core_dynamic {
                    mat.base_color
                } else {
                    target.base_color
                };
                mat.base_color = dim_color(source_col, 0.22);
            }
            None => {
                if !target.is_core_dynamic {
                    mat.base_color = target.base_color;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_toggle_solo_and_show_all_work_reliably() {
        let mut inspector = SceneInspectorState::default();
        assert!(SceneLayer::ALL.iter().all(|&l| inspector.is_layer_visible(l)));

        inspector.toggle_layer(SceneLayer::OuterRings);
        assert!(!inspector.is_layer_visible(SceneLayer::OuterRings));
        assert!(inspector.is_layer_visible(SceneLayer::InnerGears));

        inspector.solo_layer(SceneLayer::WatsonCore);
        assert!(inspector.is_layer_solo(SceneLayer::WatsonCore));
        assert!(!inspector.is_layer_visible(SceneLayer::OuterRings));
        assert!(!inspector.is_layer_visible(SceneLayer::InnerGears));
        assert!(inspector.is_layer_visible(SceneLayer::WatsonCore));
        assert!(!inspector.is_layer_visible(SceneLayer::HologramCards));

        // Clicking Solo again on the already-soloed layer restores all layers.
        inspector.solo_layer(SceneLayer::WatsonCore);
        assert!(SceneLayer::ALL.iter().all(|&l| inspector.is_layer_visible(l)));

        assert_eq!(
            SceneLayer::from_name("วงแหวนรอบนอก"),
            Some(SceneLayer::OuterRings)
        );
        assert_eq!(
            SceneLayer::from_name("hologram_cards"),
            Some(SceneLayer::HologramCards)
        );
        assert!(inspector.set_layer_by_name("all", false).is_ok());
        assert!(SceneLayer::ALL.iter().all(|&l| !inspector.is_layer_visible(l)));
        inspector.show_all_layers();
        assert!(SceneLayer::ALL.iter().all(|&l| inspector.is_layer_visible(l)));
    }

    #[test]
    fn part_selection_highlights_enables_hidden_layer_and_clears() {
        let mut inspector = SceneInspectorState::default();
        inspector.set_layer_visible(SceneLayer::InnerGears, false);

        let msg = inspector
            .inspect_part_by_name("caliper")
            .expect("caliper part should match");
        assert!(msg.contains("Caliper Gear Array"));
        assert_eq!(inspector.selected_part_id, Some("caliper_array"));
        assert!(inspector.is_layer_visible(SceneLayer::InnerGears));

        // Re-clicking active part toggles selection off.
        inspector.toggle_part("caliper_array");
        assert_eq!(inspector.selected_part_id, None);

        // Thai alias matching works and "none" clears selection cleanly.
        assert!(inspector.inspect_part_by_name("วงแหวนสุริยวิถี").is_ok());
        assert_eq!(inspector.selected_part_id, Some("ecliptic_ring"));
        assert!(inspector.inspect_part_by_name("none").is_ok());
        assert_eq!(inspector.selected_part_id, None);
    }
}
