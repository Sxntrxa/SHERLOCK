mod astrolabe;
mod health;
mod hud;
mod optics;
mod vision;
mod watson;

use crate::astrolabe::AstrolabePlugin;
use crate::health::HealthPlugin;
use crate::hud::HudPlugin;
use crate::optics::OpticsPlugin;
use crate::vision::VisionPlugin;
use crate::watson::WatsonPlugin;
use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};
use bevy_egui::EguiPlugin;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "SHERLOCK | Local 3D Astrolabe & WATSON Core".to_string(),
                resolution: WindowResolution::new(1280, 800),
                present_mode: PresentMode::AutoVsync,
                ..default()
            }),
            ..default()
        }))
        .add_plugins(EguiPlugin::default())
        .add_plugins((
            OpticsPlugin,
            AstrolabePlugin,
            WatsonPlugin,
            HealthPlugin,
            VisionPlugin,
            HudPlugin,
        ))
        .run();
}
