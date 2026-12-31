use bevy::prelude::*;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

pub const OMNICRON_URL: &str = "http://127.0.0.1:3005";

#[derive(Debug, Clone)]
pub enum OmnicronLinkStatus {
    Checking,
    Online { http_status: u16, latency_ms: u64 },
    Offline { reason: String },
}

#[derive(Resource)]
pub struct OmnicronHealth {
    pub status: OmnicronLinkStatus,
    request_tx: Mutex<Sender<()>>,
    result_rx: Mutex<Receiver<OmnicronLinkStatus>>,
    poll_timer: Timer,
}

impl OmnicronHealth {
    pub fn request_probe(&mut self) {
        self.status = OmnicronLinkStatus::Checking;
        if let Ok(tx) = self.request_tx.lock() {
            let _ = tx.send(());
        }
    }
}

pub struct HealthPlugin;

impl Plugin for HealthPlugin {
    fn build(&self, app: &mut App) {
        let (req_tx, req_rx) = mpsc::channel::<()>();
        let (res_tx, res_rx) = mpsc::channel::<OmnicronLinkStatus>();

        let _ = req_tx.send(());

        thread::Builder::new()
            .name("sherlock-omnicron-health".to_string())
            .spawn(move || health_worker_loop(req_rx, res_tx))
            .expect("failed to spawn OMNICRON health probe thread");

        app.insert_resource(OmnicronHealth {
            status: OmnicronLinkStatus::Checking,
            request_tx: Mutex::new(req_tx),
            result_rx: Mutex::new(res_rx),
            poll_timer: Timer::from_seconds(5.0, TimerMode::Repeating),
        })
        .add_systems(Update, poll_omnicron_health);
    }
}

fn health_worker_loop(req_rx: Receiver<()>, res_tx: Sender<OmnicronLinkStatus>) {
    let client = match reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(800))
        .build()
    {
        Ok(c) => c,
        Err(err) => {
            let _ = res_tx.send(OmnicronLinkStatus::Offline {
                reason: format!("HTTP client error: {err}"),
            });
            return;
        }
    };

    while req_rx.recv().is_ok() {
        // Drain queued duplicate trigger requests so only one HTTP probe executes per burst.
        while req_rx.try_recv().is_ok() {}

        let started = Instant::now();
        let status = match client.get(OMNICRON_URL).send() {
            Ok(resp) => OmnicronLinkStatus::Online {
                http_status: resp.status().as_u16(),
                latency_ms: started.elapsed().as_millis() as u64,
            },
            Err(err) => OmnicronLinkStatus::Offline {
                reason: err.to_string(),
            },
        };

        if res_tx.send(status).is_err() {
            break;
        }
    }
}

fn poll_omnicron_health(time: Res<Time>, mut health: ResMut<OmnicronHealth>) {
    let mut latest = None;
    if let Ok(rx) = health.result_rx.lock() {
        while let Ok(update) = rx.try_recv() {
            latest = Some(update);
        }
    }
    if let Some(update) = latest {
        health.status = update;
    }

    health.poll_timer.tick(time.delta());
    if health.poll_timer.just_finished() {
        if let Ok(tx) = health.request_tx.lock() {
            let _ = tx.send(());
        }
    }
}
