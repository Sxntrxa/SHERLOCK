use bevy::prelude::*;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const POLL_INTERVAL_MS: u64 = 2_000;
const SLEEP_SLICE_MS: u64 = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TelemetrySeverity {
    #[default]
    Normal,
    HighLoad,
    CriticalHeat,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TelemetrySnapshot {
    pub cpu_pct: f32,
    pub ram_pct: f32,
    pub temp_celsius: Option<f32>,
    pub has_sample: bool,
}

impl TelemetrySnapshot {
    pub fn severity(&self) -> TelemetrySeverity {
        let temp = self.temp_celsius.unwrap_or(0.0);
        if temp >= 85.0 || self.cpu_pct >= 92.0 {
            TelemetrySeverity::CriticalHeat
        } else if temp >= 72.0 || self.cpu_pct >= 70.0 || self.ram_pct >= 80.0 {
            TelemetrySeverity::HighLoad
        } else {
            TelemetrySeverity::Normal
        }
    }

    /// Normalized 0.0..=1.0 load index used to modulate WATSON Core pulse cadence.
    pub fn load_factor(&self) -> f32 {
        let cpu_norm = (self.cpu_pct / 100.0).clamp(0.0, 1.0);
        let ram_norm = (self.ram_pct / 100.0).clamp(0.0, 1.0);
        let temp_norm = self
            .temp_celsius
            .map(|t| ((t - 40.0) / 50.0).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        cpu_norm.max(temp_norm).max(ram_norm * 0.65)
    }

    pub fn compact_hud_label(&self) -> String {
        if !self.has_sample {
            return "CPU --% | RAM --% | --°C".to_string();
        }
        let cpu = self.cpu_pct.clamp(0.0, 100.0).round() as u32;
        let ram = self.ram_pct.clamp(0.0, 100.0).round() as u32;
        match self.temp_celsius {
            Some(t) => format!("CPU {cpu:2}% | RAM {ram:2}% | {:.0}°C", t.clamp(0.0, 150.0)),
            None => format!("CPU {cpu:2}% | RAM {ram:2}% | --°C"),
        }
    }
}

#[derive(Resource)]
pub struct SystemTelemetry {
    pub snapshot: TelemetrySnapshot,
    shared: Arc<Mutex<TelemetrySnapshot>>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl SystemTelemetry {
    pub fn new() -> Self {
        let shared = Arc::new(Mutex::new(TelemetrySnapshot::default()));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let shared_bg = Arc::clone(&shared);
        let stop_bg = Arc::clone(&stop_flag);

        let worker = thread::Builder::new()
            .name("sherlock-sys-telemetry".to_string())
            .spawn(move || telemetry_worker_loop(shared_bg, stop_bg))
            .ok();

        Self {
            snapshot: TelemetrySnapshot::default(),
            shared,
            stop_flag,
            worker,
        }
    }

    pub fn severity(&self) -> TelemetrySeverity {
        self.snapshot.severity()
    }

    pub fn load_factor(&self) -> f32 {
        self.snapshot.load_factor()
    }

    pub fn compact_hud_label(&self) -> String {
        self.snapshot.compact_hud_label()
    }
}

impl Default for SystemTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SystemTelemetry {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

pub struct TelemetryPlugin;

impl Plugin for TelemetryPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SystemTelemetry>()
            .add_systems(Update, sync_telemetry_resource);
    }
}

fn sync_telemetry_resource(mut telemetry: ResMut<SystemTelemetry>) {
    let latest = telemetry.shared.try_lock().ok().map(|guard| *guard);
    if let Some(snap) = latest {
        telemetry.snapshot = snap;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTotals {
    pub idle: u64,
    pub total: u64,
}

pub fn parse_proc_stat_cpu_totals(content: &str) -> Option<CpuTotals> {
    let first_line = content.lines().find(|l| l.starts_with("cpu "))?;
    let mut nums = first_line
        .split_whitespace()
        .skip(1)
        .filter_map(|tok| tok.parse::<u64>().ok());

    let user = nums.next()?;
    let nice = nums.next()?;
    let system = nums.next()?;
    let idle = nums.next()?;
    let iowait = nums.next().unwrap_or(0);
    let irq = nums.next().unwrap_or(0);
    let softirq = nums.next().unwrap_or(0);
    let steal = nums.next().unwrap_or(0);

    let idle_all = idle.saturating_add(iowait);
    let non_idle = user
        .saturating_add(nice)
        .saturating_add(system)
        .saturating_add(irq)
        .saturating_add(softirq)
        .saturating_add(steal);
    let total = idle_all.saturating_add(non_idle);

    Some(CpuTotals {
        idle: idle_all,
        total,
    })
}

pub fn compute_cpu_usage_pct(prev: CpuTotals, curr: CpuTotals) -> f32 {
    let delta_total = curr.total.saturating_sub(prev.total);
    if delta_total == 0 {
        return 0.0;
    }
    let delta_idle = curr.idle.saturating_sub(prev.idle).min(delta_total);
    let busy = delta_total - delta_idle;
    ((busy as f64 / delta_total as f64) * 100.0).clamp(0.0, 100.0) as f32
}

pub fn parse_proc_meminfo_usage_pct(content: &str) -> Option<f32> {
    let mut mem_total: Option<u64> = None;
    let mut mem_available: Option<u64> = None;
    let mut mem_free: u64 = 0;
    let mut buffers: u64 = 0;
    let mut cached: u64 = 0;

    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let value = rest
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok());
        let Some(kb) = value else {
            continue;
        };
        match key.trim() {
            "MemTotal" => mem_total = Some(kb),
            "MemAvailable" => mem_available = Some(kb),
            "MemFree" => mem_free = kb,
            "Buffers" => buffers = kb,
            "Cached" => cached = kb,
            _ => {}
        }
    }

    let total = mem_total.filter(|&t| t > 0)?;
    let avail = mem_available
        .unwrap_or_else(|| mem_free.saturating_add(buffers).saturating_add(cached))
        .min(total);
    let used = total - avail;
    Some(((used as f64 / total as f64) * 100.0).clamp(0.0, 100.0) as f32)
}

fn thermal_zone_priority(zone_type: &str) -> Option<u8> {
    let lower = zone_type.trim().to_ascii_lowercase();
    if lower == "x86_pkg_temp" || lower.contains("x86_pkg") {
        Some(100)
    } else if lower == "tcpu" || lower == "coretemp" || lower == "k10temp" {
        Some(90)
    } else if lower.contains("cpu") {
        Some(80)
    } else if lower == "acpitz" {
        Some(60)
    } else if lower.contains("iwlwifi") || lower.contains("int3400") || lower.contains("pch") {
        None
    } else {
        Some(20)
    }
}

pub fn select_cpu_thermal_celsius(zones: &[(String, i64)]) -> Option<f32> {
    let mut best: Option<(u8, f32)> = None;
    for (zone_type, raw_temp) in zones {
        let Some(prio) = thermal_zone_priority(zone_type) else {
            continue;
        };
        let celsius = if *raw_temp > 1_000 {
            *raw_temp as f32 / 1_000.0
        } else {
            *raw_temp as f32
        };
        if !(5.0..=130.0).contains(&celsius) {
            continue;
        }
        match best {
            None => best = Some((prio, celsius)),
            Some((best_prio, best_temp)) => {
                if prio > best_prio || (prio == best_prio && celsius > best_temp) {
                    best = Some((prio, celsius));
                }
            }
        }
    }
    best.map(|(_, c)| c)
}

fn read_system_thermal_celsius() -> Option<f32> {
    let thermal_root = Path::new("/sys/class/thermal");
    let entries = fs::read_dir(thermal_root).ok()?;
    let mut zones = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("thermal_zone") {
            continue;
        }
        let path = entry.path();
        let Ok(zone_type) = fs::read_to_string(path.join("type")) else {
            continue;
        };
        let Ok(temp_raw) = fs::read_to_string(path.join("temp")) else {
            continue;
        };
        if let Ok(val) = temp_raw.trim().parse::<i64>() {
            zones.push((zone_type.trim().to_string(), val));
        }
    }
    select_cpu_thermal_celsius(&zones)
}

fn sample_proc_cpu() -> Option<CpuTotals> {
    let content = fs::read_to_string("/proc/stat").ok()?;
    parse_proc_stat_cpu_totals(&content)
}

fn sample_proc_ram() -> Option<f32> {
    let content = fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo_usage_pct(&content)
}

fn telemetry_worker_loop(shared: Arc<Mutex<TelemetrySnapshot>>, stop_flag: Arc<AtomicBool>) {
    let mut prev_cpu = sample_proc_cpu();

    // Short warm-up sample so CPU % is populated right after launch without waiting 2 full seconds.
    if !stop_flag.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(250));
    }

    while !stop_flag.load(Ordering::Relaxed) {
        let curr_cpu = sample_proc_cpu();
        let cpu_pct = match (prev_cpu, curr_cpu) {
            (Some(p), Some(c)) => compute_cpu_usage_pct(p, c),
            _ => 0.0,
        };
        prev_cpu = curr_cpu;

        let ram_pct = sample_proc_ram().unwrap_or(0.0);
        let temp_celsius = read_system_thermal_celsius();

        if let Ok(mut guard) = shared.lock() {
            *guard = TelemetrySnapshot {
                cpu_pct,
                ram_pct,
                temp_celsius,
                has_sample: true,
            };
        }

        let slices = POLL_INTERVAL_MS / SLEEP_SLICE_MS;
        for _ in 0..slices {
            if stop_flag.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep(Duration::from_millis(SLEEP_SLICE_MS));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_stat_meminfo_and_prioritizes_cpu_thermal_zone() {
        let stat_a = "cpu  1000 100 300 8000 200 50 50 0 0 0\ncpu0 500 50 150 4000 100 25 25 0 0 0\n";
        let stat_b = "cpu  1300 100 400 8500 200 50 50 0 0 0\n";

        let a = parse_proc_stat_cpu_totals(stat_a).expect("parse stat_a");
        let b = parse_proc_stat_cpu_totals(stat_b).expect("parse stat_b");
        // Delta busy = 300 + 100 = 400, delta idle = 500, delta total = 900 -> 44.44%
        let cpu = compute_cpu_usage_pct(a, b);
        assert!((cpu - 44.4444).abs() < 0.05, "unexpected cpu {cpu}");

        let meminfo = "\
MemTotal:       16000000 kB
MemFree:         2000000 kB
MemAvailable:    6000000 kB
Buffers:          500000 kB
Cached:          3500000 kB
";
        let ram = parse_proc_meminfo_usage_pct(meminfo).expect("parse meminfo");
        // Used = 10_000_000 / 16_000_000 = 62.5%
        assert!((ram - 62.5).abs() < 0.01, "unexpected ram {ram}");

        let zones = vec![
            ("INT3400 Thermal".to_string(), 20000),
            ("iwlwifi_1".to_string(), 41000),
            ("acpitz".to_string(), 58000),
            ("TCPU".to_string(), 62000),
            ("x86_pkg_temp".to_string(), 64500),
        ];
        let temp = select_cpu_thermal_celsius(&zones).expect("selected x86_pkg_temp");
        assert!((temp - 64.5).abs() < 0.01);

        let normal = TelemetrySnapshot {
            cpu_pct: 25.0,
            ram_pct: 48.0,
            temp_celsius: Some(55.0),
            has_sample: true,
        };
        assert_eq!(normal.severity(), TelemetrySeverity::Normal);
        assert_eq!(normal.compact_hud_label(), "CPU 25% | RAM 48% | 55°C");

        let high = TelemetrySnapshot {
            cpu_pct: 76.0,
            ram_pct: 60.0,
            temp_celsius: Some(74.0),
            has_sample: true,
        };
        assert_eq!(high.severity(), TelemetrySeverity::HighLoad);

        let hot = TelemetrySnapshot {
            cpu_pct: 40.0,
            ram_pct: 50.0,
            temp_celsius: Some(87.0),
            has_sample: true,
        };
        assert_eq!(hot.severity(), TelemetrySeverity::CriticalHeat);
    }
}
