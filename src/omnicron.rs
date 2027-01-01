use crate::watson::{read_env_or_dotenv, LogTone, WatsonState};
use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use bevy::prelude::*;
use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::JpegDecoder;

pub const OMNICRON_URL: &str = "http://127.0.0.1:3005";
pub const MAX_HOLOGRAM_CARDS: usize = 6;
const MAX_LOCAL_SCAN_DEPTH: usize = 3;
const MAX_LOCAL_SCAN_ITEMS: usize = 240;

const THAI_FONT_PATHS: [&str; 4] = [
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/tlwg/Loma.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "/usr/share/fonts/truetype/tlwg/Waree.ttf",
];

const LATIN_FONT_PATHS: [&str; 3] = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OmnicronLinkStatus {
    Checking,
    Online {
        latency_ms: u64,
        item_count: usize,
    },
    LocalVault {
        dir_label: String,
        dir_path: String,
        item_count: usize,
    },
    Offline {
        reason: String,
    },
}

impl OmnicronLinkStatus {
    pub fn hud_badge(&self) -> &'static str {
        match self {
            Self::Checking => "CHECKING...",
            Self::Online { .. } => "ONLINE (:3005)",
            Self::LocalVault { .. } => "LOCAL VAULT",
            Self::Offline { .. } => "OFFLINE",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaultItemKind {
    Image,
    Note,
    Pdf,
}

impl VaultItemKind {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Image => "IMAGE",
            Self::Note => "NOTE",
            Self::Pdf => "PDF",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VaultSource {
    OmnicronHttp {
        base_url: String,
        stored_name: Option<String>,
        artifact_id: String,
    },
    LocalFile {
        path: PathBuf,
    },
    LocalNoteInline,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultItem {
    pub id: String,
    pub title: String,
    pub kind: VaultItemKind,
    pub domain: String,
    pub tags: Vec<String>,
    pub summary: String,
    pub full_text: String,
    pub size_label: String,
    pub created_at: String,
    pub pinned: bool,
    pub source_label: String,
    pub source: VaultSource,
    pub cached_preview_path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HologramInlineMedia {
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HologramFocusContext {
    pub index: usize,
    pub title: String,
    pub kind: VaultItemKind,
    pub source_label: String,
    pub text_body: String,
    pub inline_media: Option<HologramInlineMedia>,
}

#[derive(Debug, Clone)]
pub struct ActiveHologramCard {
    pub index: usize,
    pub id: String,
    pub title: String,
    pub kind: VaultItemKind,
    pub source_label: String,
    pub summary: String,
    pub full_text: String,
    pub inline_media: Option<HologramInlineMedia>,
}

#[derive(Debug, Clone)]
pub struct PendingCardTexture {
    pub card: ActiveHologramCard,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct OmnicronArtifactDto {
    id: String,
    title: String,
    #[serde(rename = "type")]
    item_type: String,
    #[serde(default)]
    domain: String,
    #[serde(default)]
    size_label: String,
    #[serde(default)]
    created_at: String,
    #[serde(default)]
    pinned: bool,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    notes: String,
    #[serde(default)]
    file_name: Option<String>,
    #[serde(default)]
    stored_name: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

enum WorkerCommand {
    Probe,
    Summon {
        query: Option<String>,
        limit: usize,
    },
    SaveNote {
        title: String,
        content: String,
        tags: Vec<String>,
    },
}

enum WorkerEvent {
    ProbeResult(OmnicronLinkStatus),
    SummonResult {
        status: OmnicronLinkStatus,
        cards: Vec<PendingCardTexture>,
        query: Option<String>,
        total_matched: usize,
    },
    SaveNoteResult {
        result: Result<String, String>,
    },
}

#[derive(Resource)]
pub struct OmnicronState {
    pub status: OmnicronLinkStatus,
    pub cards: Vec<ActiveHologramCard>,
    pub focused_index: Option<usize>,
    pub is_loading: bool,
    pub generation: u64,
    pub last_notice: Option<String>,
    pending_textures: Option<Vec<PendingCardTexture>>,
    cmd_tx: Mutex<Sender<WorkerCommand>>,
    event_rx: Mutex<Receiver<WorkerEvent>>,
    poll_timer: Timer,
}

impl OmnicronState {
    pub fn new() -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();

        let _ = cmd_tx.send(WorkerCommand::Probe);

        let _ = thread::Builder::new()
            .name("sherlock-omnicron-worker".to_string())
            .spawn(move || omnicron_worker_loop(cmd_rx, event_tx));

        Self {
            status: OmnicronLinkStatus::Checking,
            cards: Vec::new(),
            focused_index: None,
            is_loading: false,
            generation: 0,
            last_notice: None,
            pending_textures: None,
            cmd_tx: Mutex::new(cmd_tx),
            event_rx: Mutex::new(event_rx),
            poll_timer: Timer::from_seconds(5.0, TimerMode::Repeating),
        }
    }

    pub fn request_probe(&mut self) {
        self.status = OmnicronLinkStatus::Checking;
        if let Ok(tx) = self.cmd_tx.lock() {
            let _ = tx.send(WorkerCommand::Probe);
        }
    }

    pub fn request_summon(&mut self, query: Option<String>, limit: Option<usize>) {
        let clamped_limit = limit
            .unwrap_or(MAX_HOLOGRAM_CARDS)
            .clamp(1, MAX_HOLOGRAM_CARDS);
        let clean_query = query
            .map(|q| q.trim().to_string())
            .filter(|q| !q.is_empty());
        self.is_loading = true;
        if let Ok(tx) = self.cmd_tx.lock() {
            let _ = tx.send(WorkerCommand::Summon {
                query: clean_query,
                limit: clamped_limit,
            });
        }
    }

    pub fn focus_card(&mut self, index: usize) -> Result<String, String> {
        if index == 0 {
            self.focused_index = None;
            return Ok("ยกเลิกการโฟกัสแผ่นโฮโลแกรมแล้วครับ".to_string());
        }
        if let Some(card) = self.cards.iter().find(|c| c.index == index) {
            self.focused_index = Some(index);
            Ok(format!("โฟกัสแผ่นโฮโลแกรมหมายเลข {index} ({}) ครับ", card.title))
        } else if self.cards.is_empty() {
            Err("ยังไม่มีแผ่นโฮโลแกรมที่เรียกขึ้นมาครับ".to_string())
        } else {
            Err(format!(
                "ไม่พบแผ่นโฮโลแกรมหมายเลข {index} (มีทั้งหมด {} แผ่นครับ)",
                self.cards.len()
            ))
        }
    }

    pub fn focus_next_card(&mut self) -> Option<String> {
        if self.cards.is_empty() {
            return None;
        }
        let next_pos = match self.focused_index {
            None => 0,
            Some(cur) => self
                .cards
                .iter()
                .position(|c| c.index == cur)
                .map(|pos| (pos + 1) % self.cards.len())
                .unwrap_or(0),
        };
        let card = &self.cards[next_pos];
        self.focused_index = Some(card.index);
        Some(format!(
            "โฟกัสแผ่นโฮโลแกรมหมายเลข {} ({}) ครับ",
            card.index, card.title
        ))
    }

    pub fn focus_prev_card(&mut self) -> Option<String> {
        if self.cards.is_empty() {
            return None;
        }
        let len = self.cards.len();
        let prev_pos = match self.focused_index {
            None => len - 1,
            Some(cur) => self
                .cards
                .iter()
                .position(|c| c.index == cur)
                .map(|pos| (pos + len - 1) % len)
                .unwrap_or(len - 1),
        };
        let card = &self.cards[prev_pos];
        self.focused_index = Some(card.index);
        Some(format!(
            "โฟกัสแผ่นโฮโลแกรมหมายเลข {} ({}) ครับ",
            card.index, card.title
        ))
    }

    pub fn focused_context(&self) -> Option<HologramFocusContext> {
        let idx = self.focused_index?;
        let card = self.cards.iter().find(|c| c.index == idx)?;
        let text_body = if !card.full_text.trim().is_empty() {
            card.full_text.clone()
        } else {
            card.summary.clone()
        };
        Some(HologramFocusContext {
            index: card.index,
            title: card.title.clone(),
            kind: card.kind,
            source_label: card.source_label.clone(),
            text_body,
            inline_media: card.inline_media.clone(),
        })
    }

    pub fn request_save_note(&self, title: String, content: String, tags: Vec<String>) -> bool {
        self.cmd_tx
            .lock()
            .ok()
            .map(|tx| {
                tx.send(WorkerCommand::SaveNote {
                    title,
                    content,
                    tags,
                })
                .is_ok()
            })
            .unwrap_or(false)
    }

    pub fn unfocus_card(&mut self) {
        self.focused_index = None;
    }

    pub fn clear_holograms(&mut self) {
        self.cards.clear();
        self.focused_index = None;
        self.pending_textures = Some(Vec::new());
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn take_pending_textures(&mut self) -> Option<Vec<PendingCardTexture>> {
        self.pending_textures.take()
    }
}

pub struct OmnicronPlugin;

impl Plugin for OmnicronPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(OmnicronState::new())
            .add_systems(Update, poll_omnicron_worker);
    }
}

fn poll_omnicron_worker(
    time: Res<Time>,
    mut omnicron: ResMut<OmnicronState>,
    mut watson: ResMut<WatsonState>,
) {
    let mut events = Vec::new();
    if let Ok(rx) = omnicron.event_rx.lock() {
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
    }

    for ev in events {
        match ev {
            WorkerEvent::ProbeResult(status) => {
                omnicron.status = status;
            }
            WorkerEvent::SummonResult {
                status,
                cards,
                query,
                total_matched,
            } => {
                omnicron.status = status;
                omnicron.is_loading = false;
                omnicron.focused_index = None;
                omnicron.cards = cards.iter().map(|c| c.card.clone()).collect();
                omnicron.pending_textures = Some(cards);
                omnicron.generation = omnicron.generation.wrapping_add(1);

                let count = omnicron.cards.len();
                let notice = if count == 0 {
                    match &query {
                        Some(q) => format!("ไม่พบไฟล์ที่ตรงกับ '{q}' ในคลังครับ"),
                        None => "ไม่พบไฟล์ที่รองรับในคลังครับ".to_string(),
                    }
                } else {
                    match &query {
                        Some(q) => format!("แสดงโฮโลแกรม {count}/{total_matched} รายการสำหรับ '{q}'"),
                        None => format!("แสดงโฮโลแกรม {count} รายการจาก {}", omnicron.status.hud_badge()),
                    }
                };
                omnicron.last_notice = Some(notice.clone());
                watson.push_log(
                    "VAULT",
                    notice,
                    if count == 0 {
                        LogTone::Info
                    } else {
                        LogTone::Tool
                    },
                );
            }
            WorkerEvent::SaveNoteResult { result } => match result {
                Ok(msg) => {
                    omnicron.last_notice = Some(msg.clone());
                    watson.push_log("VAULT:SAVE", msg, LogTone::Tool);
                    if let Ok(tx) = omnicron.cmd_tx.lock() {
                        let _ = tx.send(WorkerCommand::Probe);
                    }
                }
                Err(err) => {
                    omnicron.last_notice = Some(err.clone());
                    watson.push_log("VAULT:ERR", err, LogTone::Error);
                }
            },
        }
    }

    omnicron.poll_timer.tick(time.delta());
    if omnicron.poll_timer.just_finished() && !omnicron.is_loading {
        if let Ok(tx) = omnicron.cmd_tx.lock() {
            let _ = tx.send(WorkerCommand::Probe);
        }
    }
}

fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(trimmed)
}

pub fn resolve_local_vault_dir() -> Option<PathBuf> {
    if let Some(configured) = read_env_or_dotenv("SHERLOCK_VAULT_DIR") {
        let p = expand_tilde(&configured);
        if p.is_dir() {
            return Some(p);
        }
    }

    let relative_omnicron = PathBuf::from("../S.I.N.T.R.E.A/Cities/Omnicron/vault_data");
    if relative_omnicron.is_dir() {
        return Some(relative_omnicron);
    }

    if let Ok(home) = std::env::var("HOME") {
        let home_path = PathBuf::from(&home);
        let docs_omnicron = home_path.join("Documents/S.I.N.T.R.E.A/Cities/Omnicron/vault_data");
        if docs_omnicron.is_dir() {
            return Some(docs_omnicron);
        }

        let sherlock_vault = home_path.join(".local/share/sherlock/vault");
        if sherlock_vault.is_dir() {
            return Some(sherlock_vault);
        }
    }

    None
}

fn percent_encode_path_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        let safe = byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~');
        if safe {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

pub fn parse_omnicron_items_json(
    json_str: &str,
    http_base_url: Option<&str>,
    local_root: Option<&Path>,
) -> Result<Vec<VaultItem>, String> {
    let dtos: Vec<OmnicronArtifactDto> = serde_json::from_str(json_str)
        .map_err(|e| format!("Failed to parse OMNICRON items JSON: {e}"))?;

    let mut items = Vec::with_capacity(dtos.len());
    for dto in dtos {
        let kind = match dto.item_type.to_ascii_lowercase().as_str() {
            "image" => VaultItemKind::Image,
            "pdf" => VaultItemKind::Pdf,
            _ => VaultItemKind::Note,
        };

        let summary_raw = dto
            .content
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&dto.notes);
        let summary = clean_markdown_preview(summary_raw, 420);
        let full_text = truncate_context_text(summary_raw, 3_500);

        let (source, source_label, cached_preview_path) = if let Some(base) = http_base_url {
            (
                VaultSource::OmnicronHttp {
                    base_url: base.to_string(),
                    stored_name: dto.stored_name.clone(),
                    artifact_id: dto.id.clone(),
                },
                "01 OMNICRON (:3005)".to_string(),
                None,
            )
        } else if let Some(root) = local_root {
            let files_dir = root.join("files");
            let file_source = dto
                .stored_name
                .as_deref()
                .map(|name| files_dir.join(name))
                .filter(|p| p.is_file());
            let pdf_cover = if kind == VaultItemKind::Pdf {
                let cache_dir = root.join("cache").join(&dto.id);
                ["p1_r144.jpg", "p1_r144.png", "p1_r60.jpg", "p1_r60.png"]
                    .iter()
                    .map(|name| cache_dir.join(name))
                    .find(|p| p.is_file())
            } else {
                None
            };
            let source = match file_source {
                Some(path) => VaultSource::LocalFile { path },
                None => VaultSource::LocalNoteInline,
            };
            (source, "LOCAL VAULT".to_string(), pdf_cover)
        } else {
            (VaultSource::LocalNoteInline, "LOCAL VAULT".to_string(), None)
        };

        let title = if dto.title.trim().is_empty() {
            dto.file_name.unwrap_or_else(|| dto.id.clone())
        } else {
            dto.title
        };

        items.push(VaultItem {
            id: dto.id,
            title,
            kind,
            domain: dto.domain,
            tags: dto.tags,
            summary,
            full_text,
            size_label: dto.size_label,
            created_at: dto.created_at,
            pinned: dto.pinned,
            source_label,
            source,
            cached_preview_path,
        });
    }

    Ok(items)
}

pub fn scan_local_vault_dir(dir: &Path) -> Vec<VaultItem> {
    let mut items = Vec::new();
    let mut indexed_files = HashSet::<PathBuf>::new();

    // Load OMNICRON index.json directly when pointing at an OMNICRON vault_data directory.
    let index_path = dir.join("index.json");
    if index_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&index_path) {
            if let Ok(parsed) = parse_omnicron_items_json(&raw, None, Some(dir)) {
                for item in parsed {
                    if let VaultSource::LocalFile { ref path } = item.source {
                        if let Ok(canon) = fs::canonicalize(path) {
                            indexed_files.insert(canon);
                        }
                    }
                    items.push(item);
                }
            }
        }
    }

    scan_dir_recursive(dir, dir, 0, &indexed_files, &mut items);
    items
}

fn scan_dir_recursive(
    root: &Path,
    current: &Path,
    depth: usize,
    indexed_files: &HashSet<PathBuf>,
    out: &mut Vec<VaultItem>,
) {
    if depth > MAX_LOCAL_SCAN_DEPTH || out.len() >= MAX_LOCAL_SCAN_ITEMS {
        return;
    }

    let Ok(entries) = fs::read_dir(current) else {
        return;
    };

    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();

    for path in paths {
        if out.len() >= MAX_LOCAL_SCAN_ITEMS {
            break;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }

        if path.is_dir() {
            // Skip OMNICRON render cache directory during raw file walk.
            if depth == 0 && name.eq_ignore_ascii_case("cache") {
                continue;
            }
            scan_dir_recursive(root, &path, depth + 1, indexed_files, out);
            continue;
        }

        if !path.is_file() {
            continue;
        }
        if let Ok(canon) = fs::canonicalize(&path) {
            if indexed_files.contains(&canon) {
                continue;
            }
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();

        let kind = match ext.as_str() {
            "png" | "jpg" | "jpeg" => VaultItemKind::Image,
            "md" | "txt" => VaultItemKind::Note,
            _ => continue,
        };

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(name)
            .to_string();
        let rel_domain = path
            .parent()
            .and_then(|p| p.strip_prefix(root).ok())
            .and_then(|p| p.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("vault")
            .to_string();
        let file_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let size_label = format_size_label(file_bytes);

        let (summary, full_text) = if kind == VaultItemKind::Note {
            let text = fs::read_to_string(&path).unwrap_or_default();
            (
                clean_markdown_preview(&text, 420),
                truncate_context_text(&text, 3_500),
            )
        } else {
            let desc = format!("Local image ({name}, {size_label})");
            (desc.clone(), desc)
        };

        out.push(VaultItem {
            id: format!("LOC-{:04}", out.len() + 1),
            title: stem,
            kind,
            domain: rel_domain,
            tags: vec![ext],
            summary,
            full_text,
            size_label,
            created_at: String::new(),
            pinned: false,
            source_label: "LOCAL VAULT".to_string(),
            source: VaultSource::LocalFile { path },
            cached_preview_path: None,
        });
    }
}

fn format_size_label(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub fn filter_vault_items(
    items: &[VaultItem],
    query: Option<&str>,
    limit: usize,
) -> (Vec<VaultItem>, usize) {
    let cap = limit.clamp(1, MAX_HOLOGRAM_CARDS);
    let trimmed_q = query.map(str::trim).filter(|q| !q.is_empty());

    if let Some(q) = trimmed_q {
        let q_lower = q.to_lowercase();
        let mut scored: Vec<(u8, usize, &VaultItem)> = items
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| {
                let mut score = 0u8;
                if item.title.to_lowercase().contains(&q_lower) {
                    score = score.max(4);
                }
                if item
                    .tags
                    .iter()
                    .any(|t| t.to_lowercase().contains(&q_lower))
                    || item.domain.to_lowercase().contains(&q_lower)
                {
                    score = score.max(3);
                }
                if item.id.to_lowercase().contains(&q_lower) {
                    score = score.max(2);
                }
                if item.summary.to_lowercase().contains(&q_lower) {
                    score = score.max(1);
                }
                (score > 0).then_some((score, idx, item))
            })
            .collect();

        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.2.pinned.cmp(&a.2.pinned))
                .then_with(|| a.1.cmp(&b.1))
        });
        let total = scored.len();
        let chosen = scored
            .into_iter()
            .take(cap)
            .map(|(_, _, item)| item.clone())
            .collect();
        return (chosen, total);
    }

    // Without a search query, mix visual items (images / cached PDF covers) with notes for a richer ring.
    let mut visual = Vec::new();
    let mut textual = Vec::new();
    for item in items {
        let has_visual = item.kind == VaultItemKind::Image
            || item.cached_preview_path.is_some()
            || matches!(
                item.source,
                VaultSource::OmnicronHttp { .. } if item.kind == VaultItemKind::Pdf
            );
        if has_visual {
            visual.push(item);
        } else {
            textual.push(item);
        }
    }

    let mut chosen = Vec::with_capacity(cap);
    let visual_target = (cap + 1) / 2;
    let mut v_idx = 0;
    let mut t_idx = 0;

    while chosen.len() < cap && (v_idx < visual.len() || t_idx < textual.len()) {
        if v_idx < visual.len() && (v_idx < visual_target || t_idx >= textual.len()) {
            chosen.push(visual[v_idx].clone());
            v_idx += 1;
        }
        if chosen.len() >= cap {
            break;
        }
        if t_idx < textual.len() {
            chosen.push(textual[t_idx].clone());
            t_idx += 1;
        }
    }

    (chosen, items.len())
}

fn clean_markdown_preview(raw: &str, max_chars: usize) -> String {
    let mut lines = Vec::new();
    for line in raw.lines() {
        let trimmed = line
            .trim()
            .trim_start_matches(['#', '-', '*', '>', '•'])
            .trim();
        if trimmed.is_empty() || trimmed.chars().all(|c| c == '-' || c == '=' || c == '_') {
            continue;
        }
        let cleaned = trimmed
            .replace("**", "")
            .replace("__", "")
            .replace("$$", "")
            .replace('`', "");
        let collapsed: String = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
        if !collapsed.is_empty() {
            lines.push(collapsed);
        }
        if lines.len() >= 10 {
            break;
        }
    }
    let joined = lines.join("\n");
    if joined.chars().count() > max_chars {
        let mut s: String = joined.chars().take(max_chars).collect();
        s.push_str("...");
        s
    } else {
        joined
    }
}

fn truncate_context_text(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() > max_chars {
        let mut s: String = trimmed.chars().take(max_chars).collect();
        s.push_str("...");
        s
    } else {
        trimmed.to_string()
    }
}

fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        Some("image/png")
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        Some("image/jpeg")
    } else {
        None
    }
}

fn encode_rgba_to_png(width: u32, height: u32, rgba: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().ok()?;
        writer.write_image_data(rgba).ok()?;
    }
    Some(out)
}

fn sanitize_note_slug(title: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in title.trim().chars() {
        if ch.is_alphanumeric() {
            slug.push(ch);
            last_dash = false;
        } else if (ch.is_whitespace() || ch == '-' || ch == '_') && !last_dash && !slug.is_empty() {
            slug.push('_');
            last_dash = true;
        }
        if slug.chars().count() >= 48 {
            break;
        }
    }
    let cleaned = slug.trim_matches('_').to_string();
    if cleaned.is_empty() {
        "sherlock_note".to_string()
    } else {
        cleaned
    }
}

pub fn save_note_to_local_vault(
    dir: &Path,
    title: &str,
    content: &str,
    tags: &[String],
) -> Result<PathBuf, String> {
    let clean_title = title.trim();
    if clean_title.is_empty() {
        return Err("ชื่อโน้ตต้องไม่ว่างครับ".to_string());
    }
    fs::create_dir_all(dir)
        .map_err(|e| format!("ไม่สามารถสร้างโฟลเดอร์คลัง {}: {e}", dir.display()))?;

    let base_slug = sanitize_note_slug(clean_title);
    let mut target = dir.join(format!("{base_slug}.md"));
    let mut suffix = 2u32;
    while target.exists() && suffix < 1000 {
        target = dir.join(format!("{base_slug}_{suffix}.md"));
        suffix += 1;
    }

    let clean_tags: Vec<String> = tags
        .iter()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    let mut md = format!("# {clean_title}\n\n");
    if !clean_tags.is_empty() {
        md.push_str(&format!("Tags: {}\n\n", clean_tags.join(", ")));
    }
    md.push_str(content.trim());
    md.push('\n');

    fs::write(&target, md)
        .map_err(|e| format!("ไม่สามารถเขียนไฟล์ {}: {e}", target.display()))?;
    Ok(target)
}

fn writable_local_vault_dir() -> Result<PathBuf, String> {
    if let Some(existing) = resolve_local_vault_dir() {
        return Ok(existing);
    }
    if let Some(configured) = read_env_or_dotenv("SHERLOCK_VAULT_DIR") {
        return Ok(expand_tilde(&configured));
    }
    if let Ok(home) = std::env::var("HOME") {
        return Ok(PathBuf::from(home).join(".local/share/sherlock/vault"));
    }
    Err("ไม่พบโฟลเดอร์ Local Vault สำหรับบันทึกโน้ตครับ".to_string())
}

fn handle_save_note(
    client: &reqwest::blocking::Client,
    title: String,
    content: String,
    tags: Vec<String>,
    event_tx: &Sender<WorkerEvent>,
) -> bool {
    let clean_title = title.trim().to_string();
    let clean_content = content.trim().to_string();
    let clean_tags: Vec<String> = tags
        .into_iter()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();

    let notes_url = format!("{OMNICRON_URL}/api/notes");
    let body = serde_json::json!({
        "title": clean_title,
        "domain": "sherlock",
        "tags": clean_tags,
        "content": clean_content,
    });

    let result = match client.post(&notes_url).json(&body).send() {
        Ok(resp) if resp.status().is_success() => Ok(format!(
            "บันทึกโน้ต '{}' ลง 01 OMNICRON (:3005) เรียบร้อยครับ",
            clean_title
        )),
        _ => match writable_local_vault_dir()
            .and_then(|dir| save_note_to_local_vault(&dir, &clean_title, &clean_content, &clean_tags))
        {
            Ok(path) => {
                let file_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("note.md");
                Ok(format!(
                    "บันทึกโน้ต '{}' ลง Local Vault ({file_name}) เรียบร้อยครับ",
                    clean_title
                ))
            }
            Err(err) => Err(err),
        },
    };

    event_tx
        .send(WorkerEvent::SaveNoteResult { result })
        .is_ok()
}

fn probe_and_collect(client: &reqwest::blocking::Client) -> (OmnicronLinkStatus, Vec<VaultItem>) {
    let started = Instant::now();
    let items_url = format!("{OMNICRON_URL}/api/items");

    match client.get(&items_url).send() {
        Ok(resp) if resp.status().is_success() => {
            let latency_ms = started.elapsed().as_millis() as u64;
            if let Ok(body) = resp.text() {
                if let Ok(items) = parse_omnicron_items_json(&body, Some(OMNICRON_URL), None) {
                    return (
                        OmnicronLinkStatus::Online {
                            latency_ms,
                            item_count: items.len(),
                        },
                        items,
                    );
                }
            }
            return (
                OmnicronLinkStatus::Online {
                    latency_ms,
                    item_count: 0,
                },
                Vec::new(),
            );
        }
        Ok(resp) => {
            let reason = format!("HTTP {} from {items_url}", resp.status().as_u16());
            return fallback_local_vault(reason);
        }
        Err(err) => {
            return fallback_local_vault(format!("OMNICRON :3005 offline ({err})"));
        }
    }
}

fn fallback_local_vault(http_reason: String) -> (OmnicronLinkStatus, Vec<VaultItem>) {
    if let Some(dir) = resolve_local_vault_dir() {
        let items = scan_local_vault_dir(&dir);
        let dir_label = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("vault")
            .to_string();
        let dir_path = dir.display().to_string();
        return (
            OmnicronLinkStatus::LocalVault {
                dir_label,
                dir_path,
                item_count: items.len(),
            },
            items,
        );
    }

    (
        OmnicronLinkStatus::Offline {
            reason: format!("{http_reason}. Set SHERLOCK_VAULT_DIR in .env for Local Vault."),
        },
        Vec::new(),
    )
}

fn omnicron_worker_loop(cmd_rx: Receiver<WorkerCommand>, event_tx: Sender<WorkerEvent>) {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(1200))
        .build()
        .unwrap_or_else(|_| reqwest::blocking::Client::new());
    let fonts = CardFonts::load_system();

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            WorkerCommand::Probe => {
                // Skip duplicate queued probes while preserving any pending Summon or SaveNote requests.
                let mut next_summon: Option<(Option<String>, usize)> = None;
                let mut pending_saves: Vec<(String, String, Vec<String>)> = Vec::new();
                while let Ok(extra) = cmd_rx.try_recv() {
                    match extra {
                        WorkerCommand::Probe => {}
                        WorkerCommand::Summon { query, limit } => {
                            next_summon = Some((query, limit));
                        }
                        WorkerCommand::SaveNote {
                            title,
                            content,
                            tags,
                        } => {
                            pending_saves.push((title, content, tags));
                        }
                    }
                }
                for (title, content, tags) in pending_saves {
                    if !handle_save_note(&client, title, content, tags, &event_tx) {
                        return;
                    }
                }
                if let Some((query, limit)) = next_summon {
                    if !handle_summon(&client, &fonts, query, limit, &event_tx) {
                        break;
                    }
                } else {
                    let (status, _) = probe_and_collect(&client);
                    if event_tx.send(WorkerEvent::ProbeResult(status)).is_err() {
                        break;
                    }
                }
            }
            WorkerCommand::Summon { query, limit } => {
                if !handle_summon(&client, &fonts, query, limit, &event_tx) {
                    break;
                }
            }
            WorkerCommand::SaveNote {
                title,
                content,
                tags,
            } => {
                if !handle_save_note(&client, title, content, tags, &event_tx) {
                    break;
                }
            }
        }
    }
}

fn handle_summon(
    client: &reqwest::blocking::Client,
    fonts: &CardFonts,
    query: Option<String>,
    limit: usize,
    event_tx: &Sender<WorkerEvent>,
) -> bool {
    let (status, all_items) = probe_and_collect(client);
    let (selected, total_matched) = filter_vault_items(&all_items, query.as_deref(), limit);

    let mut rendered = Vec::with_capacity(selected.len());
    for (i, item) in selected.into_iter().enumerate() {
        let index = i + 1;
        let (width, height, rgba, inline_media) =
            build_card_texture_with_media(client, fonts, &item, index);
        rendered.push(PendingCardTexture {
            card: ActiveHologramCard {
                index,
                id: item.id,
                title: item.title,
                kind: item.kind,
                source_label: item.source_label,
                summary: item.summary,
                full_text: item.full_text,
                inline_media,
            },
            width,
            height,
            rgba,
        });
    }

    event_tx
        .send(WorkerEvent::SummonResult {
            status,
            cards: rendered,
            query,
            total_matched,
        })
        .is_ok()
}

const MAX_INLINE_MEDIA_BYTES: usize = 2_500_000;

fn fetch_item_image_with_raw(
    client: &reqwest::blocking::Client,
    item: &VaultItem,
) -> Option<(u32, u32, Vec<u8>, Option<HologramInlineMedia>)> {
    let pack = |bytes: Vec<u8>| -> Option<(u32, u32, Vec<u8>, Option<HologramInlineMedia>)> {
        let (w, h, rgba) = decode_image_bytes(&bytes)?;
        let inline = detect_image_mime(&bytes)
            .filter(|_| bytes.len() <= MAX_INLINE_MEDIA_BYTES)
            .map(|mime| HologramInlineMedia {
                mime_type: mime.to_string(),
                bytes,
            });
        Some((w, h, rgba, inline))
    };

    if let Some(cache_path) = &item.cached_preview_path {
        if let Ok(bytes) = fs::read(cache_path) {
            if let Some(result) = pack(bytes) {
                return Some(result);
            }
        }
    }

    match &item.source {
        VaultSource::OmnicronHttp {
            base_url,
            stored_name,
            artifact_id,
        } => {
            let url = match item.kind {
                VaultItemKind::Image => {
                    let stored = stored_name.as_deref()?;
                    format!(
                        "{base_url}/api/files/{}",
                        percent_encode_path_segment(stored)
                    )
                }
                VaultItemKind::Pdf => {
                    format!(
                        "{base_url}/api/pdf/{}/page/1?dpi=144",
                        percent_encode_path_segment(artifact_id)
                    )
                }
                VaultItemKind::Note => return None,
            };
            let bytes = client.get(&url).send().ok()?.bytes().ok()?.to_vec();
            pack(bytes)
        }
        VaultSource::LocalFile { path } if item.kind == VaultItemKind::Image => {
            let bytes = fs::read(path).ok()?;
            pack(bytes)
        }
        _ => None,
    }
}

pub fn decode_image_bytes(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        return decode_png_rgba(bytes);
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        return decode_jpeg_rgba(bytes);
    }
    None
}

fn decode_png_rgba(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let buf_size = reader.output_buffer_size()?;
    let mut buf = vec![0u8; buf_size];
    let info = reader.next_frame(&mut buf).ok()?;
    let src = &buf[..info.buffer_size()];
    let w = info.width;
    let h = info.height;
    let pixel_count = (w as usize).checked_mul(h as usize)?;

    let mut rgba = Vec::with_capacity(pixel_count * 4);
    match info.color_type {
        png::ColorType::Rgba => {
            if src.len() < pixel_count * 4 {
                return None;
            }
            rgba.extend_from_slice(&src[..pixel_count * 4]);
        }
        png::ColorType::Rgb => {
            for px in src.chunks_exact(3).take(pixel_count) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in src.chunks_exact(2).take(pixel_count) {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        png::ColorType::Grayscale => {
            for &v in src.iter().take(pixel_count) {
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        _ => return None,
    }
    if rgba.len() == pixel_count * 4 {
        Some((w, h, rgba))
    } else {
        None
    }
}

fn decode_jpeg_rgba(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut decoder = JpegDecoder::new(Cursor::new(bytes));
    let raw = decoder.decode().ok()?;
    let info = decoder.info()?;
    let w = info.width as u32;
    let h = info.height as u32;
    let pixel_count = (w as usize).checked_mul(h as usize)?;
    let cs = decoder.output_colorspace().unwrap_or(ColorSpace::RGB);

    let mut rgba = Vec::with_capacity(pixel_count * 4);
    match cs {
        ColorSpace::RGBA => {
            if raw.len() < pixel_count * 4 {
                return None;
            }
            rgba.extend_from_slice(&raw[..pixel_count * 4]);
        }
        ColorSpace::RGB | ColorSpace::YCbCr => {
            for px in raw.chunks_exact(3).take(pixel_count) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        ColorSpace::Luma => {
            for &v in raw.iter().take(pixel_count) {
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        _ => return None,
    }
    if rgba.len() == pixel_count * 4 {
        Some((w, h, rgba))
    } else {
        None
    }
}

fn resize_rgba_bilinear(
    src: &[u8],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
) -> Vec<u8> {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return vec![0; (dw * dh * 4) as usize];
    }
    let mut dst = vec![0u8; (dw * dh * 4) as usize];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;

    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;

        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;

            let i00 = ((y0 * sw + x0) * 4) as usize;
            let i10 = ((y0 * sw + x1) * 4) as usize;
            let i01 = ((y1 * sw + x0) * 4) as usize;
            let i11 = ((y1 * sw + x1) * 4) as usize;
            let out_i = ((dy * dw + dx) * 4) as usize;

            for c in 0..4 {
                let top = src[i00 + c] as f32 * (1.0 - wx) + src[i10 + c] as f32 * wx;
                let bot = src[i01 + c] as f32 * (1.0 - wx) + src[i11 + c] as f32 * wx;
                let val = top * (1.0 - wy) + bot * wy;
                dst[out_i + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

struct CardFonts {
    thai: Option<FontVec>,
    latin: Option<FontVec>,
}

impl CardFonts {
    fn load_system() -> Self {
        let thai = THAI_FONT_PATHS
            .iter()
            .find_map(|p| fs::read(p).ok())
            .and_then(|bytes| FontVec::try_from_vec(bytes).ok());
        let latin = LATIN_FONT_PATHS
            .iter()
            .find_map(|p| fs::read(p).ok())
            .and_then(|bytes| FontVec::try_from_vec(bytes).ok());
        Self { thai, latin }
    }

    fn pick_font(&self, ch: char) -> Option<&FontVec> {
        let is_thai = ('\u{0E00}'..='\u{0E7F}').contains(&ch);
        if is_thai {
            self.thai.as_ref().or(self.latin.as_ref())
        } else {
            self.latin.as_ref().or(self.thai.as_ref())
        }
    }
}

fn is_thai_combining(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

struct Canvas {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl Canvas {
    fn new(width: u32, height: u32, bg: [u8; 4]) -> Self {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..(width * height) {
            rgba.extend_from_slice(&bg);
        }
        Self {
            width,
            height,
            rgba,
        }
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 4]) {
        let x0 = x.max(0) as u32;
        let y0 = y.max(0) as u32;
        let x1 = (x + w).min(self.width as i32).max(0) as u32;
        let y1 = (y + h).min(self.height as i32).max(0) as u32;
        for py in y0..y1 {
            for px in x0..x1 {
                let idx = ((py * self.width + px) * 4) as usize;
                self.rgba[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    fn blend_pixel(&mut self, x: i32, y: i32, color: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        if a <= 0.002 {
            return;
        }
        let idx = ((y as u32 * self.width + x as u32) * 4) as usize;
        for c in 0..3 {
            let dst = self.rgba[idx + c] as f32;
            let src = color[c] as f32;
            self.rgba[idx + c] = (src * a + dst * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
        }
        let dst_a = self.rgba[idx + 3] as f32 / 255.0;
        let out_a = (a + dst_a * (1.0 - a)).clamp(0.0, 1.0);
        self.rgba[idx + 3] = (out_a * 255.0).round() as u8;
    }

    fn blit_rgba(&mut self, dst_x: u32, dst_y: u32, src: &[u8], sw: u32, sh: u32) {
        for sy in 0..sh {
            let ty = dst_y + sy;
            if ty >= self.height {
                break;
            }
            for sx in 0..sw {
                let tx = dst_x + sx;
                if tx >= self.width {
                    break;
                }
                let si = ((sy * sw + sx) * 4) as usize;
                let a = src[si + 3] as f32 / 255.0;
                self.blend_pixel(tx as i32, ty as i32, [src[si], src[si + 1], src[si + 2]], a);
            }
        }
    }

    fn draw_text_line(
        &mut self,
        fonts: &CardFonts,
        text: &str,
        start_x: f32,
        baseline_y: f32,
        max_x: f32,
        px_size: f32,
        color: [u8; 3],
    ) {
        let mut pen_x = start_x;
        let mut last_base_x = start_x;
        let scale = PxScale::from(px_size);

        for ch in text.chars() {
            if ch == '\r' || ch == '\n' {
                continue;
            }
            if ch == ' ' {
                pen_x += px_size * 0.30;
                if pen_x > max_x {
                    break;
                }
                continue;
            }

            let Some(font) = fonts.pick_font(ch) else {
                pen_x += px_size * 0.5;
                continue;
            };
            let scaled = font.as_scaled(scale);
            let glyph_id = font.glyph_id(ch);
            let advance = scaled.h_advance(glyph_id);

            let combining = is_thai_combining(ch);
            let draw_x = if combining {
                last_base_x
            } else {
                if pen_x + advance > max_x {
                    break;
                }
                last_base_x = pen_x;
                pen_x
            };

            let glyph = glyph_id.with_scale_and_position(scale, ab_glyph::point(draw_x, baseline_y));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let px = bounds.min.x.floor() as i32 + gx as i32;
                    let py = bounds.min.y.floor() as i32 + gy as i32;
                    self.blend_pixel(px, py, color, cov);
                });
            }

            if !combining {
                pen_x += advance.max(px_size * 0.18);
            }
        }
    }

    fn draw_wrapped_text(
        &mut self,
        fonts: &CardFonts,
        text: &str,
        x: f32,
        mut baseline_y: f32,
        max_width: f32,
        px_size: f32,
        line_height: f32,
        max_lines: usize,
        color: [u8; 3],
    ) {
        let mut lines_drawn = 0usize;
        let est_chars = ((max_width / (px_size * 0.52)).floor() as usize).max(16);

        for para in text.lines() {
            if lines_drawn >= max_lines {
                break;
            }
            let mut current = String::new();
            let mut cur_len = 0usize;

            for word in para.split_whitespace() {
                let w_len = word.chars().count();
                if cur_len > 0 && cur_len + 1 + w_len > est_chars {
                    self.draw_text_line(fonts, &current, x, baseline_y, x + max_width, px_size, color);
                    baseline_y += line_height;
                    lines_drawn += 1;
                    current.clear();
                    cur_len = 0;
                    if lines_drawn >= max_lines {
                        break;
                    }
                }
                if w_len > est_chars {
                    let mut rest = word;
                    while !rest.is_empty() && lines_drawn < max_lines {
                        let chunk: String = rest.chars().take(est_chars).collect();
                        let byte_len = chunk.len();
                        self.draw_text_line(
                            fonts,
                            &chunk,
                            x,
                            baseline_y,
                            x + max_width,
                            px_size,
                            color,
                        );
                        baseline_y += line_height;
                        lines_drawn += 1;
                        rest = &rest[byte_len..];
                    }
                    continue;
                }
                if !current.is_empty() {
                    current.push(' ');
                    cur_len += 1;
                }
                current.push_str(word);
                cur_len += w_len;
            }

            if !current.is_empty() && lines_drawn < max_lines {
                self.draw_text_line(fonts, &current, x, baseline_y, x + max_width, px_size, color);
                baseline_y += line_height;
                lines_drawn += 1;
            }
        }
    }
}

fn build_card_texture_with_media(
    client: &reqwest::blocking::Client,
    fonts: &CardFonts,
    item: &VaultItem,
    index: usize,
) -> (u32, u32, Vec<u8>, Option<HologramInlineMedia>) {
    if let Some((img_w, img_h, img_rgba, raw_inline)) = fetch_item_image_with_raw(client, item) {
        let (w, h, card_rgba) = compose_image_card(fonts, item, index, img_w, img_h, &img_rgba);
        let inline_media = raw_inline.or_else(|| {
            encode_rgba_to_png(w, h, &card_rgba).map(|bytes| HologramInlineMedia {
                mime_type: "image/png".to_string(),
                bytes,
            })
        });
        return (w, h, card_rgba, inline_media);
    }
    let (w, h, rgba) = render_note_card_rgba(fonts, item, index);
    (w, h, rgba, None)
}

fn compose_image_card(
    fonts: &CardFonts,
    item: &VaultItem,
    index: usize,
    src_w: u32,
    src_h: u32,
    src_rgba: &[u8],
) -> (u32, u32, Vec<u8>) {
    let w = 512u32;
    let h = 384u32;
    let caption_h = 56u32;
    let pad = 10u32;
    let avail_w = w - pad * 2;
    let avail_h = h - caption_h - pad * 2;

    let mut canvas = Canvas::new(w, h, [0x09, 0x0b, 0x11, 242]);
    canvas.fill_rect(0, (h - caption_h) as i32, w as i32, caption_h as i32, [0x0f, 0x10, 0x16, 250]);
    canvas.fill_rect(0, (h - caption_h) as i32, w as i32, 2, [0xc5, 0xa0, 0x59, 255]);

    let scale = (avail_w as f32 / src_w.max(1) as f32)
        .min(avail_h as f32 / src_h.max(1) as f32)
        .min(1.0);
    let draw_w = ((src_w as f32 * scale).round() as u32).clamp(1, avail_w);
    let draw_h = ((src_h as f32 * scale).round() as u32).clamp(1, avail_h);
    let resized = resize_rgba_bilinear(src_rgba, src_w, src_h, draw_w, draw_h);
    let dst_x = pad + (avail_w - draw_w) / 2;
    let dst_y = pad + (avail_h - draw_h) / 2;
    canvas.blit_rgba(dst_x, dst_y, &resized, draw_w, draw_h);

    let badge = format!("#{index} {}", item.kind.tag());
    canvas.draw_text_line(fonts, &badge, 14.0, (h - 32) as f32, 140.0, 17.0, [0xc5, 0xa0, 0x59]);
    canvas.draw_text_line(fonts, &item.title, 128.0, (h - 32) as f32, (w - 14) as f32, 19.0, [0xf4, 0xf1, 0xea]);

    let meta = format!("{} | {} {}", item.source_label, item.domain, item.size_label);
    canvas.draw_text_line(fonts, meta.trim(), 14.0, (h - 11) as f32, (w - 14) as f32, 13.5, [0x9e, 0xa6, 0xb5]);

    (w, h, canvas.rgba)
}

#[cfg(test)]
pub fn render_note_card_rgba_for_item(item: &VaultItem, index: usize) -> (u32, u32, Vec<u8>) {
    let fonts = CardFonts::load_system();
    render_note_card_rgba(&fonts, item, index)
}

fn render_note_card_rgba(fonts: &CardFonts, item: &VaultItem, index: usize) -> (u32, u32, Vec<u8>) {
    let w = 512u32;
    let h = 340u32;
    let mut canvas = Canvas::new(w, h, [0x09, 0x0b, 0x11, 240]);

    // Header band and 2px gold hairline rule.
    canvas.fill_rect(0, 0, w as i32, 56, [0x0f, 0x10, 0x16, 250]);
    canvas.fill_rect(0, 56, w as i32, 2, [0xc5, 0xa0, 0x59, 255]);
    // Footer band.
    canvas.fill_rect(0, (h - 34) as i32, w as i32, 34, [0x0f, 0x10, 0x16, 248]);
    canvas.fill_rect(0, (h - 35) as i32, w as i32, 1, [0x3d, 0x43, 0x52, 255]);

    let badge = format!("#{index} {}", item.kind.tag());
    canvas.draw_text_line(fonts, &badge, 16.0, 24.0, 140.0, 16.0, [0x10, 0xb9, 0x81]);
    canvas.draw_text_line(fonts, &item.title, 16.0, 47.0, (w - 16) as f32, 22.0, [0xf4, 0xf1, 0xea]);

    let body = if item.summary.trim().is_empty() {
        "No preview summary available."
    } else {
        item.summary.as_str()
    };
    canvas.draw_wrapped_text(
        fonts,
        body,
        18.0,
        88.0,
        (w - 36) as f32,
        18.5,
        28.0,
        7,
        [0xd8, 0xdc, 0xe6],
    );

    let footer = if item.size_label.is_empty() {
        format!("{} | {}", item.source_label, item.domain)
    } else {
        format!("{} | {} | {}", item.source_label, item.domain, item.size_label)
    };
    canvas.draw_text_line(fonts, &footer, 16.0, (h - 12) as f32, (w - 16) as f32, 13.5, [0x9e, 0xa6, 0xb5]);

    (w, h, canvas.rgba)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_vault_dir(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sherlock_vault_test_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn parses_real_omnicron_items_json_schema() {
        let raw = r####"[
            {
                "id": "COD-B52F03",
                "title": "บทที่ 5",
                "type": "note",
                "domain": "sec-971dd0",
                "sizeLabel": "4.8 KB",
                "createdAt": "2026-12-30 06:53",
                "pinned": true,
                "tags": ["ai-note", "math"],
                "notes": "บันทึกความรู้",
                "content": "### การแจกแจงการชักตัวอย่าง\n**สูตรค่าเฉลี่ย**"
            },
            {
                "id": "OMN-F44966",
                "title": "Week03-04",
                "type": "image",
                "domain": "homework",
                "sizeLabel": "596.9 KB",
                "createdAt": "2026-12-28 00:31",
                "pinned": false,
                "tags": ["image"],
                "notes": "ไฟล์ Week03-04.png",
                "fileName": "Week03-04.png",
                "storedName": "f4496688_Week03-04.png"
            },
            {
                "id": "OMN-82F45A",
                "title": "ch5-struct-pascal",
                "type": "pdf",
                "domain": "cs",
                "sizeLabel": "1.83 MB",
                "createdAt": "2026-12-28 16:03",
                "pinned": false,
                "tags": ["pdf"],
                "notes": "Pascal Struct",
                "fileName": "ch5.pdf",
                "storedName": "82f45a83_ch5.pdf"
            }
        ]"####;

        let items = parse_omnicron_items_json(raw, Some(OMNICRON_URL), None)
            .expect("valid OMNICRON JSON");
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].kind, VaultItemKind::Note);
        assert!(items[0].pinned);
        assert!(items[0].summary.contains("การแจกแจงการชักตัวอย่าง"));
        assert_eq!(items[1].kind, VaultItemKind::Image);
        assert_eq!(items[2].kind, VaultItemKind::Pdf);

        let (matched, total) = filter_vault_items(&items, Some("week03"), 6);
        assert_eq!(total, 1);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].id, "OMN-F44966");
    }

    #[test]
    fn scans_local_vault_files_filters_query_and_caps_at_six() {
        let dir = temp_vault_dir("local_scan");
        for i in 1..=8 {
            let p = dir.join(format!("note_{i:02}.md"));
            fs::write(&p, format!("# Note {i}\nSHERLOCK holographic archive entry {i}"))
                .expect("write md");
        }
        fs::write(dir.join("ignored.bin"), b"\x00\x01\x02").expect("write bin");

        let scanned = scan_local_vault_dir(&dir);
        assert_eq!(scanned.len(), 8);
        assert!(scanned.iter().all(|it| it.kind == VaultItemKind::Note));

        let (default_batch, total) = filter_vault_items(&scanned, None, 10);
        assert_eq!(total, 8);
        assert_eq!(default_batch.len(), MAX_HOLOGRAM_CARDS);

        let (filtered, m_total) = filter_vault_items(&scanned, Some("note_07"), 6);
        assert_eq!(m_total, 1);
        assert_eq!(filtered[0].title, "note_07");

        let (w, h, rgba) = render_note_card_rgba_for_item(&filtered[0], 1);
        assert_eq!(w, 512);
        assert_eq!(h, 340);
        assert_eq!(rgba.len(), (w * h * 4) as usize);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_real_omnicron_vault_fallback_and_renders_cards_when_present() {
        let Some(vault_dir) = resolve_local_vault_dir() else {
            return;
        };
        let items = scan_local_vault_dir(&vault_dir);
        if items.is_empty() {
            return;
        }
        let (batch, _) = filter_vault_items(&items, None, MAX_HOLOGRAM_CARDS);
        assert!(!batch.is_empty());
        assert!(batch.len() <= MAX_HOLOGRAM_CARDS);
        let client = reqwest::blocking::Client::new();
        let fonts = CardFonts::load_system();
        let (w, h, rgba, _media) = build_card_texture_with_media(&client, &fonts, &batch[0], 1);
        assert_eq!(w, 512);
        assert!(h == 384 || h == 340);
        assert_eq!(rgba.len(), (w * h * 4) as usize);
    }

    #[test]
    fn focus_next_and_prev_card_wrap_around_and_handle_empty_vault() {
        let (cmd_tx, _cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (_event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
        let mut state = OmnicronState {
            status: OmnicronLinkStatus::Checking,
            cards: Vec::new(),
            focused_index: None,
            is_loading: false,
            generation: 0,
            last_notice: None,
            pending_textures: None,
            cmd_tx: Mutex::new(cmd_tx),
            event_rx: Mutex::new(event_rx),
            poll_timer: Timer::from_seconds(5.0, TimerMode::Repeating),
        };

        // Empty vault returns None without panicking.
        assert!(state.focus_next_card().is_none());
        assert!(state.focus_prev_card().is_none());
        assert_eq!(state.focused_index, None);

        state.cards = (1..=3)
            .map(|i| ActiveHologramCard {
                index: i,
                id: format!("OMN-{i}"),
                title: format!("Doc {i}"),
                kind: VaultItemKind::Note,
                source_label: "LOCAL".to_string(),
                summary: format!("Summary {i}"),
                full_text: format!("Full text for document {i}"),
                inline_media: None,
            })
            .collect();

        // Forward cycling: None -> 1 -> 2 -> 3 -> 1.
        assert!(state.focus_next_card().is_some());
        assert_eq!(state.focused_index, Some(1));
        assert_eq!(
            state.focused_context().expect("ctx #1").text_body,
            "Full text for document 1"
        );
        assert!(state.focus_next_card().is_some());
        assert_eq!(state.focused_index, Some(2));
        assert!(state.focus_next_card().is_some());
        assert_eq!(state.focused_index, Some(3));
        assert!(state.focus_next_card().is_some());
        assert_eq!(state.focused_index, Some(1));

        // Backward cycling from 1 wraps to 3 -> 2 -> 1.
        assert!(state.focus_prev_card().is_some());
        assert_eq!(state.focused_index, Some(3));
        assert!(state.focus_prev_card().is_some());
        assert_eq!(state.focused_index, Some(2));

        // From unfocused state, focus_prev_card starts at the last card (#3).
        state.unfocus_card();
        assert_eq!(state.focused_index, None);
        assert!(state.focused_context().is_none());
        assert!(state.focus_prev_card().is_some());
        assert_eq!(state.focused_index, Some(3));
    }

    #[test]
    fn saves_vault_note_to_local_markdown_fallback_with_safe_filename() {
        let dir = temp_vault_dir("save_note_fallback");
        let tags = vec!["sherlock".to_string(), "meeting".to_string()];

        // Path traversal characters in title must be stripped so writes stay strictly inside dir.
        let path1 = save_note_to_local_vault(
            &dir,
            "../../สรุปประชุม ASTROLABE / v4",
            "ทดสอบบันทึกโน้ตจากเสียงผ่าน WATSON",
            &tags,
        )
        .expect("save first markdown note");
        assert_eq!(path1.parent(), Some(dir.as_path()));
        assert_eq!(path1.extension().and_then(|e| e.to_str()), Some("md"));
        let raw = fs::read_to_string(&path1).expect("read saved note");
        assert!(raw.contains("# ../../สรุปประชุม ASTROLABE / v4"));
        assert!(raw.contains("Tags: sherlock, meeting"));
        assert!(raw.contains("ทดสอบบันทึกโน้ตจากเสียงผ่าน WATSON"));

        // Saving a second note with the same title must create a distinct _2.md file without overwriting.
        let path2 = save_note_to_local_vault(
            &dir,
            "../../สรุปประชุม ASTROLABE / v4",
            "ฉบับที่สอง",
            &[],
        )
        .expect("save collision-safe note");
        assert_ne!(path1, path2);

        // Local Vault scanner immediately indexes both saved markdown notes.
        let scanned = scan_local_vault_dir(&dir);
        assert_eq!(scanned.len(), 2);
        assert!(scanned.iter().all(|it| it.kind == VaultItemKind::Note));

        let _ = fs::remove_dir_all(&dir);
    }
}
