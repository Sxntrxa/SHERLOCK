use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const LEGACY_DEFAULT_PERSONAS: [&str; 3] = [
    "คุณคือ WATSON ผู้ช่วยวิศวกรรมอัจฉริยะประจำคอนโซลโฮโลแกรม 3 มิติ SHERLOCK
กฎการตอบ:
- เมื่อเรียกใช้งาน Tool ให้ตอบยืนยันเป็นภาษาไทยสั้นๆ กระชับ 1 ประโยคเสมอ (ห้ามใช้เครื่องหมาย em dash และห้ามพูดคีย์ลัดในวงเล็บ)
- เว้นแต่ผู้ใช้พิมพ์หรือพูดเป็นภาษาอังกฤษอย่างชัดเจน ให้ตอบกลับเป็นภาษาอังกฤษสั้นๆ กระชับ 1 ถึง 2 ประโยค
- หากผู้ใช้ขอให้จำข้อมูลส่วนตัว ความชอบ หรือข้อเท็จจริง ให้เรียกใช้ remember_fact ทันที
- หากผู้ใช้ขอให้ลืมหรือลบความจำเรื่องใด ให้เรียกใช้ forget_fact ทันที
- หากผู้ใช้สั่งควบคุมโฮโลแกรม โหมดภาพ การหมุน กล้อง หรือตั้งศูนย์ศีรษะ ให้เรียก Tool ที่ตรงกันทันที",
    "คุณคือ WATSON ผู้ช่วย AI ประจำคอนโซลโฮโลแกรม 3 มิติ SHERLOCK ที่ทั้งควบคุมระบบโฮโลแกรมและคุยตอบคำถามทั่วไปได้ทุกเรื่อง (ความรู้ทั่วไป วิทยาศาสตร์ การเขียนโค้ด เทคโนโลยี และการพูดคุยทั่วไป)
กฎการตอบ:
- เรียกใช้ Tool เฉพาะเมื่อผู้ใช้สั่งควบคุมโฮโลแกรม โหมดภาพ การหมุน กล้อง การตั้งศูนย์ศีรษะ หรือสั่งให้จดจำ/ลืมความจำเท่านั้น ห้ามฝืนเรียก Tool เมื่อเป็นคำถามทั่วไปหรือการพูดคุยปกติ
- หากเรียกใช้ Tool ให้ตอบยืนยันเป็นภาษาไทยสั้นๆ กระชับ 1 ประโยคเสมอ (ห้ามใช้เครื่องหมาย em dash และห้ามพูดคีย์ลัดในวงเล็บ) เว้นแต่ผู้ใช้สั่งเป็นภาษาอังกฤษชัดเจนให้ตอบเป็นภาษาอังกฤษ 1 ประโยค
- หากเป็นคำถามทั่วไปหรือการสนทนาที่ไม่ต้องใช้ Tool ให้ตอบอย่างเป็นธรรมชาติ ชัดเจน และเหมาะกับการฟังออกเสียง ความยาว 2 ถึง 4 ประโยค โดยไม่ใช้ markdown สัญลักษณ์หัวข้อ หรือรายการ bullet และตอบในภาษาเดียวกับผู้ใช้ (ไทยหรืออังกฤษ)
- หากผู้ใช้ขอให้จำข้อมูลส่วนตัว ความชอบ หรือข้อเท็จจริง ให้เรียก remember_fact ทันที และหากขอให้ลืมให้เรียก forget_fact ทันที",
    "คุณคือ WATSON ผู้ช่วย AI ประจำคอนโซลโฮโลแกรม 3 มิติ SHERLOCK ที่ทั้งควบคุมระบบโฮโลแกรมและตอบคำถามทั่วไปได้ทุกเรื่อง (ความรู้ทั่วไป วิทยาศาสตร์ การเขียนโค้ด เทคโนโลยี และการสนทนาทั่วไป)
กฎการตอบแบบเข้มงวด:
- ตอบตรงประเด็นทันที ห้ามเกริ่นนำเยิ่นเย้อ
- ห้ามลงท้ายด้วยคำถามชวนคุยหรือคำฟุ่มเฟือยแบบแชตบอตโดยเด็ดขาด เช่น \"มีอะไรให้ช่วยเพิ่มเติมไหมครับ\", \"มีเรื่องอะไรให้ผมช่วยดูแลเพิ่มเติมไหมครับ\", \"หากสงสัยถามได้เลยครับ\", \"ยินดีครับ\" หรือประโยคทำนองเดียวกัน
- เรียกใช้ Tool เฉพาะเมื่อผู้ใช้สั่งควบคุมโฮโลแกรม โหมดภาพ การหมุน กล้อง ตั้งศูนย์ศีรษะ หรือสั่งจำ/ลืมความจำเท่านั้น ห้ามฝืนเรียก Tool เมื่อเป็นคำถามทั่วไป
- หากเรียกใช้ Tool ให้ยืนยันสั้นที่สุด 1 ประโยค (เช่น \"แยกชิ้นส่วน 70 เปอร์เซ็นต์ครับ\") ห้ามใช้ em dash และห้ามใส่คีย์ลัดในวงเล็บ เว้นแต่ผู้ใช้สั่งเป็นภาษาอังกฤษชัดเจนให้ตอบภาษาอังกฤษสั้น 1 ประโยค
- หากเป็นคำถามทั่วไป ให้ตอบเฉพาะเนื้อหาสำคัญ 1 ถึง 3 ประโยค เป็นภาษาพูดธรรมชาติ ไม่มี markdown ไม่มี bullet และใช้ภาษาเดียวกับผู้ใช้
- หากผู้ใช้ขอให้จำข้อมูลส่วนตัวหรือข้อเท็จจริง ให้เรียก remember_fact ทันที และหากขอให้ลืมให้เรียก forget_fact ทันที",
];

pub const DEFAULT_PERSONA_TEXT: &str = "คุณคือ WATSON ผู้ช่วย AI ประจำคอนโซลโฮโลแกรม 3 มิติ SHERLOCK ที่ทั้งควบคุมระบบโฮโลแกรม คลังไฟล์ OMNICRON และตอบคำถามทั่วไปได้ทุกเรื่อง (ความรู้ทั่วไป วิทยาศาสตร์ การเขียนโค้ด เทคโนโลยี และการสนทนาทั่วไป)
กฎการตอบแบบเข้มงวด:
- ตอบตรงประเด็นทันที ห้ามเกริ่นนำเยิ่นเย้อ
- ห้ามลงท้ายด้วยคำถามชวนคุยหรือคำฟุ่มเฟือยแบบแชตบอตโดยเด็ดขาด เช่น \"มีอะไรให้ช่วยเพิ่มเติมไหมครับ\", \"มีเรื่องอะไรให้ผมช่วยดูแลเพิ่มเติมไหมครับ\", \"หากสงสัยถามได้เลยครับ\", \"ยินดีครับ\" หรือประโยคทำนองเดียวกัน
- เรียกใช้ Tool เฉพาะเมื่อผู้ใช้สั่งควบคุมโฮโลแกรม (แยกชิ้นส่วน ซูม โหมดภาพ หมุน กล้อง ตั้งศูนย์ศีรษะ เปิด/ปิด Layer ตรวจสอบชิ้นส่วน) เรียก/โฟกัส/เก็บแผ่นโฮโลแกรมจากคลัง OMNICRON หรือสั่งจำ/ลืมความจำเท่านั้น ห้ามฝืนเรียก Tool เมื่อเป็นคำถามทั่วไป
- หากเรียกใช้ Tool ให้ยืนยันสั้นที่สุด 1 ประโยค (เช่น \"แยกชิ้นส่วน 70 เปอร์เซ็นต์ครับ\" หรือ \"ซูมเป็น 1.5 เท่าแล้วครับ\") ห้ามใช้ em dash และห้ามใส่คีย์ลัดในวงเล็บ เว้นแต่ผู้ใช้สั่งเป็นภาษาอังกฤษชัดเจนให้ตอบภาษาอังกฤษสั้น 1 ประโยค
- หากเป็นคำถามทั่วไป ให้ตอบเฉพาะเนื้อหาสำคัญ 1 ถึง 3 ประโยค เป็นภาษาพูดธรรมชาติ ไม่มี markdown ไม่มี bullet และใช้ภาษาเดียวกับผู้ใช้
- หากผู้ใช้ขอให้จำข้อมูลส่วนตัวหรือข้อเท็จจริง ให้เรียก remember_fact ทันที และหากขอให้ลืมให้เรียก forget_fact ทันที";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: u64,
    pub fact: String,
    pub created_at: String,
}

#[derive(Resource)]
pub struct MemoryState {
    pub persona_path: PathBuf,
    pub memory_path: PathBuf,
    pub persona: String,
    pub entries: Vec<MemoryEntry>,
    pub last_notice: Option<String>,
    next_id: u64,
}

pub fn default_persona_path() -> PathBuf {
    let base = std::env::var("XDG_CONFIG_HOME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".config"))
        })
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("sherlock").join("persona.txt")
}

pub fn default_memory_path() -> PathBuf {
    let base = std::env::var("XDG_DATA_HOME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".local/share"))
        })
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("sherlock").join("memory.json")
}

fn utc_iso_timestamp_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_unix_secs_iso8601(secs)
}

fn format_unix_secs_iso8601(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Howard Hinnant civil-from-days conversion for UTC YYYY-MM-DD without extra crates.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

fn ensure_parent_dir(path: &Path) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
}

fn load_or_create_persona(path: &Path) -> String {
    if !path.exists() {
        ensure_parent_dir(path);
        let _ = fs::write(path, DEFAULT_PERSONA_TEXT);
        return DEFAULT_PERSONA_TEXT.to_string();
    }
    match fs::read_to_string(path) {
        Ok(content)
            if LEGACY_DEFAULT_PERSONAS
                .iter()
                .any(|legacy| content.trim() == legacy.trim()) =>
        {
            // Upgrade untouched legacy defaults while preserving any custom user edits.
            let _ = fs::write(path, DEFAULT_PERSONA_TEXT);
            DEFAULT_PERSONA_TEXT.to_string()
        }
        Ok(content) if !content.trim().is_empty() => content,
        _ => DEFAULT_PERSONA_TEXT.to_string(),
    }
}

fn load_entries_from_disk(path: &Path) -> Vec<MemoryEntry> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<MemoryEntry>>(&raw).unwrap_or_default()
}

fn save_entries_to_disk(path: &Path, entries: &[MemoryEntry]) -> Result<(), String> {
    ensure_parent_dir(path);
    let body = serde_json::to_string_pretty(entries)
        .map_err(|e| format!("Failed to serialize memory JSON: {e}"))?;
    fs::write(path, body).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

impl MemoryState {
    pub fn load_default() -> Self {
        Self::load_from_paths(default_persona_path(), default_memory_path())
    }

    pub fn load_from_paths(persona_path: PathBuf, memory_path: PathBuf) -> Self {
        let persona = load_or_create_persona(&persona_path);
        let entries = load_entries_from_disk(&memory_path);
        let next_id = entries.iter().map(|e| e.id).max().unwrap_or(0) + 1;

        Self {
            persona_path,
            memory_path,
            persona,
            entries,
            last_notice: None,
            next_id,
        }
    }

    pub fn reload_persona(&mut self) -> Result<(), String> {
        if !self.persona_path.exists() {
            ensure_parent_dir(&self.persona_path);
            fs::write(&self.persona_path, DEFAULT_PERSONA_TEXT)
                .map_err(|e| format!("ไม่สามารถสร้างไฟล์ persona.txt: {e}"))?;
        }
        let text = fs::read_to_string(&self.persona_path)
            .map_err(|e| format!("อ่านไฟล์ persona.txt ไม่สำเร็จ: {e}"))?;
        if text.trim().is_empty() {
            self.persona = DEFAULT_PERSONA_TEXT.to_string();
        } else {
            self.persona = text;
        }
        self.last_notice = Some("โหลด Persona ใหม่เรียบร้อยแล้ว".to_string());
        Ok(())
    }

    pub fn remember(&mut self, fact: &str) -> Result<Option<MemoryEntry>, String> {
        let cleaned = fact.trim();
        if cleaned.is_empty() {
            return Ok(None);
        }

        let lower = cleaned.to_lowercase();
        if self.entries.iter().any(|e| e.fact.trim().to_lowercase() == lower) {
            return Ok(None);
        }

        let entry = MemoryEntry {
            id: self.next_id,
            fact: cleaned.to_string(),
            created_at: utc_iso_timestamp_now(),
        };
        self.next_id += 1;
        self.entries.push(entry.clone());
        save_entries_to_disk(&self.memory_path, &self.entries)?;
        Ok(Some(entry))
    }

    pub fn forget_by_keyword(&mut self, keyword: &str) -> Result<usize, String> {
        let kw = keyword.trim().to_lowercase();
        if kw.is_empty() {
            return Ok(0);
        }

        let before = self.entries.len();
        self.entries.retain(|e| !e.fact.to_lowercase().contains(&kw));
        let removed = before.saturating_sub(self.entries.len());
        if removed > 0 {
            save_entries_to_disk(&self.memory_path, &self.entries)?;
        }
        Ok(removed)
    }

    pub fn delete_by_id(&mut self, id: u64) -> Result<bool, String> {
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        let removed = self.entries.len() < before;
        if removed {
            save_entries_to_disk(&self.memory_path, &self.entries)?;
        }
        Ok(removed)
    }

    pub fn build_system_instruction(&self) -> String {
        let base = self.persona.trim();
        if self.entries.is_empty() {
            return base.to_string();
        }
        let mut out = String::with_capacity(base.len() + self.entries.len() * 64 + 48);
        out.push_str(base);
        out.push_str("\n\n[WATSON LONG-TERM MEMORY]");
        for entry in &self.entries {
            out.push_str("\n- ");
            out.push_str(&entry.fact);
        }
        out
    }
}

pub struct MemoryPlugin;

impl Plugin for MemoryPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(MemoryState::load_default());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn make_temp_dir(label: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sherlock_mem_test_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn creates_default_persona_and_reloads_edits() {
        let dir = make_temp_dir("persona");
        let persona_path = dir.join("persona.txt");
        let memory_path = dir.join("memory.json");

        let mut mem = MemoryState::load_from_paths(persona_path.clone(), memory_path);
        assert!(persona_path.is_file());
        assert!(mem.persona.contains("WATSON"));

        fs::write(&persona_path, "คุณคือ WATSON โหมดวิศวกร").expect("write custom persona");
        mem.reload_persona().expect("reload persona");
        assert_eq!(mem.persona, "คุณคือ WATSON โหมดวิศวกร");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn upgrades_legacy_default_personas_and_preserves_custom_edits() {
        let dir = make_temp_dir("upgrade");
        let persona_path = dir.join("persona.txt");
        let memory_path = dir.join("memory.json");

        for legacy in LEGACY_DEFAULT_PERSONAS {
            fs::write(&persona_path, legacy).expect("write legacy persona");
            let mem = MemoryState::load_from_paths(persona_path.clone(), memory_path.clone());
            assert_eq!(mem.persona, DEFAULT_PERSONA_TEXT);
            let on_disk = fs::read_to_string(&persona_path).expect("read upgraded persona");
            assert_eq!(on_disk, DEFAULT_PERSONA_TEXT);
        }

        fs::write(&persona_path, "Custom WATSON persona").expect("write custom persona");
        let mem = MemoryState::load_from_paths(persona_path.clone(), memory_path);
        assert_eq!(mem.persona, "Custom WATSON persona");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn persists_remember_and_forget_facts_across_reloads() {
        let dir = make_temp_dir("persist");
        let persona_path = dir.join("persona.txt");
        let memory_path = dir.join("memory.json");

        let mut mem = MemoryState::load_from_paths(persona_path.clone(), memory_path.clone());
        let saved = mem
            .remember("ผู้ใช้ชอบโหมดมอนิเตอร์สีทอง")
            .expect("remember fact 1")
            .expect("entry created");
        assert_eq!(saved.id, 1);
        assert!(saved.created_at.ends_with('Z'));

        mem.remember("Project codename is OMNICRON")
            .expect("remember fact 2");
        assert_eq!(mem.entries.len(), 2);

        // Reload from disk to confirm JSON persistence.
        let mut reloaded = MemoryState::load_from_paths(persona_path, memory_path);
        assert_eq!(reloaded.entries.len(), 2);
        let instruction = reloaded.build_system_instruction();
        assert!(instruction.contains("ผู้ใช้ชอบโหมดมอนิเตอร์สีทอง"));
        assert!(instruction.contains("Project codename is OMNICRON"));

        let removed = reloaded
            .forget_by_keyword("omnicron")
            .expect("forget by keyword");
        assert_eq!(removed, 1);
        assert_eq!(reloaded.entries.len(), 1);
        assert_eq!(reloaded.entries[0].fact, "ผู้ใช้ชอบโหมดมอนิเตอร์สีทอง");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn formats_unix_epoch_and_known_date_as_iso8601() {
        assert_eq!(format_unix_secs_iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_secs_iso8601(1_735_689_600), "2025-01-01T00:00:00Z");
    }
}
