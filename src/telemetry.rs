//! Live session telemetry, save / load and one-key bug-report bundles.
//!
//! Layout on disk (both directories are gitignored):
//!
//! ```text
//! runs/
//!   latest -> 20261207_142233_europe_med        (relative symlink)
//!   20261207_142233_europe_med/
//!     events.jsonl                               append-only, one JSON object per line
//!     state.json                                 atomic live snapshot (every ~5 sim-days, on pause, on exit)
//!     reports/day_0123_01/                       F12 bundle
//!       screenshot.png  state.json  state.field  recent_events.jsonl  summary.txt
//! saves/
//!   20261207_143001_europe_med_d0123.json        SaveState
//!   20261207_143001_europe_med_d0123.field       optional FieldSnapshot sidecar
//! ```
//!
//! Every `state.json` (live, report or save) is a [`SaveState`], so any of
//! them loads as a repro save (`--load <path>` / `NF_LOAD=<path>`).

use crate::campaign::Campaign;
use crate::continuum::Era;
use crate::gpu_sim::FieldSnapshot;
use crate::paths;
use crate::tutorial::{GuidedTutorial, TacticsDrillState};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

pub const SAVE_VERSION: u32 = 1;
/// Recent `events.jsonl` lines kept in memory for instant bug reports.
pub const RECENT_EVENTS_CAP: usize = 150;
pub const RUNS_DIR: &str = "runs";
pub const SAVES_DIR: &str = "saves";
/// Number of rolling autosave slots retained (`autosave_1.json`..`autosave_3.json`).
pub const AUTOSAVE_SLOTS: usize = 3;

// ---------------------------------------------------------------------------
// SaveState
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedCamera {
    pub lat_rad: f32,
    pub lon_rad: f32,
    pub distance: f32,
}

/// Everything needed to reproduce what the player was looking at.
#[derive(Serialize, Deserialize)]
pub struct SaveState {
    pub version: u32,
    pub saved_at_unix: u64,
    pub theater: String,
    pub era: Era,
    pub camera: SavedCamera,
    pub paused: bool,
    pub speed: f32,
    /// `"None"`, `"Army(3)"`, `"Fleet(7)"`, `"City(1)"`, `"Port(12)"`.
    pub selection: String,
    /// Cursor `(lat_deg, lon_deg)` on the globe, if any.
    pub hover_deg: Option<(f32, f32)>,
    pub fps: f32,
    pub last_substeps: u32,
    /// Optional multiplayer `(polity_id, player_name)` roster for resuming a table across evenings.
    #[serde(default)]
    pub player_slots: Vec<(usize, String)>,
    /// Progress of the 10-stage interactive Tutorial scenario, if active.
    #[serde(default)]
    pub guided_tutorial: Option<GuidedTutorial>,
    /// Progress of a standalone Warfighting Tactics drill, if active.
    #[serde(default)]
    pub tactics_drill: Option<TacticsDrillState>,
    pub campaign: Campaign,
}

// ---------------------------------------------------------------------------
// Time / naming helpers
// ---------------------------------------------------------------------------

pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn unix_now_f64() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// UTC `YYYYMMDD_HHMMSS` for a unix timestamp (proleptic Gregorian).
pub fn utc_stamp(unix: u64) -> String {
    let days = (unix / 86_400) as i64;
    let secs = unix % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}{month:02}{day:02}_{:02}{:02}{:02}",
        secs / 3600,
        (secs / 60) % 60,
        secs % 60
    )
}

/// `"Europe & Med"` -> `"europe_med"`.
pub fn slug(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let out = out.trim_end_matches('_').to_string();
    if out.is_empty() {
        "campaign".into()
    } else {
        out
    }
}

/// `<user_data_dir>/saves/<YYYYMMDD_HHMMSS>_<theater>_d<day>.json`
pub fn default_save_path(theater: &str, sim_day: f64) -> PathBuf {
    paths::saves_dir().join(format!(
        "{}_{}_d{:04}.json",
        utc_stamp(unix_now()),
        slug(theater),
        sim_day.max(0.0).floor() as u64
    ))
}

/// Path to rolling autosave slot `1..=AUTOSAVE_SLOTS` inside `saves_dir`.
pub fn autosave_path_in(saves_dir: &Path, slot: usize) -> PathBuf {
    saves_dir.join(format!("autosave_{slot}.json"))
}

/// `true` for rolling autosave files (`autosave_1.json`, `autosave_2.json`, ...).
pub fn is_autosave(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    stem.strip_prefix("autosave_")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Rotate `autosave_1..N` and atomically write the latest campaign + `.field`
/// snapshot into `autosave_1.json` inside `<user_data_dir>/saves/`.
pub fn write_rolling_autosave(state: &SaveState, snap: Option<&FieldSnapshot>) -> Result<PathBuf, String> {
    write_rolling_autosave_in(&paths::saves_dir(), state, snap)
}

/// [`write_rolling_autosave`] targeting an explicit saves directory (for tests).
pub fn write_rolling_autosave_in(
    saves_dir: &Path,
    state: &SaveState,
    snap: Option<&FieldSnapshot>,
) -> Result<PathBuf, String> {
    fs::create_dir_all(saves_dir).map_err(|e| format!("create {}: {e}", saves_dir.display()))?;
    for slot in (1..AUTOSAVE_SLOTS).rev() {
        let src_json = autosave_path_in(saves_dir, slot);
        let dst_json = autosave_path_in(saves_dir, slot + 1);
        let src_field = sidecar_path(&src_json);
        let dst_field = sidecar_path(&dst_json);
        if src_json.exists() {
            fs::rename(&src_json, &dst_json)
                .map_err(|e| format!("rotate {} -> {}: {e}", src_json.display(), dst_json.display()))?;
            if src_field.exists() {
                let _ = fs::rename(&src_field, &dst_field);
            } else {
                let _ = fs::remove_file(&dst_field);
            }
        }
    }
    let newest = autosave_path_in(saves_dir, 1);
    save_game(&newest, state, snap)?;
    Ok(newest)
}

/// Create a standalone bug-report folder under `<user_data_dir>/reports/`
/// (`<YYYYMMDD_HHMMSS>_day_<XXXX>/`) without requiring a live `runs/` session
/// or filesystem symlinks.
pub fn create_standalone_report_dir(sim_day: f32) -> Result<PathBuf, String> {
    create_standalone_report_dir_in(&paths::reports_dir(), sim_day)
}

/// [`create_standalone_report_dir`] targeting an explicit reports root.
pub fn create_standalone_report_dir_in(root: &Path, sim_day: f32) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| format!("create {}: {e}", root.display()))?;
    let day = sim_day.max(0.0).floor() as u64;
    let base = format!("{}_day_{day:04}", utc_stamp(unix_now()));
    let mut name = base.clone();
    let mut seq = 2u32;
    while root.join(&name).exists() {
        name = format!("{base}_{seq:02}");
        seq += 1;
    }
    let dir = root.join(name);
    fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    Ok(dir)
}

/// The `.field` sidecar next to a `.json` save (`state.json` -> `state.field`).
pub fn sidecar_path(json_path: &Path) -> PathBuf {
    json_path.with_extension("field")
}

// ---------------------------------------------------------------------------
// Atomic file IO
// ---------------------------------------------------------------------------

fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// Write `bytes` to `path.tmp`, then rename over `path` (readers never see a
/// half-written file).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = tmp_path(path);
    fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Pretty-printed JSON, written atomically.
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let json = serde_json::to_vec_pretty(value).map_err(|e| format!("serialize {}: {e}", path.display()))?;
    write_atomic(path, &json)
}

/// Save `state` to `path` (JSON) plus the optional `<stem>.field` sidecar.
pub fn save_game(path: &Path, state: &SaveState, snap: Option<&FieldSnapshot>) -> Result<(), String> {
    write_json_atomic(path, state)?;
    let side = sidecar_path(path);
    match snap {
        Some(s) => write_atomic(&side, &s.to_bytes())?,
        // Never pair a fresh save with a stale sidecar from an older save.
        None => {
            let _ = fs::remove_file(&side);
        }
    }
    Ok(())
}

/// Load a [`SaveState`] JSON plus its `.field` sidecar if one exists. The
/// returned campaign still needs [`Campaign::restore_after_load`].
pub fn load_game(path: &Path) -> Result<(SaveState, Option<FieldSnapshot>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let state: SaveState = serde_json::from_slice(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if state.version > SAVE_VERSION {
        return Err(format!(
            "{} is save version {} (this build reads <= {SAVE_VERSION})",
            path.display(),
            state.version
        ));
    }
    let side = sidecar_path(path);
    let snap = if side.exists() {
        let b = fs::read(&side).map_err(|e| format!("read {}: {e}", side.display()))?;
        Some(FieldSnapshot::from_bytes(&b).map_err(|e| format!("{}: {e}", side.display()))?)
    } else {
        None
    };
    Ok((state, snap))
}

/// Saves and autosaves in `<user_data_dir>/saves/*.json`, standalone reports in
/// `<user_data_dir>/reports/*/state.json`, and opt-in session reports in
/// `<user_data_dir>/runs/latest/reports/*/state.json`, newest first.
pub fn list_saves() -> Vec<PathBuf> {
    let saves = paths::saves_dir();
    let reports = paths::reports_dir();
    let latest_session = resolve_latest_run_dir(&paths::runs_dir());
    list_saves_in_roots(&saves, &reports, latest_session.as_deref())
}

/// Resolve the newest session directory under `runs_dir` across Unix (`latest`
/// symlink) and Windows (`LATEST` text pointer).
fn resolve_latest_run_dir(runs_dir: &Path) -> Option<PathBuf> {
    let link = runs_dir.join("latest");
    if link.is_dir() {
        return Some(link);
    }
    if let Ok(name) = fs::read_to_string(runs_dir.join("LATEST")) {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            let dir = runs_dir.join(trimmed);
            if dir.is_dir() {
                return Some(dir);
            }
        }
    }
    None
}

/// [`list_saves`] with explicit roots (`session_dir` holds `reports/`).
pub fn list_saves_in(saves_dir: &Path, session_dir: &Path) -> Vec<PathBuf> {
    list_saves_in_roots(saves_dir, &PathBuf::new(), Some(session_dir))
}

/// List saves from `saves_dir`, standalone reports from `reports_dir`, and
/// optional session reports from `session_dir/reports`, newest first.
pub fn list_saves_in_roots(saves_dir: &Path, reports_dir: &Path, session_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut found: Vec<(SystemTime, PathBuf)> = Vec::new();
    let mtime = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).unwrap_or(UNIX_EPOCH);
    if let Ok(rd) = fs::read_dir(saves_dir) {
        for e in rd.flatten() {
            let p = e.path();
            let is_prefs = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(crate::settings::is_prefs_filename);
            if !is_prefs && p.extension().is_some_and(|x| x == "json") {
                found.push((mtime(&p), p));
            }
        }
    }
    let mut collect_reports = |dir: &Path| {
        if dir.as_os_str().is_empty() {
            return;
        }
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path().join("state.json");
                if p.is_file() {
                    found.push((mtime(&p), p));
                }
            }
        }
    };
    collect_reports(reports_dir);
    if let Some(sess) = session_dir {
        collect_reports(&sess.join("reports"));
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    found.into_iter().map(|(_, p)| p).collect()
}

/// `true` for a bug-report bundle's `state.json`.
pub fn is_report_state(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n == "state.json")
        && path
            .parent()
            .and_then(|d| d.parent())
            .and_then(|r| r.file_name())
            .is_some_and(|n| n == "reports")
}

/// Menu label: `[Autosave] Slot 1`, `[Save] 20261207_..._d0123`, or `[Report] day_0123_01`.
pub fn save_label(path: &Path) -> String {
    if is_report_state(path) {
        let dir = path.parent().and_then(|d| d.file_name()).map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        format!("[Report] {dir}")
    } else if is_autosave(path) {
        let slot = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("autosave_"))
            .unwrap_or("1");
        format!("[Autosave] Slot {slot}")
    } else {
        let stem = path.file_stem().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        format!("[Save] {stem}")
    }
}

/// Encode an 8-bit PNG; `pixels` is tightly packed RGBA or RGB.
pub fn write_png(path: &Path, width: u32, height: u32, pixels: &[u8]) -> Result<(), String> {
    let n = width as usize * height as usize;
    let color = if pixels.len() == n * 4 {
        png::ColorType::Rgba
    } else if pixels.len() == n * 3 {
        png::ColorType::Rgb
    } else {
        return Err(format!("{} bytes is neither RGB nor RGBA for {width}x{height}", pixels.len()));
    };
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, width, height);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        let mut w = enc.write_header().map_err(|e| format!("png header: {e}"))?;
        w.write_image_data(pixels).map_err(|e| format!("png data: {e}"))?;
    }
    write_atomic(path, &buf)
}

/// Write a bug-report bundle's data files into `dir` (the screenshot is
/// written separately once the frame capture arrives).
pub fn write_report_files(
    dir: &Path,
    state: &SaveState,
    snap: &FieldSnapshot,
    recent_events: &[String],
    summary_txt: &str,
) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    save_game(&dir.join("state.json"), state, Some(snap))?;
    let mut ev = String::with_capacity(recent_events.iter().map(|l| l.len() + 1).sum());
    for l in recent_events {
        ev.push_str(l);
        ev.push('\n');
    }
    write_atomic(&dir.join("recent_events.jsonl"), ev.as_bytes())?;
    write_atomic(&dir.join("summary.txt"), summary_txt.as_bytes())
}

/// Human / agent-readable one-page summary of a [`SaveState`].
pub fn summarize(state: &SaveState, extra: &str) -> String {
    use std::fmt::Write as _;
    let c = &state.campaign;
    let mut s = String::new();
    let _ = writeln!(s, "Natural Frontiers bug report");
    let _ = writeln!(s, "saved_at   {} UTC ({})", utc_stamp(state.saved_at_unix), state.saved_at_unix);
    let _ = writeln!(s, "theater    {}  |  era {:?}  |  day {:.2}", state.theater, state.era, c.sim_days);
    let _ = writeln!(
        s,
        "camera     lat {:.2}°  lon {:.2}°  dist {:.2}",
        state.camera.lat_rad.to_degrees(),
        state.camera.lon_rad.to_degrees(),
        state.camera.distance
    );
    let hover = state.hover_deg.map_or_else(|| "-".to_string(), |(a, b)| format!("{a:.3}°, {b:.3}°"));
    let _ = writeln!(s, "cursor     {hover}  |  selection {}", state.selection);
    let _ = writeln!(
        s,
        "sim        paused={} speed={}x  fps={:.0}  substeps/frame={}",
        state.paused, state.speed, state.fps, state.last_substeps
    );
    let _ = writeln!(
        s,
        "entities   {} cities  {} ports  {} lanes  {} armies  {} fleets  {} scouts",
        c.cities.len(),
        c.cities.iter().filter(|x| x.is_port()).count(),
        c.lanes.len(),
        c.armies.len(),
        c.fleets.len(),
        c.scouts.len()
    );
    let _ = writeln!(
        s,
        "fog        {}  |  intel {} contacts ({} last-seen ghosts)",
        if c.fog_enabled { "on" } else { "off" },
        c.intel.len(),
        c.intel.iter().filter(|x| !x.live_visible).count()
    );
    if let Some(g) = &c.game_over {
        let _ = writeln!(s, "GAME OVER  {g}");
    }
    if !extra.is_empty() {
        let _ = writeln!(s, "{extra}");
    }
    let _ = writeln!(
        s,
        "\n{:<18} {:>5} {:>6} {:>5} {:>6} {:>6} {:>6} {:>8} {:>7} {:>7} {:>7} {:>6} {:>6} {:>7}",
        "polity", "alive", "cities", "ports", "armies", "fleets", "scouts", "treasury", "land_k", "sea_k", "men_k", "levy_k", "levy%", "dead_k"
    );
    for p in &c.polities {
        let _ = writeln!(
            s,
            "{:<18} {:>5} {:>6} {:>5} {:>6} {:>6} {:>6} {:>8.0} {:>7.0} {:>7.0} {:>7.1} {:>6.0} {:>5.0}% {:>7.1}",
            truncate(&p.name, 18),
            if p.alive { "yes" } else { "no" },
            c.cities.iter().filter(|x| x.owner == p.id).count(),
            c.cities.iter().filter(|x| x.owner == p.id && x.is_port()).count(),
            c.armies.iter().filter(|x| x.owner == p.id).count(),
            c.fleets.iter().filter(|x| x.owner == p.id).count(),
            c.scouts.iter().filter(|x| x.owner == p.id).count(),
            p.treasury,
            p.land_mass,
            p.sea_mass,
            p.soldiers_in_arms_k,
            p.manpower_avail_k,
            p.manpower_health() * 100.0,
            p.casualties_k
        );
    }
    let _ = writeln!(s, "\nrecent log:");
    for e in c.log.iter().rev().take(12).collect::<Vec<_>>().into_iter().rev() {
        let _ = writeln!(s, "  d{:<6.1} {}", e.day, e.text);
    }
    s
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ---------------------------------------------------------------------------
// SessionRecorder
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct EventLine<'a> {
    t_unix: f64,
    day: f32,
    kind: &'a str,
    data: &'a serde_json::Value,
}

/// One play session's telemetry folder (`runs/<stamp>_<theater>/`).
pub struct SessionRecorder {
    root: PathBuf,
    dir: PathBuf,
    name: String,
    events: Option<File>,
    recent: VecDeque<String>,
    report_seq: u32,
    /// Highest campaign log `seq` already written to `events.jsonl`.
    pub flushed_log_seq: u64,
    /// Last write error (surfaced once in the HUD, then cleared).
    pub last_error: Option<String>,
    /// Lazily spawned background worker for periodic `state.json` writes (latest-wins slot).
    live_slot: Option<Arc<(Mutex<(Option<SaveState>, bool)>, Condvar)>>,
    live_worker: Option<thread::JoinHandle<()>>,
}

impl Drop for SessionRecorder {
    fn drop(&mut self) {
        self.flush_live_writer();
    }
}

impl SessionRecorder {
    /// Start a session under `<user_data_dir>/runs/`.
    pub fn start(theater: &str) -> Result<Self, String> {
        Self::start_in(&paths::runs_dir(), theater)
    }

    /// Start a session under `root`, pointing `root/latest` at it.
    pub fn start_in(root: &Path, theater: &str) -> Result<Self, String> {
        fs::create_dir_all(root).map_err(|e| format!("create {}: {e}", root.display()))?;
        let base = format!("{}_{}", utc_stamp(unix_now()), slug(theater));
        let mut name = base.clone();
        let mut k = 2;
        // Two restarts within one second must not share a folder.
        while root.join(&name).exists() {
            name = format!("{base}_{k}");
            k += 1;
        }
        let dir = root.join(&name);
        fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let events = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("events.jsonl"))
            .map_err(|e| format!("open events.jsonl: {e}"))?;
        let rec = Self {
            root: root.to_path_buf(),
            dir,
            name,
            events: Some(events),
            recent: VecDeque::with_capacity(RECENT_EVENTS_CAP),
            report_seq: 0,
            flushed_log_seq: 0,
            last_error: None,
            live_slot: None,
            live_worker: None,
        };
        rec.update_latest_link()?;
        Ok(rec)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// `runs/latest` (or the session dir itself where symlinks are unsupported).
    pub fn latest_dir(&self) -> PathBuf {
        let l = self.root.join("latest");
        if l.exists() {
            l
        } else {
            self.dir.clone()
        }
    }

    #[cfg(unix)]
    fn update_latest_link(&self) -> Result<(), String> {
        let link = self.root.join("latest");
        if let Ok(meta) = fs::symlink_metadata(&link) {
            if !meta.file_type().is_symlink() {
                return Err(format!("{} exists and is not a symlink; leaving it alone", link.display()));
            }
        }
        let tmp = self.root.join(format!(".latest.{}.tmp", std::process::id()));
        let _ = fs::remove_file(&tmp);
        std::os::unix::fs::symlink(&self.name, &tmp).map_err(|e| format!("symlink {}: {e}", tmp.display()))?;
        fs::rename(&tmp, &link).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("rename {} -> {}: {e}", tmp.display(), link.display())
        })
    }

    #[cfg(not(unix))]
    fn update_latest_link(&self) -> Result<(), String> {
        write_atomic(&self.root.join("LATEST"), self.name.as_bytes())
    }

    fn format_event_line(&mut self, sim_day: f32, kind: &str, data: serde_json::Value) -> Option<String> {
        let line = EventLine {
            t_unix: (unix_now_f64() * 1000.0).round() / 1000.0,
            day: if sim_day.is_finite() { sim_day } else { -1.0 },
            kind,
            data: &data,
        };
        let json = serde_json::to_string(&line).ok()?;
        if self.recent.len() == RECENT_EVENTS_CAP {
            self.recent.pop_front();
        }
        self.recent.push_back(json.clone());
        Some(json)
    }

    /// Append one `{"t_unix","day","kind","data"}` line to `events.jsonl`
    /// (flushed immediately) and remember it for bug reports.
    pub fn log_event(&mut self, sim_day: f32, kind: &str, data: serde_json::Value) {
        let Some(json) = self.format_event_line(sim_day, kind, data) else { return };
        if let Some(f) = self.events.as_mut() {
            let res = f.write_all(json.as_bytes()).and_then(|_| f.write_all(b"\n")).and_then(|_| f.flush());
            if let Err(e) = res {
                self.last_error = Some(format!("events.jsonl write failed: {e}"));
                self.events = None;
            }
        }
    }

    /// Flush campaign log entries newer than [`Self::flushed_log_seq`] as
    /// `campaign_event`s in a single batched write; reports evicted entries as a `log_gap`.
    pub fn flush_campaign_log(&mut self, campaign: &Campaign) {
        if campaign.log_seq() <= self.flushed_log_seq {
            return;
        }
        let mut expect = self.flushed_log_seq + 1;
        let fresh: Vec<_> = campaign.log_since(self.flushed_log_seq).cloned().collect();
        let mut batch = String::with_capacity(fresh.len() * 160);
        for e in fresh {
            if e.seq > expect {
                if let Some(line) = self.format_event_line(
                    e.day,
                    "log_gap",
                    serde_json::json!({ "missing_from_seq": expect, "missing_to_seq": e.seq - 1 }),
                ) {
                    batch.push_str(&line);
                    batch.push('\n');
                }
            }
            let polity = e.polity.map(|p| campaign.polity_name(p).to_string());
            if let Some(line) = self.format_event_line(
                e.day,
                "campaign_event",
                serde_json::json!({ "seq": e.seq, "polity_id": e.polity, "polity": polity, "text": e.text }),
            ) {
                batch.push_str(&line);
                batch.push('\n');
            }
            expect = e.seq + 1;
        }
        if !batch.is_empty() {
            if let Some(f) = self.events.as_mut() {
                let res = f.write_all(batch.as_bytes()).and_then(|_| f.flush());
                if let Err(e) = res {
                    self.last_error = Some(format!("events.jsonl write failed: {e}"));
                    self.events = None;
                }
            }
        }
        self.flushed_log_seq = campaign.log_seq();
    }

    pub fn recent_events(&self) -> Vec<String> {
        self.recent.iter().cloned().collect()
    }

    /// Atomically replace `state.json` in the session folder (synchronous).
    pub fn write_live_state(&self, state: &SaveState) -> Result<(), String> {
        write_json_atomic(&self.dir.join("state.json"), state)
    }

    /// Wait for any in-flight background `state.json` write to finish and stop the worker.
    pub fn flush_live_writer(&mut self) {
        if let Some(slot) = self.live_slot.take() {
            let (lock, cvar) = &*slot;
            if let Ok(mut g) = lock.lock() {
                g.1 = true;
                cvar.notify_one();
            }
        }
        if let Some(h) = self.live_worker.take() {
            let _ = h.join();
        }
    }

    /// Non-blocking periodic `state.json` refresh on a dedicated background thread.
    /// Overwrites any unconsumed queued snapshot so the latest state always wins.
    pub fn write_live_state_async(&mut self, state: SaveState) {
        if self.live_slot.is_none() {
            let slot = Arc::new((Mutex::new((None::<SaveState>, false)), Condvar::new()));
            let worker_slot = Arc::clone(&slot);
            let path = self.dir.join("state.json");
            let handle = thread::Builder::new()
                .name("nf-live-state".into())
                .spawn(move || {
                    let (lock, cvar) = &*worker_slot;
                    loop {
                        let next = {
                            let Ok(mut g) = lock.lock() else { break };
                            while g.0.is_none() && !g.1 {
                                g = match cvar.wait(g) {
                                    Ok(guard) => guard,
                                    Err(_) => return,
                                };
                            }
                            if let Some(s) = g.0.take() {
                                s
                            } else {
                                break;
                            }
                        };
                        if let Err(e) = write_json_atomic(&path, &next) {
                            eprintln!("live state: {e}");
                        }
                    }
                })
                .ok();
            if let Some(h) = handle {
                self.live_slot = Some(slot);
                self.live_worker = Some(h);
            } else {
                let _ = self.write_live_state(&state);
                return;
            }
        }
        if let Some(slot) = &self.live_slot {
            let (lock, cvar) = &**slot;
            if let Ok(mut g) = lock.lock() {
                g.0 = Some(state);
                cvar.notify_one();
            }
        }
    }

    /// Create `reports/day_{day:04}_{seq:02}/` and return its path.
    pub fn create_report_dir(&mut self, sim_day: f32) -> Result<PathBuf, String> {
        let day = sim_day.max(0.0).floor() as u64;
        loop {
            self.report_seq += 1;
            let dir = self.dir.join("reports").join(format!("day_{day:04}_{:02}", self.report_seq));
            if !dir.exists() {
                fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
                return Ok(dir);
            }
        }
    }

    /// `dir` as seen through `runs/latest` (or the session dir itself on platforms without symlinks).
    pub fn display_path(&self, dir: &Path) -> String {
        match dir.strip_prefix(&self.dir) {
            Ok(rel) => self.latest_dir().join(rel).display().to_string(),
            Err(_) => dir.display().to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuum::ContinuumWorld;
    use std::sync::OnceLock;

    fn world() -> &'static ContinuumWorld {
        static W: OnceLock<ContinuumWorld> = OnceLock::new();
        W.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
            ContinuumWorld::load_dir(&dir).expect("load continuum + overlays")
        })
    }

    /// Unique temp dir, removed on drop.
    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let p = std::env::temp_dir().join(format!("nf_{tag}_{}_{nanos}", std::process::id()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn live_state() -> SaveState {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.rebuild_lanes(w);
        let snap = FieldSnapshot::new();
        c.on_snapshot(&snap);
        for _ in 0..8 {
            c.tick(0.5, w, &snap);
        }
        // Give an army standing orders so waypoints round-trip too.
        let aid = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        c.order_army(w, aid, 47.3_f32.to_radians(), 0.7_f32.to_radians()).unwrap();
        // Phase 1 state: a bled basin around Paris, a battered corps, a busy shipyard.
        let mut france = FieldSnapshot::new();
        for cell in france.land.iter_mut() {
            cell.set(0, 1.2);
        }
        let drawn = c.draw_basin_manpower(&france, 0, 48.86_f32.to_radians(), 2.35_f32.to_radians(), 350.0, 30.0);
        assert!(drawn > 29.9);
        c.armies.iter_mut().find(|a| a.id == aid).unwrap().men_k = 17.25;
        c.cities
            .iter_mut()
            .find_map(|ci| ci.harbour.as_mut())
            .expect("coastal city")
            .shipyard_cooldown = 12.5;
        SaveState {
            version: SAVE_VERSION,
            saved_at_unix: unix_now(),
            theater: c.theater.clone(),
            era: c.era,
            camera: SavedCamera { lat_rad: 0.8, lon_rad: 0.2, distance: 2.1 },
            paused: true,
            speed: 2.0,
            selection: format!("Army({aid})"),
            hover_deg: Some((48.5, 2.25)),
            fps: 118.0,
            last_substeps: 3,
            player_slots: Vec::new(),
            guided_tutorial: None,
            tactics_drill: None,
            campaign: c,
        }
    }

    #[test]
    fn utc_stamp_and_slug() {
        assert_eq!(utc_stamp(0), "19700101_000000");
        assert_eq!(utc_stamp(951_782_400), "20000229_000000"); // leap day
        assert_eq!(utc_stamp(1_796_655_753), "20261207_150233");
        assert_eq!(slug("Europe & Med"), "europe_med");
        assert_eq!(slug("Custom Start"), "custom_start");
        assert_eq!(slug("  &&  "), "campaign");
    }

    #[test]
    fn save_state_json_round_trip() {
        let w = world();
        let state = live_state();
        let json = serde_json::to_string_pretty(&state).unwrap();
        // Agent-readable: named fields, not tuple blobs.
        assert!(json.contains("\"campaign\"") && json.contains("\"armies\"") && json.contains("\"throughput\""));
        assert!(json.contains("\"era\": \"Napoleonic\""));
        let mut back: SaveState = serde_json::from_str(&json).unwrap();
        back.campaign.restore_after_load(w);
        let (a, b) = (&state.campaign, &back.campaign);
        assert_eq!(back.selection, state.selection);
        assert_eq!(back.camera, state.camera);
        assert_eq!(back.hover_deg, state.hover_deg);
        assert_eq!(a.sim_days, b.sim_days);
        assert_eq!(a.polities.len(), b.polities.len());
        assert_eq!(a.cities.len(), b.cities.len());
        assert_eq!(
            a.cities.iter().filter(|x| x.is_port()).count(),
            b.cities.iter().filter(|x| x.is_port()).count()
        );
        assert_eq!(a.lanes.len(), b.lanes.len());
        assert!(!b.lanes.is_empty());
        assert_eq!(a.armies.len(), b.armies.len());
        assert_eq!(a.fleets.len(), b.fleets.len());
        assert_eq!(a.log.len(), b.log.len());
        assert_eq!(a.log_seq(), b.log_seq());
        for (x, y) in a.lanes.iter().zip(&b.lanes) {
            assert_eq!(x.samples.len(), y.samples.len(), "lane samples rebuilt");
            assert_eq!(x.waypoints, y.waypoints);
        }
        // The demographic grid saves sparsely and restores within a 1/255 step.
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let sparse = v["campaign"]["manpower_health"].as_array().unwrap();
        assert!(!sparse.is_empty() && sparse.len() < 300, "{} depleted cells saved", sparse.len());
        let army0 = v["campaign"]["armies"][0].as_object().unwrap();
        assert!(army0.contains_key("men_k") && !army0.contains_key("strength"), "armies save men_k, not strength");
        for (x, y) in a.manpower_grid().iter().zip(b.manpower_grid()) {
            assert!((x - y).abs() <= 0.5 / 255.0 + 1e-6);
        }
        assert!(b.manpower_grid().iter().any(|&h| h < 0.9));
        assert_eq!(
            b.cities.iter().find_map(|ci| ci.harbour.as_ref()).unwrap().shipyard_cooldown,
            12.5
        );
        for (x, y) in a.cities.iter().zip(&b.cities) {
            assert_eq!(
                x.harbour.as_ref().map(|h| h.shipyard_cooldown),
                y.harbour.as_ref().map(|h| h.shipyard_cooldown)
            );
        }
        assert!(b.armies.iter().any(|x| x.men_k == 17.25));
        for (x, y) in a.armies.iter().zip(&b.armies) {
            assert_eq!((x.id, x.owner, x.lat, x.lon, x.men_k), (y.id, y.owner, y.lat, y.lon, y.men_k));
            assert_eq!(x.waypoints, y.waypoints);
            assert_eq!(x.supply, y.supply);
        }
        for (x, y) in a.polities.iter().zip(&b.polities) {
            assert_eq!(x.treasury, y.treasury);
            assert_eq!(x.casualties_k, y.casualties_k);
            assert_eq!(x.manpower_avail_k, y.manpower_avail_k);
            assert_eq!(x.armies_raised(), y.armies_raised());
            assert_eq!(x.fleets_launched(), y.fleets_launched());
        }
        // The loaded campaign keeps simulating deterministically alongside the original.
        let snap = FieldSnapshot::new();
        let mut a = serde_json::from_str::<SaveState>(&json).unwrap().campaign;
        a.restore_after_load(w);
        let mut b = back.campaign;
        for _ in 0..20 {
            a.tick(0.5, w, &snap);
            b.tick(0.5, w, &snap);
        }
        assert_eq!(a.sim_days, b.sim_days);
        assert_eq!(a.armies.len(), b.armies.len());
        assert_eq!(a.polities[0].treasury, b.polities[0].treasury);
    }

    #[test]
    fn phase0_saves_still_load() {
        let w = world();
        let state = live_state();
        // Rewrite the save as Phase 0 wrote it: abstract army `strength`, no
        // manpower grid, shipyards or manpower stats.
        let mut v = serde_json::to_value(&state).unwrap();
        let camp = v["campaign"].as_object_mut().unwrap();
        camp.remove("manpower_health");
        for a in camp["armies"].as_array_mut().unwrap() {
            let a = a.as_object_mut().unwrap();
            a.remove("men_k");
            a.remove("target_men_k");
            a.remove("merge_into");
            a.insert("strength".into(), serde_json::json!(60.0));
        }
        for ci in camp["cities"].as_array_mut().unwrap() {
            if let Some(h) = ci.as_object_mut().and_then(|o| o.get_mut("harbour")).and_then(|v| v.as_object_mut()) {
                h.remove("shipyard_cooldown");
            }
        }
        for p in camp["polities"].as_array_mut().unwrap() {
            let p = p.as_object_mut().unwrap();
            for k in ["manpower_avail_k", "manpower_max_k", "soldiers_in_arms_k", "sailors_at_sea_k", "casualties_k", "disbanded", "merged"] {
                p.remove(k);
            }
        }
        let old = serde_json::to_string(&v).unwrap();
        assert!(!old.contains("men_k") && !old.contains("manpower_health") && !old.contains("shipyard_cooldown"));
        let mut back: SaveState = serde_json::from_str(&old).expect("Phase 0 save loads");
        back.campaign.restore_after_load(w);
        let c = &mut back.campaign;
        assert_eq!(c.armies.len(), state.campaign.armies.len());
        assert!(c.armies.iter().all(|a| (a.men_k - 15.0).abs() < 1e-4), "strength 60 -> 15k men");
        assert_eq!(c.manpower_grid().len(), crate::gpu_sim::SNAP_W * crate::gpu_sim::SNAP_H);
        assert!(c.manpower_grid().iter().all(|&h| h == 1.0));
        assert!(c.cities.iter().filter_map(|ci| ci.harbour.as_ref()).all(|h| h.shipyard_cooldown == 0.0));
        // ...and it keeps simulating, and re-saves in the new format.
        let snap = FieldSnapshot::new();
        for _ in 0..4 {
            c.tick(0.5, w, &snap);
        }
        let resaved = serde_json::to_string(&back).unwrap();
        assert!(resaved.contains("\"men_k\"") && resaved.contains("\"manpower_health\""));
    }

    #[test]
    fn phase1_saves_without_trade_fields_load() {
        let w = world();
        let state = live_state();
        assert!(!state.campaign.trunks.is_empty(), "live state trades");
        // Rewrite the save as Phase 1 wrote it: no export wealth / trade on
        // ports, no cargo on lanes, no trunks.
        let mut v = serde_json::to_value(&state).unwrap();
        let camp = v["campaign"].as_object_mut().unwrap();
        camp.remove("trunks");
        for ci in camp["cities"].as_array_mut().unwrap() {
            if let Some(h) = ci.as_object_mut().and_then(|o| o.get_mut("harbour")).and_then(|v| v.as_object_mut()) {
                for k in ["export_wealth", "transit_cargo", "own_trade"] {
                    assert!(h.remove(k).is_some(), "{k}");
                }
            }
        }
        for l in camp["lanes"].as_array_mut().unwrap() {
            let l = l.as_object_mut().unwrap();
            for k in ["cargo_value", "trunk_count"] {
                assert!(l.remove(k).is_some(), "{k}");
            }
        }
        let old = serde_json::to_string(&v).unwrap();
        assert!(!old.contains("export_wealth") && !old.contains("cargo_value") && !old.contains("\"trunks\""));
        let mut back: SaveState = serde_json::from_str(&old).expect("Phase 1 save loads");
        back.campaign.restore_after_load(w);
        let c = &mut back.campaign;
        assert!(
            c.trunks.is_empty()
                && c.cities
                    .iter()
                    .filter_map(|ci| ci.harbour.as_ref())
                    .all(|h| h.export_wealth == 0.0 && h.transit_cargo == 0.0)
        );
        assert!(c.lanes.iter().all(|l| l.cargo_value == 0.0 && l.trunk_count == 0));
        assert!(c.lanes_dirty, "lane graph re-planned under the new rules");
        // ...and it re-plans its lanes, trades again, and re-saves the new fields.
        let snap = FieldSnapshot::new();
        c.tick(0.5, w, &snap);
        assert!(!c.lanes_dirty && !c.lanes.is_empty());
        c.on_snapshot(&snap);
        let resaved = serde_json::to_string(&back).unwrap();
        assert!(resaved.contains("\"export_wealth\"") && resaved.contains("\"cargo_value\"") && resaved.contains("\"trunks\""));
    }

    #[test]
    fn phase2a_saves_without_fog_fields_load() {
        let w = world();
        let state = live_state();
        // Rewrite the save as Phase 2a wrote it: no scouts, fog flag, intel,
        // pursuit targets or scout counters.
        let mut v = serde_json::to_value(state).unwrap();
        let camp = v["campaign"].as_object_mut().unwrap();
        for k in ["scouts", "fog_enabled", "intel"] {
            assert!(camp.remove(k).is_some(), "{k}");
        }
        for list in ["armies", "fleets"] {
            for u in camp[list].as_array_mut().unwrap() {
                assert!(u.as_object_mut().unwrap().remove("pursue").is_some(), "{list}.pursue");
            }
        }
        for p in camp["polities"].as_array_mut().unwrap() {
            assert!(p.as_object_mut().unwrap().remove("scouts_raised").is_some());
        }
        let old = serde_json::to_string(&v).unwrap();
        assert!(!old.contains("fog_enabled") && !old.contains("\"scouts\"") && !old.contains("pursue") && !old.contains("\"intel\""));
        let mut back: SaveState = serde_json::from_str(&old).expect("Phase 2a save loads");
        back.campaign.restore_after_load(w);
        let c = &mut back.campaign;
        assert!(c.fog_enabled, "fog defaults on");
        assert!(c.scouts.is_empty() && c.intel.is_empty());
        assert!(c.armies.iter().all(|a| a.pursue.is_none()) && c.fleets.iter().all(|f| f.pursue.is_none()));
        assert_eq!(c.vision.len(), crate::gpu_sim::SNAP_W * crate::gpu_sim::SNAP_H, "vision rebuilt on load");
        assert!(c.polities.iter().all(|p| p.scouts_raised() == 0));
        // Sight discs alone already light up the player's capital.
        let cap = c.cities.iter().find(|x| x.owner == c.player_id() && x.is_capital).unwrap().clone();
        assert!(c.is_visible_to_player(cap.lat, cap.lon));
        let snap = FieldSnapshot::new();
        c.tick(0.5, w, &snap);
        let resaved = serde_json::to_string(&back).unwrap();
        assert!(resaved.contains("\"fog_enabled\":true") && resaved.contains("\"scouts\"") && resaved.contains("\"intel\""));
    }

    #[test]
    fn save_and_load_game_with_sidecar() {
        let tmp = TempDir::new("save");
        let state = live_state();
        let mut snap = FieldSnapshot::new();
        snap.land[1234].set(2, 0.9);
        snap.sea[777].set(5, 1.1);
        let path = tmp.0.join("saves").join("test_d0004.json");
        save_game(&path, &state, Some(&snap)).unwrap();
        assert!(path.exists() && sidecar_path(&path).exists());
        assert!(!tmp_path(&path).exists(), "no stray .tmp");
        let (back, side) = load_game(&path).unwrap();
        assert_eq!(back.campaign.cities.len(), state.campaign.cities.len());
        let side = side.expect("sidecar");
        assert!((side.land[1234][2] - 0.9).abs() < 0.01 && (side.sea[777][5] - 1.1).abs() < 0.01);
        // Re-saving without a snapshot drops the stale sidecar.
        save_game(&path, &state, None).unwrap();
        assert!(!sidecar_path(&path).exists());
        assert!(load_game(&path).unwrap().1.is_none());
        assert!(load_game(&tmp.0.join("missing.json")).is_err());
    }

    #[test]
    fn session_recorder_writes_events_state_reports_and_latest() {
        let tmp = TempDir::new("session");
        let root = tmp.0.join("runs");
        let state = live_state();

        let mut rec = SessionRecorder::start_in(&root, "Europe & Med").unwrap();
        assert!(rec.name().ends_with("_europe_med"));
        let latest = root.join("latest");
        assert!(fs::symlink_metadata(&latest).unwrap().file_type().is_symlink());
        assert_eq!(fs::read_link(&latest).unwrap(), PathBuf::from(rec.name()));

        rec.log_event(3.5, "player_action", serde_json::json!({ "action": "found_city", "ok": false, "error": "too close" }));
        rec.flush_campaign_log(&state.campaign);
        let n_log = state.campaign.log.len();
        rec.flush_campaign_log(&state.campaign); // idempotent
        let ev = fs::read_to_string(rec.dir().join("events.jsonl")).unwrap();
        let lines: Vec<&str> = ev.lines().collect();
        assert_eq!(lines.len(), 1 + n_log);
        let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(first["kind"], "player_action");
        assert_eq!(first["day"], 3.5);
        assert_eq!(first["data"]["error"], "too close");
        assert!(first["t_unix"].as_f64().unwrap() > 1.0e9);
        assert!(lines[1].contains("\"campaign_event\""));
        assert_eq!(rec.recent_events().len(), lines.len());

        rec.write_live_state(&state).unwrap();
        assert!(rec.dir().join("state.json").exists());
        assert!(!rec.dir().join("state.json.tmp").exists());
        let (live, _) = load_game(&latest.join("state.json")).unwrap();
        assert_eq!(live.selection, state.selection);

        let dir = rec.create_report_dir(123.7).unwrap();
        assert!(dir.ends_with("reports/day_0123_01"));
        let dir2 = rec.create_report_dir(123.9).unwrap();
        assert!(dir2.ends_with("reports/day_0123_02"));
        assert_eq!(rec.display_path(&dir), root.join("latest/reports/day_0123_01").display().to_string());
        let summary = summarize(&state, "");
        assert!(summary.contains("France") && summary.contains("selection Army("));
        write_report_files(&dir, &state, &FieldSnapshot::new(), &rec.recent_events(), &summary).unwrap();
        write_png(&dir.join("screenshot.png"), 2, 2, &[255u8; 16]).unwrap();
        assert!(write_png(&dir.join("bad.png"), 2, 2, &[0u8; 5]).is_err());
        for f in ["state.json", "state.field", "recent_events.jsonl", "summary.txt", "screenshot.png"] {
            assert!(dir.join(f).is_file(), "{f}");
        }
        let png_bytes = fs::read(dir.join("screenshot.png")).unwrap();
        assert_eq!(&png_bytes[1..4], b"PNG");
        let (rep, rep_snap) = load_game(&dir.join("state.json")).unwrap();
        assert!(rep_snap.is_some());
        assert_eq!(rep.campaign.armies.len(), state.campaign.armies.len());

        // A save plus the report show up in the Load menu, labeled; prefs JSON stays hidden.
        let saves = tmp.0.join("saves");
        save_game(&saves.join("a_d0001.json"), &state, None).unwrap();
        crate::settings::Settings::default().save_to_dir(&saves).unwrap();
        fs::write(saves.join(crate::settings::LEGACY_AUDIO_PREFS), "{}\n").unwrap();
        let listed = list_saves_in(&saves, &latest);
        assert_eq!(listed.len(), 2, "{listed:?}");
        assert!(listed.iter().any(|p| save_label(p) == "[Report] day_0123_01"));
        assert!(listed.iter().any(|p| save_label(p) == "[Save] a_d0001"));

        // A second session in the same second gets its own folder and takes over `latest`.
        let rec2 = SessionRecorder::start_in(&root, "Europe & Med").unwrap();
        assert_ne!(rec2.dir(), rec.dir());
        assert_eq!(fs::read_link(&latest).unwrap(), PathBuf::from(rec2.name()));
    }

    #[test]
    fn phase4a_saves_without_goodwill_fields_load() {
        let state = live_state();
        let mut val = serde_json::to_value(&state).unwrap();
        if let Some(rows) = val["campaign"]["relations"].as_array_mut() {
            for row in rows {
                if let Some(cols) = row.as_array_mut() {
                    for cell in cols {
                        if let Some(obj) = cell.as_object_mut() {
                            obj.remove("goodwill");
                            obj.remove("loyalty_until");
                            obj.remove("subsidy_cd_until");
                        }
                    }
                }
            }
        }
        let mut back: SaveState = serde_json::from_value(val).unwrap();
        back.campaign.restore_after_load(world());
        assert_eq!(back.campaign.relation_goodwill(0, 1), 0.0);
    }

    #[test]
    fn async_live_state_writer_flushes_latest_snapshot() {
        let tmp = TempDir::new("async_live");
        let root = tmp.0.join("runs");
        let mut rec = SessionRecorder::start_in(&root, "Europe & Med").unwrap();
        let mut s1 = live_state();
        s1.campaign.sim_days = 10.0;
        let mut s2 = live_state();
        s2.campaign.sim_days = 25.0;
        rec.write_live_state_async(s1);
        rec.write_live_state_async(s2);
        rec.flush_live_writer();
        let (loaded, _) = load_game(&rec.dir().join("state.json")).unwrap();
        assert_eq!(loaded.campaign.sim_days, 25.0);
    }

    #[test]
    fn rolling_autosaves_rotate_slots_and_sidecars() {
        let tmp = TempDir::new("autosave");
        let saves = tmp.0.join("saves");
        let mut snap = FieldSnapshot::new();
        for day in [30.0_f64, 60.0, 90.0, 120.0] {
            let mut st = live_state();
            st.campaign.sim_days = day;
            snap.sim_days = day;
            let p = write_rolling_autosave_in(&saves, &st, Some(&snap)).unwrap();
            assert_eq!(p, autosave_path_in(&saves, 1));
            assert!(is_autosave(&p));
            assert_eq!(save_label(&p), "[Autosave] Slot 1");
        }
        // Only AUTOSAVE_SLOTS (3) slots exist, ordered newest (120) -> oldest (60).
        assert!(!autosave_path_in(&saves, AUTOSAVE_SLOTS + 1).exists());
        let (s1, f1) = load_game(&autosave_path_in(&saves, 1)).unwrap();
        let (s2, f2) = load_game(&autosave_path_in(&saves, 2)).unwrap();
        let (s3, f3) = load_game(&autosave_path_in(&saves, 3)).unwrap();
        assert_eq!(s1.campaign.sim_days, 120.0);
        assert_eq!(s2.campaign.sim_days, 90.0);
        assert_eq!(s3.campaign.sim_days, 60.0);
        assert_eq!(f1.unwrap().sim_days, 120.0);
        assert_eq!(f2.unwrap().sim_days, 90.0);
        assert_eq!(f3.unwrap().sim_days, 60.0);
    }

    #[test]
    fn standalone_reports_appear_in_save_listing_without_runs_symlink() {
        let tmp = TempDir::new("standalone_rep");
        let saves = tmp.0.join("saves");
        let reports = tmp.0.join("reports");
        let rep_dir = create_standalone_report_dir_in(&reports, 42.0).unwrap();
        let st = live_state();
        write_report_files(&rep_dir, &st, &FieldSnapshot::new(), &[], "summary").unwrap();
        let listed = list_saves_in_roots(&saves, &reports, None);
        assert_eq!(listed.len(), 1);
        assert!(is_report_state(&listed[0]));
        assert!(save_label(&listed[0]).starts_with("[Report] "));
    }
}
