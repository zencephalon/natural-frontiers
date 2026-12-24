//! Persistent user settings (`<user_data_dir>/saves/settings.json`): typography,
//! display mode & scale, autosaves, audio preferences, and default map / HUD toggles.

use crate::paths;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Window presentation mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisplayMode {
    #[default]
    Windowed,
    Fullscreen,
}

impl DisplayMode {
    pub const ALL: [DisplayMode; 2] = [DisplayMode::Windowed, DisplayMode::Fullscreen];

    pub fn label(self) -> &'static str {
        match self {
            DisplayMode::Windowed => "Windowed",
            DisplayMode::Fullscreen => "Fullscreen",
        }
    }

    pub fn is_fullscreen(self) -> bool {
        matches!(self, DisplayMode::Fullscreen)
    }
}

/// Quick-pick autosave cadence options (in simulated days; `0` disables periodic autosaves).
pub const AUTOSAVE_PRESETS: &[(&str, u32)] = &[
    ("Off", 0),
    ("30 days", 30),
    ("60 days", 60),
    ("120 days", 120),
];

/// Settings filename inside `saves/`.
pub const SETTINGS_FILE: &str = "settings.json";
/// Legacy audio-only preferences filename migrated automatically on first load.
pub const LEGACY_AUDIO_PREFS: &str = "audio.json";

pub const UI_FONT_MIN: f32 = 0.80;
pub const UI_FONT_MAX: f32 = 1.60;
pub const MAP_FONT_MIN: f32 = 0.75;
pub const MAP_FONT_MAX: f32 = 1.75;
pub const UI_SCALE_MIN: f32 = 0.85;
pub const UI_SCALE_MAX: f32 = 1.40;

/// Quick-pick UI font size presets shown in the Settings window.
pub const UI_FONT_PRESETS: &[(&str, f32)] = &[
    ("Small", 0.90),
    ("Standard", 1.00),
    ("Large", 1.20),
    ("Largest", 1.40),
];

/// Quick-pick map label size presets shown in the Settings window.
pub const MAP_FONT_PRESETS: &[(&str, f32)] = &[
    ("Small", 0.85),
    ("Standard", 1.00),
    ("Large", 1.25),
    ("Largest", 1.50),
];

/// Base egui text-style sizes (in logical points) at `ui_font_scale = 1.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextStyleSizes {
    pub small: f32,
    pub body: f32,
    pub button: f32,
    pub heading: f32,
    pub monospace: f32,
}

impl TextStyleSizes {
    pub fn scaled(ui_font_scale: f32) -> Self {
        let s = clamp_finite(ui_font_scale, UI_FONT_MIN, UI_FONT_MAX, 1.0);
        Self {
            small: 9.0 * s,
            body: 12.5 * s,
            button: 12.5 * s,
            heading: 18.0 * s,
            monospace: 12.0 * s,
        }
    }
}

/// User-configurable preferences persisted to `<user_data_dir>/saves/settings.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Windowed or borderless fullscreen presentation.
    pub display_mode: DisplayMode,
    /// Draw the globe with 4x MSAA on top of the smoothing its shaders do anyway
    /// (auto-disabled after a graphics driver failure).
    pub globe_msaa: bool,
    /// Multiplier for HUD, menus, modals, and Start Screen text (`0.80..=1.60`).
    pub ui_font_scale: f32,
    /// Multiplier for globe labels (cities, ports, world places, unit badges) (`0.75..=1.75`).
    pub map_font_scale: f32,
    /// Overall egui viewport zoom factor (`0.85..=1.40`, `1.0` = native).
    pub ui_scale: f32,
    /// Adaptive orchestral score volume (`0.0..=1.0`).
    pub music_volume: f32,
    /// Mute the orchestral score.
    pub music_muted: bool,
    /// UI and campaign sound effects volume (`0.0..=1.0`).
    pub sfx_volume: f32,
    /// Mute UI and campaign sound effects.
    pub sfx_muted: bool,
    /// Whether the player has completed or dismissed the first-campaign field guide.
    pub tutorial_completed: bool,
    /// Bitmask of completed Warfighting Tactics drills (`TacticsDrill::bit`).
    pub completed_drills: u32,
    /// Periodic rolling autosave cadence in simulated days (`0` = off).
    pub autosave_days: u32,
    /// Write an autosave when quitting or leaving an active campaign.
    pub autosave_on_exit: bool,
    /// Opt-in continuous session event logs (`runs/`). Off by default in release builds.
    pub session_telemetry: bool,
    /// Map overlays.
    pub show_sea_overlay: bool,
    pub show_shipping_lanes: bool,
    pub show_roads: bool,
    pub show_rivers: bool,
    pub show_coasts: bool,
    pub show_borders: bool,
    pub show_place_names: bool,
    /// Realm names lettered across the globe when zoomed out.
    pub show_realm_names: bool,
    /// HUD panels.
    pub show_outliner: bool,
    pub show_event_ticker: bool,
    /// Danger alerts: live threat board (sieges / invasions) in the top-left.
    pub show_threat_board: bool,
    /// Auto-pause when a siege begins, a city falls, or a realm declares war on you.
    pub pause_on_siege: bool,
    /// Auto-pause when a visible hostile army starts marching on one of your sites.
    pub pause_on_invasion: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            display_mode: DisplayMode::Windowed,
            globe_msaa: false,
            ui_font_scale: 1.0,
            map_font_scale: 1.0,
            ui_scale: 1.0,
            music_volume: 0.7,
            music_muted: false,
            sfx_volume: 0.75,
            sfx_muted: false,
            tutorial_completed: false,
            completed_drills: 0,
            autosave_days: 60,
            autosave_on_exit: true,
            session_telemetry: false,
            show_sea_overlay: true,
            show_shipping_lanes: true,
            show_roads: true,
            show_rivers: true,
            show_coasts: true,
            show_borders: false,
            show_place_names: false,
            show_realm_names: true,
            show_outliner: true,
            show_event_ticker: true,
            show_threat_board: true,
            pause_on_siege: true,
            pause_on_invasion: true,
        }
    }
}

impl Settings {
    /// Clamp every numeric field into its valid range (replacing NaN/inf with defaults).
    pub fn sanitize(&mut self) {
        self.ui_font_scale = clamp_finite(self.ui_font_scale, UI_FONT_MIN, UI_FONT_MAX, 1.0);
        self.map_font_scale = clamp_finite(self.map_font_scale, MAP_FONT_MIN, MAP_FONT_MAX, 1.0);
        self.ui_scale = clamp_finite(self.ui_scale, UI_SCALE_MIN, UI_SCALE_MAX, 1.0);
        self.music_volume = clamp_finite(self.music_volume, 0.0, 1.0, 0.7);
        self.sfx_volume = clamp_finite(self.sfx_volume, 0.0, 1.0, 0.75);
        if self.autosave_days > 0 {
            self.autosave_days = self.autosave_days.clamp(5, 365);
        }
    }

    /// Scale an explicit HUD / modal font size in logical points.
    #[inline]
    pub fn ui_pt(&self, base_pt: f32) -> f32 {
        base_pt * self.ui_font_scale
    }

    /// Scale an explicit on-globe label font size in logical points.
    #[inline]
    pub fn map_pt(&self, base_pt: f32) -> f32 {
        base_pt * self.map_font_scale
    }

    /// Scaled standard egui text styles for the current `ui_font_scale`.
    pub fn text_styles(&self) -> TextStyleSizes {
        TextStyleSizes::scaled(self.ui_font_scale)
    }

    /// Adjust `ui_font_scale` by `delta`, snapped to 5% increments and clamped.
    pub fn step_ui_font(&mut self, delta: f32) -> bool {
        let prev = self.ui_font_scale;
        let next = ((prev + delta) * 20.0).round() / 20.0;
        self.ui_font_scale = next.clamp(UI_FONT_MIN, UI_FONT_MAX);
        (self.ui_font_scale - prev).abs() > 1e-4
    }

    /// Reset typography & display scaling to defaults while keeping audio and map toggles.
    pub fn reset_typography(&mut self) {
        self.ui_font_scale = 1.0;
        self.map_font_scale = 1.0;
        self.ui_scale = 1.0;
    }

    /// Load `<user_data_dir>/saves/settings.json`, migrating `audio.json` if needed.
    pub fn load() -> Self {
        Self::load_from_dir(&paths::saves_dir())
    }

    /// Save to `<user_data_dir>/saves/settings.json`.
    pub fn save(&self) -> Result<PathBuf, String> {
        self.save_to_dir(&paths::saves_dir())
    }

    /// Load from an explicit directory (for tests and custom roots).
    pub fn load_from_dir(dir: &Path) -> Self {
        let settings_path = dir.join(SETTINGS_FILE);
        if let Ok(text) = fs::read_to_string(&settings_path) {
            if let Ok(mut parsed) = serde_json::from_str::<Settings>(&text) {
                parsed.sanitize();
                return parsed;
            }
        }
        let mut settings = Settings::default();
        // Migrate legacy `audio.json` if present so existing players keep their volume/mute.
        let legacy_path = dir.join(LEGACY_AUDIO_PREFS);
        if let Ok(text) = fs::read_to_string(&legacy_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(vol) = v["music_volume"].as_f64() {
                    settings.music_volume = vol as f32;
                }
                if let Some(muted) = v["music_muted"].as_bool() {
                    settings.music_muted = muted;
                }
                settings.sanitize();
            }
        }
        settings
    }

    /// Atomically write `settings.json` into `dir`.
    pub fn save_to_dir(&self, dir: &Path) -> Result<PathBuf, String> {
        let mut clean = self.clone();
        clean.sanitize();
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let path = dir.join(SETTINGS_FILE);
        let tmp = dir.join(format!(".{SETTINGS_FILE}.tmp"));
        let body = serde_json::to_string_pretty(&clean).map_err(|e| format!("serialize settings: {e}"))?;
        fs::write(&tmp, format!("{body}\n")).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        fs::rename(&tmp, &path).map_err(|e| format!("rename {}: {e}", path.display()))?;
        Ok(path)
    }
}

/// True for preference JSON files kept inside `saves/` that are not saved campaigns.
pub fn is_prefs_filename(name: &str) -> bool {
    name == SETTINGS_FILE || name == LEGACY_AUDIO_PREFS
}

fn clamp_finite(val: f32, min: f32, max: f32, default: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        default
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let dir = std::env::temp_dir().join(format!("nf_settings_{tag}_{stamp}_{}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn round_trip_save_and_load() {
        let tmp = TempDir::new("rt");
        let s = Settings {
            ui_font_scale: 1.35,
            map_font_scale: 1.50,
            ui_scale: 1.15,
            music_volume: 0.42,
            music_muted: true,
            show_sea_overlay: false,
            show_borders: true,
            show_place_names: true,
            show_outliner: false,
            ..Settings::default()
        };
        s.save_to_dir(&tmp.0).unwrap();
        let loaded = Settings::load_from_dir(&tmp.0);
        assert_eq!(loaded, s);
    }

    #[test]
    fn migrates_legacy_audio_json_when_settings_missing() {
        let tmp = TempDir::new("legacy");
        fs::write(tmp.0.join(LEGACY_AUDIO_PREFS), r#"{ "music_volume": 0.25, "music_muted": true }"#).unwrap();
        let loaded = Settings::load_from_dir(&tmp.0);
        assert!((loaded.music_volume - 0.25).abs() < 1e-6);
        assert!(loaded.music_muted);
        assert_eq!(loaded.ui_font_scale, 1.0);
    }

    #[test]
    fn partial_json_and_out_of_range_values_sanitize_cleanly() {
        let tmp = TempDir::new("sanitize");
        fs::write(
            tmp.0.join(SETTINGS_FILE),
            r#"{ "ui_font_scale": 9.5, "map_font_scale": 0.1, "music_volume": -2.0 }"#,
        )
        .unwrap();
        let loaded = Settings::load_from_dir(&tmp.0);
        assert_eq!(loaded.ui_font_scale, UI_FONT_MAX);
        assert_eq!(loaded.map_font_scale, MAP_FONT_MIN);
        assert_eq!(loaded.music_volume, 0.0);
        assert!(loaded.show_sea_overlay);
        assert!(!loaded.show_borders);

        let mut bad = Settings {
            ui_font_scale: f32::NAN,
            map_font_scale: f32::INFINITY,
            ui_scale: f32::NEG_INFINITY,
            music_volume: f32::NAN,
            ..Settings::default()
        };
        bad.sanitize();
        assert_eq!(bad.ui_font_scale, 1.0);
        assert_eq!(bad.map_font_scale, 1.0);
        assert_eq!(bad.ui_scale, 1.0);
        assert_eq!(bad.music_volume, 0.7);
    }

    #[test]
    fn step_ui_font_snaps_and_clamps() {
        let mut s = Settings::default();
        assert!(s.step_ui_font(0.10));
        assert!((s.ui_font_scale - 1.10).abs() < 1e-5);
        for _ in 0..20 {
            s.step_ui_font(0.10);
        }
        assert_eq!(s.ui_font_scale, UI_FONT_MAX);
        assert!(!s.step_ui_font(0.10));
    }

    #[test]
    fn text_styles_scale_linearly() {
        let base = TextStyleSizes::scaled(1.0);
        let large = TextStyleSizes::scaled(1.4);
        assert!((large.body - base.body * 1.4).abs() < 1e-4);
        assert!((large.small - base.small * 1.4).abs() < 1e-4);
        assert!((large.heading - base.heading * 1.4).abs() < 1e-4);
        assert!((large.monospace - base.monospace * 1.4).abs() < 1e-4);
    }
}
