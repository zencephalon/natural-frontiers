//! Executable-relative asset resolution and OS user-data directories.
//!
//! Packaged builds cannot assume the current working directory is the repo root
//! or that the install directory is writable:
//!
//! * Read-only game assets (`data/`, `assets/`) resolve next to the executable
//!   first, then macOS `.app/Contents/Resources/`, then CWD, and finally
//!   `CARGO_MANIFEST_DIR` in debug builds only.
//! * Writable user data (`saves/`, `settings.json`, `reports/`, `logs/`,
//!   opt-in `runs/`) resolves to the platform's standard per-user data folder
//!   (or `NF_USER_DIR` when explicitly overridden).

use std::fs;
use std::path::{Path, PathBuf};

const APP_DIR_PRETTY: &str = "Natural Frontiers";
const APP_DIR_SLUG: &str = "natural-frontiers";
const LEGACY_MIGRATED_MARKER: &str = ".legacy_migrated";

/// Locate the read-only `data/` directory holding `continuum.bin`, `overlays.bin`,
/// `places.bin`, and optionally `visual_4k.bin`.
pub fn data_dir() -> PathBuf {
    let exe = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();
    let env_override = non_empty_env("NF_DATA_DIR").map(PathBuf::from);
    #[cfg(debug_assertions)]
    let manifest = Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    #[cfg(not(debug_assertions))]
    let manifest: Option<PathBuf> = None;

    resolve_bundle_subdir(
        "data",
        "continuum.bin",
        env_override.as_deref(),
        exe.as_deref(),
        cwd.as_deref(),
        manifest.as_deref(),
    )
}

/// Locate the read-only `assets/` directory holding `music/` (and future `sfx/`).
pub fn assets_dir() -> PathBuf {
    let exe = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();
    let env_override = non_empty_env("NF_ASSETS_DIR").map(PathBuf::from);
    #[cfg(debug_assertions)]
    let manifest = Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    #[cfg(not(debug_assertions))]
    let manifest: Option<PathBuf> = None;

    resolve_bundle_subdir(
        "assets",
        "music/manifest.json",
        env_override.as_deref(),
        exe.as_deref(),
        cwd.as_deref(),
        manifest.as_deref(),
    )
}

/// Search order for a read-only bundle directory containing `sentinel`:
/// 1. explicit env override
/// 2. `<exe_dir>/<subdir>`
/// 3. `<exe_dir>/../Resources/<subdir>` (macOS `.app` bundle)
/// 4. `<cwd>/<subdir>`
/// 5. `<manifest_dir>/<subdir>` (debug builds only)
/// 6. fallback `<exe_dir>/<subdir>` (or `<subdir>`) so error messages name the
///    packaged location rather than a developer checkout path.
pub fn resolve_bundle_subdir(
    subdir: &str,
    sentinel: &str,
    env_override: Option<&Path>,
    exe_path: Option<&Path>,
    cwd: Option<&Path>,
    manifest_dir: Option<&Path>,
) -> PathBuf {
    if let Some(p) = env_override {
        return p.to_path_buf();
    }
    let exe_dir = exe_path.and_then(|p| p.parent());
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(4);
    if let Some(ed) = exe_dir {
        candidates.push(ed.join(subdir));
        if let Some(parent) = ed.parent() {
            candidates.push(parent.join("Resources").join(subdir));
        }
    }
    if let Some(c) = cwd {
        candidates.push(c.join(subdir));
    }
    if let Some(m) = manifest_dir {
        candidates.push(m.join(subdir));
    }
    for cand in &candidates {
        if cand.join(sentinel).exists() {
            return cand.clone();
        }
    }
    exe_dir.map_or_else(|| PathBuf::from(subdir), |ed| ed.join(subdir))
}

/// Platform-standard writable per-user data root for Natural Frontiers.
///
/// Overridable via `NF_USER_DIR` for tests, portable installs, or dev isolation.
pub fn user_data_dir() -> PathBuf {
    if let Some(override_dir) = non_empty_env("NF_USER_DIR") {
        return PathBuf::from(override_dir);
    }
    platform_user_data_dir()
}

fn platform_user_data_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = non_empty_env("APPDATA") {
            return PathBuf::from(appdata).join(APP_DIR_PRETTY);
        }
        if let Some(profile) = non_empty_env("USERPROFILE") {
            return PathBuf::from(profile)
                .join("AppData")
                .join("Roaming")
                .join(APP_DIR_PRETTY);
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = non_empty_env("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join(APP_DIR_PRETTY);
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = non_empty_env("XDG_DATA_HOME") {
            return PathBuf::from(xdg).join(APP_DIR_SLUG);
        }
        if let Some(home) = non_empty_env("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join(APP_DIR_SLUG);
        }
    }
    let _ = APP_DIR_SLUG;
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("user_data")))
        .unwrap_or_else(|| PathBuf::from(APP_DIR_PRETTY))
}

/// Writable saves and settings folder (`<user_data_dir>/saves`).
pub fn saves_dir() -> PathBuf {
    user_data_dir().join("saves")
}

/// Writable bug-report bundles folder (`<user_data_dir>/reports`).
pub fn reports_dir() -> PathBuf {
    user_data_dir().join("reports")
}

/// Writable opt-in session telemetry folder (`<user_data_dir>/runs`).
pub fn runs_dir() -> PathBuf {
    user_data_dir().join("runs")
}

/// Writable crash/diagnostic logs folder (`<user_data_dir>/logs`).
pub fn logs_dir() -> PathBuf {
    user_data_dir().join("logs")
}

/// One-time, non-destructive migration of legacy `./saves/` files (settings and
/// campaigns created before OS user-data directories were introduced) into
/// [`saves_dir`]. Skips when `NF_USER_DIR` is explicitly set.
pub fn migrate_legacy_saves_if_needed() {
    if non_empty_env("NF_USER_DIR").is_some() {
        return;
    }
    let legacy = Path::new("saves");
    let dest = saves_dir();
    let _ = migrate_legacy_saves_between(legacy, &dest);
}

/// Copy missing `.json` and `.field` files from `legacy_dir` into `dest_dir`
/// once, leaving `legacy_dir` intact and never overwriting newer files in
/// `dest_dir`. Returns the number of files copied.
pub fn migrate_legacy_saves_between(legacy_dir: &Path, dest_dir: &Path) -> usize {
    if !legacy_dir.is_dir() {
        return 0;
    }
    if let (Ok(a), Ok(b)) = (fs::canonicalize(legacy_dir), fs::canonicalize(dest_dir)) {
        if a == b {
            return 0;
        }
    }
    let marker = dest_dir.join(LEGACY_MIGRATED_MARKER);
    if marker.exists() {
        return 0;
    }
    let Ok(rd) = fs::read_dir(legacy_dir) else {
        return 0;
    };
    if fs::create_dir_all(dest_dir).is_err() {
        return 0;
    }
    let mut copied = 0usize;
    for entry in rd.flatten() {
        let src = entry.path();
        if !src.is_file() {
            continue;
        }
        let ext = src.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext != "json" && ext != "field" {
            continue;
        }
        let Some(name) = src.file_name() else {
            continue;
        };
        let dst = dest_dir.join(name);
        if !dst.exists() && fs::copy(&src, &dst).is_ok() {
            copied += 1;
        }
    }
    let _ = fs::write(&marker, b"migrated\n");
    copied
}

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let dir = std::env::temp_dir().join(format!("nf_paths_{tag}_{stamp}_{}", std::process::id()));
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
    fn resolve_prefers_exe_dir_then_macos_resources_then_cwd() {
        let tmp = TempDir::new("resolve");
        let app_root = tmp.0.join("NaturalFrontiers.app");
        let exe = app_root.join("Contents/MacOS/natural-frontiers");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        let resources_data = app_root.join("Contents/Resources/data");
        let cwd = tmp.0.join("cwd");
        let cwd_data = cwd.join("data");
        fs::create_dir_all(&cwd_data).unwrap();
        fs::write(cwd_data.join("continuum.bin"), b"cwd").unwrap();

        // Only CWD has data -> resolves to CWD.
        let got = resolve_bundle_subdir("data", "continuum.bin", None, Some(&exe), Some(&cwd), None);
        assert_eq!(got, cwd_data);

        // macOS Resources takes precedence over CWD.
        fs::create_dir_all(&resources_data).unwrap();
        fs::write(resources_data.join("continuum.bin"), b"res").unwrap();
        let got = resolve_bundle_subdir("data", "continuum.bin", None, Some(&exe), Some(&cwd), None);
        assert_eq!(got, resources_data);

        // Exe-adjacent takes precedence over Resources.
        let exe_data = exe.parent().unwrap().join("data");
        fs::create_dir_all(&exe_data).unwrap();
        fs::write(exe_data.join("continuum.bin"), b"exe").unwrap();
        let got = resolve_bundle_subdir("data", "continuum.bin", None, Some(&exe), Some(&cwd), None);
        assert_eq!(got, exe_data);

        // Explicit env override wins over everything.
        let custom = tmp.0.join("custom");
        let got = resolve_bundle_subdir("data", "continuum.bin", Some(&custom), Some(&exe), Some(&cwd), None);
        assert_eq!(got, custom);
    }

    #[test]
    fn missing_bundle_falls_back_to_exe_adjacent_not_manifest() {
        let tmp = TempDir::new("missing");
        let exe = tmp.0.join("bin/natural-frontiers");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        let got = resolve_bundle_subdir("data", "continuum.bin", None, Some(&exe), Some(&tmp.0), None);
        assert_eq!(got, tmp.0.join("bin/data"));
    }

    #[test]
    fn legacy_migration_copies_once_without_overwriting() {
        let tmp = TempDir::new("migrate");
        let legacy = tmp.0.join("legacy_saves");
        let dest = tmp.0.join("user_saves");
        fs::create_dir_all(&legacy).unwrap();
        fs::create_dir_all(&dest).unwrap();
        fs::write(legacy.join("settings.json"), r#"{"music_volume":0.3}"#).unwrap();
        fs::write(legacy.join("campaign.json"), r#"{"version":1}"#).unwrap();
        fs::write(legacy.join("campaign.field"), b"field").unwrap();
        fs::write(legacy.join("ignore.txt"), b"nope").unwrap();
        // Pre-existing settings in dest must not be overwritten.
        fs::write(dest.join("settings.json"), r#"{"music_volume":0.9}"#).unwrap();

        let copied = migrate_legacy_saves_between(&legacy, &dest);
        assert_eq!(copied, 2);
        assert_eq!(fs::read_to_string(dest.join("settings.json")).unwrap(), r#"{"music_volume":0.9}"#);
        assert!(dest.join("campaign.json").exists());
        assert!(dest.join("campaign.field").exists());
        assert!(!dest.join("ignore.txt").exists());

        // Second run is a no-op because the marker is present.
        fs::write(legacy.join("later.json"), r#"{}"#).unwrap();
        assert_eq!(migrate_legacy_saves_between(&legacy, &dest), 0);
        assert!(!dest.join("later.json").exists());
    }
}
