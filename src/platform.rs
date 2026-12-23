//! Platform diagnostics: crash log rotation, panic hook, and native error dialogs.
//!
//! Packaged builds on Windows use `windows_subsystem = "windows"` (no console
//! window), so fatal startup failures or panics must write a readable crash log
//! and surface a native OS alert rather than disappearing silently on stderr.

use crate::paths;
use crate::telemetry;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

const CRASH_LOG_FILE: &str = "crash.log";
const CRASH_LOG_PREV: &str = "crash.prev.log";
const GL_BOOT_SENTINEL: &str = ".gl_booting";
const MAX_CRASH_LOG_BYTES: u64 = 512 * 1024;

/// Mark the start of OpenGL window/context initialization. Returns `true` if a
/// previous launch crashed or panicked before [`gl_boot_sentinel_clear`] ran,
/// signaling that this launch should fall back to safe graphics (`MSAA = 0`).
pub fn gl_boot_sentinel_begin() -> bool {
    gl_boot_sentinel_begin_in(&paths::logs_dir())
}

/// Clear the OpenGL boot sentinel once GPU initialization succeeds.
pub fn gl_boot_sentinel_clear() {
    gl_boot_sentinel_clear_in(&paths::logs_dir());
}

pub fn gl_boot_sentinel_begin_in(dir: &Path) -> bool {
    let sentinel = dir.join(GL_BOOT_SENTINEL);
    let prev_failed = sentinel.exists();
    if fs::create_dir_all(dir).is_ok() {
        let _ = fs::write(&sentinel, format!("{}\n", std::process::id()));
    }
    prev_failed
}

pub fn gl_boot_sentinel_clear_in(dir: &Path) {
    let _ = fs::remove_file(dir.join(GL_BOOT_SENTINEL));
}

/// True when running under automated screenshot/report/headless env flags where
/// blocking modal OS dialogs must never be shown.
pub fn is_automated_run() -> bool {
    let on = |k: &str| std::env::var(k).is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0");
    on("NF_SCREENSHOT") || on("NF_AUTO_REPORT") || on("NF_HEADLESS") || on("NF_BENCH") || on("NF_FILM")
}

/// Append a timestamped diagnostic entry to `<user_data_dir>/logs/crash.log`
/// (rotating to `crash.prev.log` once it exceeds 512 KB).
pub fn write_crash_log(kind: &str, details: &str) -> Option<PathBuf> {
    write_crash_log_in(&paths::logs_dir(), kind, details)
}

/// [`write_crash_log`] targeting an explicit directory (for unit tests).
pub fn write_crash_log_in(dir: &Path, kind: &str, details: &str) -> Option<PathBuf> {
    fs::create_dir_all(dir).ok()?;
    let log_path = dir.join(CRASH_LOG_FILE);
    if fs::metadata(&log_path).is_ok_and(|m| m.len() >= MAX_CRASH_LOG_BYTES) {
        let prev = dir.join(CRASH_LOG_PREV);
        let _ = fs::rename(&log_path, &prev);
    }
    let mut f = OpenOptions::new().create(true).append(true).open(&log_path).ok()?;
    let stamp = telemetry::utc_stamp(telemetry::unix_now());
    let _ = writeln!(
        f,
        "=== {stamp} UTC | {kind} | v{} | {}-{} ===",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let _ = writeln!(f, "{details}\n");
    let _ = f.flush();
    Some(log_path)
}

/// Log a fatal startup/runtime error, print it to stderr, and show a native OS
/// dialog unless running in an automated/headless session.
pub fn report_fatal_error(title: &str, user_message: &str, technical_detail: &str) {
    let log_body = if technical_detail.is_empty() {
        user_message.to_string()
    } else {
        format!("{user_message}\n\nDetails: {technical_detail}")
    };
    let log_path = write_crash_log(title, &log_body);
    eprintln!("{title}: {log_body}");
    let mut dialog_msg = user_message.to_string();
    if !technical_detail.is_empty() {
        dialog_msg.push_str("\n\nDetails: ");
        dialog_msg.push_str(technical_detail);
    }
    if let Some(path) = log_path {
        dialog_msg.push_str(&format!("\n\nA diagnostic log was saved to:\n{}", path.display()));
    }
    show_error_dialog(title, &dialog_msg);
}

/// Install a panic hook that writes the panic message + backtrace to
/// `<user_data_dir>/logs/crash.log` and alerts the user in release builds.
pub fn install_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "unknown panic payload".to_string()
        };
        let location = info
            .location()
            .map_or_else(|| "<unknown location>".to_string(), |l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
        let bt = std::backtrace::Backtrace::force_capture();
        let details = format!("panic at {location}: {payload}\n\n{bt}");
        let log_path = write_crash_log("PANIC", &details);
        prev(info);
        if !cfg!(debug_assertions) && !is_automated_run() {
            let mut msg = format!("Natural Frontiers encountered an unexpected error and had to close.\n\n{payload}");
            if let Some(p) = log_path {
                msg.push_str(&format!("\n\nCrash log saved to:\n{}", p.display()));
            }
            show_error_dialog("Natural Frontiers — Unexpected Error", &msg);
        }
    }));
}

/// Display a native OS error dialog (no-op during automated captures/tests).
pub fn show_error_dialog(title: &str, message: &str) {
    if is_automated_run() {
        return;
    }
    show_native_dialog(title, message);
}

#[cfg(target_os = "windows")]
fn show_native_dialog(title: &str, message: &str) {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::null_mut;

    const MB_OK: u32 = 0x0000_0000;
    const MB_ICONERROR: u32 = 0x0000_0010;

    #[link(name = "user32")]
    extern "system" {
        fn MessageBoxW(hwnd: *mut std::ffi::c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }

    let to_wide = |s: &str| -> Vec<u16> { OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect() };
    let text = to_wide(message);
    let caption = to_wide(title);
    unsafe {
        MessageBoxW(null_mut(), text.as_ptr(), caption.as_ptr(), MB_OK | MB_ICONERROR);
    }
}

#[cfg(target_os = "macos")]
fn show_native_dialog(title: &str, message: &str) {
    // Pass title and message via argv so quotes/newlines never need shell/AppleScript escaping.
    let script = "on run argv\n\
                  display alert (item 1 of argv) message (item 2 of argv) as critical\n\
                  end run";
    let _ = std::process::Command::new("osascript")
        .arg("-e")
        .arg(script)
        .arg(title)
        .arg(message)
        .status();
}

#[cfg(all(unix, not(target_os = "macos")))]
fn show_native_dialog(title: &str, message: &str) {
    use std::process::Command;
    if Command::new("zenity")
        .args(["--error", "--title", title, "--text", message, "--no-markup"])
        .status()
        .is_ok_and(|s| s.success())
    {
        return;
    }
    if Command::new("kdialog")
        .args(["--error", message, "--title", title])
        .status()
        .is_ok_and(|s| s.success())
    {
        return;
    }
    let _ = Command::new("xmessage")
        .args(["-center", &format!("{title}\n\n{message}")])
        .status();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn crash_log_writes_and_rotates() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("nf_crash_{stamp}_{}", std::process::id()));
        let p = write_crash_log_in(&dir, "Startup Error", "missing continuum.bin").unwrap();
        let body = fs::read_to_string(&p).unwrap();
        assert!(body.contains("Startup Error"));
        assert!(body.contains("missing continuum.bin"));

        // Force rotation by exceeding MAX_CRASH_LOG_BYTES.
        fs::write(&p, vec![b'x'; MAX_CRASH_LOG_BYTES as usize + 16]).unwrap();
        write_crash_log_in(&dir, "Second Error", "after rotation").unwrap();
        assert!(dir.join(CRASH_LOG_PREV).exists());
        let fresh = fs::read_to_string(&p).unwrap();
        assert!(fresh.contains("Second Error"));
        assert!(fresh.len() < 4096);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gl_boot_sentinel_detects_interrupted_startup() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("nf_glboot_{stamp}_{}", std::process::id()));
        // Clean first boot -> false.
        assert!(!gl_boot_sentinel_begin_in(&dir));
        // Simulated crash before clear -> second boot detects it.
        assert!(gl_boot_sentinel_begin_in(&dir));
        // Clear after healthy init -> subsequent boot is clean again.
        gl_boot_sentinel_clear_in(&dir);
        assert!(!gl_boot_sentinel_begin_in(&dir));
        gl_boot_sentinel_clear_in(&dir);
        let _ = fs::remove_dir_all(&dir);
    }
}
