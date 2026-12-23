# Plan: Steam Release

*Status: Draft — Pre-production.*

## Goal

Take Natural Frontiers from a strong Apple Silicon dev build to a polished, commercial Steam release. The core game is largely built—sparse 64-polity GPU influence fluid, 4K relief globe, 36-tech tree, supply/manpower/maritime trade, fog of war, diplomacy/peace terms/supremacy, adaptive music, save/load, and P2P multiplayer—and the baked data footprint is lean (~78 MB). What remains is cross-platform packaging, real-GPU hardening, onboarding/SFX polish, Steamworks integration, and storefront execution.

---

## Early Decisions to Lock

Settle these before heavy Phase 3–5 work starts, because each affects store setup or asset production:

1. **Soundtrack & Steam AI Disclosure:** `assets/music/*.ogg` is currently generated via FAL / ElevenLabs Music v2.5 (`scripts/gen_music.py`). Steam requires disclosing pre-generated AI assets on the store page. Decide early:
   - *Keep AI score:* verify commercial rights under your FAL/ElevenLabs plan tier and fill out Steam's AI Content Disclosure honestly.
   - *Replace with human score:* license or commission ~8–10 orchestral cues matching the existing mood slots (`title`, `peace_a/b`, `tension`, `war`, `crisis`, `supremacy`, `victory`, `defeat`) to ship without an AI disclosure notice.
2. **License & Repo Visibility:** `LICENSE` is currently MIT and `Cargo.toml` links the GitHub repo. Selling an MIT game on Steam is permitted, as long as it is intentional. If you do not want free redistributions of release builds, change the license / make the repository private before shipping.
3. **Launch Shape:**
   - *Tight 1.0:* launch complete with single-player + friends multiplayer once Phases 1–5 are done.
   - *Early Access:* launch earlier around a public roadmap (e.g., Phase 3b courier latency / WEGO, deeper claims/peace borders, Steam multiplayer lobbies).
4. **Launch Platforms:** Windows x86_64 is mandatory (~95% of Steam). Decide whether macOS (universal or arm64) and native Linux (vs verified Proton / Steam Deck) ship on day one or follow shortly after.
5. **Multiplayer Scope at Launch:** Decide between shipping native Steam Lobbies + Steam Networking Sockets at launch (best UX, Valve carries relay traffic) vs launching with the existing invite-ticket / direct transport backed by a self-hosted relay.

---

## Phased Engineering Roadmap

### Phase 1 — Packaged Paths, User Data & Desktop Hygiene
*Scope:* `src/paths.rs` (new), `src/main.rs`, `src/telemetry.rs`, `src/settings.rs`, `src/settings_ui.rs`, `src/start_ui.rs`, `build.rs` (new), `Cargo.toml`

1. **Executable-relative asset & data lookup (`src/paths.rs`):**
   - Replace CWD + `env!("CARGO_MANIFEST_DIR")` resolution in `data_dir()` and `assets_dir()` (`src/main.rs`) with a clean search order: beside `std::env::current_exe()`, macOS bundle `../Resources/`, CWD, and (only in debug builds) `CARGO_MANIFEST_DIR`.
   - Verify whether `data/world.bin` (5.2 MB) is still read at runtime; drop it from the shippable bundle if unused.
2. **OS user-data directories:**
   - Move `saves/` and `settings.json` out of CWD into standard per-user directories (`%APPDATA%\Natural Frontiers` on Windows, `~/Library/Application Support/Natural Frontiers` on macOS, `$XDG_DATA_HOME/natural-frontiers` on Linux) so Steam installs stay clean across updates and Steam Cloud maps cleanly.
   - Keep one-way detection/migration for existing local `saves/` in dev runs.
3. **Release-safe telemetry & rolling autosaves:**
   - Default continuous `runs/` session logging (`events.jsonl` + periodic `state.json`) **off** in release builds so the game never fills a player's disk over months of play. Keep `F12` bug-report bundles on demand (writing into user-data `reports/` without requiring symlinks, since `runs/latest` symlinks fail on Windows without Developer Mode).
   - Add proper rolling player autosaves (`autosave_1..3` in `saves/`, configurable cadence such as every 30 / 60 / 120 sim-days plus optional save-on-exit), surfaced cleanly in the Saved tab alongside manual saves.
4. **Windows & desktop-app polish:**
   - Add `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` so Windows users never see a stray console window.
   - Embed a proper application icon (`ViewportBuilder::with_icon` for runtime window/taskbar, Windows `.ico` via `build.rs` + `winres`, macOS `.icns` in the `.app` bundle).
   - Add **Display mode** (Windowed / Borderless Fullscreen / Fullscreen) to `Settings` (`src/settings_ui.rs`).
   - Add a **Quit to Desktop** action on the start screen and in-game menu, with an unsaved-progress confirmation when leaving an active campaign.
   - Replace stderr-and-exit fatal paths (`src/main.rs` missing data / GPU init failure) with native OS message dialogs (`rfd` or minimal platform dialog) plus a crash log written to user-data `logs/crash.log`.

*Verification:* Launch a packaged binary from an arbitrary working directory (e.g., `/tmp` or `C:\Program Files\...`) with no repo present; verify assets load, settings/saves persist in OS user-data dirs, fullscreen toggles cleanly, and missing-asset errors show a readable native dialog.

---

### Phase 2 — Cross-Platform CI, Packaging & Real-GPU Matrix
*Scope:* `.github/workflows/release.yml` (new), `scripts/package_*` (new), `src/gpu_sim.rs`, `src/continuum_globe.rs`, `src/main.rs`

1. **Shippable payload (~78 MB uncompressed):**
   - Binary (`natural-frontiers` / `natural-frontiers.exe`) — fonts are already embedded via `include_bytes!` in `src/theme.rs`.
   - `data/continuum.bin` (14 MB), `data/visual_4k.bin` (48 MB), `data/overlays.bin` (216 KB), `data/places.bin` (28 KB).
   - `assets/music/*.ogg` + `assets/music/manifest.json` (10 MB) and `assets/sfx/` (Phase 3).
   - `THIRD_PARTY_LICENSES.txt` (generated via `cargo-about` + SIL OFL font notices + ETOPO/Natural Earth attributions).
   - Never ship `data/raw/` (767 MB).
2. **Automated release builds (GitHub Actions):**
   - Build Windows (`x86_64-pc-windows-msvc`), macOS (`aarch64-apple-darwin`, optionally universal binary), and Linux (`x86_64-unknown-linux-gnu` against Steam Linux Runtime / glibc baseline).
   - Strip release binaries while archiving PDB / dSYM debug symbols per build for crash triage.
   - Set up Apple Developer ID signing and `notarytool` notarization for the macOS `.app` bundle so Gatekeeper allows launch without warnings.
3. **Real-world GPU & driver verification:**
   - Test `continuum_smoke` and full interactive play on at least one **NVIDIA**, one **AMD** (Windows Adrenalin OpenGL), and one **Intel** (UHD/Iris/Arc) GPU.
   - Audit every `#version 330 core` shader in `src/gpu_sim.rs` and `src/continuum_globe.rs` for strict GLSL compliance (integer `usampler2D` / `RGBA8UI` + `RGBA32F` MRT attachments, implicit casts, uninitialized locals, loop bounds).
   - Add graceful fallback if `multisampling: 4` fails context creation on integrated GPUs (retry with `0`).
   - Test Windows fractional DPI scaling (`100%`, `125%`, `150%`, `200%`) and ultrawide / 1280×800 (Steam Deck) viewports.
   - Verify the **Steam Overlay** hooks cleanly into `eframe`/`glow` OpenGL on Windows without freezing input or corrupting FBO state.
4. **Performance floor check:**
   - Benchmark `Europe & Med` and `Global 64` at 1×–4× speed on a mid-tier Windows laptop and Steam Deck-class hardware; fix any frame-pacing hitches or CPU spikes.

*Verification:* Green CI artifacts for every target OS; recorded pass on NVIDIA, AMD, and Intel GPUs; Steam Overlay opens and closes cleanly over the live 3D globe.

---

### Phase 3 — Onboarding, Sound Effects, Difficulty & Balance Polish
*Scope:* `src/sfx.rs` (new), `assets/sfx/`, `src/tutorial.rs` (new), `src/campaign.rs`, `src/start_ui.rs`, `src/settings_ui.rs`, `src/main.rs`

1. **Guided first-campaign onboarding (`src/tutorial.rs`):**
   - Build a concise, non-blocking guided opening (5–7 dismissible contextual cards triggered on a player's first campaign, replayable from Settings):
     1. *Influence is a fluid* — how capitals and cities radiate territory across valleys, rivers, and mountains.
     2. *Raising & moving armies* — muster basins, supply from friendly fluid %, and marching/embarking.
     3. *Ports & shipping lanes* — maritime trade wealth and choking enemy straits with fleets.
     4. *Sieges, capture & unrest* — holding a city and garrisoning occupied territory.
     5. *Diplomacy, research & victory* — treaties, alliances, tech branches, and Supremacy.
   - Keep it skippable in one click so grand-strategy veterans are never trapped in a modal.
2. **Sound effects (`src/sfx.rs`):**
   - Add a dedicated SFX playback channel on `rodio` with its own volume slider and mute toggle in Settings.
   - Ship ~20 crisp, restrained audio cues matching the brass-and-atlas tone: UI click/tab/toggle, pause/resume tick, speed step, army march / fleet sail / scout dispatch, city/port founded, road completed, war declaration horn, siege warning bell, battle skirmish/rout, city captured, diplomatic dispatch arrival, treaty signed, tech unlocked, supremacy claim alarm.
3. **Difficulty settings (`src/start_ui.rs`, `src/campaign.rs`):**
   - Add a Difficulty selector (**Relaxed**, **Standard**, **Hard**) on the Start Screen (persisted in `SaveState` with `#[serde(default)]`).
   - Tune AI economic/manpower margins, reaction cadence, and strategic boldness transparently (documented on hover) while keeping fog-of-war honesty intact.
4. **Balance & scenario cleanup:**
   - Resolve the known soak issues from `PLAN.md`: Eurasia AI-vs-AI passivity (e.g., border claims / rivalry catalysts so campaigns stay dynamic) and Americas late-game stall / Peru starting deficit.
   - Run 500-day and 2,000-day `soak_sim` passes across every theater and era (`Ancient`, `Napoleonic`, `Rail`, `Modern`) and log baseline health.
5. **Credits & licenses modal:**
   - Add an accessible Credits / Third-Party Licenses window on the start screen (OFL font licenses, Phosphor Icons, NOAA ETOPO 2022, Natural Earth, Rust dependencies, music attribution).

*Verification:* Watch 2–3 fresh playtesters who have never seen the game play their first 30 minutes unassisted; fix every point where they hesitate or misunderstand supply/borders/UI.

---

### Phase 4 — Steamworks SDK & Multiplayer Productionization
*Scope:* `src/steam.rs` (new, gated by `--features steam`), `Cargo.toml`, `src/net/`, `src/table_ui.rs`

1. **Optional `steam` Cargo feature (`src/steam.rs`):**
   - Wrap the `steamworks` crate behind a clean trait/facade so `cargo test`, `soak_sim`, `continuum_smoke`, and non-Steam builds work without `steam_api64.dll` / `libsteam_api.dylib`.
   - Call `steamworks::Client::init_app(APP_ID)` on startup (with `restart_app_if_necessary` in release Steam builds) and pump `single.run_callbacks()` once per frame.
2. **Steam Cloud:**
   - Configure Auto-Cloud rules in Steamworks Partner matching Phase 1's per-OS user-data directories (`saves/*.json`, `saves/*.field`, `settings.json`; exclude `logs/` and `reports/`).
   - Keep `.field` sidecars compact (already ~450 KB raw, or gzip-compressed ~30 KB) so cloud sync finishes in < 1 second on exit.
3. **Achievements (15–25 meaningful milestones):**
   - Define achievements cleanly in `src/steam.rs` triggered from campaign events: first city captured, win in each era (`Ancient`, `Napoleonic`, `Rail`, `Modern`), win via Supremacy, win via Total Conquest, win a Custom Start, win on Hard, blockade a major strait (Gibraltar / Bosporus / Suez / Panama), forge & win a coalition war, complete an entire tech branch, survive 500 days in Global 64, etc.
4. **Rich Presence:**
   - Publish `#Status` strings (`"Leading France · Europe & Med · Day 240"`, `"In Multiplayer Lobby (3/8)"`) so friends see active campaigns on Steam.
5. **Multiplayer ops & lobby UX:**
   - *Recommended path:* Implement a `SteamLobby` + `SteamNetworkingSockets` transport alongside `src/net/transport.rs` so players invite friends directly through the Steam Overlay without copying tickets and Valve provides global relay routing for free.
   - *Fallback path (if deferring Steam Networking):* Provision a self-hosted `iroh-relay` / `nf-relay` server instead of relying on n0's free public `presets::N0` relays (`src/net/transport.rs`), set `NF_IROH_RELAY` / default relay URL to your own infrastructure, and label multiplayer clearly as "Play with Friends".

*Verification:* Full end-to-end test via Steam client using a private test branch: launch from Steam, unlock an achievement, save and verify Steam Cloud syncs to a second machine, verify Rich Presence and (if built) Steam friend invite join.

---

### Phase 5 — Steamworks Setup, Storefront, Playtest & Launch
*Runs in parallel with Phases 1–4 where lead times apply.*

1. **Steamworks partner onboarding (start during Phase 1):**
   - Register Steamworks partner account, pay $100 Steam Direct fee, complete tax/identity/banking verification (~1–2 weeks).
   - Reserve AppID, configure depots (`Windows`, `macOS`, `Linux`), launch options, and automated `steamcmd` VDF upload scripts.
2. **Store page ("Coming Soon"):**
   - Commission professional capsule art (Header, Small, Main, Vertical, Library Hero/Logo/Capsule) — single highest-ROI spend for click-through rate.
   - Write tight store copy centered on the core hook (*"Influence is a fluid — real Earth geography replaces hard borders"*).
   - Capture 6–8 crisp, legible screenshots: 4K relief close-up with fluid spilling down a river valley, Mediterranean shipping lanes & Gibraltar blockade, active war & encirclement, Diplomacy/Peace Terms, Research tree, and Global 64 overview.
   - Cut a 60–90 second gameplay trailer that shows the fluid border simulation moving in the first 5 seconds (no long studio logos).
   - Complete content survey, AI content disclosure (per Early Decision #1), and system requirements (minimum & recommended OpenGL 3.3 GPU specs).
3. **Public Playtest & Steam Demo:**
   - Open a free **Steam Playtest** (or Next Fest **Demo** locked to e.g. Europe & Med, Ancient/Napoleonic) 1–3 months before launch.
   - Goals: gather real AMD/Intel/NVIDIA crash/shader reports, iterate on tutorial clarity, validate multiplayer stability in the wild, and build wishlists.
4. **Pre-launch & launch week checklist:**
   - Store page live as "Coming Soon" for **at least 14 days** before release (Steam requirement).
   - Submit final store page + release build for Valve review **>= 10 business days** before launch date.
   - Set pricing & regional pricing (e.g., $14.99–$19.99 USD with 10–15% launch discount).
   - Run a clean install smoke test from Steam on Windows, macOS, and Linux/Steam Deck: fresh install → first-run tutorial → save → exit → Cloud sync → relaunch → load → overlay → achievements → uninstall.
   - Prepare launch-week support: Steam Discussions pinned bug-report thread explaining `F12` report bundles, Discord/email contact, and fast hotfix depot pushes.

---

## Suggested Milestone Order

| Milestone | Phases | Exit Criteria |
| --- | --- | --- |
| **M1: Standalone Beta** | Phase 1 + Phase 2 | Signed Windows + macOS builds run cleanly outside the repo on NVIDIA, AMD, and Intel GPUs with autosaves, fullscreen, and crash dialogs |
| **M2: Public Playtest / Demo** | Phase 3 + Store "Coming Soon" | Guided onboarding, SFX, difficulty, balance fixes, Steam Playtest/Demo live to gather wishlists and hardware telemetry |
| **M3: Release Candidate** | Phase 4 | Steamworks Cloud, Achievements, Rich Presence, Steam Overlay verified, multiplayer ops settled |
| **M4: Steam Launch** | Phase 5 | Valve build/store review approved, clean Steam install verified across platforms, launch live |
