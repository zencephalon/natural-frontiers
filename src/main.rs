//! Natural Frontiers: pausable real-time continuum campaign.
//!
//! Each frame: advance the campaign by `sim_days`, relax the GPU influence
//! fluid with a few PDE substeps, read the fields back at ~4 Hz for supply /
//! lanes / economy, and paint the globe plus 2D unit markers with egui.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod bench;
mod film;
mod ledger_ui;
mod settings_ui;
mod start_ui;
mod summary_ui;
mod table_ui;
mod tech_ui;
mod theme;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Stroke, Vec2};
use eframe::glow;
use glam::Vec3;
use natural_frontiers::alerts::{Alert, AlertKind, AlertLevel, AlertSite, AlertTracker, Threat, ThreatKind};
use natural_frontiers::campaign::{
    destination, fmt_men, scenarios,
    stakes::{SUPREMACY_DAYS, SUPREMACY_RATIO, TRADE_HEGEMONY_DAYS, TRADE_HEGEMONY_RATIO, TREATY_MAX_CITIES},
    warmup_substeps, Army, Campaign, City, ContactKind, Difficulty, DipState, NationPreview, OverlandTrunk, PeaceTerms,
    ProposalKind, PursuitTarget, RouteRiverCrossing, ScenarioInfo, SupplyStatus, SupremacyClaim, TradeTrunk, UnitPosture, ARMY_GOLD_PER_K,
    ARMY_MUSTER_START_GOLD, CAPTURE_DAYS, CITY_BUILD_DAYS, FLEET_CREW_K, INTEL_FADE_DAYS,
    LEVY_RADIUS_KM, MAX_CORPS_MEN_K, MERGE_RADIUS_KM, MIN_ARMY_LEVY_K, SAILOR_RADIUS_KM, SCOUT_COST, SCOUT_MEN_K, SCOUT_UPKEEP,
    SCOUT_VISION_KM, TARGET_ARMY_LEVY_K, THEATERS, TRUNK_MIN_WEALTH, TUTORIAL_THEATER, WARMUP_DT, WARMUP_SUBSTEPS,
};
use natural_frontiers::command::{AckPayload, CommandAction, CommandAck, FixedStepClock, PlayerCommand};
use natural_frontiers::continuum::{
    canal_label, great_circle_km, latlon_to_unit, ContinuumWorld, Era, VisualAtlas, MAX_POLITIES, WATER_COASTAL, WATER_LAKE, WATER_LAND,
    WATER_OPEN_OCEAN, WATER_PANAMA, WATER_SEA_ICE, WATER_SUEZ,
};
use natural_frontiers::continuum_globe::{
    Camera, CameraProjector, ContinuumGlobeRenderer, GlobePaintOptions, GlobeView, RibbonPath, RELIEF_LIFT,
};
use natural_frontiers::gpu_sim::{gl_driver_summary, FieldCell, FieldSnapshot, GpuFieldSim, SIM_H, SIM_W};
use natural_frontiers::music::{self, MoodSignals, MusicPlayer};
use natural_frontiers::net::client::ClientSession;
use natural_frontiers::net::host::{HostSession, HOST_PLAYER_ID, MAP_PING_TTL_SECS};
use natural_frontiers::net::protocol::{
    ChatChannel, ChatMessage, LobbyRules, MapPing, PauseQuorumMode, PauseTransition, SessionPhase, SpeedRule,
};
use natural_frontiers::net::transport::{
    is_iroh_target, short_join_info, HostEndpoint, DEFAULT_DIRECT_PORT, DEFAULT_RELAY_PORT,
};
use natural_frontiers::paths;
use natural_frontiers::platform;
use natural_frontiers::settings::{
    DisplayMode, Settings, AUTOSAVE_PRESETS, MAP_FONT_MAX, MAP_FONT_MIN, MAP_FONT_PRESETS, UI_FONT_MAX, UI_FONT_MIN,
    UI_FONT_PRESETS, UI_SCALE_MAX, UI_SCALE_MIN,
};
use natural_frontiers::sfx::{SfxCue, SfxPlayer};
use natural_frontiers::tech::{CityBuilding, ResearchFunding, RoadTier, SiteRef, TechBranch, TechId};
use natural_frontiers::telemetry::{self, SaveState, SavedCamera, SessionRecorder};
use natural_frontiers::tutorial::{
    BeaconTarget, DrillBeacon, GuidedEvent, GuidedTutorial, GuidedUnit, Spotlight, TacticsDrill,
    TacticsDrillState, TutorialEvent, TutorialLesson, TutorialState, GUIDED_STAGES,
    TACTICS_DRILLS,
};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use theme::*;

/// Simulated days per real second at 1x.
const DAYS_PER_SECOND: f32 = 1.5;
const SPEEDS: [f32; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
const SPEEDS_OBSERVER: [f32; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0];
/// GPU PDE substeps allowed per frame (keeps the frame budget at 60 FPS).
const MAX_SUBSTEPS_PER_FRAME: u32 = 6;
/// Snapshot readback period (real seconds).
const READBACK_PERIOD: f32 = 0.25;
/// GPU source refresh period while units move (real seconds).
const SOURCE_PERIOD: f32 = 0.1;
/// Warmup sweeps per frame while the map unfurls after a (re)start.
const BLOOM_SUBSTEPS_PER_FRAME: u32 = 10;
/// Screen-space pick radius for markers (px).
struct OrderSite {
    name: String,
    screen: Pos2,
    land: (f32, f32),
    water: Option<(f32, f32)>,
}

const PICK_PX: f32 = 18.0;
const SITE_SNAP_PX: f32 = 24.0;
/// Write `runs/<session>/state.json` at least this often (simulated days),
/// throttled by [`LIVE_STATE_MIN_REAL_SECS`] so high-speed observer runs never thrash disk I/O.
const LIVE_STATE_PERIOD_DAYS: f64 = 5.0;
const LIVE_STATE_MIN_REAL_SECS: f32 = 2.0;
/// Wall-clock CPU budget per frame for `Campaign::tick` loops so input & globe orbiting
/// stay responsive even during rare multi-AI pathfinding or era-transition spikes.
const SIM_TICK_FRAME_BUDGET: Duration = Duration::from_millis(9);
/// Settle sweeps after restoring the fluid from a saved `.field` sidecar.
const LOAD_SETTLE_SUBSTEPS: u32 = 20;
/// Give up waiting for a bug-report screenshot after this long (real seconds).
const REPORT_SHOT_TIMEOUT: f32 = 3.0;
/// Debug inspector GPU pixel probe period (real seconds).
const PROBE_PERIOD: f32 = 0.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tool {
    Command,
    FoundCity,
    RaiseArmy,
    BuildFleet,
    RaiseScout,
    BuildRoad,
}

impl Tool {
    fn mode_title(self) -> &'static str {
        match self {
            Tool::Command => "Command",
            Tool::FoundCity => "Found a city",
            Tool::RaiseArmy => "Raise an army",
            Tool::BuildFleet => "Launch a fleet",
            Tool::RaiseScout => "Raise scouts",
            Tool::BuildRoad => "Lay a road",
        }
    }

    fn glyph(self) -> &'static str {
        match self {
            Tool::Command => icon::CURSOR,
            Tool::FoundCity => icon::CASTLE_TURRET,
            Tool::RaiseArmy => icon::SWORD,
            Tool::BuildFleet => icon::SAILBOAT,
            Tool::RaiseScout => icon::BINOCULARS,
            Tool::BuildRoad => icon::ROAD_HORIZON,
        }
    }

    fn accent(self) -> Color32 {
        match self {
            Tool::Command => BRASS,
            Tool::FoundCity => Color32::from_rgb(76, 214, 132),
            Tool::RaiseArmy => Color32::from_rgb(245, 118, 72),
            Tool::BuildFleet => Color32::from_rgb(76, 198, 240),
            Tool::RaiseScout => Color32::from_rgb(138, 224, 214),
            Tool::BuildRoad => Color32::from_rgb(232, 186, 94),
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Tool::Command => "Click to select, right-click to give orders. Press F1 for every shortcut.",
            Tool::FoundCity => "Click fertile land where you hold at least 16% influence. Cities near navigable coast double as ports.",
            Tool::RaiseArmy => "Click a highlighted city to start raising a corps. It grows by the day at 2 gold per 1k men; pause or cancel any time.",
            Tool::BuildFleet => "Click a highlighted port. It needs 4k coastal sailors and an idle shipyard that is not blockaded.",
            Tool::RaiseScout => "Click a highlighted city. 1k fast riders see far, more so from high ground, but hold no land and break easily.",
            Tool::BuildRoad => "Click one of your cities, then a second city of yours, an ally or a peaceful neighbor. Roads speed trade and marching.",
        }
    }
}

/// Inspector / hotkey unit commands (applied after the UI borrow ends).
#[derive(Clone, Debug, PartialEq, Eq)]
enum UnitAction {
    DisbandArmy(u32),
    DisbandFleet(u32),
    DisbandScout(u32),
    /// `(into, other)`
    Merge(u32, u32),
    /// Split one or more friendly land armies in half, selecting the new detachments.
    SplitArmies(Vec<u32>),
    /// Combine two or more friendly land armies (packing nearby and rallying distant).
    CombineArmies(Vec<u32>),
    /// Halt one or more friendly units in place.
    HaltUnits(Vec<PursuitTarget>),
    /// Set standing tactical posture (`Engage` / `Hold`) for one or more armies/fleets.
    SetPosture(Vec<PursuitTarget>, UnitPosture),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Selection {
    None,
    Army(u32),
    Fleet(u32),
    City(u32),
    Scout(u32),
    /// A last-seen ghost contact (by entity id).
    Contact(u32),
    /// Two or more player units selected together.
    Group(Vec<PursuitTarget>),
}

impl Selection {
    /// Single unit behind a single-unit selection, as a pursuit handle.
    fn unit(&self) -> Option<PursuitTarget> {
        match *self {
            Selection::Army(id) => Some(PursuitTarget::Army(id)),
            Selection::Fleet(id) => Some(PursuitTarget::Fleet(id)),
            Selection::Scout(id) => Some(PursuitTarget::Scout(id)),
            _ => None,
        }
    }

    /// All units in the selection (0 for sites/contacts/none, 1 for single unit, N for Group).
    fn units(&self) -> Vec<PursuitTarget> {
        match self {
            Selection::Army(id) => vec![PursuitTarget::Army(*id)],
            Selection::Fleet(id) => vec![PursuitTarget::Fleet(*id)],
            Selection::Scout(id) => vec![PursuitTarget::Scout(*id)],
            Selection::Group(v) => v.clone(),
            _ => Vec::new(),
        }
    }

    /// Whether `target` is currently selected (either solo or inside a Group).
    fn is_unit_selected(&self, target: PursuitTarget) -> bool {
        match self {
            Selection::Army(id) => target == PursuitTarget::Army(*id),
            Selection::Fleet(id) => target == PursuitTarget::Fleet(*id),
            Selection::Scout(id) => target == PursuitTarget::Scout(*id),
            Selection::Group(v) => v.contains(&target),
            _ => false,
        }
    }

    /// Whether a single-entity `Selection` marker is currently selected.
    fn contains_single(&self, s: &Selection) -> bool {
        if let Some(u) = s.unit() {
            self.is_unit_selected(u)
        } else {
            self == s
        }
    }

    fn of_unit(t: PursuitTarget) -> Selection {
        match t {
            PursuitTarget::Army(id) => Selection::Army(id),
            PursuitTarget::Fleet(id) => Selection::Fleet(id),
            PursuitTarget::Scout(id) => Selection::Scout(id),
        }
    }

    /// Build a normalized selection from a list of player units (deduplicated).
    fn from_units(units: impl IntoIterator<Item = PursuitTarget>) -> Selection {
        let mut out: Vec<PursuitTarget> = Vec::new();
        for u in units {
            if !out.contains(&u) {
                out.push(u);
            }
        }
        match out.len() {
            0 => Selection::None,
            1 => Selection::of_unit(out[0]),
            _ => Selection::Group(out),
        }
    }

    /// Toggle a player unit in/out of the current selection (Shift-click).
    /// Non-unit or rival selections are replaced by the toggled unit.
    fn toggle_player_unit(&mut self, unit: PursuitTarget, current_owned: impl Fn(PursuitTarget) -> bool) {
        let mut cur: Vec<PursuitTarget> = self.units().into_iter().filter(|&u| current_owned(u)).collect();
        if let Some(pos) = cur.iter().position(|&u| u == unit) {
            cur.remove(pos);
        } else {
            cur.push(unit);
        }
        *self = Selection::from_units(cur);
    }

    /// Remove a single unit from a Group (or clear if solo).
    fn remove_unit(&mut self, unit: PursuitTarget) {
        let cur: Vec<PursuitTarget> = self.units().into_iter().filter(|&u| u != unit).collect();
        *self = Selection::from_units(cur);
    }

    /// Inverse of the `Debug` form stored in saves (`"Army(3)"`, `"None"`).
    fn parse(s: &str) -> Selection {
        let Some((kind, rest)) = s.split_once('(') else { return Selection::None };
        let Ok(id) = rest.trim_end_matches(')').trim().parse::<u32>() else { return Selection::None };
        match kind.trim() {
            "Army" => Selection::Army(id),
            "Fleet" => Selection::Fleet(id),
            "City" | "Port" => Selection::City(id),
            "Scout" => Selection::Scout(id),
            "Contact" => Selection::Contact(id),
            _ => Selection::None,
        }
    }
}

/// A bug report whose data files are written and whose screenshot is pending.
struct PendingReport {
    dir: PathBuf,
    display: String,
    requested_at: Instant,
    sim_day: f32,
}

/// Exact GPU field values at one raster pixel (debug inspector).
struct DebugProbe {
    px: (usize, usize),
    land: FieldCell,
    sea: FieldCell,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum UnitKind {
    Army,
    Fleet,
    Scout,
}

#[derive(Clone, Copy, Debug)]
struct UnitBadge {
    unit: PursuitTarget,
    owner: usize,
    kind: UnitKind,
    id: u32,
    anchor: Pos2,
    pos: Pos2,
    fanned: bool,
    moving: bool,
    in_combat: bool,
    vel_km_per_day: f32,
    vel_bearing: f32,
}

impl UnitBadge {
    fn selection(&self) -> Selection {
        Selection::of_unit(self.unit)
    }
}

#[derive(Clone, Copy, Debug)]
enum SiteAttackStatus {
    Calm,
    Contested {
        attackers: usize,
        defenders: usize,
        lead_attacker: usize,
    },
    UnderSiege {
        attacker: usize,
        attackers: usize,
        progress: f32,
        rate: f32,
    },
}

struct Gpu {
    sim: GpuFieldSim,
    globe: ContinuumGlobeRenderer,
}

struct Overlays {
    sea: bool,
    lanes: bool,
    roads: bool,
    rivers: bool,
    coasts: bool,
    borders: bool,
    ref_cities: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LedgerTab {
    Diplomacy,
    Relations,
    Cities,
    Powers,
    Trade,
    Chronicle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CityFilter {
    All,
    Coastal,
    Inland,
    Idle,
    Unfortified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CitySort {
    Size,
    Name,
    Basin,
    Coastal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelGraphScope {
    Auto,
    All,
    Top16,
    FocusWeb,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MenuSection {
    Theater,
    Era,
    Load,
    Conclude,
    TakeCommand,
}

/// What the player picked in the campaign menu, applied once the bar is drawn.
#[derive(Default)]
struct MenuActs {
    open_scenarios: bool,
    quit_app: bool,
    restart_same: bool,
    load_path: Option<PathBuf>,
    start_theater: Option<&'static str>,
    next_era: Option<Era>,
    do_save: bool,
    do_report: bool,
    do_resign: bool,
    do_enter_observer: bool,
    do_take_command: Option<usize>,
}

/// Destination waiting on the unsaved-progress confirmation dialog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LeaveAction {
    StartScreen,
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Screen {
    Start,
    Lobby,
    Playing,
}

enum NetSession {
    Offline,
    Host(HostSession),
    Client(ClientSession),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MpTransportMode {
    Iroh,
    Relay,
    Direct,
}

struct MpUiState {
    panel_open: bool,
    player_name: String,
    transport: MpTransportMode,
    relay_addr: String,
    preferred_code: String,
    direct_port: String,
    join_target: String,
    pause_quorum: PauseQuorumMode,
    speed_rule: SpeedRule,
    since_net_tick: f32,
    roster_open: bool,
    chat_open: bool,
    chat_unread: usize,
    chat_draft: String,
    chat_channel: ChatChannel,
    ping_mode: bool,
    ping_label: String,
    host_save_open: bool,
    host_cached_saves: Vec<PathBuf>,
    pending_host_save: Option<(SaveState, Option<FieldSnapshot>)>,
    history_requested: bool,
    arena_expected_players: Option<usize>,
    arena_pulse_days: Option<f64>,
    arena_next_pulse_day: f64,
    arena_autosave_days: Option<f64>,
    arena_next_autosave_day: f64,
    arena_needs_initial_sync: bool,
    arena_autosave_dir: Option<PathBuf>,
}

impl Default for MpUiState {
    fn default() -> Self {
        let default_name = std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .unwrap_or_else(|_| "Commander".into());
        let relay_addr = std::env::var("NF_RELAY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("127.0.0.1:{DEFAULT_RELAY_PORT}"));
        Self {
            panel_open: false,
            player_name: default_name,
            transport: MpTransportMode::Iroh,
            relay_addr,
            preferred_code: String::new(),
            direct_port: DEFAULT_DIRECT_PORT.to_string(),
            join_target: String::new(),
            pause_quorum: PauseQuorumMode::Majority,
            speed_rule: SpeedRule::LowestRequested,
            since_net_tick: 0.0,
            roster_open: false,
            chat_open: false,
            chat_unread: 0,
            chat_draft: String::new(),
            chat_channel: ChatChannel::Table,
            ping_mode: false,
            ping_label: String::new(),
            host_save_open: false,
            host_cached_saves: Vec::new(),
            pending_host_save: None,
            history_requested: false,
            arena_expected_players: None,
            arena_pulse_days: None,
            arena_next_pulse_day: 0.0,
            arena_autosave_days: None,
            arena_next_autosave_day: 0.0,
            arena_needs_initial_sync: false,
            arena_autosave_dir: None,
        }
    }
}

struct StartMenuState {
    scenarios: Vec<ScenarioInfo>,
    scenario_idx: usize,
    nation_idx: usize,
    tutorial_lesson: TutorialLesson,
    observer: bool,
    era: Era,
    difficulty: Difficulty,
    load_open: bool,
    cached_saves: Vec<PathBuf>,
}

impl StartMenuState {
    fn new(era: Era) -> Self {
        Self {
            scenarios: scenarios(),
            scenario_idx: 0,
            nation_idx: 0,
            tutorial_lesson: TutorialLesson::Fundamentals,
            observer: false,
            era,
            difficulty: Difficulty::Standard,
            load_open: false,
            cached_saves: Vec::new(),
        }
    }

    fn current_scenario(&self) -> &ScenarioInfo {
        &self.scenarios[self.scenario_idx.min(self.scenarios.len().saturating_sub(1))]
    }

    /// Scenario metadata for the currently selected scenario or Tutorial sub-lesson.
    fn active_scenario_info(&self) -> ScenarioInfo {
        let sc = self.current_scenario();
        if sc.is_tutorial && self.tutorial_lesson != TutorialLesson::Fundamentals {
            natural_frontiers::campaign::scenario_info(self.tutorial_lesson.theater_id())
        } else {
            sc.clone()
        }
    }

    fn current_nation(&self) -> Option<&NationPreview> {
        let s = self.current_scenario();
        if s.nations.is_empty() {
            None
        } else {
            s.nations.get(self.nation_idx).or_else(|| s.nations.first())
        }
    }
}

struct HudState {
    outliner_open: bool,
    outliner_armies: bool,
    outliner_fleets: bool,
    outliner_scouts: bool,
    outliner_sites: bool,
    ledger_open: bool,
    ledger_tab: LedgerTab,
    tech_open: bool,
    road_from: Option<SiteRef>,
    ticker_open: bool,
    camera_target: Option<(f32, f32)>,
    camera_dist_target: Option<f32>,
    menu_section: Option<MenuSection>,
    settings_open: bool,
    /// Keyboard shortcut sheet (F1).
    help_open: bool,
    /// Credits & third-party licenses modal.
    credits_open: bool,
    /// Where the next top-center banner goes, so banners stack instead of overlapping.
    top_stack_y: f32,
    /// Bottom edge of the top-left guided tutorial panel (so war_room stacks cleanly beneath it).
    tutorial_bottom: f32,
    /// Right edge of the top-left guided tutorial panel (so top-center mode banners stay clear of it).
    tutorial_right: f32,
    /// Last frame's rectangles of the bottom panels, so they can dodge each other.
    dock_rect: Rect,
    layers_rect: Rect,
    inspector_right: f32,
    /// Top edge of whatever occupies the bottom-right corner.
    right_floor: f32,
    outliner_left: f32,
    cached_saves: Vec<PathBuf>,
    summary: summary_ui::SummaryUiState,
    /// Newest campaign alert `seq` already ingested by the HUD.
    alert_cursor: u64,
    /// Live alert toasts `(alert, age_secs)`, newest last (age freezes while paused).
    alert_toasts: Vec<(Alert, f32)>,
    /// Live threats to the player's sites (refreshed each frame).
    threats: Vec<Threat>,
    threats_collapsed: bool,
    /// Selected realm to inspect in the read-only Tech window while in Observer Mode.
    observer_tech_pid: Option<usize>,
    /// Peace terms being drafted: `(target realm, terms)`.
    treaty_draft: Option<(usize, PeaceTerms)>,
    /// Cycling index for Observer Mode's "Jump to Action" camera button.
    action_cycle: usize,
    /// Whether the Active Fronts section in the Observer Outliner is expanded.
    observer_fronts_open: bool,
    /// Mass City Upgrades screen filter & sort state.
    city_filter: CityFilter,
    city_sort: CitySort,
    /// Diplomatic Relationship Graph view state.
    rel_focus: Option<usize>,
    rel_web_layout: bool,
    rel_scope: RelGraphScope,
    rel_show_wars: bool,
    rel_show_allies: bool,
    rel_show_truces: bool,
    rel_show_tensions: bool,
    rel_show_cordial: bool,
    /// Per-army cached route river crossings shared between inspector and map Pass 2d.
    route_xings_cache: std::cell::RefCell<Vec<(u32, RouteXingsKey, Vec<RouteRiverCrossing>)>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RouteXingsKey {
    owner: usize,
    lat_bits: u32,
    lon_bits: u32,
    wp_len: usize,
    first_wp: (u32, u32, bool),
    mid_wp: (u32, u32, bool),
    last_wp: (u32, u32, bool),
    sim_days_bits: u64,
    roads_len: usize,
    cities_len: usize,
    log_seq: u64,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            outliner_open: true,
            outliner_armies: true,
            outliner_fleets: true,
            outliner_scouts: true,
            outliner_sites: false,
            ledger_open: false,
            ledger_tab: LedgerTab::Powers,
            tech_open: false,
            road_from: None,
            ticker_open: true,
            camera_target: None,
            camera_dist_target: None,
            menu_section: None,
            settings_open: false,
            help_open: false,
            credits_open: false,
            top_stack_y: 0.0,
            tutorial_bottom: 0.0,
            tutorial_right: 0.0,
            dock_rect: Rect::NOTHING,
            layers_rect: Rect::NOTHING,
            inspector_right: 0.0,
            right_floor: f32::MAX,
            outliner_left: f32::MAX,
            cached_saves: Vec::new(),
            summary: summary_ui::SummaryUiState::default(),
            alert_cursor: 0,
            alert_toasts: Vec::new(),
            threats: Vec::new(),
            threats_collapsed: false,
            observer_tech_pid: None,
            treaty_draft: None,
            action_cycle: 0,
            observer_fronts_open: true,
            city_filter: CityFilter::All,
            city_sort: CitySort::Size,
            rel_focus: None,
            rel_web_layout: false,
            rel_scope: RelGraphScope::Auto,
            rel_show_wars: true,
            rel_show_allies: true,
            rel_show_truces: true,
            rel_show_tensions: true,
            rel_show_cordial: false,
            route_xings_cache: std::cell::RefCell::new(Vec::new()),
        }
    }
}

struct App {
    world: ContinuumWorld,
    gpu: Arc<Mutex<Gpu>>,
    screen: Screen,
    start_menu: StartMenuState,
    campaign: Campaign,
    snapshot: FieldSnapshot,
    /// Client-side alert & threat tracker derived for the local player's polity.
    alert_tracker: AlertTracker,
    /// Client-monotonic sequence counter for [`PlayerCommand`].
    cmd_seq: u32,
    /// Fixed-timestep accumulator decoupling `Campaign::tick` from render FPS.
    sim_clock: FixedStepClock,
    /// Active multiplayer session (`Offline`, authoritative `Host`, or remote `Client`).
    net: NetSession,
    /// Multiplayer lobby / connection UI state.
    mp: MpUiState,
    camera: Camera,
    era: Era,
    theater: String,
    player_idx: usize,
    paused: bool,
    speed: f32,
    tool: Tool,
    selection: Selection,
    /// Active Shift/Cmd+drag marquee selection rectangle `(start, current)` in screen px.
    box_select: Option<(Pos2, Pos2)>,
    /// Last primary click `(time, unit, screen_pos)` for double-click nearby selection.
    last_click: Option<(Instant, PursuitTarget, Pos2)>,
    overlays: Overlays,
    hud: HudState,
    hover: Option<(f32, f32)>,
    toast: Option<(String, bool, Instant)>,
    start: Instant,
    last_frame: Instant,
    since_readback: f32,
    since_sources: f32,
    since_ribbons: f32,
    needs_warmup: bool,
    /// Remaining warmup sweeps (the campaign clock holds until the map has bloomed).
    bloom_left: u32,
    sources_dirty: bool,
    ribbons_dirty: bool,
    roads_ribbon_dirty: bool,
    lanes_ribbon_dirty: bool,
    paths_dirty: bool,
    vision_dirty: bool,
    /// PDE substeps last frame (HUD diagnostics).
    last_substeps: u32,
    /// `NF_SCREENSHOT=out.ppm` (or `.png`): capture the window after
    /// `NF_SCREENSHOT_AFTER` seconds (default 8) and exit. `NF_SPEED` /
    /// `NF_SELECT_ARMY` preset the HUD; `NF_DEMO_SCOUT=lat,lon` (degrees)
    /// places and selects a player scout there.
    autoshot: Option<(PathBuf, f32, bool)>,
    /// `NF_HOVER=0.5,0.6`: pretend the pointer rests at this fraction of the map (captures only).
    demo_hover: Option<(f32, f32)>,
    /// Smoothed frame time (s) for the status line.
    frame_time: f32,
    /// Live session telemetry (`runs/<session>/`); `None` with `NF_NO_TELEMETRY=1`.
    recorder: Option<SessionRecorder>,
    telemetry_enabled: bool,
    /// Sim day of the last `state.json` write.
    last_state_day: f64,
    /// Wall time of the last `state.json` write (throttles high-speed observer I/O).
    last_state_write: Instant,
    prev_paused: bool,
    prev_speed: f32,
    pending_report: Option<PendingReport>,
    /// Fluid snapshot from a loaded save, seeded into the GPU on the next frame.
    pending_seed: Option<FieldSnapshot>,
    /// F9 pixel & GPU diagnostics panel.
    debug: bool,
    probe: Option<DebugProbe>,
    since_probe: f32,
    /// Smoothed CPU time spent in `gpu_frame` (ms).
    gpu_ms: f32,
    /// `NF_AUTO_REPORT=<secs>`: trigger one F12 report automatically (smoke tests).
    auto_report: Option<(f32, bool)>,
    /// Adaptive orchestral score; `None` without assets / audio device or with `NF_MUSIC=0`.
    music: Option<MusicPlayer>,
    /// Low-latency UI and map sound effects; `None` without assets / audio device or with `NF_SFX=0`.
    sfx: Option<SfxPlayer>,
    /// Edge-detection counters for passive campaign SFX triggers (tech unlocks, incoming dispatches, nearby battles).
    sfx_prev_techs: usize,
    sfx_prev_proposals: usize,
    sfx_prev_pulses: usize,
    /// Guided 5-step field guide for first-time campaigns.
    tutorial: TutorialState,
    /// Full 10-stage interactive curriculum for the dedicated `"Tutorial"` scenario.
    guided_tutorial: GuidedTutorial,
    /// Standalone Warfighting Tactics drill tracker (selected from the Tutorial sub-picker).
    tactics_drill: TacticsDrillState,
    /// Previous frame's active dock tool (used by the Tutorial to detect returning to Command mode).
    prev_tool: Tool,
    /// Persistent user settings (`<user_data_dir>/saves/settings.json`).
    settings: Settings,
    /// Last applied typography / UI scale / display mode so viewport updates fire only when changed.
    applied_ui_font_scale: f32,
    applied_ui_scale: f32,
    applied_display_mode: DisplayMode,
    /// Sim day of the last manual or rolling autosave (used for cadence & unsaved-progress prompt).
    last_autosave_day: f64,
    last_saved_day: f64,
    /// In-flight background rolling autosave writer (joined before starting another or on exit).
    autosave_worker: Option<std::thread::JoinHandle<()>>,
    /// Pending confirmation modal when leaving an active campaign with unsaved progress.
    pending_leave: Option<LeaveAction>,
    /// Set true once a quit action has been confirmed so the OS close handler lets the window close.
    allow_close: bool,
    /// OpenGL vendor/renderer/version summary captured at startup (logged in F12 reports).
    gl_driver: String,
    /// Set true when the player explicitly chose "Quit without saving".
    skip_exit_autosave: bool,
    /// `NF_BENCH=<frames>` frame-time benchmark, when requested.
    bench: Option<bench::Bench>,
    /// `NF_FILM=<shot.json>` scripted recording, when requested.
    film: Option<film::Film>,
    /// A Mac Control-click is being passed on as a right click (see [`mac_control_click`]).
    mac_control_held: bool,
    /// The globe as laid out by this frame's UI, waiting to be drawn.
    globe_view: Option<GlobeView>,
    /// False in a `--safe-graphics` session, whatever the settings say.
    msaa_allowed: bool,
}

/// Most alert toasts shown at once in the war room.
const MAX_ALERT_TOASTS: usize = 4;
/// Most threat-board rows listed before "+N more".
const MAX_THREAT_ROWS: usize = 6;

/// How long an alert toast stays up (real seconds).
fn alert_toast_secs(level: AlertLevel) -> f32 {
    match level {
        AlertLevel::Critical => 24.0,
        AlertLevel::Warning => 14.0,
        AlertLevel::Info => 8.0,
    }
}

fn c32(c: [f32; 3], a: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0) as u8,
        (a.clamp(0.0, 1.0) * 255.0) as u8,
    )
}

/// Shipping-lane cargo (gold/day) mapped to a 0..1 ribbon volume (sqrt so
/// mid-sized trunks still read clearly next to the imperial arteries).
fn lane_volume(cargo_value: f32) -> f32 {
    (cargo_value.max(0.0) / 1.6).sqrt().min(1.0)
}

/// `Brest – Greenland – Newfoundland` for a trade trunk.
fn trunk_chain(c: &Campaign, t: &TradeTrunk) -> String {
    let name = |id: u32| c.cities.iter().find(|p| p.id == id).map_or("?", |p| p.name.as_str());
    std::iter::once(t.from_port_id)
        .chain(t.via_port_ids.iter().copied())
        .chain(std::iter::once(t.to_port_id))
        .map(name)
        .collect::<Vec<_>>()
        .join(" – ")
}

fn overland_trunk_chain(c: &Campaign, t: &OverlandTrunk) -> String {
    let name = |s: SiteRef| c.site_info(s).map_or_else(|| "?".to_string(), |x| x.3);
    std::iter::once(t.from)
        .chain(t.via.iter().copied())
        .chain(std::iter::once(t.to))
        .map(name)
        .collect::<Vec<_>>()
        .join(" – ")
}

/// Overland road/rail cargo (gold/day) mapped to a 0..1 ribbon volume.
fn road_volume(cargo_value: f32) -> f32 {
    (cargo_value.max(0.0) / 0.9).sqrt().min(1.0)
}

fn lighten(c: [f32; 3], t: f32) -> [f32; 3] {
    [c[0] + (1.0 - c[0]) * t, c[1] + (1.0 - c[1]) * t, c[2] + (1.0 - c[2]) * t]
}

fn fmt_latlon(lat: f32, lon: f32, decimals: usize) -> String {
    format!(
        "{:.*}°{} {:.*}°{}",
        decimals,
        lat.to_degrees().abs(),
        if lat >= 0.0 { "N" } else { "S" },
        decimals,
        lon.to_degrees().abs(),
        if lon >= 0.0 { "E" } else { "W" }
    )
}

const POSTURE_HOLD: Color32 = Color32::from_rgb(122, 204, 250);
const POSTURE_ENGAGE: Color32 = Color32::from_rgb(255, 132, 74);

fn posture_color(p: UnitPosture) -> Color32 {
    match p {
        UnitPosture::Hold => POSTURE_HOLD,
        UnitPosture::Engage => POSTURE_ENGAGE,
    }
}

/// Draw the standing-posture vector icon (`Hold`: blue heater shield, `Engage`: orange crossed swords).
/// When `medallion` is true, wraps the glyph in a dark circular pip rimmed by posture color.
fn paint_posture_icon(painter: &egui::Painter, center: Pos2, radius: f32, posture: UnitPosture, medallion: bool) {
    let col = posture_color(posture);
    if medallion {
        painter.circle_filled(center, radius + 0.9, Color32::from_rgba_unmultiplied(8, 12, 18, 215));
        painter.circle(
            center,
            radius,
            Color32::from_rgba_unmultiplied(16, 22, 32, 245),
            Stroke::new(1.25_f32, col),
        );
    }
    let s = radius * if medallion { 0.56 } else { 0.80 };
    match posture {
        UnitPosture::Hold => {
            let shield = vec![
                center + egui::vec2(-0.88 * s, -0.92 * s),
                center + egui::vec2(0.88 * s, -0.92 * s),
                center + egui::vec2(0.88 * s, 0.05 * s),
                center + egui::vec2(0.0, 1.05 * s),
                center + egui::vec2(-0.88 * s, 0.05 * s),
            ];
            painter.add(egui::Shape::convex_polygon(
                shield,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 225),
                Stroke::new((radius * 0.14).max(0.85), Color32::from_rgb(230, 246, 255)),
            ));
            painter.line_segment(
                [center + egui::vec2(0.0, -0.72 * s), center + egui::vec2(0.0, 0.78 * s)],
                Stroke::new((radius * 0.14).max(0.85), Color32::from_rgba_unmultiplied(14, 30, 48, 155)),
            );
        }
        UnitPosture::Engage => {
            let blade_w = (radius * 0.24).max(1.2);
            let guard_w = (radius * 0.20).max(1.05);
            let blade_col = Color32::from_rgb(255, 234, 216);
            painter.line_segment(
                [center + egui::vec2(-0.92 * s, 0.92 * s), center + egui::vec2(0.95 * s, -0.95 * s)],
                Stroke::new(blade_w, blade_col),
            );
            painter.line_segment(
                [center + egui::vec2(0.92 * s, 0.92 * s), center + egui::vec2(-0.95 * s, -0.95 * s)],
                Stroke::new(blade_w, blade_col),
            );
            painter.line_segment(
                [center + egui::vec2(-0.88 * s, 0.14 * s), center + egui::vec2(-0.14 * s, 0.88 * s)],
                Stroke::new(guard_w, col),
            );
            painter.line_segment(
                [center + egui::vec2(0.88 * s, 0.14 * s), center + egui::vec2(0.14 * s, 0.88 * s)],
                Stroke::new(guard_w, col),
            );
        }
    }
}

/// Compact clickable posture toggle pill with the matching map-badge vector icon.
fn posture_toggle_button(ui: &mut egui::Ui, posture: UnitPosture, active: bool, tip: &str) -> egui::Response {
    let col = posture_color(posture);
    let label = posture.label();
    let scale = ui
        .style()
        .text_styles
        .get(&egui::TextStyle::Body)
        .map_or(1.0, |f| (f.size / 12.5).clamp(0.8, 1.8));
    let font = FontId::proportional(11.5 * scale);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font, if active { Color32::WHITE } else { TEXT_BODY });
    let icon_d = 12.0;
    let pad_x = 6.0;
    let gap = 4.5;
    let height = (galley.size().y + 6.0).max(19.0);
    let size = egui::vec2(pad_x * 2.0 + icon_d + gap + galley.size().x, height);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let hovered = resp.hovered();
        let fill = if active {
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 52)
        } else if hovered {
            Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 24)
        } else {
            Color32::from_rgba_unmultiplied(24, 32, 46, 175)
        };
        let stroke = if active {
            Stroke::new(1.2_f32, col)
        } else if hovered {
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 150))
        } else {
            Stroke::new(1.0_f32, EDGE_DIM)
        };
        let p = ui.painter();
        p.rect(rect, egui::Rounding::same(4.0), fill, stroke);
        let icon_center = Pos2::new(rect.left() + pad_x + icon_d * 0.5, rect.center().y);
        paint_posture_icon(p, icon_center, 5.2, posture, false);
        let text_pos = Pos2::new(rect.left() + pad_x + icon_d + gap, rect.center().y - galley.size().y * 0.5);
        p.galley(text_pos, galley, if active { Color32::WHITE } else { TEXT_BODY });
    }
    resp.on_hover_text(tip)
}

impl App {
    fn new(
        cc: &eframe::CreationContext<'_>,
        world: ContinuumWorld,
        visual: Option<VisualAtlas>,
        load: Option<PathBuf>,
        safe_graphics_fallback: bool,
    ) -> Result<Self, String> {
        let gl = cc.gl.as_ref().ok_or("eframe glow context missing")?;
        let gl_driver = gl_driver_summary(gl);
        eprintln!("GPU: {gl_driver}");
        let sim = GpuFieldSim::new(gl, &world)?;
        // The 4K atlas lives on the GPU only; the CPU copy is dropped here.
        let globe = ContinuumGlobeRenderer::new(gl, &world, visual.as_ref())?;
        drop(visual);
        platform::gl_boot_sentinel_clear();
        let era = Era::Ancient;
        let theater = THEATERS[0].to_string();
        let start_menu = StartMenuState::new(era);
        let init_cam = start_menu.current_scenario().camera;
        let mut camera = Camera::default();
        camera.lat = init_cam.0.to_radians().clamp(-1.48, 1.48);
        camera.lon = init_cam.1.to_radians();
        camera.distance = init_cam.2;
        let campaign = Campaign::new_for_player(&world, era, &theater, 0);
        let mut settings = Settings::load();
        // `NF_FONT_SCALE=1.4`: check a layout at another text size without touching the saved settings.
        if let Some(v) = std::env::var("NF_FONT_SCALE").ok().and_then(|v| v.parse().ok()) {
            settings.ui_font_scale = v;
            settings.sanitize();
        }
        theme::install(&cc.egui_ctx, &settings);
        let mut hud = HudState::default();
        hud.outliner_open = settings.show_outliner;
        hud.ticker_open = settings.show_event_ticker;
        let overlays = Overlays {
            sea: settings.show_sea_overlay,
            lanes: settings.show_shipping_lanes,
            roads: settings.show_roads,
            rivers: settings.show_rivers,
            coasts: settings.show_coasts,
            borders: settings.show_borders,
            ref_cities: settings.show_place_names,
        };
        let music = start_music(settings.music_volume, settings.music_muted);
        let sfx = start_sfx(settings.sfx_volume, settings.sfx_muted);
        let force_tutorial = std::env::var("NF_TUTORIAL").is_ok_and(|v| !v.is_empty() && v != "0");
        let tutorial = TutorialState::for_new_campaign(
            !force_tutorial && (settings.tutorial_completed || platform::is_automated_run()),
        );
        let applied_ui_font_scale = settings.ui_font_scale;
        let applied_ui_scale = settings.ui_scale;
        let applied_display_mode = settings.display_mode;
        let telemetry_enabled = resolve_telemetry_enabled(&settings);
        Ok(Self {
            world,
            gpu: Arc::new(Mutex::new(Gpu { sim, globe })),
            screen: Screen::Start,
            start_menu,
            campaign,
            snapshot: FieldSnapshot::new(),
            alert_tracker: AlertTracker::new(),
            cmd_seq: 0,
            sim_clock: FixedStepClock::default(),
            net: NetSession::Offline,
            mp: MpUiState::default(),
            camera,
            era,
            theater,
            player_idx: 0,
            paused: true,
            speed: 1.0,
            tool: Tool::Command,
            selection: Selection::None,
            box_select: None,
            last_click: None,
            overlays,
            hud,
            hover: None,
            toast: None,
            start: Instant::now(),
            last_frame: Instant::now(),
            since_readback: 0.0,
            since_sources: 0.0,
            since_ribbons: 0.0,
            needs_warmup: true,
            bloom_left: 0,
            sources_dirty: true,
            ribbons_dirty: true,
            roads_ribbon_dirty: true,
            lanes_ribbon_dirty: true,
            paths_dirty: true,
            vision_dirty: true,
            last_substeps: 0,
            frame_time: 1.0 / 60.0,
            demo_hover: std::env::var("NF_HOVER").ok().and_then(|v| {
                let (x, y) = v.split_once(',')?;
                Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
            }),
            autoshot: std::env::var("NF_SCREENSHOT").ok().map(|p| {
                let after = std::env::var("NF_SCREENSHOT_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0);
                (PathBuf::from(p), after, false)
            }),
            recorder: None,
            telemetry_enabled,
            last_state_day: 0.0,
            last_state_write: Instant::now(),
            prev_paused: true,
            prev_speed: 1.0,
            pending_report: None,
            pending_seed: None,
            debug: std::env::var("NF_DEBUG").is_ok_and(|v| !v.is_empty() && v != "0"),
            probe: None,
            since_probe: 0.0,
            gpu_ms: 0.0,
            auto_report: std::env::var("NF_AUTO_REPORT").ok().and_then(|v| v.parse().ok()).map(|t| (t, false)),
            music,
            sfx,
            sfx_prev_techs: 0,
            sfx_prev_proposals: 0,
            sfx_prev_pulses: 0,
            tutorial,
            guided_tutorial: GuidedTutorial::inactive(),
            tactics_drill: TacticsDrillState::inactive(),
            prev_tool: Tool::Command,
            settings,
            applied_ui_font_scale,
            applied_ui_scale,
            applied_display_mode,
            last_autosave_day: 0.0,
            last_saved_day: 0.0,
            autosave_worker: None,
            pending_leave: None,
            allow_close: false,
            gl_driver,
            skip_exit_autosave: false,
            bench: bench::Bench::from_env(),
            film: film::Film::from_env(),
            mac_control_held: false,
            globe_view: None,
            msaa_allowed: !safe_graphics_requested(),
        })
        .map(|mut app: Self| {
            if safe_graphics_fallback {
                app.settings.globe_msaa = false;
                app.persist_settings();
                app.set_toast(
                    "Started in safe graphics mode (MSAA off) after a previous graphics error.",
                    false,
                );
            }
            let force_start_screen = std::env::var("NF_START_SCREEN").is_ok_and(|v| !v.is_empty() && v != "0");
            let env_speed = std::env::var("NF_SPEED").ok().and_then(|v| v.parse::<f32>().ok());
            if let Some(s) = env_speed {
                app.speed = s;
            }
            if let Some(era) = std::env::var("NF_ERA").ok().and_then(|v| Era::ALL.into_iter().find(|e| format!("{e:?}").eq_ignore_ascii_case(&v))) {
                app.era = era;
                app.start_menu.era = era;
            }
            let env_drill = std::env::var("NF_TUTORIAL_DRILL")
                .ok()
                .and_then(|v| TacticsDrill::from_slug_or_num(&v));
            let env_theater = std::env::var("NF_THEATER")
                .ok()
                .and_then(|v| THEATERS.into_iter().find(|t| t.eq_ignore_ascii_case(&v)));
            if let Some(d) = env_drill {
                if let Some(idx) = app.start_menu.scenarios.iter().position(|s| s.is_tutorial) {
                    app.start_menu.scenario_idx = idx;
                }
                app.start_menu.tutorial_lesson = TutorialLesson::Tactics(d);
                app.start_menu.era = Era::Napoleonic;
                app.theater = d.theater_id().to_string();
            } else if let Some(t) = env_theater {
                if let Some(idx) = app.start_menu.scenarios.iter().position(|s| s.id == t) {
                    app.start_menu.scenario_idx = idx;
                }
                app.theater = t.to_string();
            }
            let env_nation = std::env::var("NF_NATION").ok().and_then(|v| {
                let s = app.start_menu.current_scenario();
                s.nations
                    .iter()
                    .find(|n| n.name.eq_ignore_ascii_case(&v))
                    .map(|n| n.index)
            });
            if let Some(nidx) = env_nation {
                app.start_menu.nation_idx = nidx;
                app.player_idx = nidx;
            }

            let env_observer = std::env::var("NF_OBSERVER").is_ok_and(|v| !v.is_empty() && v != "0");
            if env_observer {
                app.start_menu.observer = true;
            }
            let direct_play = load.is_some()
                || (!force_start_screen
                    && (app.autoshot.is_some()
                        || app.auto_report.is_some()
                        || env_drill.is_some()
                        || env_theater.is_some()
                        || env_nation.is_some()
                        || env_observer
                        || std::env::var("NF_DEMO_SUMMARY").is_ok()));

            if direct_play {
                let t = app.theater.clone();
                if env_observer {
                    app.start_observer_campaign(&t);
                    if let Some(s) = env_speed {
                        app.speed = s;
                    }
                } else {
                    let pidx = app.player_idx;
                    app.start_campaign_as(&t, pidx);
                    // Preserve headless screenshot runs that explicitly pass NF_SPEED to advance time.
                    if app.autoshot.is_some() && env_speed.is_some() {
                        app.paused = false;
                    }
                }
            } else {
                app.screen = Screen::Start;
                let s_info = app.start_menu.active_scenario_info();
                let s_id = s_info.id;
                let s_cam = s_info.camera;
                app.campaign = Campaign::new_for_player(&app.world, app.start_menu.era, s_id, app.start_menu.nation_idx);
                if env_nation.is_some() {
                    if let Some(n) = app.start_menu.current_nation() {
                        app.camera.lat = n.capital_lat_deg.to_radians().clamp(-1.48, 1.48);
                        app.camera.lon = n.capital_lon_deg.to_radians();
                        app.camera.distance = s_cam.2.min(2.05);
                    }
                } else {
                    app.camera.lat = s_cam.0.to_radians().clamp(-1.48, 1.48);
                    app.camera.lon = s_cam.1.to_radians();
                    app.camera.distance = s_cam.2;
                }
                app.needs_warmup = true;
                app.ribbons_dirty = true;
            }

            if let Ok(arena_bind) = std::env::var("NF_ARENA_BIND") {
                let bind = arena_bind.trim();
                if !bind.is_empty() {
                    let expected = std::env::var("NF_ARENA_PLAYERS")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok());
                    let pulse_days = std::env::var("NF_ARENA_PULSE_DAYS")
                        .ok()
                        .and_then(|v| v.trim().parse::<f64>().ok())
                        .filter(|&d| d > 0.0);
                    let autosave_dir = match std::env::var("NF_ARENA_AUTOSAVE_DIR") {
                        Ok(v) => {
                            let t = v.trim();
                            if t.is_empty() || t.eq_ignore_ascii_case("none") || t == "0" {
                                None
                            } else {
                                Some(PathBuf::from(t))
                            }
                        }
                        Err(_) => Some(PathBuf::from("runs/arena/autosave")),
                    };
                    let arena_load = std::env::var("NF_ARENA_LOAD")
                        .ok()
                        .map(|v| v.trim().to_string())
                        .filter(|v| !v.is_empty())
                        .map(PathBuf::from);
                    app.start_arena_spectator_host(
                        bind,
                        expected,
                        pulse_days,
                        env_speed.unwrap_or(2.0),
                        autosave_dir,
                        arena_load.as_deref(),
                    );
                }
            }
            if let Some(path) = load {
                if let Err(e) = app.load_from(&path) {
                    eprintln!("--load {}: {e}", path.display());
                    app.set_toast(format!("Load failed: {e}"), false);
                }
            }
            if std::env::var("NF_OPEN_TECH").is_ok() {
                app.hud.tech_open = true;
            }
            if let Ok(stage_str) = std::env::var("NF_TUTORIAL_STAGE") {
                if let Ok(n) = stage_str.trim().parse::<usize>() {
                    if n >= 1 && n <= GUIDED_STAGES.len() && app.guided_tutorial.active {
                        app.guided_tutorial.go_to(n - 1);
                        app.campaign.set_tutorial_peace_guard(app.guided_tutorial.should_peace_guard());
                    }
                }
            }
            if std::env::var("NF_SELECT_ARMY").is_ok() {
                let me = app.player();
                if let Some(a) = app.campaign.armies.iter().find(|a| a.owner == me) {
                    app.selection = Selection::Army(a.id);
                }
            }
            if std::env::var("NF_SELECT_ARMIES").is_ok() {
                let me = app.player();
                let ids: Vec<PursuitTarget> = app
                    .campaign
                    .armies
                    .iter()
                    .filter(|a| a.owner == me)
                    .map(|a| PursuitTarget::Army(a.id))
                    .collect();
                app.selection = Selection::from_units(ids);
            }
            if std::env::var("NF_SELECT_CITY").is_ok() {
                let me = app.player();
                if let Some(c) = app.campaign.cities.iter().find(|c| c.owner == me && c.is_capital) {
                    app.selection = Selection::City(c.id);
                }
            }
            if let Ok(tab) = std::env::var("NF_LEDGER") {
                app.hud.ledger_open = true;
                app.hud.ledger_tab = match tab.trim().to_ascii_lowercase().as_str() {
                    "diplomacy" => LedgerTab::Diplomacy,
                    "relations" => LedgerTab::Relations,
                    "cities" => LedgerTab::Cities,
                    "trade" => LedgerTab::Trade,
                    "chronicle" => LedgerTab::Chronicle,
                    _ => LedgerTab::Powers,
                };
            }
            if let Some(n) = std::env::var("NF_TOOL").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
                let tools = [Tool::Command, Tool::FoundCity, Tool::RaiseArmy, Tool::BuildFleet, Tool::RaiseScout, Tool::BuildRoad];
                app.tool = tools[n.clamp(1, 6) - 1];
            }
            app.hud.settings_open = std::env::var("NF_SETTINGS").is_ok();
            app.hud.help_open = std::env::var("NF_HELP").is_ok();
            app.hud.credits_open = std::env::var("NF_CREDITS").is_ok();
            if std::env::var("NF_DIPLOMACY").is_ok() {
                app.hud.ledger_open = true;
                app.hud.ledger_tab = LedgerTab::Diplomacy;
            }
            if let Some((la, lo)) = std::env::var("NF_DEMO_SCOUT").ok().and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.trim().parse::<f32>().ok()?.to_radians(), b.trim().parse::<f32>().ok()?.to_radians()))
            }) {
                if let Some(id) = app.campaign.place_scout(&app.world, app.player(), la, lo) {
                    app.selection = Selection::Scout(id);
                }
            }
            // `NF_DEMO_TABLE=lobby|play`: host a loopback table, for captures of the
            // multiplayer panels. `NF_START_PAGE=saves|online` opens a start-screen page.
            if let Ok(what) = std::env::var("NF_DEMO_TABLE") {
                app.demo_table(&what);
            }
            match std::env::var("NF_START_PAGE").as_deref() {
                Ok("saves") => {
                    app.start_menu.load_open = true;
                    app.start_menu.cached_saves = telemetry::list_saves();
                }
                Ok("online") => app.mp.panel_open = true,
                _ => {}
            }
            // `NF_DEMO_STAKES=treaty|city|claim|army`: stage a war with an occupied
            // city, a routed army and a supremacy bid, then open that panel.
            if let Ok(what) = std::env::var("NF_DEMO_STAKES") {
                app.demo_stakes(what.trim());
            }
            // `NF_CAMERA=lat,lon,dist` (degrees, distance from globe centre):
            // preset the view, e.g. for close-up screenshots.
            if let Ok(v) = std::env::var("NF_CAMERA") {
                let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if f.len() >= 2 {
                    app.camera.lat = f[0].to_radians().clamp(-1.48, 1.48);
                    app.camera.lon = f[1].to_radians();
                }
                if let Some(&d) = f.get(2) {
                    app.camera.distance = d.clamp(1.0 + natural_frontiers::continuum_globe::MIN_CAMERA_ALT, 3.8);
                }
            }
            if let Ok(tab_arg) = std::env::var("NF_DEMO_SUMMARY") {
                if app.campaign.game_over.is_none() && !app.campaign.awaiting_capital {
                    app.campaign.resign();
                }
                app.hud.summary.open = true;
                app.hud.summary.auto_opened_for_game_over = true;
                app.hud.summary.tab = match tab_arg.trim().to_ascii_lowercase().as_str() {
                    "timeline" => summary_ui::SummaryTab::Timeline,
                    "military" => summary_ui::SummaryTab::Military,
                    "economy" => summary_ui::SummaryTab::Economy,
                    "tech" | "technology" => summary_ui::SummaryTab::Technology,
                    "chronicle" => summary_ui::SummaryTab::Chronicle,
                    _ => summary_ui::SummaryTab::Overview,
                };
            }
            app.prev_paused = app.paused;
            app.prev_speed = app.speed;
            app
        })
    }

    // ---- Telemetry, save / load, bug reports --------------------------------

    /// Start a fresh `runs/<stamp>_<theater>/` session (unless disabled).
    fn start_session(&mut self) {
        self.recorder = None;
        if !self.telemetry_enabled {
            return;
        }
        match SessionRecorder::start(&self.theater) {
            Ok(rec) => {
                self.recorder = Some(rec);
                let (era, theater) = (self.era, self.theater.clone());
                let nation = self.campaign.player().map(|p| p.name.clone());
                self.log_event("campaign_start", json!({ "theater": theater, "era": era, "nation": nation }));
            }
            Err(e) => {
                eprintln!("telemetry disabled: {e}");
                self.set_toast(format!("Telemetry disabled: {e}"), false);
            }
        }
        self.last_state_day = self.campaign.sim_days;
        self.last_state_write = Instant::now();
    }

    fn log_event(&mut self, kind: &str, data: serde_json::Value) {
        let day = self.campaign.sim_days as f32;
        if let Some(rec) = self.recorder.as_mut() {
            rec.log_event(day, kind, data);
        }
    }

    /// Log a player click / order / build attempt with its exact outcome.
    fn log_action(&mut self, action: &str, at: Option<(f32, f32)>, result: &Result<String, String>) {
        let (ok, msg) = match result {
            Ok(m) => (true, m.as_str()),
            Err(e) => (false, e.as_str()),
        };
        let (lat_deg, lon_deg) = at.map_or((None, None), |(a, b)| (Some(a.to_degrees()), Some(b.to_degrees())));
        let data = json!({
            "action": action,
            "ok": ok,
            "message": if ok { Some(msg) } else { None },
            "error": if ok { None } else { Some(msg) },
            "lat_deg": lat_deg,
            "lon_deg": lon_deg,
            "tool": format!("{:?}", self.tool),
            "selection": format!("{:?}", self.selection),
        });
        self.log_event("player_action", data);
    }

    fn flush_campaign_log(&mut self) {
        if let Some(rec) = self.recorder.as_mut() {
            rec.flush_campaign_log(&self.campaign);
        }
    }

    /// Everything a repro needs, frozen now.
    fn save_state(&self) -> SaveState {
        SaveState {
            version: telemetry::SAVE_VERSION,
            saved_at_unix: telemetry::unix_now(),
            theater: self.theater.clone(),
            era: self.era,
            camera: SavedCamera {
                lat_rad: self.camera.lat,
                lon_rad: self.camera.lon,
                distance: self.camera.distance,
            },
            paused: self.paused,
            speed: self.speed,
            selection: format!("{:?}", self.selection),
            hover_deg: self.hover.map(|(a, b)| (a.to_degrees(), b.to_degrees())),
            fps: 1.0 / self.frame_time.max(1e-3),
            last_substeps: self.last_substeps,
            player_slots: match &self.net {
                NetSession::Host(h) => h.player_slots(),
                _ => Vec::new(),
            },
            guided_tutorial: self.campaign.is_tutorial().then(|| self.guided_tutorial.clone()),
            tactics_drill: self.campaign.is_tactics_drill().then(|| self.tactics_drill.clone()),
            campaign: self.campaign.clone(),
        }
    }

    /// Queue an asynchronous atomic refresh of `runs/<session>/state.json`.
    fn write_live_state_async(&mut self) {
        self.last_state_day = self.campaign.sim_days;
        self.last_state_write = Instant::now();
        if self.recorder.is_none() {
            return;
        }
        self.flush_campaign_log();
        let state = self.save_state();
        if let Some(rec) = self.recorder.as_mut() {
            rec.write_live_state_async(state);
        }
    }

    /// Synchronously flush any background writer and atomically write `runs/<session>/state.json` (on exit).
    fn write_live_state(&mut self) {
        self.last_state_day = self.campaign.sim_days;
        self.last_state_write = Instant::now();
        if self.recorder.is_none() {
            return;
        }
        self.flush_campaign_log();
        let state = self.save_state();
        if let Some(rec) = self.recorder.as_mut() {
            rec.flush_live_writer();
            if let Err(e) = rec.write_live_state(&state) {
                eprintln!("live state: {e}");
                self.set_toast(format!("state.json write failed: {e}"), false);
            }
        }
    }

    fn save_now(&mut self) {
        let path = telemetry::default_save_path(&self.theater, self.campaign.sim_days);
        let state = self.save_state();
        match telemetry::save_game(&path, &state, Some(&self.snapshot)) {
            Ok(()) => {
                self.last_saved_day = self.campaign.sim_days;
                self.log_event("save", json!({ "path": path.display().to_string() }));
                self.set_toast(format!("Saved: {}", path.display()), true);
            }
            Err(e) => {
                self.log_event("save_failed", json!({ "path": path.display().to_string(), "error": e }));
                self.set_toast(format!("Save failed: {e}"), false);
            }
        }
    }

    fn flush_autosave_worker(&mut self) {
        if let Some(h) = self.autosave_worker.take() {
            let _ = h.join();
        }
    }

    /// Synchronous rolling autosave (`autosave_1..3.json` + `.field`) used on
    /// exit or explicit "Save & Quit".
    fn autosave_now(&mut self) -> Result<PathBuf, String> {
        self.flush_autosave_worker();
        let state = self.save_state();
        let res = telemetry::write_rolling_autosave(&state, Some(&self.snapshot));
        if let Ok(ref path) = res {
            self.last_autosave_day = self.campaign.sim_days;
            self.last_saved_day = self.campaign.sim_days;
            self.log_event("autosave", json!({ "path": path.display().to_string() }));
        }
        res
    }

    /// Non-blocking periodic rolling autosave so gameplay never hitches.
    fn autosave_async(&mut self) {
        if let Some(h) = self.autosave_worker.as_ref() {
            if !h.is_finished() {
                return;
            }
            self.flush_autosave_worker();
        }
        let state = self.save_state();
        let snap = self.snapshot.clone();
        self.last_autosave_day = self.campaign.sim_days;
        self.last_saved_day = self.campaign.sim_days;
        match std::thread::Builder::new().name("nf-autosave".into()).spawn(move || {
            if let Err(e) = telemetry::write_rolling_autosave(&state, Some(&snap)) {
                eprintln!("autosave failed: {e}");
            }
        }) {
            Ok(h) => self.autosave_worker = Some(h),
            Err(e) => eprintln!("autosave spawn failed: {e}"),
        }
    }

    /// True when the player is in an active playable campaign with progress
    /// beyond the last manual or automatic save.
    fn has_unsaved_campaign(&self) -> bool {
        self.screen == Screen::Playing
            && !self.is_observer()
            && !self.campaign.awaiting_capital
            && self.campaign.game_over.is_none()
            && !matches!(self.net, NetSession::Client(_))
            && self.campaign.sim_days > self.last_saved_day + 0.05
            && !platform::is_automated_run()
    }

    /// Request returning to the start screen or quitting the app, prompting if
    /// an active campaign has unsaved progress.
    pub(crate) fn request_leave(&mut self, ctx: &egui::Context, action: LeaveAction) {
        if self.has_unsaved_campaign() {
            self.paused = true;
            self.pending_leave = Some(action);
            return;
        }
        self.execute_leave(ctx, action, false);
    }

    fn execute_leave(&mut self, ctx: &egui::Context, action: LeaveAction, save_first: bool) {
        self.pending_leave = None;
        if save_first {
            if let Err(e) = self.autosave_now() {
                self.set_toast(format!("Autosave failed: {e}"), false);
                return;
            }
        }
        match action {
            LeaveAction::StartScreen => {
                self.open_start_screen();
            }
            LeaveAction::Quit => {
                self.skip_exit_autosave = !save_first;
                self.allow_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    fn leave_confirm_window(&mut self, ctx: &egui::Context) {
        let Some(action) = self.pending_leave else { return };
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let w = (420.0 * s).min(ctx.screen_rect().width() - 64.0);
        let title = match action {
            LeaveAction::Quit => "Quit Natural Frontiers?",
            LeaveAction::StartScreen => "Return to start screen?",
        };
        let save_lbl = match action {
            LeaveAction::Quit => "Save & Quit",
            LeaveAction::StartScreen => "Save & Return",
        };
        let discard_lbl = match action {
            LeaveAction::Quit => "Quit without saving",
            LeaveAction::StartScreen => "Leave without saving",
        };
        let mut choice: Option<Option<bool>> = None; // None = open, Some(None) = cancel, Some(Some(save))
        modal("leave_confirm_window").show(ctx, |ui| {
            ui.set_width(w);
            if modal_header(ui, icon::SIGN_OUT, title, None) {
                choice = Some(None);
            }
            let day = self.campaign.sim_days.floor() as u64;
            ui.label(
                RichText::new(format!(
                    "You have unsaved progress in {} (Day {day}). Saving updates Autosave Slot 1.",
                    self.theater
                ))
                .color(TEXT_BODY),
            );
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if ui.add(tinted_button(save_lbl, BRASS)).clicked() {
                    choice = Some(Some(true));
                }
                if ui.add(tinted_button(discard_lbl, WARN)).clicked() {
                    choice = Some(Some(false));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(option_button("Cancel", false)).clicked() {
                        choice = Some(None);
                    }
                });
            });
        });
        match choice {
            Some(None) => self.pending_leave = None,
            Some(Some(save_first)) => self.execute_leave(ctx, action, save_first),
            None => {}
        }
    }

    /// Non-blocking 5-step field guide shown on a player's first campaign (or replayed from Settings).
    fn tutorial_card(&mut self, ctx: &egui::Context) {
        if !self.tutorial.active
            || self.is_observer()
            || self.campaign.awaiting_capital
            || self.hud.summary.open
            || self.pending_leave.is_some()
        {
            return;
        }
        // Observe live HUD/selection goals organically without extra wiring across panels.
        match self.selection {
            Selection::Fleet(_) => self.tutorial.record(TutorialEvent::SelectedSiteOrFleet),
            Selection::City(id) => {
                if self.campaign.cities.iter().any(|c| c.id == id && c.is_port()) {
                    self.tutorial.record(TutorialEvent::SelectedSiteOrFleet);
                }
            }
            _ => {}
        }
        if self.hud.tech_open || (self.hud.ledger_open && self.hud.ledger_tab == LedgerTab::Diplomacy) {
            self.tutorial.record(TutorialEvent::OpenedDiplomacyOrTech);
        }

        let Some(step) = self.tutorial.current() else { return };
        let s = self.settings.ui_font_scale.clamp(0.85, 1.45);
        let screen = ctx.screen_rect();
        let w = (390.0 * s).min(screen.width() - 40.0);
        let y = (self.hud.top_stack_y + 4.0).max(58.0 * s);
        let mut do_prev = false;
        let mut do_next = false;
        let mut do_skip = false;

        egui::Area::new(egui::Id::new("field_guide_card"))
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, y))
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(CARD_BG)
                    .stroke(Stroke::new(1.2_f32, if self.tutorial.goal_met { GOOD } else { BRASS }))
                    .rounding(8.0)
                    .inner_margin(egui::Margin::symmetric(14.0, 11.0))
                    .show(ui, |ui| {
                        ui.set_width(w);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(iconed(
                                    icon::BOOK_OPEN_TEXT,
                                    &format!("FIELD GUIDE  ·  {} / {}", self.tutorial.step + 1, self.tutorial.total_steps()),
                                ))
                                .small()
                                .bold()
                                .color(BRASS),
                            );
                            if self.tutorial.goal_met {
                                ui.label(RichText::new(iconed(icon::CHECK_CIRCLE, "Done")).small().bold().color(GOOD));
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.add(egui::Button::new(RichText::new("Skip").small().color(TEXT_DIM)).frame(false)).clicked() {
                                    do_skip = true;
                                }
                            });
                        });
                        ui.add_space(3.0);
                        ui.label(RichText::new(step.title).font(font_display(16.5 * s)).color(TEXT_HEAD));
                        ui.add_space(3.0);
                        ui.label(RichText::new(step.body).color(TEXT_BODY));
                        ui.add_space(5.0);
                        well_frame(egui::Margin::symmetric(9.0, 6.0)).show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            let col = if self.tutorial.goal_met { GOOD } else { BRASS_BRIGHT };
                            ui.label(RichText::new(step.hint).small().color(col));
                        });
                        ui.add_space(7.0);
                        ui.horizontal(|ui| {
                            if self.tutorial.step > 0 && ui.add(option_button("Back", false)).clicked() {
                                do_prev = true;
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let next_lbl = if self.tutorial.is_last() { "Finish" } else { "Next" };
                                let tint = if self.tutorial.goal_met || self.tutorial.is_last() { GOOD } else { BRASS };
                                if ui.add(tinted_button(next_lbl, tint)).clicked() {
                                    do_next = true;
                                }
                            });
                        });
                    });
            });

        if do_prev {
            self.play_sfx(SfxCue::UiTab);
            self.tutorial.prev();
        } else if do_next {
            self.play_sfx(SfxCue::UiClick);
            if self.tutorial.next() {
                self.settings.tutorial_completed = true;
                self.persist_settings();
                self.set_toast("Field guide complete — replay anytime from Settings.", true);
            }
        } else if do_skip {
            self.play_sfx(SfxCue::UiClick);
            self.tutorial.dismiss();
            self.settings.tutorial_completed = true;
            self.persist_settings();
        }
    }

    // ---- 10-stage Interactive Tutorial Scenario ("Tutorial") ---------------

    fn record_guided(&mut self, ev: GuidedEvent) {
        if !self.guided_tutorial.active {
            return;
        }
        let was_done = self.guided_tutorial.stage_complete();
        if self.guided_tutorial.record(ev) {
            if !was_done && self.guided_tutorial.stage_complete() {
                self.play_sfx(SfxCue::TreatySeal);
            } else {
                self.play_sfx(SfxCue::UiTab);
            }
        }
    }

    fn record_guided_command(&mut self, action: &CommandAction) {
        if !self.guided_tutorial.active {
            return;
        }
        match action {
            CommandAction::OrderArmy { append, .. } => {
                self.record_guided(GuidedEvent::OrderedArmy);
                if *append {
                    self.record_guided(GuidedEvent::QueuedWaypoint);
                }
            }
            CommandAction::HaltUnit { .. } => self.record_guided(GuidedEvent::HaltedUnit),
            CommandAction::RaiseArmy { .. } => self.record_guided(GuidedEvent::RaisedArmy),
            CommandAction::SplitArmy { .. } => self.record_guided(GuidedEvent::SplitArmy),
            CommandAction::SetUnitPosture { .. } => self.record_guided(GuidedEvent::ChangedPosture),
            CommandAction::MergeArmy { .. } | CommandAction::CombineArmies { .. } => {
                self.record_guided(GuidedEvent::MergedArmies);
            }
            CommandAction::FoundCity { .. } => self.record_guided(GuidedEvent::FoundedCity),
            CommandAction::BuildCityUpgrade { .. } => self.record_guided(GuidedEvent::BuiltCityUpgrade),
            CommandAction::BuildRoad { .. } => self.record_guided(GuidedEvent::BuiltRoad),
            CommandAction::OrderFleet { append, .. } => {
                self.record_guided(GuidedEvent::OrderedFleet);
                if *append {
                    self.record_guided(GuidedEvent::QueuedWaypoint);
                }
            }
            CommandAction::BuildFleet { .. } => self.record_guided(GuidedEvent::BuiltFleet),
            CommandAction::SetActiveTech { .. } => self.record_guided(GuidedEvent::PickedTech),
            CommandAction::SetResearchFunding { funding } if *funding != ResearchFunding::None => {
                self.record_guided(GuidedEvent::SetResearchFunding);
            }
            CommandAction::RaiseScout { .. } => self.record_guided(GuidedEvent::RaisedScout),
            CommandAction::OrderScout { append, .. } => {
                self.record_guided(GuidedEvent::OrderedScout);
                if *append {
                    self.record_guided(GuidedEvent::QueuedWaypoint);
                }
            }
            CommandAction::OrderPursue { unit, .. } => {
                match unit {
                    PursuitTarget::Scout(_) => self.record_guided(GuidedEvent::OrderedScout),
                    PursuitTarget::Army(_) => self.record_guided(GuidedEvent::OrderedArmy),
                    PursuitTarget::Fleet(_) => self.record_guided(GuidedEvent::OrderedFleet),
                }
                self.record_guided(GuidedEvent::EngagedOrBlockaded);
            }
            CommandAction::SendSubsidy { .. } => self.record_guided(GuidedEvent::SentSubsidy),
            CommandAction::ProposeAlliance { .. } | CommandAction::AcceptProposal { .. } => {
                let me = self.player();
                if !self.campaign.allies_of(me).is_empty() {
                    self.record_guided(GuidedEvent::ForgedAlliance);
                }
            }
            CommandAction::SetWarTarget { .. } => self.record_guided(GuidedEvent::SetWarTarget),
            CommandAction::DeclareWar { .. } => self.record_guided(GuidedEvent::DeclaredWar),
            CommandAction::OfferPeace { .. } | CommandAction::OfferTreaty { .. } => {
                self.record_guided(GuidedEvent::OfferedPeaceOrWon);
            }
            _ => {}
        }
    }

    /// Observe live selection, open windows, and campaign world milestones each frame
    /// so every tutorial objective checks off honestly and can never soft-lock.
    fn sync_guided_tutorial_from_state(&mut self) {
        if !self.guided_tutorial.active {
            self.prev_tool = self.tool;
            return;
        }
        if self.prev_tool != Tool::Command && self.tool == Tool::Command {
            self.record_guided(GuidedEvent::ReturnedToCommand);
        }
        self.prev_tool = self.tool;
        let me = self.player();
        // Ensure a player experimenting freely in earlier build stages never hits a gold wall
        // on Fleet (Stage 5), Scout (Stage 7), or Subsidy (Stage 8) objectives.
        let need_gold = match self.guided_tutorial.stage {
            2 if !self.guided_tutorial.objective_done(0) => Some((ARMY_MUSTER_START_GOLD + 25.0, 160.0)),
            3 if !self.guided_tutorial.stage_complete() => Some((self.campaign.city_price(me) + 20.0, 180.0)),
            4 if !self.guided_tutorial.objective_done(2) => Some((self.campaign.fleet_price(me) + 5.0, (self.campaign.fleet_price(me) + 60.0).max(160.0))),
            6 if !self.guided_tutorial.objective_done(0) => Some((SCOUT_COST + 5.0, 120.0)),
            7 if !self.guided_tutorial.objective_done(1) => Some((65.0, 150.0)),
            _ => None,
        };
        if let Some((min_g, target_g)) = need_gold {
            if self.campaign.grant_tutorial_stipend(me, min_g, target_g) {
                self.set_toast(format!("Tutorial stipend: treasury topped up to {target_g:.0}g for this stage."), true);
            }
        }
        // Selection & HUD observations.
        match &self.selection {
            Selection::Army(id) => {
                if self.campaign.army(*id).is_some_and(|a| a.owner == me) {
                    self.record_guided(GuidedEvent::SelectedOwnArmy);
                }
            }
            Selection::Group(units) => {
                if units.iter().any(|u| matches!(u, PursuitTarget::Army(id) if self.campaign.army(*id).is_some_and(|a| a.owner == me))) {
                    self.record_guided(GuidedEvent::SelectedOwnArmy);
                }
            }
            Selection::City(id) => {
                if self.campaign.city(*id).is_some_and(|c| c.owner == me && c.is_port()) {
                    self.record_guided(GuidedEvent::InspectedPort);
                }
            }
            _ => {}
        }
        if self.hud.tech_open {
            self.record_guided(GuidedEvent::OpenedResearch);
        }
        if self.hud.ledger_open {
            match self.hud.ledger_tab {
                LedgerTab::Diplomacy | LedgerTab::Relations => self.record_guided(GuidedEvent::OpenedDiplomacy),
                LedgerTab::Powers | LedgerTab::Trade | LedgerTab::Chronicle => self.record_guided(GuidedEvent::OpenedLedger),
                LedgerTab::Cities => {}
            }
        }

        // World state milestones (ensure progress survives save/load or early actions).
        let mut world_events: Vec<GuidedEvent> = Vec::new();
        {
            let c = &self.campaign;
            if c.armies.iter().filter(|a| a.owner == me).count() >= 2
                || c.armies.iter().any(|a| a.owner == me && a.is_mustering())
            {
                world_events.push(GuidedEvent::RaisedArmy);
            }
            if c.cities.iter().filter(|ci| ci.owner == me).count() >= 6 {
                world_events.push(GuidedEvent::FoundedCity);
            }
            if c.cities
                .iter()
                .any(|ci| ci.owner == me && (!ci.buildings.is_empty() || ci.building_in_progress.is_some()))
            {
                world_events.push(GuidedEvent::BuiltCityUpgrade);
            }
            if c.roads.iter().any(|r| r.owner == me) {
                world_events.push(GuidedEvent::BuiltRoad);
            }
            if c.fleets.iter().filter(|f| f.owner == me).count() >= 2 {
                world_events.push(GuidedEvent::BuiltFleet);
            }
            if c.polities
                .get(me)
                .is_some_and(|p| p.tech.funding != ResearchFunding::None)
            {
                world_events.push(GuidedEvent::SetResearchFunding);
            }
            if c.scouts.iter().any(|sc| sc.owner == me) {
                world_events.push(GuidedEvent::RaisedScout);
            }
            let spotted_rival = c.armies.iter().any(|a| a.owner != me && c.target_visible(PursuitTarget::Army(a.id)))
                || c.fleets.iter().any(|f| f.owner != me && c.target_visible(PursuitTarget::Fleet(f.id)))
                || c.scouts.iter().any(|sc| sc.owner != me && c.target_visible(PursuitTarget::Scout(sc.id)));
            if spotted_rival {
                world_events.push(GuidedEvent::SpottedRivalUnit);
            }
            if !c.allies_of(me).is_empty() {
                world_events.push(GuidedEvent::ForgedAlliance);
            }
            if c.polities.get(me).is_some_and(|p| p.stats.subsidies_sent > 0.0) {
                world_events.push(GuidedEvent::SentSubsidy);
            }
            if c.war_target_of(me).is_some() {
                world_events.push(GuidedEvent::SetWarTarget);
            }
            if !c.enemies_of(me).is_empty() {
                world_events.push(GuidedEvent::DeclaredWar);
            }
            let combat_or_blockade = c.armies.iter().any(|a| a.owner == me && a.in_combat)
                || c.fleets.iter().any(|f| f.owner == me && f.in_combat)
                || c.cities.iter().any(|ci| {
                    c.are_at_war(me, ci.owner)
                        && (ci.siege_by == Some(me) || ci.harbour.as_ref().is_some_and(|h| h.blockade > 0.05))
                })
                || c.polities
                    .get(me)
                    .is_some_and(|p| p.stats.kills_k > 0.1 || p.stats.cities_captured > 0 || p.stats.ports_captured > 0);
            if combat_or_blockade {
                world_events.push(GuidedEvent::EngagedOrBlockaded);
            }
            let captured = c.cities.iter().any(|ci| {
                ci.owner == me
                    && (ci.unrest > 0.01
                        || matches!(ci.name.as_str(), "Zaragoza" | "Barcelona" | "Madrid" | "Seville" | "Cadiz"))
            });
            if captured {
                world_events.push(GuidedEvent::CapturedCity);
            }
            let spain_gone = c.polities.get(2).is_some_and(|p| !p.alive);
            let has_truce_with_spain = c.polities.len() > 2 && c.truce_remaining(me, 2) > 0.5;
            if spain_gone || has_truce_with_spain || c.game_over.is_some() {
                world_events.push(GuidedEvent::OfferedPeaceOrWon);
            }
        }
        for ev in world_events {
            self.record_guided(ev);
        }
    }

    /// Resolve the current guided objective's (or active Tactics Drill's) globe beacon `(lat_rad, lon_rad, cam_dist, label)`.
    fn guided_beacon_coords(&self) -> Option<(f32, f32, f32, String)> {
        if self.tactics_drill.active {
            return self.drill_beacon_coords();
        }
        let target = self.guided_tutorial.active_beacon()?;
        let me = self.player();
        let c = &self.campaign;
        let own_army = || c.armies.iter().find(|a| a.owner == me).map(|a| (a.lat, a.lon, 1.55, a.name.clone()));
        let own_city = |name: &str| c.cities.iter().find(|ci| ci.owner == me && ci.name == name);
        match target {
            BeaconTarget::Coords {
                lat_deg,
                lon_deg,
                dist,
                label,
            } => Some((lat_deg.to_radians(), lon_deg.to_radians(), dist, label.to_string())),
            BeaconTarget::OwnArmy => own_army(),
            BeaconTarget::OwnCity(name) => own_city(name).map(|ci| (ci.lat, ci.lon, 1.55, ci.name.clone())),
            BeaconTarget::RoadBetween(a, b) => {
                let begun = own_city(a).is_some_and(|ci| self.hud.road_from == Some(SiteRef::City(ci.id)));
                own_city(if begun { b } else { a }).map(|ci| (ci.lat, ci.lon, 1.55, ci.name.clone()))
            }
            BeaconTarget::Order {
                unit,
                lat_deg,
                lon_deg,
                label,
            } => {
                let selected = self.selection.units().into_iter().any(|u| {
                    let kind = match u {
                        PursuitTarget::Army(_) => GuidedUnit::Army,
                        PursuitTarget::Fleet(_) => GuidedUnit::Fleet,
                        PursuitTarget::Scout(_) => GuidedUnit::Scout,
                    };
                    kind == unit && c.target_info(u).is_some_and(|i| i.0 == me)
                });
                if selected {
                    return Some((lat_deg.to_radians(), lon_deg.to_radians(), 1.55, label.to_string()));
                }
                match unit {
                    GuidedUnit::Army => own_army(),
                    GuidedUnit::Fleet => c.fleets.iter().find(|f| f.owner == me).map(|f| (f.lat, f.lon, 1.55, f.name.clone())),
                    GuidedUnit::Scout => c.scouts.iter().find(|sc| sc.owner == me).map(|sc| (sc.lat, sc.lon, 1.55, sc.name.clone())),
                }
            }
            BeaconTarget::OwnPort => c
                .cities
                .iter()
                .find(|ci| ci.owner == me && ci.is_port())
                .map(|ci| (ci.lat, ci.lon, 1.55, format!("{} Port", ci.name))),
            BeaconTarget::RivalFrontier => c
                .cities
                .iter()
                .find(|ci| ci.owner == 2 && matches!(ci.name.as_str(), "Zaragoza" | "Barcelona"))
                .or_else(|| c.cities.iter().find(|ci| ci.owner == 2))
                .map(|ci| (ci.lat, ci.lon, 1.58, ci.name.clone())),
            BeaconTarget::FriendlyCapital => c
                .cities
                .iter()
                .find(|ci| ci.owner == 1 && ci.is_capital)
                .map(|ci| (ci.lat, ci.lon, 1.62, format!("{} (Britain)", ci.name))),
            BeaconTarget::RivalCapital => c
                .cities
                .iter()
                .find(|ci| ci.owner == 2 && ci.is_capital)
                .map(|ci| (ci.lat, ci.lon, 1.62, format!("{} (Spain)", ci.name))),
        }
    }

    fn paint_spotlight_rect(&self, painter: &egui::Painter, rect: Rect, rounding: f32) {
        let pulse = 0.5 + 0.5 * (self.anim_time() * 4.5).sin();
        let alpha = (135.0 + 115.0 * pulse) as u8;
        painter.rect_stroke(
            rect.expand(1.5),
            rounding + 1.5,
            Stroke::new(2.0_f32, with_alpha(BRASS_BRIGHT, alpha)),
        );
    }

    fn active_spotlight(&self) -> Spotlight {
        if self.guided_tutorial.active && !self.is_observer() {
            if self.tool != Tool::Command
                && self
                    .guided_tutorial
                    .next_objective()
                    .is_some_and(|o| o.event.needs_command_mode())
            {
                return Spotlight::Dock(1);
            }
            self.guided_tutorial.active_spotlight()
        } else {
            Spotlight::None
        }
    }

    /// Docked top-left 10-stage interactive curriculum card for the `"Tutorial"` scenario.
    fn guided_tutorial_panel(&mut self, ctx: &egui::Context) {
        self.hud.tutorial_bottom = 0.0;
        self.hud.tutorial_right = 0.0;
        if !self.guided_tutorial.active
            || self.is_observer()
            || self.campaign.awaiting_capital
            || self.hud.summary.open
            || self.pending_leave.is_some()
        {
            return;
        }
        self.sync_guided_tutorial_from_state();
        let Some(st) = self.guided_tutorial.current() else { return };

        let s = self.settings.ui_font_scale.clamp(0.85, 1.45);
        let screen = ctx.screen_rect();
        let top_off = self.top_bar_h() + 10.0;
        let (done_n, total_n) = self.guided_tutorial.stage_counts();
        let all_done = self.guided_tutorial.stage_complete();
        let modal_open = self.hud.ledger_open || self.hud.tech_open || self.hud.treaty_draft.is_some();

        // While a large centered modal (Research, Diplomacy, Ledger, Treaty) is open,
        // show a sleek non-overlapping 1-line objective strip pinned at the top center
        // above the modal instead of sitting half-occluded behind it.
        if modal_open {
            let next_text = st
                .objectives
                .iter()
                .enumerate()
                .find(|(i, _)| !self.guided_tutorial.objective_done(*i))
                .map(|(_, o)| o.label)
                .unwrap_or("Stage complete — close this window to continue!");
            let edge = if all_done { GOOD } else { BRASS };
            egui::Area::new(egui::Id::new("guided_tutorial_modal_strip"))
                .order(egui::Order::Tooltip)
                .anchor(Align2::CENTER_TOP, [0.0, self.top_bar_h() + 6.0])
                .show(ctx, |ui| {
                    card_frame(CARD_BG, edge, egui::Margin::symmetric(12.0, 5.0)).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(iconed(
                                    icon::GRADUATION_CAP,
                                    &format!("Stage {}/{} ({done_n}/{total_n})", self.guided_tutorial.stage + 1, self.guided_tutorial.total_stages()),
                                ))
                                .small()
                                .bold()
                                .color(if all_done { GOOD } else { BRASS_BRIGHT }),
                            );
                            ui.label(RichText::new("·").small().color(TEXT_DIM));
                            ui.label(
                                RichText::new(next_text)
                                    .small()
                                    .color(if all_done { GOOD } else { TEXT_HEAD }),
                            );
                        });
                    });
                });
            return;
        }

        let mut do_prev = false;
        let mut do_next = false;
        let mut do_try_drills = false;
        let mut do_exit = false;
        let mut jump_to: Option<usize> = None;
        let mut toggle_collapse = false;
        let mut focus_beacon = false;
        let mut exit_build_mode = false;
        let stuck_in_build_mode = self.tool != Tool::Command
            && self
                .guided_tutorial
                .next_objective()
                .is_some_and(|o| o.event.needs_command_mode());
        let beacon = self.guided_beacon_coords();

        let area = egui::Area::new(egui::Id::new("guided_tutorial_panel"))
            .order(egui::Order::Foreground)
            .anchor(Align2::LEFT_TOP, [14.0, top_off])
            .show(ctx, |ui| {
                if self.guided_tutorial.collapsed {
                    let edge = if all_done { GOOD } else { BRASS };
                    card_frame(CARD_BG, edge, egui::Margin::symmetric(10.0, 6.0)).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(iconed(
                                    icon::GRADUATION_CAP,
                                    &format!(
                                        "Stage {}/{} · {} ({done_n}/{total_n})",
                                        self.guided_tutorial.stage + 1,
                                        self.guided_tutorial.total_stages(),
                                        st.short_title
                                    ),
                                ))
                                .small()
                                .bold()
                                .color(if all_done { GOOD } else { BRASS_BRIGHT }),
                            );
                            if icon_button(ui, icon::CARET_DOWN, "Expand tutorial guide").clicked() {
                                toggle_collapse = true;
                            }
                        });
                    });
                    return;
                }

                let max_w = if modal_open && screen.width() < 1260.0 {
                    (280.0 * s).min(screen.width() - 32.0)
                } else {
                    (336.0 * s).min(screen.width() * 0.36).clamp(270.0, 410.0)
                };
                let edge = if all_done { GOOD } else { BRASS };
                card_frame(CARD_BG, edge, egui::Margin::symmetric(13.0, 10.0)).show(ui, |ui| {
                    ui.set_width(max_w);
                    // Header row: badge + stage number + collapse/exit controls.
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(iconed(
                                icon::GRADUATION_CAP,
                                &format!(
                                    "TUTORIAL  ·  STAGE {} / {}",
                                    self.guided_tutorial.stage + 1,
                                    self.guided_tutorial.total_stages()
                                ),
                            ))
                            .small()
                            .bold()
                            .color(if all_done { GOOD } else { BRASS }),
                        );
                        if all_done {
                            ui.label(RichText::new(iconed(icon::CHECK_CIRCLE, "Ready")).small().bold().color(GOOD));
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if icon_button(ui, icon::MINUS, "Minimize tutorial card").clicked() {
                                toggle_collapse = true;
                            }
                            if ui
                                .add(egui::Button::new(RichText::new("Exit").small().color(TEXT_DIM)).frame(false))
                                .on_hover_text("Dismiss the guide and play freely (restart anytime from Settings)")
                                .clicked()
                            {
                                do_exit = true;
                            }
                        });
                    });

                    // Compact 1..10 clickable stage progress pills.
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let gap = 3.0;
                        let n = GUIDED_STAGES.len();
                        let pw = ((ui.available_width() - gap * (n as f32 - 1.0)) / n as f32).max(16.0);
                        let ph = 15.0 * s;
                        ui.spacing_mut().item_spacing.x = gap;
                        for (i, spec) in GUIDED_STAGES.iter().enumerate() {
                            let is_cur = i == self.guided_tutorial.stage;
                            let is_done = (self.guided_tutorial.completed_stages & (1u16 << i)) != 0;
                            let (r, resp) = ui.allocate_exact_size(egui::vec2(pw, ph), egui::Sense::click());
                            let (bg, border, fg) = if is_cur {
                                (if all_done { with_alpha(GOOD, 55) } else { BRASS_WASH }, if all_done { GOOD } else { BRASS_BRIGHT }, TEXT_HEAD)
                            } else if is_done {
                                (with_alpha(GOOD, 35), with_alpha(GOOD, 140), GOOD)
                            } else if resp.hovered() {
                                (PILL_HOVER, BRASS_DIM, TEXT_BODY)
                            } else {
                                (PILL_BG, EDGE_DIM, TEXT_DIM)
                            };
                            ui.painter().rect(r, 3.0, bg, Stroke::new(1.0_f32, border));
                            ui.painter().text(
                                r.center(),
                                Align2::CENTER_CENTER,
                                format!("{}", i + 1),
                                font_bold(9.5 * s),
                                fg,
                            );
                            if resp
                                .on_hover_text(format!("Stage {}: {}", i + 1, spec.title))
                                .clicked()
                                && !is_cur
                            {
                                jump_to = Some(i);
                            }
                        }
                    });

                    ui.add_space(5.0);
                    ui.label(RichText::new(st.title).font(font_display(16.5 * s)).color(TEXT_HEAD));

                    // Keep body height bounded so the bottom-left Inspector always has room.
                    let max_body_h = if self.selection != Selection::None {
                        (screen.height() * 0.30).clamp(110.0, 260.0)
                    } else {
                        (screen.height() * 0.48).clamp(150.0, 390.0)
                    };
                    egui::ScrollArea::vertical()
                        .id_source("guided_tutorial_body")
                        .max_height(max_body_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            if !modal_open {
                                ui.add_space(2.0);
                                ui.label(RichText::new(st.briefing).color(TEXT_BODY));
                            }
                            if stuck_in_build_mode {
                                ui.add_space(5.0);
                                card_frame(BRASS_WASH, BRASS_BRIGHT, egui::Margin::symmetric(8.0, 5.0)).show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "In {} mode — press Esc or 1 (Command) to select units again.",
                                                self.tool.mode_title()
                                            ))
                                            .small()
                                            .bold()
                                            .color(TEXT_HEAD),
                                        );
                                        if ui.add(tinted_button("Command [1]", BRASS)).clicked() {
                                            exit_build_mode = true;
                                        }
                                    });
                                });
                            }
                            ui.add_space(6.0);
                            well_frame(egui::Margin::symmetric(9.0, 7.0)).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.spacing_mut().item_spacing.y = 4.0;
                                let mut first_open = true;
                                for (i, obj) in st.objectives.iter().enumerate() {
                                    let done = self.guided_tutorial.objective_done(i);
                                    let is_next = !done && first_open;
                                    if !done {
                                        first_open = false;
                                    }
                                    ui.horizontal_wrapped(|ui| {
                                        let (glyph, col) = if done {
                                            (icon::CHECK_CIRCLE, GOOD)
                                        } else if is_next {
                                            (icon::CARET_RIGHT, BRASS_BRIGHT)
                                        } else {
                                            (icon::CARET_RIGHT, TEXT_DIM)
                                        };
                                        ui.label(RichText::new(glyph).font(font_icon(12.5 * s)).color(col));
                                        let txt = RichText::new(obj.label).small().color(if done {
                                            with_alpha(GOOD, 210)
                                        } else if is_next {
                                            TEXT_HEAD
                                        } else {
                                            TEXT_DIM
                                        });
                                        ui.label(if is_next { txt.strong() } else { txt });
                                    });
                                }
                            });
                            if !modal_open {
                                ui.add_space(5.0);
                                ui.label(RichText::new(st.tip).small().color(TEXT_DIM));
                            }
                        });

                    ui.add_space(7.0);
                    ui.horizontal(|ui| {
                        if self.guided_tutorial.stage > 0
                            && ui.add(option_button("Back", false)).clicked()
                        {
                            do_prev = true;
                        }
                        if let Some((_, _, _, ref blabel)) = beacon {
                            if ui
                                .add(option_button(iconed(icon::CROSSHAIR, "Show"), false))
                                .on_hover_text(format!("Focus camera on {blabel}"))
                                .clicked()
                            {
                                focus_beacon = true;
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let next_lbl = if self.guided_tutorial.is_last() {
                                if all_done { "Graduate" } else { "Finish" }
                            } else if all_done {
                                "Next stage"
                            } else {
                                "Skip stage"
                            };
                            let tint = if all_done { GOOD } else { BRASS };
                            if ui.add(tinted_button(next_lbl, tint)).clicked() {
                                do_next = true;
                            }
                            if self.guided_tutorial.is_last()
                                && ui
                                    .add(option_button(iconed(icon::SWORD, "Tactics drills"), false))
                                    .on_hover_text("Continue to standalone Warfighting Tactics drills (flanking, rivers, sieges, landings, defense)")
                                    .clicked()
                            {
                                do_try_drills = true;
                            }
                        });
                    });
                });
            });

        self.hud.tutorial_bottom = area.response.rect.bottom() + 8.0;
        self.hud.tutorial_right = area.response.rect.right();

        if toggle_collapse {
            self.play_sfx(SfxCue::UiTab);
            self.guided_tutorial.collapsed = !self.guided_tutorial.collapsed;
        }
        if exit_build_mode {
            self.play_sfx(SfxCue::UiClick);
            self.tool = Tool::Command;
            self.hud.road_from = None;
        }
        if focus_beacon {
            if let Some((la, lo, dist, _)) = beacon {
                self.play_sfx(SfxCue::UiClick);
                self.focus_on_with_dist(la, lo, dist);
            }
        }
        if let Some(idx) = jump_to {
            self.play_sfx(SfxCue::UiTab);
            self.guided_tutorial.go_to(idx);
            let me = self.player();
            let already_at_war = !self.campaign.enemies_of(me).is_empty();
            self.campaign
                .set_tutorial_peace_guard(self.guided_tutorial.should_peace_guard() && !already_at_war);
            if let Some((la, lo, dist, _)) = self.guided_beacon_coords() {
                self.focus_on_with_dist(la, lo, dist);
            }
        } else if do_prev {
            self.play_sfx(SfxCue::UiTab);
            self.guided_tutorial.prev();
        } else if do_next {
            self.play_sfx(SfxCue::UiClick);
            if self.guided_tutorial.next() {
                self.campaign.set_tutorial_peace_guard(false);
                self.settings.tutorial_completed = true;
                self.persist_settings();
                self.play_sfx(SfxCue::TreatySeal);
                self.set_toast(
                    "Tutorial complete! Keep commanding France to victory, or open the Start Screen for any campaign or Multiplayer.",
                    true,
                );
            } else {
                let me = self.player();
                let already_at_war = !self.campaign.enemies_of(me).is_empty();
                self.campaign
                    .set_tutorial_peace_guard(self.guided_tutorial.should_peace_guard() && !already_at_war);
                if let Some((la, lo, dist, _)) = self.guided_beacon_coords() {
                    self.focus_on_with_dist(la, lo, dist);
                }
            }
        } else if do_try_drills {
            self.play_sfx(SfxCue::TreatySeal);
            self.settings.tutorial_completed = true;
            self.persist_settings();
            self.start_campaign_as(TacticsDrill::FlankAndPocket.theater_id(), 0);
        } else if do_exit {
            self.play_sfx(SfxCue::UiClick);
            self.guided_tutorial.dismiss();
            self.campaign.set_tutorial_peace_guard(false);
            self.set_toast("Tutorial guide closed — full AI diplomacy is now active. Restart anytime from Settings.", true);
        }
    }

    /// Sync active Warfighting Tactics drill milestones directly from real campaign state.
    fn sync_tactics_drill_from_state(&mut self) {
        if !self.tactics_drill.active {
            return;
        }
        let me = self.player();
        let was_done = self.tactics_drill.all_done();
        let flipped = self.tactics_drill.sync_from_campaign(&self.campaign, &self.world, me);
        if !flipped.is_empty() {
            if !was_done && self.tactics_drill.all_done() {
                let d = self.tactics_drill.drill;
                self.settings.completed_drills |= d.bit();
                self.persist_settings();
                self.play_sfx(SfxCue::TreatySeal);
                self.set_toast(
                    format!("Drill complete: {}! Advance to the next drill or replay anytime.", d.spec().title),
                    true,
                );
            } else {
                self.play_sfx(SfxCue::UiClick);
            }
        }
    }

    fn drill_beacon_coords(&self) -> Option<(f32, f32, f32, String)> {
        let target = self.tactics_drill.active_beacon()?;
        let me = self.player();
        let enemy = usize::from(me == 0);
        let c = &self.campaign;
        match target {
            DrillBeacon::Coords {
                lat_deg,
                lon_deg,
                dist,
                label,
            } => Some((lat_deg.to_radians(), lon_deg.to_radians(), dist, label.to_string())),
            DrillBeacon::EnemyArmy => c
                .armies
                .iter()
                .find(|a| a.owner == enemy && c.target_visible(PursuitTarget::Army(a.id)))
                .map(|a| (a.lat, a.lon, 1.48, a.name.clone()))
                .or_else(|| {
                    c.cities
                        .iter()
                        .find(|ci| ci.owner == enemy)
                        .map(|ci| (ci.lat, ci.lon, 1.52, format!("Enemy approach ({})", ci.name)))
                }),
            DrillBeacon::EnemyFleet => c
                .fleets
                .iter()
                .find(|f| f.owner == enemy && c.target_visible(PursuitTarget::Fleet(f.id)))
                .map(|f| (f.lat, f.lon, 1.48, f.name.clone())),
            DrillBeacon::EnemyCity(name) => c
                .cities
                .iter()
                .find(|ci| ci.name == name)
                .map(|ci| (ci.lat, ci.lon, 1.48, ci.name.clone())),
            DrillBeacon::OwnCity(name) => c
                .cities
                .iter()
                .find(|ci| ci.owner == me && ci.name == name)
                .map(|ci| (ci.lat, ci.lon, 1.48, format!("{} (Bridge)", ci.name))),
            DrillBeacon::OwnScout => c
                .scouts
                .iter()
                .find(|sc| sc.owner == me)
                .map(|sc| (sc.lat, sc.lon, 1.50, sc.name.clone())),
            DrillBeacon::OwnArmy => c
                .armies
                .iter()
                .find(|a| a.owner == me)
                .map(|a| (a.lat, a.lon, 1.48, a.name.clone())),
        }
    }

    /// Docked top-left briefing & live tactical checklist for standalone Warfighting Tactics drills.
    fn tactics_drill_panel(&mut self, ctx: &egui::Context) {
        if !self.tactics_drill.active
            || self.is_observer()
            || self.campaign.awaiting_capital
            || self.hud.summary.open
            || self.pending_leave.is_some()
        {
            return;
        }
        self.sync_tactics_drill_from_state();
        let Some(sp) = self.tactics_drill.spec() else { return };

        let s = self.settings.ui_font_scale.clamp(0.85, 1.45);
        let screen = ctx.screen_rect();
        let top_off = self.top_bar_h() + 10.0;
        let (done_n, total_n) = self.tactics_drill.counts();
        let all_done = self.tactics_drill.all_done();
        let modal_open = self.hud.ledger_open || self.hud.tech_open || self.hud.treaty_draft.is_some();

        if modal_open {
            let next_text = sp
                .objectives
                .iter()
                .enumerate()
                .find(|(i, _)| !self.tactics_drill.objective_done(*i))
                .map(|(_, o)| o.label)
                .unwrap_or("Drill complete — close this window to advance!");
            let edge = if all_done { GOOD } else { BRASS };
            egui::Area::new(egui::Id::new("tactics_drill_modal_strip"))
                .order(egui::Order::Tooltip)
                .anchor(Align2::CENTER_TOP, [0.0, self.top_bar_h() + 6.0])
                .show(ctx, |ui| {
                    card_frame(CARD_BG, edge, egui::Margin::symmetric(12.0, 5.0)).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(iconed(
                                    icon::SWORD,
                                    &format!("Drill {}/{} ({done_n}/{total_n})", sp.drill.index() + 1, TacticsDrill::ALL.len()),
                                ))
                                .small()
                                .bold()
                                .color(if all_done { GOOD } else { BRASS_BRIGHT }),
                            );
                            ui.label(RichText::new("·").small().color(TEXT_DIM));
                            ui.label(
                                RichText::new(next_text)
                                    .small()
                                    .color(if all_done { GOOD } else { TEXT_HEAD }),
                            );
                        });
                    });
                });
            return;
        }

        let mut switch_drill: Option<TacticsDrill> = None;
        let mut do_restart = false;
        let mut do_next = false;
        let mut do_exit = false;
        let mut toggle_collapse = false;
        let mut focus_beacon = false;
        let beacon = self.drill_beacon_coords();

        let area = egui::Area::new(egui::Id::new("tactics_drill_panel"))
            .order(egui::Order::Foreground)
            .anchor(Align2::LEFT_TOP, [14.0, top_off])
            .show(ctx, |ui| {
                let edge = if all_done { GOOD } else { BRASS };
                if self.tactics_drill.collapsed {
                    card_frame(CARD_BG, edge, egui::Margin::symmetric(10.0, 6.0)).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(iconed(
                                    icon::SWORD,
                                    &format!(
                                        "Drill {}/{} · {} ({done_n}/{total_n})",
                                        sp.drill.index() + 1,
                                        TacticsDrill::ALL.len(),
                                        sp.short_title
                                    ),
                                ))
                                .small()
                                .bold()
                                .color(if all_done { GOOD } else { BRASS_BRIGHT }),
                            );
                            if icon_button(ui, icon::CARET_DOWN, "Expand tactics drill card").clicked() {
                                toggle_collapse = true;
                            }
                        });
                    });
                    return;
                }

                let max_w = (336.0 * s).min(screen.width() * 0.36).clamp(270.0, 410.0);
                card_frame(CARD_BG, edge, egui::Margin::symmetric(13.0, 10.0)).show(ui, |ui| {
                    ui.set_width(max_w);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(iconed(
                                icon::SWORD,
                                &format!("TACTICS DRILL  ·  {} / {}", sp.drill.index() + 1, TacticsDrill::ALL.len()),
                            ))
                            .small()
                            .bold()
                            .color(if all_done { GOOD } else { BRASS }),
                        );
                        if all_done {
                            ui.label(RichText::new(iconed(icon::CHECK_CIRCLE, "Complete")).small().bold().color(GOOD));
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if icon_button(ui, icon::MINUS, "Minimize drill card").clicked() {
                                toggle_collapse = true;
                            }
                            if ui
                                .add(egui::Button::new(RichText::new("Exit").small().color(TEXT_DIM)).frame(false))
                                .on_hover_text("Hide this drill card and command freely")
                                .clicked()
                            {
                                do_exit = true;
                            }
                        });
                    });

                    // Compact 1..5 drill switcher pills.
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let gap = 4.0;
                        let n = TacticsDrill::ALL.len();
                        let pw = ((ui.available_width() - gap * (n as f32 - 1.0)) / n as f32).max(24.0);
                        let ph = 16.0 * s;
                        ui.spacing_mut().item_spacing.x = gap;
                        for d in TacticsDrill::ALL {
                            let is_cur = d == sp.drill;
                            let is_done = (self.settings.completed_drills & d.bit()) != 0 || (is_cur && all_done);
                            let (r, resp) = ui.allocate_exact_size(egui::vec2(pw, ph), egui::Sense::click());
                            let (bg, border, fg) = if is_cur {
                                (if all_done { with_alpha(GOOD, 55) } else { BRASS_WASH }, if all_done { GOOD } else { BRASS_BRIGHT }, TEXT_HEAD)
                            } else if is_done {
                                (with_alpha(GOOD, 35), with_alpha(GOOD, 140), GOOD)
                            } else if resp.hovered() {
                                (PILL_HOVER, BRASS_DIM, TEXT_BODY)
                            } else {
                                (PILL_BG, EDGE_DIM, TEXT_DIM)
                            };
                            ui.painter().rect(r, 3.0, bg, Stroke::new(1.0_f32, border));
                            ui.painter().text(
                                r.center(),
                                Align2::CENTER_CENTER,
                                d.spec().tag,
                                font_bold(9.5 * s),
                                fg,
                            );
                            if resp
                                .on_hover_text(format!("Drill {}: {} — {}", d.index() + 1, d.spec().title, d.spec().summary))
                                .clicked()
                                && !is_cur
                            {
                                switch_drill = Some(d);
                            }
                        }
                    });

                    ui.add_space(5.0);
                    ui.label(RichText::new(sp.title).font(font_display(16.5 * s)).color(TEXT_HEAD));

                    let max_body_h = if self.selection != Selection::None {
                        (screen.height() * 0.30).clamp(110.0, 260.0)
                    } else {
                        (screen.height() * 0.48).clamp(150.0, 390.0)
                    };
                    egui::ScrollArea::vertical()
                        .id_source("tactics_drill_body")
                        .max_height(max_body_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.add_space(2.0);
                            ui.label(RichText::new(sp.briefing).color(TEXT_BODY));
                            ui.add_space(6.0);
                            well_frame(egui::Margin::symmetric(9.0, 7.0)).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.spacing_mut().item_spacing.y = 4.0;
                                let mut first_open = true;
                                for (i, obj) in sp.objectives.iter().enumerate() {
                                    let done = self.tactics_drill.objective_done(i);
                                    let is_next = !done && first_open;
                                    if !done {
                                        first_open = false;
                                    }
                                    ui.horizontal_wrapped(|ui| {
                                        let (glyph, col) = if done {
                                            (icon::CHECK_CIRCLE, GOOD)
                                        } else if is_next {
                                            (icon::CARET_RIGHT, BRASS_BRIGHT)
                                        } else {
                                            (icon::CARET_RIGHT, TEXT_DIM)
                                        };
                                        ui.label(RichText::new(glyph).font(font_icon(12.5 * s)).color(col));
                                        let txt = RichText::new(obj.label).small().color(if done {
                                            with_alpha(GOOD, 210)
                                        } else if is_next {
                                            TEXT_HEAD
                                        } else {
                                            TEXT_DIM
                                        });
                                        ui.label(if is_next { txt.strong() } else { txt });
                                    });
                                }
                            });
                            ui.add_space(5.0);
                            ui.label(RichText::new(sp.tip).small().color(TEXT_DIM));
                        });

                    ui.add_space(7.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(option_button(iconed(icon::ARROW_COUNTER_CLOCKWISE, "Restart"), false))
                            .on_hover_text("Reset this drill to its starting positions")
                            .clicked()
                        {
                            do_restart = true;
                        }
                        if let Some((_, _, _, ref blabel)) = beacon {
                            if ui
                                .add(option_button(iconed(icon::CROSSHAIR, "Show"), false))
                                .on_hover_text(format!("Focus camera on {blabel}"))
                                .clicked()
                            {
                                focus_beacon = true;
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let has_next = sp.drill.next().is_some();
                            let next_lbl = if has_next {
                                "Next drill"
                            } else if all_done {
                                "Back to menu"
                            } else {
                                "Finish"
                            };
                            let tint = if all_done { GOOD } else { BRASS };
                            if ui.add(tinted_button(next_lbl, tint)).clicked() {
                                do_next = true;
                            }
                        });
                    });
                });
            });

        self.hud.tutorial_bottom = area.response.rect.bottom() + 8.0;
        self.hud.tutorial_right = area.response.rect.right();

        if toggle_collapse {
            self.play_sfx(SfxCue::UiTab);
            self.tactics_drill.collapsed = !self.tactics_drill.collapsed;
        }
        if focus_beacon {
            if let Some((la, lo, dist, _)) = beacon {
                self.play_sfx(SfxCue::UiClick);
                self.focus_on_with_dist(la, lo, dist);
            }
        }
        if let Some(d) = switch_drill {
            self.play_sfx(SfxCue::UiTab);
            self.start_campaign_as(d.theater_id(), 0);
        } else if do_restart {
            self.play_sfx(SfxCue::UiClick);
            let tid = self.tactics_drill.drill.theater_id();
            self.start_campaign_as(tid, 0);
        } else if do_next {
            self.play_sfx(SfxCue::UiClick);
            if let Some(next_d) = self.tactics_drill.drill.next() {
                self.start_campaign_as(next_d.theater_id(), 0);
            } else {
                self.open_start_screen();
            }
        } else if do_exit {
            self.play_sfx(SfxCue::UiClick);
            self.tactics_drill.dismiss();
            self.set_toast("Drill card closed. Restart anytime from Settings.", true);
        }
    }

    /// Credits & third-party license attributions modal (accessible from Start Screen and Menu).
    fn credits_window(&mut self, ctx: &egui::Context) {
        if !self.hud.credits_open {
            return;
        }
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let screen = ctx.screen_rect();
        let w = (540.0 * s).min(screen.width() - 80.0);
        let mut close = false;
        modal("credits_window").show(ctx, |ui| {
            ui.set_width(w);
            close = modal_header(
                ui,
                icon::INFO,
                &format!("Natural Frontiers  v{}", env!("CARGO_PKG_VERSION")),
                None,
            );
            egui::ScrollArea::vertical()
                .id_source("credits_scroll")
                .max_height(screen.height() - 210.0 * s.max(1.0))
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.label(RichText::new("Design & Engineering").bold().color(BRASS));
                    ui.label(RichText::new("Created by Matthew Bunday.").color(TEXT_BODY));
                    ui.add_space(10.0);

                    ui.label(RichText::new("Geographic Data Sources").bold().color(BRASS));
                    well_frame(egui::Margin::symmetric(11.0, 8.0)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new("NOAA NCEI — ETOPO 2022 Global Relief Model (Public Domain)").color(TEXT_HEAD));
                        ui.label(RichText::new("Global 60 arc-second elevation and bathymetry raster.").small().color(TEXT_DIM));
                        ui.add_space(4.0);
                        ui.label(RichText::new("Natural Earth — 1:50m Physical, Cultural & Populated Places (Public Domain)").color(TEXT_HEAD));
                        ui.label(RichText::new("Shaded relief, coastlines, rivers, lakes, borders, and place names.").small().color(TEXT_DIM));
                    });
                    ui.add_space(10.0);

                    ui.label(RichText::new("Typefaces & Icons").bold().color(BRASS));
                    well_frame(egui::Margin::symmetric(11.0, 8.0)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new("Alegreya Sans — Huerta Tipográfica (SIL Open Font License 1.1)").color(TEXT_BODY));
                        ui.label(RichText::new("Marcellus — Astigmatic / Brian J. Bonislawsky (SIL Open Font License 1.1)").color(TEXT_BODY));
                        ui.label(RichText::new("Phosphor Icons — via egui-phosphor (MIT License)").color(TEXT_BODY));
                    });
                    ui.add_space(10.0);

                    ui.label(RichText::new("Open-Source Software").bold().color(BRASS));
                    well_frame(egui::Margin::symmetric(11.0, 8.0)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new(
                                "Built in Rust with eframe / egui, glow (OpenGL 3.3 Core), glam, rodio, iroh, tokio, serde, png, and flate2.",
                            )
                            .color(TEXT_BODY),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new("Complete third-party notices and full SIL OFL license texts are distributed in THIRD_PARTY_LICENSES.txt beside the application.")
                                .small()
                                .color(TEXT_DIM),
                        );
                    });
                });
        });
        if close {
            self.hud.credits_open = false;
        }
    }

    /// Load a save or bug-report `state.json` (plus `.field` sidecar) into the
    /// live window. Loads start paused so the frozen moment can be inspected.
    fn load_from(&mut self, path: &Path) -> Result<(), String> {
        let (state, snap) = telemetry::load_game(path)?;
        let mut campaign = state.campaign;
        campaign.restore_after_load(&self.world);
        self.screen = Screen::Playing;
        self.era = campaign.era;
        self.theater = state.theater;
        self.player_idx = campaign.player_id();
        self.campaign = campaign;
        self.hud.camera_target = None;
        self.hud.camera_dist_target = None;
        self.hud.menu_section = None;
        self.camera.lat = state.camera.lat_rad.clamp(-1.48, 1.48);
        self.camera.lon = state.camera.lon_rad;
        if state.camera.distance.is_finite() && state.camera.distance > 1.0 {
            self.camera.distance = state.camera.distance;
        }
        if state.speed.is_finite() && state.speed > 0.0 {
            self.speed = state.speed;
        }
        self.paused = true;
        self.prev_paused = true;
        self.sim_clock.reset();
        self.alert_tracker.reset();
        self.prev_speed = self.speed;
        self.selection = Selection::parse(&state.selection);
        self.tool = Tool::Command;
        self.hud.summary.reset_for_campaign(&self.theater);
        if self.campaign.is_tutorial() && !self.is_observer() {
            self.guided_tutorial = state.guided_tutorial.unwrap_or_else(GuidedTutorial::start_new);
            self.tactics_drill = TacticsDrillState::inactive();
            self.tutorial.dismiss();
        } else if let Some(d) = self.campaign.tactics_drill().filter(|_| !self.is_observer()) {
            self.guided_tutorial = GuidedTutorial::inactive();
            self.tactics_drill = state.tactics_drill.unwrap_or_else(|| TacticsDrillState::start(d));
            self.tutorial.dismiss();
        } else {
            self.guided_tutorial = GuidedTutorial::inactive();
            self.tactics_drill = TacticsDrillState::inactive();
        }
        let seeded = snap.is_some();
        self.snapshot = snap.clone().unwrap_or_default();
        self.pending_seed = snap;
        self.needs_warmup = true;
        self.sources_dirty = true;
        self.ribbons_dirty = true;
        self.last_state_day = self.campaign.sim_days;
        self.last_autosave_day = self.campaign.sim_days;
        self.last_saved_day = self.campaign.sim_days;
        if self.recorder.is_none() {
            self.start_session();
        }
        let seq = self.campaign.log_seq();
        if let Some(rec) = self.recorder.as_mut() {
            rec.flushed_log_seq = seq;
        }
        let (theater, era, day) = (self.theater.clone(), self.era, self.campaign.sim_days);
        self.log_event(
            "load",
            json!({ "path": path.display().to_string(), "theater": theater, "era": era, "day": day, "field_sidecar": seeded }),
        );
        self.set_toast(
            format!(
                "Loaded {} (day {:.0}{}). Press Space to resume.",
                telemetry::save_label(path),
                day,
                if seeded { ", fluid restored" } else { ", re-blooming fluid" }
            ),
            true,
        );
        Ok(())
    }

    /// F12: write state / fluid / recent events / summary now, then grab the
    /// screenshot on the next frame. Works standalone under `<user_data_dir>/reports/`
    /// even when passive session telemetry is disabled.
    fn request_report(&mut self, ctx: &egui::Context) {
        if self.pending_report.is_some() {
            self.set_toast("A bug report is already being captured", false);
            return;
        }
        self.flush_campaign_log();
        let state = self.save_state();
        let sim_day = self.campaign.sim_days as f32;
        let extra = format!(
            "frame      {:.1} ms  |  gpu_frame cpu {:.2} ms  |  bloom_left {}\ngpu        {}",
            self.frame_time * 1000.0,
            self.gpu_ms,
            self.bloom_left,
            self.gl_driver
        );
        let summary = telemetry::summarize(&state, &extra);
        let res = if let Some(rec) = self.recorder.as_mut() {
            rec.create_report_dir(sim_day).and_then(|dir| {
                let display = rec.display_path(&dir);
                telemetry::write_report_files(&dir, &state, &self.snapshot, &rec.recent_events(), &summary)
                    .map(|_| (dir, display))
            })
        } else {
            telemetry::create_standalone_report_dir(sim_day).and_then(|dir| {
                let display = dir.display().to_string();
                telemetry::write_report_files(&dir, &state, &self.snapshot, &[], &summary).map(|_| (dir, display))
            })
        };
        match res {
            Ok((dir, display)) => {
                self.pending_report = Some(PendingReport {
                    dir,
                    display,
                    requested_at: Instant::now(),
                    sim_day,
                });
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
            }
            Err(e) => {
                self.log_event("bug_report_failed", json!({ "error": e }));
                self.set_toast(format!("Report failed: {e}"), false);
            }
        }
    }

    fn finish_report(&mut self, p: PendingReport, image: Option<&egui::ColorImage>) {
        let shot = image.map(|img| {
            let [w, h] = img.size;
            let mut rgb = Vec::with_capacity(w * h * 3);
            for px in &img.pixels {
                rgb.extend_from_slice(&[px.r(), px.g(), px.b()]);
            }
            let path = p.dir.join("screenshot.png");
            // PNG-encode a retina frame off the UI thread.
            std::thread::spawn(move || {
                if let Err(e) = telemetry::write_png(&path, w as u32, h as u32, &rgb) {
                    eprintln!("report screenshot: {e}");
                }
            });
            [w, h]
        });
        self.log_event(
            "bug_report",
            json!({
                "dir": p.dir.display().to_string(),
                "report_day": p.sim_day,
                "screenshot": shot.map(|[w, h]| format!("screenshot.png ({w}x{h})")),
            }),
        );
        println!("bug report: {}", p.display);
        let note = if shot.is_some() { "" } else { " (no screenshot)" };
        self.set_toast(format!("Saved report: {}{note}", p.display), true);
    }

    /// Route `egui::Event::Screenshot` to the pending bug report and / or the
    /// `NF_SCREENSHOT` autoshot (one capture can satisfy both).
    fn handle_screenshots(&mut self, ctx: &egui::Context) {
        let shot = ctx.input(|i| {
            i.raw.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let (Some(f), Some(img)) = (self.film.as_mut(), shot.as_ref()) {
            f.push(img);
            return;
        }
        let Some(img) = shot else {
            if self
                .pending_report
                .as_ref()
                .is_some_and(|p| p.requested_at.elapsed().as_secs_f32() > REPORT_SHOT_TIMEOUT)
            {
                let p = self.pending_report.take().unwrap();
                self.finish_report(p, None);
            }
            return;
        };
        if let Some(p) = self.pending_report.take() {
            self.finish_report(p, Some(&img));
        }
        if let Some((path, _, true)) = self.autoshot.clone() {
            let [w, h] = img.size;
            let mut rgb = Vec::with_capacity(w * h * 3);
            for px in &img.pixels {
                rgb.extend_from_slice(&[px.r(), px.g(), px.b()]);
            }
            let res = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
                telemetry::write_png(&path, w as u32, h as u32, &rgb)
            } else {
                let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                ppm.extend_from_slice(&rgb);
                std::fs::write(&path, ppm).map_err(|e| e.to_string())
            };
            match res {
                Ok(()) => println!("screenshot: {} ({w}x{h})", path.display()),
                Err(e) => eprintln!("screenshot failed: {e}"),
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    /// Per-frame telemetry: tail the campaign log, note pause / speed changes,
    /// refresh `state.json` every few sim-days and on pause.
    /// Steer the adaptive score toward the player's current strategic mood.
    fn update_music(&mut self, dt: f32) {
        let Some(player) = self.music.as_mut() else { return };
        let on_map = self.screen == Screen::Playing && !self.campaign.awaiting_capital;
        let signals = if on_map { MoodSignals::from_campaign(&self.campaign) } else { MoodSignals::title() };
        let concluded = self.campaign.outcome.is_some() || self.campaign.game_over.is_some();
        player.update(music::classify(&signals), dt, on_map && self.paused && !concluded);
    }

    /// Re-apply egui typography, viewport scale, and display mode whenever settings change.
    fn sync_theme_if_needed(&mut self, ctx: &egui::Context) {
        if (self.settings.ui_font_scale - self.applied_ui_font_scale).abs() > 1e-4
            || (self.settings.ui_scale - self.applied_ui_scale).abs() > 1e-4
        {
            theme::apply(ctx, &self.settings);
            self.applied_ui_font_scale = self.settings.ui_font_scale;
            self.applied_ui_scale = self.settings.ui_scale;
        }
        if self.settings.display_mode != self.applied_display_mode {
            self.applied_display_mode = self.settings.display_mode;
            if !platform::is_automated_run() {
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(
                    self.settings.display_mode.is_fullscreen(),
                ));
            }
        }
    }

    fn persist_settings(&self) {
        if let Err(e) = self.settings.save() {
            eprintln!("settings: save failed ({e})");
        }
    }

    fn sync_audio_from_settings(&self) {
        if let Some(player) = self.music.as_ref() {
            player.set_volume(self.settings.music_volume);
            player.set_muted(self.settings.music_muted);
        }
        if let Some(sfx) = self.sfx.as_ref() {
            sfx.set_volume(self.settings.sfx_volume);
            sfx.set_muted(self.settings.sfx_muted);
        }
    }

    fn play_sfx(&mut self, cue: SfxCue) {
        let era = self.sfx_era();
        if let Some(f) = self.film.as_mut() {
            f.note("sfx", json!({ "cue": format!("{cue:?}"), "era": era, "gain": 1.0, "pan": 0.0 }));
        }
        if let Some(sfx) = self.sfx.as_mut() {
            sfx.play(cue, era);
        }
    }

    /// The age the player hears: their own realm's, or the world's when watching.
    fn sfx_era(&self) -> Era {
        if self.is_observer() {
            self.campaign.era
        } else {
            self.campaign.polity_era(self.player())
        }
    }

    /// Sound the visible fresh fighting nearest the middle of the view, quieter
    /// with distance and altitude and panned to its side of the screen.
    fn play_battle_sfx(&mut self) {
        let (lat0, lon0) = (self.camera.lat.to_degrees(), self.camera.lon.to_degrees());
        let nearest = self
            .campaign
            .pulses
            .iter()
            .filter(|bp| bp.age < 0.5 && self.campaign.vision_at(bp.lat, bp.lon) >= 0.35)
            .map(|bp| (great_circle_km(lat0, lon0, bp.lat, bp.lon), bp))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((km, bp)) = nearest else { return };
        let cue = if bp.is_naval { SfxCue::BattleNaval } else { SfxCue::Battle };
        let (gain, pan) = battle_sfx_mix(km, bp.lon - lon0, self.camera.distance);
        let era = self.sfx_era();
        if let Some(f) = self.film.as_mut() {
            f.note("sfx", json!({ "cue": format!("{cue:?}"), "era": era, "gain": gain, "pan": pan }));
        }
        if let Some(sfx) = self.sfx.as_mut() {
            sfx.play_at(cue, era, gain, pan);
        }
    }

    fn sync_sfx_baseline(&mut self) {
        let me = self.player();
        self.sfx_prev_techs = self.campaign.polities.get(me).map_or(0, |p| p.tech.unlocked.len());
        self.sfx_prev_proposals = self.campaign.proposals.iter().filter(|p| p.to == me).count();
        self.sfx_prev_pulses = self.campaign.pulses.len();
    }

    fn apply_all_settings(&mut self, ctx: &egui::Context) {
        self.settings.sanitize();
        self.sync_theme_if_needed(ctx);
        self.sync_audio_from_settings();
        let ribbons_changed = self.overlays.lanes != self.settings.show_shipping_lanes
            || self.overlays.roads != self.settings.show_roads;
        self.overlays.sea = self.settings.show_sea_overlay;
        self.overlays.lanes = self.settings.show_shipping_lanes;
        self.overlays.roads = self.settings.show_roads;
        self.overlays.rivers = self.settings.show_rivers;
        self.overlays.coasts = self.settings.show_coasts;
        self.overlays.borders = self.settings.show_borders;
        self.overlays.ref_cities = self.settings.show_place_names;
        self.hud.outliner_open = self.settings.show_outliner;
        self.hud.ticker_open = self.settings.show_event_ticker;
        if ribbons_changed {
            self.ribbons_dirty = true;
        }
        let want_telem = resolve_telemetry_enabled(&self.settings);
        if want_telem != self.telemetry_enabled {
            self.telemetry_enabled = want_telem;
            if !want_telem {
                self.write_live_state();
                self.recorder = None;
            } else if self.screen == Screen::Playing && self.recorder.is_none() {
                self.start_session();
            }
        }
        self.persist_settings();
    }

    /// Top-bar music control: click for volume, mute and the current mood.
    fn music_menu(&mut self, ui: &mut egui::Ui) {
        let Some(player) = self.music.as_ref() else { return };
        let muted = player.muted();
        let silent = muted || player.volume() <= 0.001;
        let sc = scale_of(ui);
        let glyph = if silent { icon::SPEAKER_SLASH } else { icon::SPEAKER_HIGH };
        let title = RichText::new(glyph).font(font_icon(16.0 * sc)).color(if silent { TEXT_DIM } else { TEXT_HEAD });
        let mut updated: Option<(f32, bool)> = None;
        let mut open_settings = false;
        ui.menu_button(title, |ui| {
            ui.set_width(210.0 * sc);
            ui.label(eyebrow("Music"));
            let mut vol = player.volume();
            let mut mute = muted;
            let mut changed = ui.add(egui::Slider::new(&mut vol, 0.0..=1.0).show_value(false).text("Volume")).changed();
            changed |= ui.checkbox(&mut mute, "Mute").changed();
            if changed {
                player.set_volume(vol);
                player.set_muted(mute);
                updated = Some((vol, mute));
            }
            ui.separator();
            let cue = player.now_playing().unwrap_or_else(|| "—".into());
            ui.label(RichText::new(format!("Mood: {}  ·  {cue}", player.mood().label())).small().color(TEXT_DIM));
            ui.add_space(2.0);
            if menu_row(ui, icon::GEAR, "Audio and display settings", "", TEXT_BODY).clicked() {
                open_settings = true;
                ui.close_menu();
            }
        })
        .response
        .on_hover_text("Music volume & mute");
        if let Some((vol, mute)) = updated {
            self.settings.music_volume = vol;
            self.settings.music_muted = mute;
            self.persist_settings();
        }
        if open_settings {
            self.hud.settings_open = true;
        }
    }

    fn telemetry_frame(&mut self) {
        self.flush_campaign_log();
        if self.speed != self.prev_speed {
            let (from, to) = (self.prev_speed, self.speed);
            self.prev_speed = self.speed;
            self.play_sfx(SfxCue::SpeedTick);
            self.log_event("speed", json!({ "from": from, "to": to }));
        }
        if self.paused != self.prev_paused {
            self.prev_paused = self.paused;
            let paused = self.paused;
            self.play_sfx(if paused { SfxCue::Pause } else { SfxCue::Resume });
            if !paused {
                self.tutorial.record(TutorialEvent::Unpaused);
                self.record_guided(GuidedEvent::Unpaused);
            }
            self.log_event("pause", json!({ "paused": paused }));
            if paused {
                self.write_live_state_async();
            }
        }
        // Passive campaign SFX edge-detection (tech unlocked, incoming diplomatic dispatch, nearby battle).
        if self.screen == Screen::Playing && !self.is_observer() && !self.campaign.awaiting_capital {
            let me = self.player();
            let techs = self.campaign.polities.get(me).map_or(0, |p| p.tech.unlocked.len());
            if techs > self.sfx_prev_techs {
                self.play_sfx(SfxCue::TechComplete);
            }
            self.sfx_prev_techs = techs;
            let props = self.campaign.proposals.iter().filter(|p| p.to == me).count();
            if props > self.sfx_prev_proposals {
                self.play_sfx(SfxCue::Dispatch);
            }
            self.sfx_prev_proposals = props;
            let pulses = self.campaign.pulses.len();
            if pulses > self.sfx_prev_pulses && !self.paused {
                self.play_battle_sfx();
            }
            self.sfx_prev_pulses = pulses;
        }
        if self.film.is_some() && self.is_observer() {
            let pulses = self.campaign.pulses.len();
            if pulses > self.sfx_prev_pulses && !self.paused {
                self.play_battle_sfx();
            }
            self.sfx_prev_pulses = pulses;
        }
        if self.campaign.sim_days - self.last_state_day >= LIVE_STATE_PERIOD_DAYS
            && self.last_state_write.elapsed().as_secs_f32() >= LIVE_STATE_MIN_REAL_SECS
        {
            self.write_live_state_async();
        }
        let auto_days = self.settings.autosave_days;
        if auto_days > 0
            && self.screen == Screen::Playing
            && !self.is_observer()
            && !self.campaign.awaiting_capital
            && self.campaign.game_over.is_none()
            && !matches!(self.net, NetSession::Client(_))
            && !platform::is_automated_run()
            && self.campaign.sim_days - self.last_autosave_day >= f64::from(auto_days)
        {
            self.autosave_async();
        }
    }

    /// Opt-in automated screenshot (see `autoshot`); the capture itself is
    /// written by [`App::handle_screenshots`]. Waits for a pending bug report so
    /// the window never closes before the report's own capture lands.
    /// Advance the `NF_BENCH` run; returns whether one is in progress.
    fn bench_frame(&mut self, ctx: &egui::Context) -> bool {
        let Some(mut b) = self.bench.take() else { return false };
        if self.needs_warmup || self.bloom_left > 0 {
            self.bench = Some(b);
            return true;
        }
        self.paused = b.paused;
        if let Some(s) = b.speed {
            self.speed = s;
        }
        if b.orbit {
            self.camera.lon += 0.004;
        }
        if b.frame(self.campaign.sim_days) {
            let size = ctx.screen_rect().size() * ctx.pixels_per_point();
            let extra = format!(
                "{} {}x  {:.0}x{:.0} px  {} realms {} cities {} armies {} fleets{}",
                self.theater,
                self.speed,
                size.x,
                size.y,
                self.campaign.polities.iter().filter(|p| p.alive).count(),
                self.campaign.cities.len(),
                self.campaign.armies.len(),
                self.campaign.fleets.len(),
                match (b.paused, b.orbit) {
                    (true, true) => "  (paused, orbiting)",
                    (true, false) => "  (paused)",
                    (false, true) => "  (orbiting)",
                    (false, false) => "",
                },
            );
            b.report(self.campaign.sim_days, &extra);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.bench = Some(b);
        true
    }

    fn autoshot(&mut self, ctx: &egui::Context) {
        let Some((path, after, requested)) = self.autoshot.clone() else { return };
        if !requested && self.pending_report.is_none() && self.start.elapsed().as_secs_f32() >= after {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
            self.autoshot = Some((path, after, true));
        }
    }

    fn player(&self) -> usize {
        self.campaign.player_id()
    }

    fn is_observer(&self) -> bool {
        self.campaign.is_observer()
    }

    /// Build a [`PlayerCommand`] for the local player and execute it via [`Campaign::apply_command`].
    fn dispatch_command(&mut self, action: CommandAction) -> Result<CommandAck, String> {
        self.dispatch_command_as(self.player(), action)
    }

    /// Build a [`PlayerCommand`] for `actor` and execute it via [`Campaign::apply_command`],
    /// or dispatch it over the network when connected as a multiplayer client.
    fn dispatch_command_as(&mut self, actor: usize, action: CommandAction) -> Result<CommandAck, String> {
        if let NetSession::Client(cl) = &mut self.net {
            let seq = cl.send_command(action)?;
            return Ok(CommandAck {
                seq,
                message: "Order sent...".into(),
                payload: AckPayload::None,
            });
        }
        self.cmd_seq = self.cmd_seq.wrapping_add(1);
        let cmd = PlayerCommand::new(actor, self.cmd_seq, action.clone());
        let res = self.campaign.apply_command(&self.world, &self.snapshot, cmd);
        if res.is_ok() {
            if let CommandAction::DeclareWar { target } = action {
                self.alert_tracker.note_war(target);
            }
            if actor == self.player() {
                if let Some(cue) = sfx_for_command(&action) {
                    self.play_sfx(cue);
                }
                if matches!(
                    action,
                    CommandAction::OrderArmy { .. }
                        | CommandAction::OrderFleet { .. }
                        | CommandAction::OrderScout { .. }
                        | CommandAction::OrderPursue { .. }
                ) {
                    self.tutorial.record(TutorialEvent::OrderedUnit);
                }
                self.record_guided_command(&action);
            }
        }
        res
    }

    fn is_mp(&self) -> bool {
        !matches!(self.net, NetSession::Offline)
    }

    fn is_net_client(&self) -> bool {
        matches!(self.net, NetSession::Client(_))
    }

    fn toggle_pause_or_vote(&mut self) {
        match &mut self.net {
            NetSession::Offline => {
                self.paused = !self.paused;
            }
            NetSession::Host(h) => {
                let tr = h.local_toggle_pause();
                self.paused = h.pause.paused;
                match tr {
                    PauseTransition::PausedByQuorum => self.set_toast("Table paused by quorum", true),
                    PauseTransition::CountdownStarted => self.set_toast("Everyone is ready. Resuming in 3 seconds.", true),
                    PauseTransition::CountdownCancelled => self.set_toast("Resume countdown cancelled", false),
                    _ => {}
                }
            }
            NetSession::Client(cl) => {
                if let Err(e) = cl.toggle_pause_vote() {
                    self.set_toast(format!("Vote failed: {e}"), false);
                }
            }
        }
    }

    /// Speeds on offer in this session.
    fn speed_steps(&self) -> &'static [f32] {
        if self.is_mp() {
            if matches!(&self.net, NetSession::Host(h) if h.spectator_host) {
                &[0.5, 1.0, 2.0, 4.0, 8.0]
            } else {
                &[0.5, 1.0, 2.0]
            }
        } else if self.is_observer() {
            &SPEEDS_OBSERVER
        } else {
            &SPEEDS
        }
    }

    fn request_speed_or_set(&mut self, speed: f32) {
        match &mut self.net {
            NetSession::Offline => {
                self.speed = speed;
                self.paused = false;
            }
            NetSession::Host(h) => {
                h.local_request_speed(speed);
                self.speed = h.lobby.active_speed;
            }
            NetSession::Client(cl) => {
                if let Err(e) = cl.request_speed(speed) {
                    self.set_toast(format!("Speed request failed: {e}"), false);
                }
            }
        }
    }

    fn host_multiplayer_table(&mut self) {
        self.mp.pending_host_save = None;
        self.host_multiplayer_table_inner(None);
    }

    fn arena_autosave_pulse(&self) {
        let Some(dir) = self.mp.arena_autosave_dir.as_ref() else {
            return;
        };
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("arena autosave mkdir failed ({}): {e}", dir.display());
            return;
        }
        let state = self.save_state();
        let snap = Some(&self.snapshot);
        let day = self.campaign.sim_days.round() as u64;
        let latest = dir.join("latest.json");
        let stamped = dir.join(format!("day_{day:04}.json"));
        if let Err(e) = telemetry::save_game(&latest, &state, snap) {
            eprintln!("arena autosave latest failed: {e}");
        }
        if let Err(e) = telemetry::save_game(&stamped, &state, snap) {
            eprintln!("arena autosave day_{day:04} failed: {e}");
        }
    }

    fn start_arena_spectator_host(
        &mut self,
        bind_addr: &str,
        expected_players: Option<usize>,
        pulse_days: Option<f64>,
        initial_speed: f32,
        autosave_dir: Option<PathBuf>,
        load_path: Option<&Path>,
    ) {
        let endpoint = match HostEndpoint::bind_direct(bind_addr) {
            Ok(ep) => ep,
            Err(e) => {
                eprintln!("NF_ARENA_BIND failed ({bind_addr}): {e}");
                self.set_toast(format!("Arena bind failed: {e}"), false);
                return;
            }
        };
        let mut loaded_save: Option<(SaveState, Option<FieldSnapshot>)> = None;
        if let Some(lp) = load_path {
            match telemetry::load_game(lp) {
                Ok((mut st, snap)) => {
                    st.campaign.restore_after_load(&self.world);
                    self.theater = st.theater.clone();
                    self.era = st.era;
                    eprintln!(
                        "Arena spectator host loaded save {} (Day {:.1}, theater={}, era={:?})",
                        lp.display(),
                        st.campaign.sim_days,
                        st.theater,
                        st.era
                    );
                    loaded_save = Some((st, snap));
                }
                Err(e) => {
                    eprintln!("NF_ARENA_LOAD failed ({}): {e}", lp.display());
                    self.set_toast(format!("Arena load failed: {e}"), false);
                }
            }
        }
        let theater = self.theater.clone();
        let era = self.era;
        let rules = LobbyRules {
            theater: theater.clone(),
            era,
            fog_enabled: true,
            max_speed: 8.0,
            speed_rule: SpeedRule::HostLocked,
            pause_quorum: PauseQuorumMode::Unanimous,
            ai_backfill: true,
        };
        let mut host = HostSession::new(endpoint, "Spectator".into(), rules, Vec::new());
        host.enable_spectator_host();
        host.local_request_speed(initial_speed.clamp(0.5, 8.0));

        self.campaign = Campaign::new_observer(&self.world, era, &theater);
        self.snapshot = FieldSnapshot::new();
        self.pending_seed = None;
        let s_info = natural_frontiers::campaign::scenario_info(&theater);
        self.camera.lat = s_info.camera.0.to_radians().clamp(-1.48, 1.48);
        self.camera.lon = s_info.camera.1.to_radians();
        self.camera.distance = s_info.camera.2;
        self.needs_warmup = true;
        self.ribbons_dirty = true;

        let addr_str = host.join_info().to_string();
        self.net = NetSession::Host(host);
        self.screen = Screen::Lobby;
        self.paused = true;
        self.prev_paused = true;
        self.speed = initial_speed.clamp(0.5, 8.0);
        self.mp.since_net_tick = 0.0;
        self.mp.chat_open = true;
        self.mp.roster_open = true;
        self.mp.chat_unread = 0;
        self.mp.chat_channel = ChatChannel::Table;
        self.mp.pending_host_save = loaded_save;
        self.mp.arena_expected_players = expected_players;
        self.mp.arena_pulse_days = pulse_days;
        self.mp.arena_next_pulse_day = pulse_days.unwrap_or(0.0);
        let env_autosave_days = std::env::var("NF_ARENA_AUTOSAVE_DAYS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|&d| d > 0.0);
        self.mp.arena_autosave_days = env_autosave_days.or_else(|| {
            if pulse_days.is_none() && autosave_dir.is_some() {
                Some(30.0)
            } else {
                None
            }
        });
        self.mp.arena_next_autosave_day = self.mp.arena_autosave_days.unwrap_or(0.0);
        self.mp.arena_needs_initial_sync = false;
        self.mp.arena_autosave_dir = autosave_dir;
        eprintln!(
            "Arena spectator host listening on {addr_str} (theater={theater}, era={era:?}, expected={expected_players:?}, pulse_days={pulse_days:?}, autosave={:?})",
            self.mp.arena_autosave_dir
        );
        self.set_toast(format!("Arena Spectator Host: {addr_str}"), true);
    }

    fn host_multiplayer_table_from_save(&mut self, path: &Path) {
        match telemetry::load_game(path) {
            Ok((mut state, snap)) => {
                state.campaign.restore_after_load(&self.world);
                let saved_slots = state.player_slots.clone();
                let theater = state.theater.clone();
                let era = state.era;
                let fog = state.campaign.fog_enabled;
                self.mp.pending_host_save = Some((state, snap));
                self.host_multiplayer_table_inner(Some((theater, era, fog, saved_slots)));
            }
            Err(e) => self.set_toast(format!("Load for host failed: {e}"), false),
        }
    }

    fn host_multiplayer_table_inner(&mut self, saved: Option<(String, Era, bool, Vec<(usize, String)>)>) {
        let ep_res = match self.mp.transport {
            MpTransportMode::Iroh => HostEndpoint::bind_iroh(),
            MpTransportMode::Relay => {
                let pref = self.mp.preferred_code.trim();
                let pref_opt = (!pref.is_empty()).then(|| pref.to_string());
                HostEndpoint::connect_relay(self.mp.relay_addr.trim(), pref_opt)
            }
            MpTransportMode::Direct => {
                let port = self.mp.direct_port.trim().parse::<u16>().unwrap_or(DEFAULT_DIRECT_PORT);
                HostEndpoint::bind_direct(&format!("0.0.0.0:{port}"))
            }
        };
        let endpoint = match ep_res {
            Ok(ep) => ep,
            Err(e) => {
                self.mp.pending_host_save = None;
                self.set_toast(format!("Host failed: {e}"), false);
                return;
            }
        };
        self.open_table(endpoint, saved);
    }

    fn open_table(&mut self, endpoint: HostEndpoint, saved: Option<(String, Era, bool, Vec<(usize, String)>)>) {
        let (theater, era, fog, saved_slots, is_custom) = match saved {
            Some((t, e, f, slots)) => (t, e, f, slots, false),
            None => (
                self.start_menu.current_scenario().id.to_string(),
                self.start_menu.era,
                true,
                Vec::new(),
                self.start_menu.current_scenario().is_custom,
            ),
        };
        let rules = LobbyRules {
            theater,
            era,
            fog_enabled: fog,
            max_speed: 2.0,
            speed_rule: self.mp.speed_rule,
            pause_quorum: self.mp.pause_quorum,
            ai_backfill: true,
        };
        let mut host = HostSession::new(endpoint, self.mp.player_name.clone(), rules, saved_slots);
        if !is_custom && host.local_polity().is_none() {
            let _ = host.local_claim_polity(Some(self.start_menu.nation_idx));
        }
        let info_short = short_join_info(host.join_info());
        self.net = NetSession::Host(host);
        self.screen = Screen::Lobby;
        self.paused = true;
        self.prev_paused = true;
        self.mp.since_net_tick = 0.0;
        self.mp.chat_unread = 0;
        self.mp.chat_channel = ChatChannel::Table;
        self.mp.ping_mode = false;
        self.set_toast(format!("Hosting table: {info_short}"), true);
    }

    fn join_multiplayer_table(&mut self) {
        let raw = self.mp.join_target.trim();
        if raw.is_empty() {
            self.set_toast("Enter an iroh ticket, Room Code, or host:port first", false);
            return;
        }
        let target = if is_iroh_target(raw) || raw.starts_with("relay://") || raw.contains(':') {
            raw.to_string()
        } else {
            format!("relay://{}/{}", self.mp.relay_addr.trim(), raw.to_ascii_uppercase())
        };
        let target_short = short_join_info(&target);
        match ClientSession::connect(&target, self.mp.player_name.clone(), None) {
            Ok(cl) => {
                self.net = NetSession::Client(cl);
                self.screen = Screen::Lobby;
                self.paused = true;
                self.prev_paused = true;
                self.set_toast(format!("Connecting to {target_short}..."), true);
            }
            Err(e) => {
                self.set_toast(format!("Join failed: {e}"), false);
            }
        }
    }

    fn leave_multiplayer_table(&mut self) {
        match std::mem::replace(&mut self.net, NetSession::Offline) {
            NetSession::Offline => {}
            NetSession::Host(_) => {
                self.set_toast("Closed hosted multiplayer table", true);
            }
            NetSession::Client(cl) => {
                cl.leave();
                self.set_toast("Left multiplayer table", true);
            }
        }
        self.mp.roster_open = false;
        self.mp.chat_open = false;
        self.mp.chat_unread = 0;
        self.mp.ping_mode = false;
        self.mp.pending_host_save = None;
        self.mp.history_requested = false;
        self.open_start_screen();
    }

    fn selected_owner(&self) -> Option<usize> {
        match &self.selection {
            Selection::Army(id) => self.campaign.army(*id).map(|a| a.owner),
            Selection::Fleet(id) => self.campaign.fleet(*id).map(|f| f.owner),
            Selection::Scout(id) => self.campaign.scout(*id).map(|s| s.owner),
            Selection::City(id) => self.campaign.city(*id).map(|c| c.owner),
            Selection::Contact(id) => self.campaign.ghost_contacts().find(|g| g.entity_id == *id).map(|g| g.owner),
            Selection::Group(_) | Selection::None => None,
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>, ok: bool) {
        self.toast = Some((msg.into(), ok, Instant::now()));
    }

    fn start_campaign(&mut self, theater: &str) {
        self.start_campaign_as(theater, 0);
    }

    fn start_observer_campaign(&mut self, theater: &str) {
        self.screen = Screen::Playing;
        self.theater = theater.to_string();
        self.campaign = Campaign::new_observer(&self.world, self.era, theater);
        self.guided_tutorial = GuidedTutorial::inactive();
        self.tactics_drill = TacticsDrillState::inactive();
        self.player_idx = 0;
        self.speed = 2.0;
        self.paused = self.campaign.awaiting_capital;
        self.prev_paused = self.paused;
        self.sim_clock.reset();
        self.alert_tracker.reset();
        self.prev_speed = self.speed;
        self.selection = Selection::None;
        self.box_select = None;
        self.tool = Tool::Command;
        self.hud.summary.reset_for_campaign(theater);
        self.hud.road_from = None;
        self.hud.ledger_open = false;
        self.hud.tech_open = false;
        self.hud.menu_section = None;
        self.hud.camera_target = None;
        self.hud.camera_dist_target = None;
        self.hud.observer_tech_pid = None;
        self.hud.treaty_draft = None;
        self.hud.action_cycle = 0;
        self.hud.alert_toasts.clear();
        self.hud.threats.clear();
        self.alert_tracker.reset();
        self.needs_warmup = true;
        self.sources_dirty = true;
        self.ribbons_dirty = true;
        let cam = natural_frontiers::campaign::scenario_info(theater).camera;
        self.camera.lat = cam.0.to_radians().clamp(-1.48, 1.48);
        self.camera.lon = cam.1.to_radians();
        self.camera.distance = cam.2;
        if self.campaign.awaiting_capital {
            self.set_toast("Click any land on the globe to raise the realms there.", true);
        } else {
            self.set_toast(format!("Watching {theater} at 2×. The AI leads every realm."), true);
        }
        self.last_autosave_day = 0.0;
        self.last_saved_day = 0.0;
        self.sync_sfx_baseline();
        self.start_session();
    }

    fn enter_observer_mode(&mut self) {
        if self.is_observer() {
            return;
        }
        self.campaign.set_observer();
        self.tool = Tool::Command;
        self.hud.road_from = None;
        self.hud.alert_toasts.clear();
        self.hud.threats.clear();
        self.alert_tracker.reset();
        self.hud.menu_section = None;
        self.hud.observer_tech_pid = None;
        self.hud.treaty_draft = None;
        self.selection = Selection::None;
        self.box_select = None;
        self.ribbons_dirty = true;
        self.log_event("observer_mode_entered", json!({ "day": self.campaign.sim_days }));
        self.set_toast("You are now watching. The AI leads every realm.", true);
    }

    fn take_command_of(&mut self, pid: usize) {
        if !self.campaign.polities.get(pid).is_some_and(|p| p.alive) {
            return;
        }
        self.campaign.set_player(pid);
        self.player_idx = pid;
        self.tool = Tool::Command;
        self.selection = Selection::None;
        self.box_select = None;
        self.hud.road_from = None;
        self.hud.menu_section = None;
        self.speed = self.speed.min(8.0);
        self.paused = true;
        self.prev_paused = true;
        self.ribbons_dirty = true;
        if let Some(cap) = self.campaign.cities.iter().find(|c| c.owner == pid && c.is_capital) {
            self.focus_on_with_dist(cap.lat, cap.lon, 1.85);
        }
        let name = self.campaign.polity_name(pid).to_string();
        self.log_event("take_command", json!({ "polity": pid, "name": name }));
        self.set_toast(format!("You now lead {name}. Press Space to resume."), true);
    }

    fn start_campaign_as(&mut self, theater: &str, player_idx: usize) {
        self.screen = Screen::Playing;
        self.theater = theater.to_string();
        let is_tut = theater == TUTORIAL_THEATER && !self.is_mp();
        let drill = TacticsDrill::from_theater(theater).filter(|_| !self.is_mp());
        let is_any_tut = is_tut || drill.is_some();
        if is_any_tut && std::env::var("NF_ERA").is_err() {
            self.era = Era::Napoleonic;
            self.start_menu.era = Era::Napoleonic;
        }
        self.campaign = Campaign::new_for_player(&self.world, self.era, theater, if is_any_tut { 0 } else { player_idx });
        if let Ok(spec) = std::env::var("NF_AI_BRAINS") {
            for msg in self.campaign.apply_wasm_brains_from_spec(&self.world, &self.snapshot, &spec) {
                eprintln!("{msg}");
            }
        }
        self.campaign.difficulty = if is_tut {
            Difficulty::Relaxed
        } else if drill.is_some() {
            Difficulty::Standard
        } else {
            self.start_menu.difficulty
        };
        self.player_idx = self.campaign.player_id();
        self.paused = true;
        self.prev_paused = true;
        self.sim_clock.reset();
        self.alert_tracker.reset();
        self.selection = Selection::None;
        self.box_select = None;
        self.tool = Tool::Command;
        self.hud.summary.reset_for_campaign(theater);
        self.hud.road_from = None;
        self.hud.ledger_open = false;
        self.hud.tech_open = false;
        self.hud.menu_section = None;
        self.hud.camera_target = None;
        self.hud.camera_dist_target = None;
        self.needs_warmup = true;
        self.sources_dirty = true;
        self.ribbons_dirty = true;
        let me = self.player();
        if is_any_tut {
            let cam = natural_frontiers::campaign::scenario_info(theater).camera;
            self.camera.lat = cam.0.to_radians().clamp(-1.48, 1.48);
            self.camera.lon = cam.1.to_radians();
            self.camera.distance = cam.2;
        } else if let Some(cap) = self.campaign.cities.iter().find(|c| c.owner == me && c.is_capital) {
            self.camera.lat = cap.lat.clamp(-1.2, 1.2);
            self.camera.lon = cap.lon;
            self.camera.distance = 1.85;
        } else {
            let cam = natural_frontiers::campaign::scenario_info(theater).camera;
            self.camera.lat = cam.0.to_radians().clamp(-1.48, 1.48);
            self.camera.lon = cam.1.to_radians();
            self.camera.distance = cam.2;
        }
        if self.campaign.awaiting_capital {
            self.set_toast("Click any land on the globe to found your capital.", true);
        } else if is_tut {
            self.set_toast("Welcome to the Interactive Tutorial! Follow the guide on the left at your own pace.", true);
        } else if let Some(d) = drill {
            self.set_toast(format!("Drill: {} — press Space when ready to command.", d.spec().title), true);
        } else {
            let nation = self.campaign.player().map_or("your realm", |p| p.name.as_str());
            self.set_toast(format!("Leading {nation} in {theater}. Press Space to begin."), true);
        }
        // A restart is a new session folder (the old one keeps its final events).
        self.last_autosave_day = 0.0;
        self.last_saved_day = 0.0;
        self.sync_sfx_baseline();
        let force_tut = std::env::var("NF_TUTORIAL").is_ok_and(|v| !v.is_empty() && v != "0");
        if is_tut {
            self.guided_tutorial = GuidedTutorial::start_new();
            self.tactics_drill = TacticsDrillState::inactive();
            self.tutorial = TutorialState::for_new_campaign(true);
        } else if let Some(d) = drill {
            self.guided_tutorial = GuidedTutorial::inactive();
            self.tactics_drill = TacticsDrillState::start(d);
            self.tutorial = TutorialState::for_new_campaign(true);
        } else {
            self.guided_tutorial = GuidedTutorial::inactive();
            self.tactics_drill = TacticsDrillState::inactive();
            self.tutorial = TutorialState::for_new_campaign(
                !force_tut && (self.settings.tutorial_completed || platform::is_automated_run() || self.is_mp()),
            );
        }
        self.start_session();
    }

    fn open_start_screen(&mut self) {
        self.screen = Screen::Start;
        self.paused = true;
        self.prev_paused = true;
        self.sim_clock.reset();
        self.alert_tracker.reset();
        self.selection = Selection::None;
        self.box_select = None;
        self.tool = Tool::Command;
        self.hud.ledger_open = false;
        self.hud.tech_open = false;
        self.hud.summary.open = false;
        self.hud.menu_section = None;
        self.hud.road_from = None;
        self.start_menu.era = self.era;
        self.start_menu.observer = self.campaign.is_observer();
        self.start_menu.load_open = false;
        if let Some(d) = TacticsDrill::from_theater(&self.theater) {
            if let Some(idx) = self.start_menu.scenarios.iter().position(|s| s.is_tutorial) {
                self.start_menu.scenario_idx = idx;
                self.start_menu.tutorial_lesson = TutorialLesson::Tactics(d);
            }
        } else if let Some(idx) = self.start_menu.scenarios.iter().position(|s| s.id == self.theater) {
            self.start_menu.scenario_idx = idx;
            if self.start_menu.scenarios[idx].is_tutorial {
                self.start_menu.tutorial_lesson = TutorialLesson::Fundamentals;
            }
        }
        let max_n = self.start_menu.active_scenario_info().nations.len();
        self.start_menu.nation_idx = if max_n == 0 { 0 } else { self.player_idx.min(max_n - 1) };
        self.rebuild_start_preview(true);
    }

    fn select_tutorial_lesson(&mut self, lesson: TutorialLesson) {
        if self.start_menu.tutorial_lesson == lesson {
            return;
        }
        self.start_menu.tutorial_lesson = lesson;
        self.start_menu.nation_idx = 0;
        self.start_menu.era = Era::Napoleonic;
        self.start_menu.observer = false;
        self.rebuild_start_preview(true);
    }

    fn select_start_scenario(&mut self, idx: usize) {
        if idx >= self.start_menu.scenarios.len() {
            return;
        }
        if self.start_menu.scenario_idx == idx {
            return;
        }
        self.start_menu.scenario_idx = idx;
        self.start_menu.nation_idx = 0;
        if self.start_menu.scenarios[idx].is_tutorial {
            self.start_menu.era = Era::Napoleonic;
            self.start_menu.difficulty = Difficulty::Relaxed;
            self.start_menu.observer = false;
        }
        self.rebuild_start_preview(true);
    }

    fn select_start_era(&mut self, era: Era) {
        if self.start_menu.era == era {
            return;
        }
        self.start_menu.era = era;
        self.era = era;
        self.rebuild_start_preview(false);
    }

    fn select_start_nation(&mut self, nation_idx: usize) {
        let Some(n) = self.start_menu.current_scenario().nations.get(nation_idx).cloned() else {
            return;
        };
        self.start_menu.observer = false;
        self.start_menu.nation_idx = nation_idx;
        self.campaign.set_player(nation_idx);
        let target_dist = self.start_menu.current_scenario().camera.2.min(2.05);
        self.focus_on_with_dist(n.capital_lat_deg.to_radians(), n.capital_lon_deg.to_radians(), target_dist);
    }

    fn rebuild_start_preview(&mut self, focus_overview: bool) {
        let info = self.start_menu.active_scenario_info();
        let era = self.start_menu.era;
        self.era = era;
        self.campaign = Campaign::new_for_player(&self.world, era, info.id, self.start_menu.nation_idx);
        self.needs_warmup = true;
        self.sources_dirty = true;
        self.ribbons_dirty = true;
        if focus_overview {
            let (lat, lon, dist) = info.camera;
            self.focus_on_with_dist(lat.to_radians(), lon.to_radians(), dist);
        }
    }

    fn begin_selected_campaign(&mut self) {
        let info = self.start_menu.active_scenario_info();
        let is_tut = self.start_menu.current_scenario().is_tutorial;
        self.era = self.start_menu.era;
        if self.start_menu.observer && !is_tut {
            self.start_observer_campaign(info.id);
        } else {
            let pidx = if info.is_custom || is_tut { 0 } else { self.start_menu.nation_idx };
            self.start_campaign_as(info.id, pidx);
        }
    }

    fn set_era(&mut self, era: Era) {
        if era == self.era {
            return;
        }
        let from = self.era;
        self.era = era;
        self.campaign.set_era(&self.world, era);
        self.log_event("era_change", json!({ "from": from, "to": era }));
        self.sources_dirty = true;
        self.ribbons_dirty = true;
        self.set_toast(format!("Era: {}", era.label()), true);
    }

    // ---- GPU pipeline -----------------------------------------------------

    fn gpu_frame(&mut self, gl: &glow::Context, real_dt: f32) {
        // 0. Poll multiplayer runtime (host or client) before GPU work.
        let mut client_seed_field = false;
        let mut client_nudge_field = false;
        let mut net_toasts: Vec<(String, bool)> = Vec::new();
        match &mut self.net {
            NetSession::Offline => {}
            NetSession::Host(h) => {
                let res = h.poll(&mut self.campaign, &self.world, &self.snapshot, real_dt);
                if res.sources_dirty {
                    self.sources_dirty = true;
                }
                if res.ribbons_dirty {
                    self.ribbons_dirty = true;
                }
                if res.entered_playing {
                    self.screen = Screen::Playing;
                    self.needs_warmup = true;
                    if let Some(pid) = h.local_polity() {
                        self.player_idx = pid;
                    }
                }
                if h.lobby.phase == SessionPhase::Lobby {
                    if let Some(expected) = self.mp.arena_expected_players {
                        if expected > 0 && h.ready_remote_count() >= expected {
                            let resumed = if let Some((save_state, snap)) = self.mp.pending_host_save.take() {
                                self.era = save_state.era;
                                self.theater = save_state.theater;
                                self.campaign = save_state.campaign;
                                self.campaign.set_observer_view();
                                self.snapshot = snap.clone().unwrap_or_default();
                                self.pending_seed = snap;
                                true
                            } else {
                                let theater = h.lobby.rules.theater.clone();
                                let era = h.lobby.rules.era;
                                self.era = era;
                                self.theater = theater.clone();
                                self.campaign = Campaign::new(&self.world, era, &theater);
                                self.snapshot = FieldSnapshot::new();
                                self.pending_seed = None;
                                false
                            };
                            self.sim_clock.reset();
                            self.alert_tracker.reset();
                            match h.start_match(&mut self.campaign, &self.world, &self.snapshot) {
                                Ok(SessionPhase::Playing) => {
                                    if let Ok(spec) = std::env::var("NF_AI_BRAINS") {
                                        for msg in self.campaign.apply_wasm_brains_from_spec(&self.world, &self.snapshot, &spec) {
                                            eprintln!("{msg}");
                                        }
                                    }
                                    let pause_msg = if resumed {
                                        format!("Day {:.0} — resumed, awaiting orders", self.campaign.sim_days)
                                    } else {
                                        "Day 0 — awaiting opening orders".into()
                                    };
                                    h.force_pause_for_pulse(pause_msg);
                                    self.screen = Screen::Playing;
                                    self.paused = true;
                                    self.speed = h.lobby.active_speed;
                                    self.needs_warmup = true;
                                    self.ribbons_dirty = true;
                                    self.mp.arena_needs_initial_sync = true;
                                    if let Some(pd) = self.mp.arena_pulse_days {
                                        self.mp.arena_next_pulse_day = self.campaign.sim_days + pd;
                                    }
                                    if let Some(ad) = self.mp.arena_autosave_days {
                                        self.mp.arena_next_autosave_day = self.campaign.sim_days + ad;
                                    }
                                    net_toasts.push(("Arena match started! Warming influence field...".into(), true));
                                }
                                Ok(_) => {}
                                Err(e) => net_toasts.push((format!("Arena auto-start failed: {e}"), false)),
                            }
                        }
                    }
                }
                if h.lobby.phase == SessionPhase::Playing {
                    self.paused = h.pause.paused;
                    self.speed = h.lobby.active_speed;
                }
                if res.new_chat_count > 0 && !self.mp.chat_open {
                    self.mp.chat_unread += res.new_chat_count;
                }
                net_toasts.extend(res.toasts);
            }
            NetSession::Client(cl) => {
                let res = cl.poll(&mut self.campaign, &self.world, real_dt);
                if res.new_chat_count > 0 && !self.mp.chat_open {
                    self.mp.chat_unread += res.new_chat_count;
                }
                if self.hud.summary.open && !self.mp.history_requested && self.campaign.history.samples.is_empty() {
                    if cl.request_history().is_ok() {
                        self.mp.history_requested = true;
                    }
                } else if !self.hud.summary.open {
                    self.mp.history_requested = false;
                }
                if res.needs_field_seed {
                    client_seed_field = true;
                    self.snapshot = cl.host_snapshot.clone();
                }
                if res.needs_field_nudge {
                    client_nudge_field = true;
                    self.snapshot = cl.host_snapshot.clone();
                }
                if res.state_updated {
                    self.sources_dirty = true;
                    self.ribbons_dirty = true;
                    self.vision_dirty = true;
                    self.lanes_ribbon_dirty = true;
                    self.roads_ribbon_dirty = true;
                    self.era = self.campaign.era;
                }
                if res.entered_playing {
                    self.screen = Screen::Playing;
                    self.selection = Selection::None;
                    self.alert_tracker.reset();
                    if let Some(pid) = cl.my_polity() {
                        self.player_idx = pid;
                        if let Some(cap) = self.campaign.cities.iter().find(|c| c.owner == pid && c.is_capital) {
                            self.camera.lat = cap.lat.clamp(-1.2, 1.2);
                            self.camera.lon = cap.lon;
                            self.camera.distance = 1.85;
                        }
                    }
                } else if cl.phase() == SessionPhase::Placement && self.screen == Screen::Lobby {
                    self.screen = Screen::Playing;
                    self.campaign.awaiting_capital = true;
                }
                if cl.phase() == SessionPhase::Playing {
                    self.paused = cl.pause.paused;
                    self.speed = cl.active_speed;
                    if let Some(pid) = cl.my_polity() {
                        self.player_idx = pid;
                    }
                }
                net_toasts.extend(res.toasts);
            }
        }
        for (msg, ok) in net_toasts {
            self.set_toast(msg, ok);
        }

        if self.campaign.lanes_dirty && !self.is_net_client() {
            self.campaign.rebuild_lanes(&self.world);
            self.lanes_ribbon_dirty = true;
        }
        let gpu_arc = Arc::clone(&self.gpu);
        let mut gpu = gpu_arc.lock().unwrap();
        if self.campaign.roads_dirty {
            self.campaign.roads_dirty = false;
            let rects = self.campaign.road_dirty_rects.take();
            gpu.sim.set_infra_rects(gl, &self.campaign.road_grid, rects.as_deref());
            self.roads_ribbon_dirty = true;
        }
        if client_seed_field {
            let (land, sea) = self.campaign.build_gpu_sources();
            gpu.sim.reset(gl);
            gpu.sim.set_infra(gl, &self.campaign.road_grid);
            gpu.sim.set_sources(gl, &land, &sea);
            if gpu.sim.seed_from_snapshot(gl, &self.snapshot).is_ok() {
                let params = self.campaign.gpu_sim_params(WARMUP_DT);
                gpu.sim.seed_burst(gl, &params, LOAD_SETTLE_SUBSTEPS);
            }
            self.sources_dirty = false;
            self.vision_dirty = true;
            self.ribbons_dirty = true;
            self.needs_warmup = false;
            self.bloom_left = 0;
        } else if client_nudge_field {
            let _ = gpu.sim.nudge_from_snapshot(gl, &self.snapshot, 0.22, 0.06);
        }
        if self.needs_warmup {
            self.needs_warmup = false;
            let (land, sea) = self.campaign.build_gpu_sources();
            gpu.sim.reset(gl);
            gpu.sim.set_infra(gl, &self.campaign.road_grid);
            self.campaign.road_dirty_rects = None;
            gpu.sim.set_sources(gl, &land, &sea);
            self.bloom_left = 0;
            // A loaded save restores its fluid directly, then settles briefly.
            let seeded = match self.pending_seed.take() {
                Some(snap) => match gpu.sim.seed_from_snapshot(gl, &snap) {
                    Ok(()) => {
                        let params = self.campaign.gpu_sim_params(WARMUP_DT);
                        gpu.sim.seed_burst(gl, &params, LOAD_SETTLE_SUBSTEPS);
                        true
                    }
                    Err(e) => {
                        eprintln!("fluid seed failed, re-blooming: {e}");
                        false
                    }
                },
                None => false,
            };
            if !seeded && !land.is_empty() {
                let params = self.campaign.gpu_sim_params(WARMUP_DT);
                gpu.sim.seed_burst(gl, &params, WARMUP_SUBSTEPS);
                self.bloom_left = warmup_substeps(self.campaign.era).saturating_sub(WARMUP_SUBSTEPS);
            }
            gpu.sim.readback_snapshot(gl, &mut self.snapshot);
            self.campaign.on_snapshot(&self.snapshot);
            self.since_readback = 0.0;
            self.sources_dirty = false;
            self.ribbons_dirty = true;
            self.vision_dirty = true;
            if self.bloom_left == 0 && self.mp.arena_needs_initial_sync {
                self.mp.arena_needs_initial_sync = false;
                if let NetSession::Host(h) = &mut self.net {
                    h.broadcast_full_sync_all(&self.campaign, &self.snapshot);
                }
                self.arena_autosave_pulse();
            }
        } else if self.bloom_left > 0 {
            let n = self.bloom_left.min(BLOOM_SUBSTEPS_PER_FRAME);
            let params = self.campaign.gpu_sim_params(WARMUP_DT);
            gpu.sim.seed_burst(gl, &params, n);
            self.bloom_left -= n;
            self.since_readback += real_dt;
            if self.bloom_left == 0 {
                gpu.sim.readback_snapshot(gl, &mut self.snapshot);
                self.campaign.on_snapshot(&self.snapshot);
                self.since_readback = 0.0;
                self.vision_dirty = true;
                self.lanes_ribbon_dirty = true;
                self.roads_ribbon_dirty = true;
                if self.mp.arena_needs_initial_sync {
                    self.mp.arena_needs_initial_sync = false;
                    if let NetSession::Host(h) = &mut self.net {
                        h.broadcast_full_sync_all(&self.campaign, &self.snapshot);
                    }
                    self.arena_autosave_pulse();
                }
            } else {
                if gpu.sim.poll_readback(gl, &mut self.snapshot) {
                    self.campaign.on_snapshot(&self.snapshot);
                    self.vision_dirty = true;
                }
                if self.since_readback >= READBACK_PERIOD {
                    gpu.sim.enqueue_readback(gl);
                    self.since_readback = 0.0;
                }
            }
        }

        let running = self.screen == Screen::Playing
            && !self.paused
            && self.bloom_left == 0
            && !self.campaign.awaiting_capital
            && self.campaign.game_over.is_none();
        self.last_substeps = 0;
        if self.is_net_client() {
            // Remote client: never run Campaign::tick locally; run visual-only 1440x720 PDE
            // on known cities, roads, and fog-visible units for sharp river tendrils.
            if running {
                self.since_sources += real_dt;
                if self.sources_dirty || self.since_sources >= SOURCE_PERIOD {
                    let (land, sea) = self.campaign.build_gpu_sources();
                    gpu.sim.set_sources(gl, &land, &sea);
                    self.since_sources = 0.0;
                    self.sources_dirty = false;
                }
                let frame_days = real_dt * DAYS_PER_SECOND * self.speed;
                if frame_days > 0.0 {
                    let max_dt = self.campaign.max_gpu_substep_days();
                    let n = ((frame_days / max_dt).ceil() as u32).clamp(1, MAX_SUBSTEPS_PER_FRAME);
                    let dt = (frame_days / n as f32).min(0.25);
                    let params = self.campaign.gpu_sim_params(dt);
                    gpu.sim.step(gl, &params, n);
                    self.last_substeps = n;
                }
                self.since_ribbons += real_dt;
                if self.since_ribbons >= 0.1 {
                    self.since_ribbons = 0.0;
                    self.paths_dirty = true;
                }
            }
        } else if running {
            // Collect any completed async PBO readback before stepping the campaign (zero GPU stall).
            let mut got_fresh_snapshot = false;
            let _s = bench::scope("sim: readback");
            // While filming, the readback asked for last frame always lands on this one.
            if self.film.is_some() {
                unsafe { glow::HasContext::finish(gl) };
            }
            if gpu.sim.poll_readback(gl, &mut self.snapshot) {
                got_fresh_snapshot = true;
                self.campaign.on_snapshot(&self.snapshot);
                self.vision_dirty = true;
                self.lanes_ribbon_dirty = true;
                if !self.campaign.roads.is_empty() {
                    self.roads_ribbon_dirty = true;
                }
            }
            drop(_s);
            let frame_sim_days = real_dt * DAYS_PER_SECOND * self.speed;
            let ticks = self.sim_clock.prepare(frame_sim_days);
            let step_days = self.sim_clock.step_days();
            let mut executed = 0u32;
            let sim_start = Instant::now();
            for _ in 0..ticks {
                let _s = bench::scope("sim: campaign tick");
                self.campaign.tick(step_days, &self.world, &self.snapshot);
                drop(_s);
                self.sim_clock.commit_tick();
                executed += 1;
                if self.campaign.game_over.is_some() {
                    self.sim_clock.reset_remainder();
                    break;
                }
                if executed < ticks && self.film.is_none() && sim_start.elapsed() >= SIM_TICK_FRAME_BUDGET {
                    self.sim_clock.reset_remainder();
                    break;
                }
            }
            let stepped_days = executed as f32 * step_days;
            if executed > 0 {
                self.vision_dirty = true;
                self.era = self.campaign.era;
            }
            if self.campaign.roads_dirty {
                self.campaign.roads_dirty = false;
                let rects = self.campaign.road_dirty_rects.take();
                gpu.sim.set_infra_rects(gl, &self.campaign.road_grid, rects.as_deref());
                self.roads_ribbon_dirty = true;
            }
            self.since_sources += real_dt;
            if self.sources_dirty || self.since_sources >= SOURCE_PERIOD {
                let _s = bench::scope("gl: sources");
                let (land, sea) = self.campaign.build_gpu_sources();
                gpu.sim.set_sources(gl, &land, &sea);
                bench::gpu_fence(gl);
                self.since_sources = 0.0;
                self.sources_dirty = false;
            }
            if stepped_days > 0.0 {
                let max_dt = self.campaign.max_gpu_substep_days();
                let n = ((stepped_days / max_dt).ceil() as u32).clamp(1, MAX_SUBSTEPS_PER_FRAME);
                let dt = (stepped_days / n as f32).min(0.25);
                let _s = bench::scope("gl: fluid step");
                let params = self.campaign.gpu_sim_params(dt);
                gpu.sim.step(gl, &params, n);
                bench::gpu_fence(gl);
                self.last_substeps = n;
            }
            self.since_readback += real_dt;
            self.since_ribbons += real_dt;
            if self.since_readback >= READBACK_PERIOD {
                let _s = bench::scope("gl: readback");
                gpu.sim.enqueue_readback(gl);
                bench::gpu_fence(gl);
                self.since_readback = 0.0;
            }
            if self.since_ribbons >= 0.1 {
                self.since_ribbons = 0.0;
                self.paths_dirty = true;
                if self.campaign.has_growing_roads() {
                    self.roads_ribbon_dirty = true;
                }
            }
            let mut hit_pulse_pause = false;
            if let Some(pd) = self.mp.arena_pulse_days {
                if self.campaign.game_over.is_some() || self.campaign.sim_days >= self.mp.arena_next_pulse_day {
                    hit_pulse_pause = true;
                    while self.mp.arena_next_pulse_day <= self.campaign.sim_days + 1e-3 {
                        self.mp.arena_next_pulse_day += pd;
                    }
                    gpu.sim.readback_snapshot(gl, &mut self.snapshot);
                    self.campaign.on_snapshot(&self.snapshot);
                    self.since_readback = 0.0;
                    got_fresh_snapshot = true;
                    self.paused = true;
                    self.sim_clock.reset_remainder();
                }
            }
            if let NetSession::Host(h) = &mut self.net {
                if hit_pulse_pause {
                    let msg = if self.campaign.game_over.is_some() {
                        "Campaign concluded".into()
                    } else {
                        format!("Day {:.0} — awaiting orders", self.campaign.sim_days)
                    };
                    h.force_pause_for_pulse(msg);
                    self.mp.since_net_tick = 0.0;
                    h.broadcast_tick(&self.campaign, &self.snapshot, true);
                } else {
                    self.mp.since_net_tick += real_dt;
                    if self.mp.since_net_tick >= 0.10 || got_fresh_snapshot {
                        self.mp.since_net_tick = 0.0;
                        h.broadcast_tick(&self.campaign, &self.snapshot, got_fresh_snapshot);
                    }
                }
            }
            if hit_pulse_pause {
                self.arena_autosave_pulse();
            } else if let Some(ad) = self.mp.arena_autosave_days {
                if self.campaign.game_over.is_some() || self.campaign.sim_days >= self.mp.arena_next_autosave_day {
                    while self.mp.arena_next_autosave_day <= self.campaign.sim_days + 1e-3 {
                        self.mp.arena_next_autosave_day += ad;
                    }
                    self.arena_autosave_pulse();
                }
            }
        } else {
            self.sim_clock.reset_remainder();
            if self.sources_dirty {
                // Paused edits (new city / port / army) show up immediately.
                let (land, sea) = self.campaign.build_gpu_sources();
                gpu.sim.set_sources(gl, &land, &sea);
                self.sources_dirty = false;
                self.campaign.refresh_vision();
                self.vision_dirty = true;
            }
            if let NetSession::Host(h) = &mut self.net {
                self.mp.since_net_tick += real_dt;
                if self.mp.since_net_tick >= 0.25 {
                    self.mp.since_net_tick = 0.0;
                    h.broadcast_tick(&self.campaign, &self.snapshot, false);
                }
            }
        }
        // Upload live vision mask only when vision changed.
        if self.vision_dirty && self.campaign.fog_active() {
            self.vision_dirty = false;
            let _s = bench::scope("gl: vision upload");
            gpu.globe.update_vision(gl, &self.campaign.vision);
        }

        // F9 inspector: exact fp32 field values under the cursor, a few times a second.
        self.since_probe += real_dt;
        if !self.debug {
            self.probe = None;
        } else if self.since_probe >= PROBE_PERIOD {
            self.since_probe = 0.0;
            self.probe = self.hover.map(|(lat, lon)| {
                let (x, y) = self.world.latlon_to_px(lat, lon);
                let (land, sea) = gpu.sim.read_pixel(gl, x, y);
                DebugProbe { px: (x, y), land, sea }
            });
        }

        if self.ribbons_dirty {
            self.ribbons_dirty = false;
            self.roads_ribbon_dirty = true;
            self.lanes_ribbon_dirty = true;
            self.paths_dirty = true;
        }
        if self.roads_ribbon_dirty || self.lanes_ribbon_dirty || self.paths_dirty {
            if matches!(self.screen, Screen::Start | Screen::Lobby) {
                if self.roads_ribbon_dirty {
                    gpu.globe.update_roads(gl, &[]);
                    self.roads_ribbon_dirty = false;
                }
                if self.lanes_ribbon_dirty {
                    gpu.globe.update_shipping_lanes(gl, &[]);
                    self.lanes_ribbon_dirty = false;
                }
                if self.paths_dirty {
                    gpu.globe.update_unit_paths(gl, &[]);
                    self.paths_dirty = false;
                }
            } else {
                if self.roads_ribbon_dirty {
                    self.roads_ribbon_dirty = false;
                    let _s = bench::scope("ribbons: roads");
                    let roads: Vec<RibbonPath> = if self.overlays.roads { self.road_ribbons() } else { Vec::new() };
                    gpu.globe.update_roads(gl, &roads);
                }
                if self.lanes_ribbon_dirty {
                    self.lanes_ribbon_dirty = false;
                    let _s = bench::scope("ribbons: lanes");
                    let lanes: Vec<RibbonPath> = if self.overlays.lanes { self.lane_ribbons() } else { Vec::new() };
                    gpu.globe.update_shipping_lanes(gl, &lanes);
                }
                if self.paths_dirty {
                    self.paths_dirty = false;
                    let _s = bench::scope("ribbons: paths");
                    let paths = self.unit_paths();
                    gpu.globe.update_unit_paths(gl, &paths);
                }
            }
        }
    }

    /// Overland road & railway ribbons for the globe renderer, scaled crisply by overland cargo.
    /// Unfinished corridors render their laid prefix at full tier style and their remaining
    /// planned route ahead of the growing railhead as a faint surveyed trace (or underlying Road).
    fn road_ribbons(&self) -> Vec<RibbonPath> {
        let mut out = Vec::new();
        let tier_style = |tier: RoadTier, vol: f32, h: f32| match tier {
            RoadTier::Road => (
                [
                    0.78 + 0.18 * vol,
                    0.66 + 0.18 * vol,
                    0.44 + 0.12 * vol,
                    0.86 + 0.12 * vol,
                ],
                0.05 + 0.40 * h,
                0.64 + 0.68 * vol,
            ),
            RoadTier::Rail => (
                [
                    0.78 + 0.18 * vol,
                    0.80 + 0.17 * vol,
                    0.82 + 0.16 * vol,
                    0.92 + 0.08 * vol,
                ],
                0.55 + 0.45 * h,
                0.86 + 0.74 * vol,
            ),
        };
        for r in &self.campaign.roads {
            if r.waypoints.len() < 2 {
                continue;
            }
            let vol = road_volume(r.cargo_value);
            let h = r.throughput.clamp(0.0, 1.0);
            if r.is_complete() {
                let pts: Vec<Vec3> = r.waypoints.iter().map(|&(la, lo)| latlon_to_unit(la, lo)).collect();
                let (col, thr, w) = tier_style(r.tier, vol, h);
                out.push(RibbonPath {
                    points: pts,
                    color: col,
                    throughput: thr,
                    at_sea: false,
                    width_scale: w,
                });
            } else {
                let (built, planned) = r.split_at_frac(r.built_frac);
                if built.len() >= 2 {
                    let pts: Vec<Vec3> = built.iter().map(|&(la, lo)| latlon_to_unit(la, lo)).collect();
                    let (col, thr, w) = tier_style(r.tier, vol, h);
                    out.push(RibbonPath {
                        points: pts,
                        color: col,
                        throughput: thr,
                        at_sea: false,
                        width_scale: w,
                    });
                }
                if planned.len() >= 2 {
                    let pts: Vec<Vec3> = planned.iter().map(|&(la, lo)| latlon_to_unit(la, lo)).collect();
                    if let Some(base) = r.base_tier {
                        let (mut col, thr, w) = tier_style(base, vol, h);
                        if r.build_stalled {
                            col = [0.85, 0.45, 0.36, 0.72];
                        }
                        out.push(RibbonPath {
                            points: pts,
                            color: col,
                            throughput: thr,
                            at_sea: false,
                            width_scale: w,
                        });
                    } else {
                        let col = if r.build_stalled {
                            [0.86, 0.36, 0.30, 0.32]
                        } else {
                            [0.88, 0.74, 0.42, 0.34]
                        };
                        out.push(RibbonPath {
                            points: pts,
                            color: col,
                            throughput: 0.15,
                            at_sea: false,
                            width_scale: 0.46,
                        });
                    }
                }
            }
        }
        out
    }

    /// Shipping-lane ribbons. Under fog a rival lane only shows along the
    /// stretches inside the player's live vision.
    fn lane_ribbons(&self) -> Vec<RibbonPath> {
        let c = &self.campaign;
        let me = self.player();
        let fog = c.fog_active();
        let mut out = Vec::new();
        for l in &c.lanes {
            // Idle feeders draw thin and subtle; trunk arteries bold and bright.
            let vol = lane_volume(l.cargo_value);
            let is_allied_lane = l.partner_owner.is_some();
            let col = if is_allied_lane {
                [0.92, 0.80, 0.42]
            } else {
                lighten(c.polities[l.owner].color, 0.25 + 0.25 * vol)
            };
            let ribbon = |pts: Vec<Vec3>| RibbonPath {
                width_scale: 0.55 + 1.30 * vol,
                ..RibbonPath::new(pts, [col[0], col[1], col[2], 0.55 + 0.42 * vol], l.throughput, true)
            };
            let ours = l.owner == me || l.partner_owner == Some(me) || c.are_allied(me, l.owner);
            if !fog || ours {
                out.push(ribbon(l.waypoints.iter().map(|&(a, b)| latlon_to_unit(a, b)).collect()));
                continue;
            }
            let mut run: Vec<Vec3> = Vec::new();
            for &(la, lo) in &l.samples {
                if c.is_visible_to_player(la, lo) {
                    run.push(latlon_to_unit(la, lo));
                } else {
                    if run.len() >= 2 {
                        out.push(ribbon(std::mem::take(&mut run)));
                    }
                    run.clear();
                }
            }
            if run.len() >= 2 {
                out.push(ribbon(run));
            }
        }
        out
    }

    /// Route ribbons: the selected unit brightly, other player units subtly.
    /// In Observer Mode, shows the selected unit brightly and either the selected
    /// realm's marching forces or subtle global movements.
    fn unit_paths(&self) -> Vec<RibbonPath> {
        let obs = self.is_observer();
        let human = self.campaign.live_player();
        let focus_realm = if obs { self.selected_owner() } else { None };
        let show_bg = |owner: usize| -> Option<f32> {
            if obs {
                if let Some(fr) = focus_realm {
                    (owner == fr).then_some(0.42)
                } else {
                    Some(0.24)
                }
            } else {
                (human == Some(owner)).then_some(0.38)
            }
        };
        let mut out = Vec::new();
        for a in &self.campaign.armies {
            let selected = self.selection.is_unit_selected(PursuitTarget::Army(a.id));
            let Some(alpha) = (if selected { Some(1.0) } else { show_bg(a.owner) }) else {
                continue;
            };
            if a.waypoints.is_empty() {
                continue;
            }
            let base = lighten(self.campaign.polities[a.owner].color, 0.45);
            let color = [base[0], base[1], base[2], alpha];
            // Split into land / sea legs (each leg shares its boundary point).
            let mut leg: Vec<Vec3> = vec![latlon_to_unit(a.lat, a.lon)];
            let mut leg_sea = a.waypoints[0].2;
            for &(la, lo, sea) in &a.waypoints {
                let p = latlon_to_unit(la, lo);
                leg.push(p);
                if sea != leg_sea {
                    out.push(RibbonPath::new(std::mem::replace(&mut leg, vec![p]), color, 1.0, leg_sea));
                    leg_sea = sea;
                }
            }
            out.push(RibbonPath::new(leg, color, 1.0, leg_sea));
        }
        for f in &self.campaign.fleets {
            let selected = self.selection.is_unit_selected(PursuitTarget::Fleet(f.id));
            let Some(alpha) = (if selected { Some(1.0) } else { show_bg(f.owner) }) else {
                continue;
            };
            if f.waypoints.is_empty() {
                continue;
            }
            let base = lighten(self.campaign.polities[f.owner].color, 0.55);
            let mut pts = vec![latlon_to_unit(f.lat, f.lon)];
            pts.extend(f.waypoints.iter().map(|&(a, b)| latlon_to_unit(a, b)));
            out.push(RibbonPath::new(pts, [base[0], base[1], base[2], alpha], 1.0, true));
        }
        for s in &self.campaign.scouts {
            let selected = self.selection.is_unit_selected(PursuitTarget::Scout(s.id));
            let bg = if obs {
                focus_realm.filter(|&fr| fr == s.owner).map(|_| 0.30)
            } else {
                (human == Some(s.owner)).then_some(0.32)
            };
            let Some(alpha) = (if selected { Some(0.95) } else { bg }) else {
                continue;
            };
            if s.waypoints.is_empty() {
                continue;
            }
            let base = lighten([0.55, 0.95, 0.92], 0.2);
            let color = [base[0], base[1], base[2], alpha];
            let mut leg: Vec<Vec3> = vec![latlon_to_unit(s.lat, s.lon)];
            let mut leg_sea = s.waypoints[0].2;
            for &(la, lo, sea) in &s.waypoints {
                let p = latlon_to_unit(la, lo);
                leg.push(p);
                if sea != leg_sea {
                    out.push(RibbonPath::new(std::mem::replace(&mut leg, vec![p]), color, 1.0, leg_sea));
                    leg_sea = sea;
                }
            }
            out.push(RibbonPath::new(leg, color, 1.0, leg_sea));
        }
        out
    }

    // ---- Input --------------------------------------------------------------

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        // Global settings, fullscreen & font-size shortcuts work on both the Start Screen and in-game.
        let mut toggle_settings = false;
        let mut toggle_help = false;
        let mut toggle_fullscreen = false;
        let mut close_leave = false;
        let mut font_delta: f32 = 0.0;
        let mut font_reset = false;
        ctx.input(|i| {
            let cmd = i.modifiers.command || i.modifiers.ctrl;
            if self.pending_leave.is_some() && i.key_pressed(egui::Key::Escape) {
                close_leave = true;
            }
            if cmd && i.key_pressed(egui::Key::Comma) {
                toggle_settings = true;
            }
            if i.key_pressed(egui::Key::F1) || i.key_pressed(egui::Key::Questionmark) {
                toggle_help = true;
            }
            if (i.modifiers.alt && i.key_pressed(egui::Key::Enter))
                || (!cfg!(target_os = "macos") && i.key_pressed(egui::Key::F11))
            {
                toggle_fullscreen = true;
            }
            if cmd && (i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals)) {
                font_delta = 0.05;
            } else if cmd && i.key_pressed(egui::Key::Minus) {
                font_delta = -0.05;
            } else if cmd && i.key_pressed(egui::Key::Num0) {
                font_reset = true;
            }
        });
        if close_leave {
            self.pending_leave = None;
            return;
        }
        if toggle_fullscreen {
            self.settings.display_mode = if self.settings.display_mode.is_fullscreen() {
                DisplayMode::Windowed
            } else {
                DisplayMode::Fullscreen
            };
            self.sync_theme_if_needed(ctx);
            self.persist_settings();
        }
        if self.pending_leave.is_some() {
            return;
        }
        if toggle_settings {
            self.hud.settings_open = !self.hud.settings_open;
        }
        if toggle_help {
            self.hud.help_open = !self.hud.help_open;
        }
        if font_reset {
            if (self.settings.ui_font_scale - 1.0).abs() > 1e-4 {
                self.settings.ui_font_scale = 1.0;
                self.sync_theme_if_needed(ctx);
                self.persist_settings();
                self.set_toast("UI font size reset to 100%", true);
            }
        } else if font_delta.abs() > 1e-4 && self.settings.step_ui_font(font_delta) {
            self.sync_theme_if_needed(ctx);
            self.persist_settings();
            self.set_toast(format!("UI font size: {:.0}%", self.settings.ui_font_scale * 100.0), true);
        }

        if self.screen == Screen::Lobby {
            return;
        }
        if self.screen == Screen::Start {
            let mut begin = false;
            let mut step_nation: i32 = 0;
            let mut close_settings = false;
            ctx.input(|i| {
                if i.key_pressed(egui::Key::Escape) && (self.hud.settings_open || self.hud.credits_open || self.hud.help_open) {
                    close_settings = true;
                }
                if i.key_pressed(egui::Key::F9) {
                    self.debug = !self.debug;
                }
                if !self.hud.settings_open && !self.hud.credits_open && !self.hud.help_open {
                    if i.key_pressed(egui::Key::Enter) {
                        begin = true;
                    }
                    if i.key_pressed(egui::Key::ArrowDown) {
                        step_nation = 1;
                    } else if i.key_pressed(egui::Key::ArrowUp) {
                        step_nation = -1;
                    }
                }
            });
            if close_settings {
                self.hud.settings_open = false;
                self.hud.credits_open = false;
                self.hud.help_open = false;
            }
            if step_nation != 0 {
                let count = self.start_menu.current_scenario().nations.len();
                if count > 0 {
                    let next = (self.start_menu.nation_idx as i32 + step_nation).rem_euclid(count as i32) as usize;
                    self.select_start_nation(next);
                }
            }
            if begin {
                self.begin_selected_campaign();
            }
            return;
        }
        let mut deselect = false;
        let mut report = false;
        let mut disband = false;
        let mut split = false;
        let mut combine = false;
        let mut halt = false;
        let mut toggle_posture = false;
        let mut toggle_pause = false;
        let mut speed_step = 0i32;
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Space) {
                toggle_pause = true;
            }
            if i.key_pressed(egui::Key::F9) {
                self.debug = !self.debug;
            }
            if i.key_pressed(egui::Key::L) {
                self.hud.ledger_open = !self.hud.ledger_open;
            }
            if i.key_pressed(egui::Key::D) {
                self.toggle_ledger(LedgerTab::Diplomacy);
            }
            if i.key_pressed(egui::Key::G) {
                self.toggle_ledger(LedgerTab::Relations);
            }
            if !self.is_observer() && i.key_pressed(egui::Key::B) {
                self.toggle_ledger(LedgerTab::Cities);
            }
            if !i.modifiers.command && !i.modifiers.ctrl {
                if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
                    speed_step = 1;
                } else if i.key_pressed(egui::Key::Minus) {
                    speed_step = -1;
                }
            }
            if i.key_pressed(egui::Key::O) {
                self.hud.outliner_open = !self.hud.outliner_open;
                self.settings.show_outliner = self.hud.outliner_open;
                self.persist_settings();
                self.record_guided(GuidedEvent::ToggledMapLayer);
            }
            if i.key_pressed(egui::Key::T) {
                self.hud.tech_open = !self.hud.tech_open;
            }
            report = i.key_pressed(egui::Key::F12);
            if self.is_observer() {
                for (k, spd) in [
                    (egui::Key::Num1, 1.0),
                    (egui::Key::Num2, 2.0),
                    (egui::Key::Num3, 4.0),
                    (egui::Key::Num4, 8.0),
                    (egui::Key::Num5, 16.0),
                ] {
                    if i.key_pressed(k) {
                        self.speed = spd;
                        self.paused = false;
                    }
                }
            } else {
                for (k, t) in [
                    (egui::Key::Num1, Tool::Command),
                    (egui::Key::Num2, Tool::FoundCity),
                    (egui::Key::Num3, Tool::RaiseArmy),
                    (egui::Key::Num4, Tool::BuildFleet),
                    (egui::Key::Num5, Tool::RaiseScout),
                    (egui::Key::Num6, Tool::BuildRoad),
                ] {
                    if i.key_pressed(k) {
                        self.tool = t;
                        if t != Tool::BuildRoad {
                            self.hud.road_from = None;
                        }
                    }
                }
                disband = i.key_pressed(egui::Key::X);
                split = i.key_pressed(egui::Key::S);
                combine = i.key_pressed(egui::Key::M);
                halt = i.key_pressed(egui::Key::H);
                toggle_posture = i.key_pressed(egui::Key::P);
            }
            deselect = i.key_pressed(egui::Key::Escape);
        });
        if disband {
            match self.selection {
                Selection::Army(id) => self.apply_unit_action(UnitAction::DisbandArmy(id)),
                Selection::Fleet(id) => self.apply_unit_action(UnitAction::DisbandFleet(id)),
                Selection::Scout(id) => self.apply_unit_action(UnitAction::DisbandScout(id)),
                Selection::Group(_) => self.set_toast("Disband one unit at a time (select a single unit first)", false),
                _ => {}
            }
        }
        if split {
            let me = self.player();
            let army_ids: Vec<u32> = self
                .selection
                .units()
                .into_iter()
                .filter_map(|u| match u {
                    PursuitTarget::Army(id) if self.campaign.army(id).is_some_and(|a| a.owner == me) => Some(id),
                    _ => None,
                })
                .collect();
            if !army_ids.is_empty() {
                self.apply_unit_action(UnitAction::SplitArmies(army_ids));
            }
        }
        if combine {
            let me = self.player();
            let army_ids: Vec<u32> = self
                .selection
                .units()
                .into_iter()
                .filter_map(|u| match u {
                    PursuitTarget::Army(id) if self.campaign.army(id).is_some_and(|a| a.owner == me) => Some(id),
                    _ => None,
                })
                .collect();
            if army_ids.len() >= 2 {
                self.apply_unit_action(UnitAction::CombineArmies(army_ids));
            } else if let [id] = army_ids.as_slice() {
                if let Some(&other) = self.campaign.merge_candidates(*id).first() {
                    self.apply_unit_action(UnitAction::Merge(*id, other));
                } else {
                    self.set_toast("No friendly army within 110 km to merge (Shift-select two armies to rally & combine)", false);
                }
            }
        }
        if halt {
            let me = self.player();
            let mine: Vec<PursuitTarget> = self
                .selection
                .units()
                .into_iter()
                .filter(|&u| self.campaign.target_info(u).is_some_and(|i| i.0 == me))
                .collect();
            if !mine.is_empty() {
                self.apply_unit_action(UnitAction::HaltUnits(mine));
            }
        }
        if toggle_posture {
            let me = self.player();
            let mine: Vec<PursuitTarget> = self
                .selection
                .units()
                .into_iter()
                .filter(|&u| {
                    matches!(u, PursuitTarget::Army(_) | PursuitTarget::Fleet(_))
                        && self.campaign.target_info(u).is_some_and(|i| i.0 == me)
                })
                .collect();
            if !mine.is_empty() {
                let any_engage = mine
                    .iter()
                    .any(|&u| self.campaign.unit_posture(u) == Some(UnitPosture::Engage));
                let next = if any_engage { UnitPosture::Hold } else { UnitPosture::Engage };
                self.apply_unit_action(UnitAction::SetPosture(mine, next));
            }
        }
        if toggle_pause {
            self.toggle_pause_or_vote();
        }
        if speed_step != 0 {
            let speeds = self.speed_steps();
            let at = speeds.iter().position(|v| (self.speed - v).abs() < 0.01).unwrap_or(0) as i32;
            let next = speeds[(at + speed_step).clamp(0, speeds.len() as i32 - 1) as usize];
            if next != self.speed {
                self.request_speed_or_set(next);
            }
        }
        if deselect {
            if self.hud.credits_open {
                self.hud.credits_open = false;
            } else if self.hud.help_open {
                self.hud.help_open = false;
            } else if self.hud.settings_open {
                self.hud.settings_open = false;
            } else if self.hud.treaty_draft.is_some() {
                self.hud.treaty_draft = None;
            } else if self.hud.summary.open {
                self.hud.summary.open = false;
            } else if self.hud.tech_open {
                self.hud.tech_open = false;
            } else if self.hud.ledger_open {
                self.hud.ledger_open = false;
            } else if self.hud.road_from.is_some() {
                self.hud.road_from = None;
            } else {
                self.tool = Tool::Command;
                self.selection = Selection::None;
                self.box_select = None;
                self.ribbons_dirty = true;
            }
        }
        if report {
            self.request_report(ctx);
        }
    }

    fn surface_point(&self, lat: f32, lon: f32, lift: f32) -> Vec3 {
        let e = self.world.elev_at(lat, lon).clamp(0.0, 6500.0);
        latlon_to_unit(lat, lon) * (1.0 + RELIEF_LIFT * e / 6500.0 + lift)
    }

    #[inline]
    fn screen_with(&self, proj: &CameraProjector, lat: f32, lon: f32) -> Option<Pos2> {
        proj.project(self.surface_point(lat, lon, 0.004))
    }

    fn screen(&self, lat: f32, lon: f32, rect: Rect) -> Option<Pos2> {
        self.camera.project_to_screen(self.surface_point(lat, lon, 0.004), rect)
    }

    fn site_attack_status(
        &self,
        owner: usize,
        lat: f32,
        lon: f32,
        siege: f32,
        siege_by: Option<usize>,
    ) -> SiteAttackStatus {
        // Fast zero-alloc early exit for the 99% of sites that are calm.
        let has_attacker = self.campaign.armies.iter().any(|a| {
            self.campaign.are_at_war(owner, a.owner) && self.campaign.army_reaches_site(&self.world, a, lat, lon)
        });
        if !has_attacker && siege <= 0.05 {
            return SiteAttackStatus::Calm;
        }
        let all_attackers: Vec<(usize, f32)> = self
            .campaign
            .armies
            .iter()
            .filter(|a| self.campaign.are_at_war(owner, a.owner) && self.campaign.army_reaches_site(&self.world, a, lat, lon))
            .map(|a| (a.owner, a.men_k))
            .collect();
        let all_defenders: Vec<usize> = self
            .campaign
            .armies
            .iter()
            .filter(|a| self.campaign.is_friendly(owner, a.owner) && self.campaign.army_reaches_site(&self.world, a, lat, lon))
            .map(|a| a.owner)
            .collect();
        let mut active_attackers: Vec<(usize, f32)> = all_attackers
            .iter()
            .copied()
            .filter(|&(att_owner, _)| !all_defenders.iter().any(|&def_owner| self.campaign.are_at_war(att_owner, def_owner)))
            .collect();
        let blocking_defenders = all_defenders
            .iter()
            .filter(|&&def_owner| all_attackers.iter().any(|&(att_owner, _)| self.campaign.are_at_war(att_owner, def_owner)))
            .count();

        if !all_attackers.is_empty() && active_attackers.is_empty() && blocking_defenders > 0 {
            let mut sorted = all_attackers;
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            return SiteAttackStatus::Contested {
                attackers: sorted.len(),
                defenders: blocking_defenders,
                lead_attacker: sorted[0].0,
            };
        }
        if !active_attackers.is_empty() || siege > 0.05 {
            active_attackers.sort_by(|a, b| b.1.total_cmp(&a.1));
            let attacker = siege_by.or_else(|| active_attackers.first().map(|a| a.0)).unwrap_or(0);
            let field = self.snapshot.sample_land(lat, lon);
            let rate = if active_attackers.is_empty() {
                0.0
            } else if field[attacker.min(MAX_POLITIES - 1)] > field[owner.min(MAX_POLITIES - 1)] {
                3.0
            } else {
                1.0
            };
            return SiteAttackStatus::UnderSiege {
                attacker,
                attackers: active_attackers.len(),
                progress: siege,
                rate,
            };
        }
        SiteAttackStatus::Calm
    }

    /// Deterministically fan out stacked stationary units (and co-moving stacks
    /// of the same realm) while keeping moving units pinned to their true screen
    /// anchors so passing other ships/armies never visually slows or drags them.
    fn layout_units(&self, rect: Rect) -> Vec<UnitBadge> {
        let human = self.campaign.live_player();
        let c = &self.campaign;
        // Military fog: rival units only show while inside live vision.
        let seen = |owner: usize, lat: f32, lon: f32| human == Some(owner) || c.is_visible_to_player(lat, lon);
        let units = c
            .armies
            .iter()
            .map(|a| {
                (
                    PursuitTarget::Army(a.id),
                    UnitKind::Army,
                    a.id,
                    a.owner,
                    a.lat,
                    a.lon,
                    !a.waypoints.is_empty() && a.landing_penalty_days <= 0.0,
                    a.in_combat,
                    a.vel_km_per_day,
                    a.vel_bearing,
                )
            })
            .chain(c.fleets.iter().map(|f| {
                (
                    PursuitTarget::Fleet(f.id),
                    UnitKind::Fleet,
                    f.id,
                    f.owner,
                    f.lat,
                    f.lon,
                    !f.waypoints.is_empty(),
                    f.in_combat,
                    f.vel_km_per_day,
                    f.vel_bearing,
                )
            }))
            .chain(c.scouts.iter().map(|s| {
                (
                    PursuitTarget::Scout(s.id),
                    UnitKind::Scout,
                    s.id,
                    s.owner,
                    s.lat,
                    s.lon,
                    !s.waypoints.is_empty(),
                    false,
                    s.vel_km_per_day,
                    s.vel_bearing,
                )
            }));
        let proj = self.camera.projector(rect);
        let mut badges: Vec<UnitBadge> = Vec::new();
        for (unit, kind, id, owner, lat, lon, moving, in_combat, vel_km_per_day, vel_bearing) in units {
            if !seen(owner, lat, lon) {
                continue;
            }
            if let Some(sp) = self.screen_with(&proj, lat, lon) {
                badges.push(UnitBadge {
                    unit,
                    owner,
                    kind,
                    id,
                    anchor: sp,
                    pos: sp,
                    fanned: false,
                    moving,
                    in_combat,
                    vel_km_per_day,
                    vel_bearing,
                });
            }
        }

        let mut sites: Vec<Pos2> = Vec::new();
        for ci in &self.campaign.cities {
            if let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) {
                sites.push(sp);
            }
        }

        layout_unit_badges(&mut badges, &sites, human.unwrap_or(usize::MAX));
        badges
    }

    fn snap_order_site(&self, pos: Pos2, rect: Rect) -> Option<OrderSite> {
        let mut best: Option<(f32, OrderSite)> = None;
        for ci in &self.campaign.cities {
            if let Some(sp) = self.screen(ci.lat, ci.lon, rect) {
                let d = sp.distance(pos);
                if d <= SITE_SNAP_PX && best.as_ref().map_or(true, |b| d < b.0) {
                    best = Some((
                        d,
                        OrderSite {
                            name: ci.name.clone(),
                            screen: sp,
                            land: (ci.lat, ci.lon),
                            water: ci.water_pos(),
                        },
                    ));
                }
            }
        }
        best.map(|(_, s)| s)
    }

    fn hits_at(&self, pos: Pos2, rect: Rect, badges: &[UnitBadge]) -> Vec<(f32, Selection)> {
        let mut hits: Vec<(f32, Selection)> = Vec::new();
        for b in badges {
            let d = b.pos.distance(pos);
            if d <= PICK_PX {
                hits.push((d, b.selection()));
            }
        }
        for c in &self.campaign.cities {
            if let Some(sp) = self.screen(c.lat, c.lon, rect) {
                let d = sp.distance(pos);
                if d <= PICK_PX {
                    hits.push((d, Selection::City(c.id)));
                }
            }
        }
        for g in self.campaign.ghost_contacts() {
            if let Some(sp) = self.screen(g.lat, g.lon, rect) {
                let d = sp.distance(pos);
                if d <= PICK_PX {
                    // Ghosts rank behind live markers at the same spot.
                    hits.push((d + 4.0, Selection::Contact(g.entity_id)));
                }
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        hits
    }

    fn pick(&self, pos: Pos2, rect: Rect) -> Selection {
        let badges = self.layout_units(rect);
        let hits = self.hits_at(pos, rect, &badges);
        if hits.is_empty() {
            return Selection::None;
        }
        if hits.len() > 1 {
            if let Some(cur) = hits.iter().position(|(_, s)| *s == self.selection) {
                return hits[(cur + 1) % hits.len()].1.clone();
            }
        }
        hits[0].1.clone()
    }

    fn finish_box_select(&mut self, box_rect: Rect, badges: &[UnitBadge]) {
        if self.is_observer() {
            return;
        }
        let me = self.player();
        let units: Vec<PursuitTarget> = badges
            .iter()
            .filter(|b| b.owner == me && (box_rect.contains(b.pos) || box_rect.contains(b.anchor)))
            .map(|b| b.unit)
            .collect();
        self.selection = Selection::from_units(units.clone());
        self.ribbons_dirty = true;
        let msg = summarize_unit_counts(&units);
        let r = Ok(if units.is_empty() { "None".to_string() } else { format!("Selected {msg}") });
        self.log_action("box_select", self.hover, &r);
        if !units.is_empty() {
            self.set_toast(format!("Selected {msg}"), true);
        }
    }

    fn primary_click(&mut self, pos: Pos2, rect: Rect, shift: bool) {
        let obs = self.is_observer();
        let me = self.player();
        if self.campaign.awaiting_capital {
            if let Some((lat, lon)) = self.hover {
                if self.is_mp() {
                    let res = match &mut self.net {
                        NetSession::Host(h) => h
                            .local_submit_pin(&mut self.campaign, &self.world, lat, lon)
                            .map(|_| "Capital chosen. Click Ready when you are set.".to_string()),
                        NetSession::Client(cl) => cl
                            .submit_placement_pin(lat, lon)
                            .map(|_| "Capital chosen. Click Ready when you are set.".to_string()),
                        NetSession::Offline => unreachable!(),
                    };
                    match res {
                        Ok(m) => self.set_toast(m, true),
                        Err(e) => self.set_toast(e, false),
                    }
                    return;
                }
                let r = self
                    .dispatch_command(CommandAction::FoundCustomCapital { lat, lon })
                    .map(|ack| ack.message);
                self.log_action("found_capital", Some((lat, lon)), &r);
                match r {
                    Ok(_) => {
                        self.paused = !obs;
                        self.prev_paused = self.paused;
                        self.needs_warmup = true;
                        self.ribbons_dirty = true;
                        if obs {
                            self.set_toast("The realms have risen.", true);
                        } else {
                            self.set_toast("Capital founded. Press Space to begin.", true);
                        }
                    }
                    Err(e) => self.set_toast(e, false),
                }
            }
            return;
        }
        if obs {
            self.selection = self.pick(pos, rect);
            self.ribbons_dirty = true;
            return;
        }
        if self.tool == Tool::Command {
            let badges = self.layout_units(rect);
            let hits = self.hits_at(pos, rect, &badges);
            if shift {
                // Shift-click toggles a friendly unit in/out of the current selection.
                if let Some(unit) = hits
                    .iter()
                    .filter_map(|(_, s)| s.unit())
                    .find(|&u| self.campaign.target_info(u).is_some_and(|i| i.0 == me))
                {
                    let c = &self.campaign;
                    self.selection.toggle_player_unit(unit, |u| c.target_info(u).is_some_and(|i| i.0 == me));
                    self.ribbons_dirty = true;
                    let r = Ok(format!("{:?}", self.selection));
                    self.log_action("select", self.hover, &r);
                    return;
                }
            } else {
                // Double-clicking a friendly unit grabs all nearby friendly units of the same kind on screen.
                if let Some(unit) = hits
                    .iter()
                    .filter_map(|(_, s)| s.unit())
                    .find(|&u| self.campaign.target_info(u).is_some_and(|i| i.0 == me))
                {
                    let now = Instant::now();
                    let is_dbl = self.last_click.is_some_and(|(t, prev_u, prev_pos)| {
                        prev_u == unit && now.duration_since(t).as_secs_f32() <= 0.38 && prev_pos.distance(pos) <= 14.0
                    });
                    if is_dbl {
                        self.last_click = None;
                        if let Some((_, la, lo, _, _)) = self.campaign.target_info(unit) {
                            let kind = unit_kind_of(unit);
                            let nearby: Vec<PursuitTarget> = badges
                                .iter()
                                .filter(|b| b.owner == me && b.kind == kind)
                                .filter(|b| {
                                    self.campaign
                                        .target_info(b.unit)
                                        .is_some_and(|(_, ula, ulo, _, _)| great_circle_km(la, lo, ula, ulo) <= 800.0)
                                })
                                .map(|b| b.unit)
                                .collect();
                            self.selection = Selection::from_units(nearby.clone());
                            self.ribbons_dirty = true;
                            let msg = summarize_unit_counts(&nearby);
                            let r = Ok(format!("Selected {msg}"));
                            self.log_action("select_nearby", self.hover, &r);
                            if nearby.len() > 1 {
                                self.set_toast(format!("Selected {msg} nearby"), true);
                            }
                            return;
                        }
                    } else {
                        self.last_click = Some((now, unit, pos));
                    }
                } else {
                    self.last_click = None;
                }
            }
            self.selection = self.pick(pos, rect);
            self.ribbons_dirty = true;
            let r = Ok(format!("{:?}", self.selection));
            self.log_action("select", self.hover, &r);
            return;
        }
        let Some((lat, lon)) = self.hover else { return };
        let r = match self.tool {
            Tool::FoundCity => self
                .dispatch_command(CommandAction::FoundCity { lat, lon })
                .map(|ack| {
                    if let AckPayload::CityFounded { city_id, .. } = ack.payload {
                        self.selection = Selection::City(city_id);
                    }
                    ack.message
                }),
            Tool::RaiseArmy => self
                .dispatch_command(CommandAction::RaiseArmy { lat, lon })
                .map(|ack| {
                    if let AckPayload::ArmyRaised { army_id } = ack.payload {
                        self.selection = Selection::Army(army_id);
                    }
                    ack.message
                }),
            Tool::BuildFleet => self
                .dispatch_command(CommandAction::BuildFleet { lat, lon })
                .map(|ack| {
                    if let AckPayload::FleetBuilt { fleet_id } = ack.payload {
                        self.selection = Selection::Fleet(fleet_id);
                    }
                    ack.message
                }),
            Tool::RaiseScout => self
                .dispatch_command(CommandAction::RaiseScout { lat, lon })
                .map(|ack| {
                    if let AckPayload::ScoutRaised { scout_id } = ack.payload {
                        self.selection = Selection::Scout(scout_id);
                    }
                    ack.message
                }),
            Tool::BuildRoad => {
                let Some(tier) = self.campaign.polity_effects(me).max_road_tier else {
                    self.set_toast("Research Imperial Highways [T] to build Roads", false);
                    return;
                };
                let mut best: Option<(f32, SiteRef, String)> = None;
                let eligible = |owner: usize| -> bool {
                    if self.hud.road_from.is_none() {
                        owner == me
                    } else {
                        !self.campaign.are_at_war(me, owner)
                    }
                };
                for ci in &self.campaign.cities {
                    if eligible(ci.owner) {
                        let d = great_circle_km(lat, lon, ci.lat, ci.lon);
                        if d <= 120.0 && best.as_ref().map_or(true, |b| d < b.0) {
                            best = Some((d, SiteRef::City(ci.id), ci.name.clone()));
                        }
                    }
                }
                let Some((_, clicked, cname)) = best else {
                    let msg = if self.hud.road_from.is_none() {
                        "Click one of your own Cities to start a Road/Rail"
                    } else {
                        "Click a domestic, allied, or peaceful City to connect"
                    };
                    self.set_toast(msg, false);
                    return;
                };
                if let Some(from) = self.hud.road_from {
                    if from == clicked {
                        self.hud.road_from = None;
                        self.set_toast("Road origin cleared", true);
                        return;
                    }
                    let res = self
                        .dispatch_command(CommandAction::BuildRoad { from, to: clicked, tier })
                        .map(|ack| ack.message);
                    self.log_action("build_road", Some((lat, lon)), &res);
                    match res {
                        Ok(msg) => {
                            self.hud.road_from = Some(clicked);
                            self.ribbons_dirty = true;
                            self.set_toast(msg, true);
                        }
                        Err(e) => self.set_toast(e, false),
                    }
                    return;
                } else {
                    self.hud.road_from = Some(clicked);
                    self.set_toast(format!("{} from {cname}. Click the city it should reach.", tier.label()), true);
                    return;
                }
            }
            Tool::Command => return,
        };
        let action = match self.tool {
            Tool::FoundCity => "found_city",
            Tool::RaiseArmy => "raise_army",
            Tool::BuildFleet => "build_fleet",
            Tool::RaiseScout => "raise_scout",
            Tool::BuildRoad => "build_road",
            Tool::Command => "command",
        };
        self.log_action(action, Some((lat, lon)), &r);
        match r {
            Ok(msg) => {
                self.sources_dirty = true;
                self.ribbons_dirty = true;
                self.set_toast(msg, true);
            }
            Err(e) => self.set_toast(e, false),
        }
    }

    fn secondary_click(&mut self, click_pos: Option<Pos2>, rect: Rect, overland: bool, append: bool) {
        if self.is_observer() {
            return;
        }
        let Some((lat, lon)) = self.hover else { return };
        let me = self.player();
        let all_units = self.selection.units();
        let own_units: Vec<PursuitTarget> = all_units
            .iter()
            .copied()
            .filter(|&u| self.campaign.target_info(u).is_some_and(|i| i.0 == me))
            .collect();
        if own_units.is_empty() {
            let err = if !all_units.is_empty() {
                "That unit is not yours to command".to_string()
            } else {
                "Select one or more of your Armies, Fleets or Scouts first (tool [1])".to_string()
            };
            let r: Result<String, String> = Err(err.clone());
            self.log_action("order", Some((lat, lon)), &r);
            self.set_toast(err, false);
            return;
        }
        // Right-clicking a visible rival unit with ours selected: all compatible selected units pursue it
        // (unless holding Shift to append a geographic waypoint leg).
        if !append {
            if let Some(pos) = click_pos {
                let badges = self.layout_units(rect);
                let quarry = self
                    .hits_at(pos, rect, &badges)
                    .into_iter()
                    .filter_map(|(_, sel)| sel.unit())
                    .find(|t| self.campaign.target_info(*t).is_some_and(|i| i.0 != me));
                if let Some(target) = quarry {
                    let mut ok_units: Vec<PursuitTarget> = Vec::new();
                    let mut first_ok: Option<String> = None;
                    let mut first_err: Option<String> = None;
                    for &unit in &own_units {
                        let res = self
                            .dispatch_command(CommandAction::OrderPursue { unit, target, overland })
                            .map(|ack| ack.message);
                        match res {
                            Ok(m) => {
                                ok_units.push(unit);
                                if first_ok.is_none() {
                                    first_ok = Some(m);
                                }
                            }
                            Err(e) => {
                                if first_err.is_none() {
                                    first_err = Some(e);
                                }
                            }
                        }
                    }
                    let r = if !ok_units.is_empty() {
                        if own_units.len() == 1 {
                            Ok(first_ok.unwrap())
                        } else {
                            let qname = self.campaign.target_info(target).map_or("target", |i| i.3);
                            let via = if overland && ok_units.iter().any(|u| !matches!(u, PursuitTarget::Fleet(_))) {
                                " overland"
                            } else {
                                ""
                            };
                            Ok(format!("{} pursue {qname}{via}", summarize_unit_counts(&ok_units)))
                        }
                    } else {
                        Err(first_err.unwrap_or_else(|| "Cannot pursue target".to_string()))
                    };
                    self.log_action(if overland { "pursue_overland" } else { "pursue" }, Some((lat, lon)), &r);
                    match r {
                        Ok(m) => {
                            self.ribbons_dirty = true;
                            self.set_toast(m, true);
                        }
                        Err(e) => self.set_toast(e, false),
                    }
                    return;
                }
            }
        }
        // Right-clicking on or near a City or Port snaps movement orders straight into its center.
        let snapped_site = click_pos.and_then(|pos| self.snap_order_site(pos, rect));
        let land_goal = snapped_site.as_ref().map_or((lat, lon), |s| s.land);
        let sea_goal = snapped_site.as_ref().and_then(|s| s.water).unwrap_or((lat, lon));
        let site_label = snapped_site.as_ref().map(|s| s.name.as_str());

        // Single-unit move keeps the exact classic message; group move issues orders to every selected unit.
        if own_units.len() == 1 {
            let unit = own_units[0];
            let (log_ll, r) = match unit {
                PursuitTarget::Army(id) => {
                    let t = Instant::now();
                    let ord = self.dispatch_command(CommandAction::OrderArmy {
                        army_id: id,
                        lat: land_goal.0,
                        lon: land_goal.1,
                        overland,
                        append,
                    });
                    let res = ord.map(|_| {
                        let a = self.campaign.army(id).unwrap();
                        let sea = a.waypoints.iter().any(|w| w.2);
                        let unbridged = self
                            .campaign
                            .route_river_crossings(&self.world, a.owner, (a.lat, a.lon), &a.waypoints)
                            .iter()
                            .filter(|x| !x.bridged)
                            .count();
                        let dest = site_label.map_or_else(String::new, |s| format!(" to {s}"));
                        let verb = if append {
                            format!("queues waypoint #{}", a.queued_stops.len().max(1))
                        } else if overland {
                            "marches overland".to_string()
                        } else if sea {
                            "embarks for an amphibious landing".to_string()
                        } else {
                            "marches".to_string()
                        };
                        let ford_note = match unbridged {
                            0 => String::new(),
                            1 => ", 1 unbridged river ford".to_string(),
                            n => format!(", {n} unbridged river fords"),
                        };
                        let eta_note = self
                            .campaign
                            .estimate_route_days(&self.world, PursuitTarget::Army(id))
                            .map_or_else(String::new, |(_, d)| format!(", ~{d:.1}d"));
                        format!(
                            "{} {}{}{}{} (route {:.0} ms)",
                            a.name,
                            verb,
                            dest,
                            ford_note,
                            eta_note,
                            t.elapsed().as_secs_f32() * 1000.0
                        )
                    });
                    (land_goal, res)
                }
                PursuitTarget::Fleet(id) => {
                    let res = self
                        .dispatch_command(CommandAction::OrderFleet {
                            fleet_id: id,
                            lat: sea_goal.0,
                            lon: sea_goal.1,
                            append,
                        })
                        .map(|_| {
                            let f = self.campaign.fleet(id).unwrap();
                            let eta_note = self
                                .campaign
                                .estimate_route_days(&self.world, PursuitTarget::Fleet(id))
                                .map_or_else(String::new, |(_, d)| format!(" (~{d:.1}d)"));
                            if append {
                                let leg = f.queued_stops.len().max(1);
                                let dest = snapped_site
                                    .as_ref()
                                    .filter(|s| s.water.is_some())
                                    .map_or_else(String::new, |s| format!(" to {}", s.name));
                                format!("{} queues waypoint #{leg}{dest}{eta_note}", f.name)
                            } else if let Some(site) = snapped_site.as_ref().filter(|s| s.water.is_some()) {
                                format!("{} sails to {}{eta_note}", f.name, site.name)
                            } else {
                                format!("{} sets sail{eta_note}", f.name)
                            }
                        });
                    (sea_goal, res)
                }
                PursuitTarget::Scout(id) => {
                    let ord = self.dispatch_command(CommandAction::OrderScout {
                        scout_id: id,
                        lat: land_goal.0,
                        lon: land_goal.1,
                        overland,
                        append,
                    });
                    let res = ord.map(|_| {
                        let s = self.campaign.scout(id).unwrap();
                        let sea = s.waypoints.iter().any(|w| w.2);
                        let dest = site_label.map_or_else(String::new, |n| format!(" to {n}"));
                        let eta_note = self
                            .campaign
                            .estimate_route_days(&self.world, PursuitTarget::Scout(id))
                            .map_or_else(String::new, |(_, d)| format!(" (~{d:.1}d)"));
                        let verb = if append {
                            format!("queues waypoint #{}", s.queued_stops.len().max(1))
                        } else if overland {
                            "ride overland".to_string()
                        } else if sea {
                            "take to the boats".to_string()
                        } else {
                            "ride out".to_string()
                        };
                        format!("{} {}{}{eta_note}", s.name, verb, dest)
                    });
                    (land_goal, res)
                }
            };
            let action = match unit {
                PursuitTarget::Army(_) if append => "order_army_append",
                PursuitTarget::Army(_) if overland => "order_army_overland",
                PursuitTarget::Army(_) => "order_army",
                PursuitTarget::Fleet(_) if append => "order_fleet_append",
                PursuitTarget::Fleet(_) => "order_fleet",
                PursuitTarget::Scout(_) if append => "order_scout_append",
                PursuitTarget::Scout(_) if overland => "order_scout_overland",
                PursuitTarget::Scout(_) => "order_scout",
            };
            self.log_action(action, Some(log_ll), &r);
            match r {
                Ok(m) => {
                    self.ribbons_dirty = true;
                    self.set_toast(m, true);
                }
                Err(e) => self.set_toast(e, false),
            }
            return;
        }

        // Multi-unit order.
        let mut moved: Vec<PursuitTarget> = Vec::new();
        let mut failed = 0usize;
        let mut first_err: Option<String> = None;
        for &unit in &own_units {
            let cmd = match unit {
                PursuitTarget::Army(id) => CommandAction::OrderArmy {
                    army_id: id,
                    lat: land_goal.0,
                    lon: land_goal.1,
                    overland,
                    append,
                },
                PursuitTarget::Fleet(id) => CommandAction::OrderFleet {
                    fleet_id: id,
                    lat: sea_goal.0,
                    lon: sea_goal.1,
                    append,
                },
                PursuitTarget::Scout(id) => CommandAction::OrderScout {
                    scout_id: id,
                    lat: land_goal.0,
                    lon: land_goal.1,
                    overland,
                    append,
                },
            };
            match self.dispatch_command(cmd) {
                Ok(_) => moved.push(unit),
                Err(e) => {
                    failed += 1;
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        let r = if !moved.is_empty() {
            let dest = site_label.map_or_else(String::new, |s| format!(" to {s}"));
            let via = if overland && moved.iter().any(|u| !matches!(u, PursuitTarget::Fleet(_))) {
                " overland"
            } else {
                ""
            };
            let verb = if append { "queued waypoint" } else { "ordered" };
            let mut msg = format!("{} {verb}{via}{dest}", summarize_unit_counts(&moved));
            if failed > 0 {
                msg.push_str(&format!(" ({failed} could not reach)"));
            }
            Ok(msg)
        } else {
            Err(first_err.unwrap_or_else(|| "No route for selected units".to_string()))
        };
        let act = if append {
            "order_group_append"
        } else if overland {
            "order_group_overland"
        } else {
            "order_group"
        };
        self.log_action(act, Some(land_goal), &r);
        match r {
            Ok(m) => {
                self.ribbons_dirty = true;
                self.set_toast(m, true);
            }
            Err(e) => self.set_toast(e, false),
        }
    }

    /// Disband / decommission / merge, logged to `events.jsonl`.
    fn apply_unit_action(&mut self, act: UnitAction) {
        if self.is_observer() {
            return;
        }
        let (action, at, r) = match act {
            UnitAction::DisbandArmy(id) => {
                let at = self.campaign.army(id).map(|a| (a.lat, a.lon));
                let r = self
                    .dispatch_command(CommandAction::DisbandArmy { army_id: id })
                    .map(|ack| ack.message);
                ("disband_army", at, r)
            }
            UnitAction::DisbandFleet(id) => {
                let at = self.campaign.fleet(id).map(|f| (f.lat, f.lon));
                let r = self
                    .dispatch_command(CommandAction::DisbandFleet { fleet_id: id })
                    .map(|ack| ack.message);
                ("disband_fleet", at, r)
            }
            UnitAction::DisbandScout(id) => {
                let at = self.campaign.scout(id).map(|s| (s.lat, s.lon));
                let r = self
                    .dispatch_command(CommandAction::DisbandScout { scout_id: id })
                    .map(|ack| ack.message);
                ("disband_scout", at, r)
            }
            UnitAction::Merge(into, other) => {
                let at = self.campaign.army(into).map(|a| (a.lat, a.lon));
                let r = self
                    .dispatch_command(CommandAction::MergeArmy { into, other })
                    .map(|ack| ack.message);
                ("merge_army", at, r)
            }
            UnitAction::SplitArmies(ref ids) => {
                let at = ids.first().and_then(|&id| self.campaign.army(id)).map(|a| (a.lat, a.lon));
                let mut created: Vec<PursuitTarget> = Vec::new();
                let mut first_msg: Option<String> = None;
                let mut first_err: Option<String> = None;
                for &id in ids {
                    match self.dispatch_command(CommandAction::SplitArmy { army_id: id, frac: 0.5 }) {
                        Ok(ack) => {
                            if let AckPayload::ArmySplit { new_army_id } = ack.payload {
                                created.push(PursuitTarget::Army(new_army_id));
                            }
                            if first_msg.is_none() {
                                first_msg = Some(ack.message);
                            }
                        }
                        Err(e) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                    }
                }
                let r = if !created.is_empty() {
                    self.selection = Selection::from_units(created.clone());
                    if created.len() == 1 {
                        Ok(first_msg.unwrap())
                    } else {
                        Ok(format!("Split {} armies. The new detachments are selected.", created.len()))
                    }
                } else {
                    Err(first_err.unwrap_or_else(|| "Cannot split selected army".to_string()))
                };
                ("split_army", at, r)
            }
            UnitAction::CombineArmies(ref ids) => {
                let at = ids.first().and_then(|&id| self.campaign.army(id)).map(|a| (a.lat, a.lon));
                let r = self
                    .dispatch_command(CommandAction::CombineArmies { army_ids: ids.clone() })
                    .map(|ack| {
                        if let AckPayload::ArmiesCombined { survivors, .. } = ack.payload {
                            self.selection = Selection::from_units(survivors.into_iter().map(PursuitTarget::Army));
                        }
                        ack.message
                    });
                ("combine_armies", at, r)
            }
            UnitAction::HaltUnits(ref units) => {
                let at = units.first().and_then(|&u| self.campaign.target_info(u)).map(|i| (i.1, i.2));
                let mut halted = 0usize;
                for &u in units {
                    if let Ok(ack) = self.dispatch_command(CommandAction::HaltUnit { unit: u }) {
                        if matches!(ack.payload, AckPayload::Changed(true)) {
                            halted += 1;
                        }
                    }
                }
                let r = if halted > 0 {
                    Ok(format!("Halted {halted} {}", if halted == 1 { "unit" } else { "units" }))
                } else {
                    Ok("Already holding position".to_string())
                };
                ("halt_units", at, r)
            }
            UnitAction::SetPosture(ref units, posture) => {
                let at = units.first().and_then(|&u| self.campaign.target_info(u)).map(|i| (i.1, i.2));
                let mut changed = 0usize;
                let mut eligible = 0usize;
                for &u in units {
                    if let Ok(ack) = self.dispatch_command(CommandAction::SetUnitPosture { unit: u, posture }) {
                        eligible += 1;
                        if matches!(ack.payload, AckPayload::Changed(true)) {
                            changed += 1;
                        }
                    }
                }
                let lbl = posture.label();
                let r = if changed > 0 {
                    Ok(format!(
                        "{changed} {} set to {lbl} posture",
                        if changed == 1 { "unit" } else { "units" }
                    ))
                } else if eligible > 0 {
                    Ok(format!("Already in {lbl} posture"))
                } else {
                    Err("Select an Army or Fleet to change posture".to_string())
                };
                ("set_posture", at, r)
            }
        };
        self.log_action(action, at, &r);
        match r {
            Ok(m) => {
                if matches!(act, UnitAction::DisbandArmy(_) | UnitAction::DisbandFleet(_) | UnitAction::DisbandScout(_)) {
                    self.selection = Selection::None;
                }
                self.sources_dirty = true;
                self.ribbons_dirty = true;
                self.set_toast(m, true);
            }
            Err(e) => self.set_toast(e, false),
        }
    }

    // ---- Camera focus -------------------------------------------------------

    fn focus_on(&mut self, lat: f32, lon: f32) {
        self.hud.camera_target = Some((lat.clamp(-1.45, 1.45), lon));
    }

    fn focus_on_with_dist(&mut self, lat: f32, lon: f32, dist: f32) {
        self.hud.camera_target = Some((lat.clamp(-1.45, 1.45), lon));
        self.hud.camera_dist_target = Some(dist.clamp(1.0 + natural_frontiers::continuum_globe::MIN_CAMERA_ALT, 3.8));
    }

    fn step_camera_focus(&mut self, dt: f32) {
        let k = 1.0 - (-8.5 * dt).exp();
        if let Some((tlat, tlon)) = self.hud.camera_target {
            let dlat = tlat - self.camera.lat;
            let mut dlon = tlon - self.camera.lon;
            if dlon > std::f32::consts::PI {
                dlon -= std::f32::consts::TAU;
            } else if dlon < -std::f32::consts::PI {
                dlon += std::f32::consts::TAU;
            }
            if dlat.abs() < 0.002 && dlon.abs() < 0.002 {
                self.camera.lat = tlat;
                self.camera.lon = tlon;
                self.hud.camera_target = None;
            } else {
                self.camera.lat = (self.camera.lat + dlat * k).clamp(-1.48, 1.48);
                self.camera.lon += dlon * k;
                if self.camera.lon > std::f32::consts::PI {
                    self.camera.lon -= std::f32::consts::TAU;
                } else if self.camera.lon < -std::f32::consts::PI {
                    self.camera.lon += std::f32::consts::TAU;
                }
            }
        }
        if let Some(tdist) = self.hud.camera_dist_target {
            let dd = tdist - self.camera.distance;
            if dd.abs() < 0.004 {
                self.camera.distance = tdist;
                self.hud.camera_dist_target = None;
            } else {
                self.camera.distance += dd * k;
            }
        }
    }

    // ---- UI -----------------------------------------------------------------

    /// Height of the top bar; it grows with the text so nothing is squeezed.
    fn top_bar_h(&self) -> f32 {
        (44.0 * (1.0 + (self.settings.ui_font_scale - 1.0) * 0.85)).max(40.0)
    }

    /// Open the ledger on `tab`, or close it when that tab is already showing.
    fn toggle_ledger(&mut self, tab: LedgerTab) {
        if self.hud.ledger_open && self.hud.ledger_tab == tab {
            self.hud.ledger_open = false;
        } else {
            self.hud.ledger_open = true;
            self.hud.ledger_tab = tab;
        }
    }

    /// Top bar, left side: the player's realm, purse, levies, research and forces.
    /// Cells shrink or drop out in order of importance when space is short.
    fn top_realm(&mut self, ui: &mut egui::Ui, armies_n: usize, fleets_n: usize, scouts_n: usize) {
        let s = scale_of(ui);
        let me = self.player();
        let Some(p) = self.campaign.player() else {
            ui.label(RichText::new("Natural Frontiers").font(font_display(17.0 * s)).color(TEXT_HEAD));
            return;
        };
        let net_col = if p.net_income >= 0.0 { GOOD } else { BAD };
        let gold = group_digits(p.treasury as f64);
        let net = format!("{:+.2} a day", p.net_income).replace('-', "−");
        let health = p.manpower_health();
        let levies = fmt_men(p.manpower_avail_k);
        let levies_sub = format!("levies · {:.0}%", health * 100.0);
        let (r_base, r_uni, r_fund) = self.campaign.polity_research_rate(me);
        let r_tot = r_base + r_uni + r_fund;
        let all_known = p.tech.unlocked.len() >= TechId::ALL.len();
        let (tech_name, tech_sub, tech_frac) = match p.tech.active {
            Some(t) => {
                let frac = (p.tech.progress_rp / t.cost_rp()).clamp(0.0, 1.0);
                let left = (t.cost_rp() - p.tech.progress_rp).max(0.0);
                let days = if r_tot > 1e-3 { format!("{:.0} days", (left / r_tot).ceil()) } else { "stalled".into() };
                (ellipsize(t.label(), 22), format!("{:.0}% · {days}", frac * 100.0), Some(frac))
            }
            None if all_known => ("All researched".to_string(), format!("{} techs", TechId::ALL.len()), None),
            None => ("Choose research".to_string(), format!("{} of {} known", p.tech.unlocked.len(), TechId::ALL.len()), None),
        };
        let idle_lab = p.tech.active.is_none() && !all_known;
        let tech_col = if idle_lab { WARN } else { RESEARCH };
        let compact_pct = tech_frac.map_or_else(|| if idle_lab { "Choose".to_string() } else { "Done".into() }, |f| format!("{:.0}%", f * 100.0));

        let treasury = Stat { glyph: icon::COINS, tint: GOLD, value: &gold, value_col: TEXT_HEAD, sub: &net, sub_col: net_col };
        let manpower = Stat {
            glyph: icon::USERS_THREE,
            tint: health_color(health),
            value: &levies,
            value_col: TEXT_HEAD,
            sub: &levies_sub,
            sub_col: TEXT_DIM,
        };
        let research = |full: bool| Stat {
            glyph: icon::FLASK,
            tint: tech_col,
            value: if full { &tech_name } else { &compact_pct },
            value_col: if idle_lab { WARN } else { TEXT_HEAD },
            sub: if full { &tech_sub } else { "research" },
            sub_col: TEXT_DIM,
        };
        let forces = [(icon::SWORD, armies_n), (icon::SAILBOAT, fleets_n), (icon::BINOCULARS, scouts_n)];
        let forces_w = 3.0 * 38.0 * s;

        // Fit: full research label, then its short form, then a clipped realm name.
        let avail = ui.available_width();
        let crest_w = 30.0 * s;
        let name_g = ui.painter().layout_no_wrap(p.name.clone(), font_display(16.5 * s), TEXT_HEAD);
        let base = crest_w + treasury.width(ui) + manpower.width(ui) + 24.0;
        let mut full_research = true;
        let mut room = avail - base - forces_w - research(true).width(ui);
        if room < name_g.size().x + 8.0 {
            full_research = false;
            room = avail - base - forces_w - research(false).width(ui);
        }
        let mut show_forces = true;
        if room < 54.0 * s {
            show_forces = false;
            room += forces_w;
        }
        let name = fit_text(ui, &p.name, font_display(16.5 * s), room.min(230.0 * s));
        let era = era_short(self.campaign.polity_era(me));

        let h = ui.available_height();
        let ng = ui.painter().layout_no_wrap(name, font_display(16.5 * s), TEXT_HEAD);
        let eg = ui.painter().layout_no_wrap(era.to_uppercase(), font_bold(8.8 * s), BRASS);
        let show_name = room > 40.0 * s;
        let id_w = crest_w + if show_name { ng.size().x.max(eg.size().x) + 12.0 } else { 2.0 };
        let (rect, id_resp) = ui.allocate_exact_size(egui::vec2(id_w, h), egui::Sense::click());
        paint_crest(ui.painter(), egui::pos2(rect.left() + 13.0 * s, rect.center().y), 11.0 * s, c32(p.color, 1.0), BRASS_BRIGHT);
        if show_name {
            let x = rect.left() + crest_w;
            let hh = ng.size().y + eg.size().y - 2.0;
            let top = rect.center().y - hh * 0.5;
            let ny = ng.size().y;
            ui.painter().galley(egui::pos2(x, top), ng, TEXT_HEAD);
            ui.painter().galley(egui::pos2(x, top + ny - 2.0), eg, BRASS);
        }
        let capital = self.campaign.cities.iter().find(|c| c.owner == me && c.is_capital).map(|c| (c.id, c.lat, c.lon));
        let id_resp = id_resp.on_hover_text(format!("{} · {era}\nClick to view your capital", p.name));
        bar_divider(ui);

        treasury.show(ui, false).on_hover_ui(|ui| {
            ui.set_width(230.0 * s);
            ui.label(eyebrow("Treasury"));
            let up = |v: f32| format!("+{v:.2}");
            let down = |v: f32| format!("−{v:.2}");
            tip_row(ui, "Harvest", &up(p.harvest_income), GOOD);
            tip_row(ui, "Trade", &up(p.trade_income), GOOD);
            tip_row(ui, "Taxes", &up(p.gross_income - p.harvest_income - p.trade_income), GOOD);
            tip_row(ui, "Upkeep", &down(p.upkeep), BAD);
            if p.admin_cost > 0.005 {
                tip_row(ui, "Governing (grows with income)", &down(p.admin_cost), BAD);
            }
            if p.graft > 0.005 {
                tip_row(ui, "Graft (idle gold leaks: spend it)", &down(p.graft), WARN);
            }
            ui.separator();
            tip_row(ui, "Net per day", &format!("{:+.2}", p.net_income).replace('-', "−"), net_col);
            ui.add_space(2.0);
            tip_row(ui, "Land held", &format!("{}k km²", group_digits(p.land_mass as f64)), TEXT_BODY);
            tip_row(ui, "Sea held", &format!("{}k km²", group_digits(p.sea_mass as f64)), TEXT_BODY);
        });
        manpower.show(ui, false).on_hover_ui(|ui| {
            ui.set_width(230.0 * s);
            ui.label(eyebrow("Levies"));
            tip_row(ui, "Available", &format!("{} of {}", fmt_men(p.manpower_avail_k), fmt_men(p.manpower_max_k)), health_color(health));
            tip_row(ui, "Under arms", &fmt_men(p.soldiers_in_arms_k), TEXT_BODY);
            tip_row(ui, "Sailors", &fmt_men(p.sailors_at_sea_k), TEXT_BODY);
            tip_row(ui, "War dead", &fmt_men(p.casualties_k), TEXT_BODY);
            let labor_loss = 0.65 * (1.0 - health);
            if labor_loss > 0.02 {
                ui.separator();
                tip_row(ui, "Harvest labor lost to levies", &format!("−{:.0}%", labor_loss * 100.0), WARN);
            }
        });
        let tech_resp = research(full_research).show(ui, self.hud.tech_open);
        if self.active_spotlight() == Spotlight::TopResearch {
            self.paint_spotlight_rect(ui.painter(), tech_resp.rect.shrink2(egui::vec2(1.0, 2.0)), 5.0);
        }
        if let Some(f) = tech_frac {
            let r = tech_resp.rect;
            let bar = Rect::from_min_max(egui::pos2(r.left() + 6.0, r.bottom() - 3.5), egui::pos2(r.right() - 6.0, r.bottom() - 1.0));
            paint_meter(ui.painter(), bar, f, RESEARCH);
        }
        let tech_resp = tech_resp.on_hover_ui(|ui| {
            ui.set_width(270.0 * s);
            ui.label(eyebrow("Research [T]"));
            if let Some(t) = p.tech.active {
                ui.label(RichText::new(t.label()).bold().color(TEXT_HEAD));
                ui.label(RichText::new(t.summary()).small().color(TEXT_DIM));
                tip_row(ui, "Progress", &format!("{:.0} of {:.0} RP", p.tech.progress_rp, t.cost_rp()), TEXT_BODY);
                ui.separator();
            }
            tip_row(ui, "Capital", &format!("+{r_base:.1}"), TEXT_BODY);
            tip_row(ui, "Universities", &format!("+{:.1}", r_uni.max(0.0) + 0.0), TEXT_BODY);
            tip_row(ui, "Patronage", &format!("+{r_fund:.1}"), TEXT_BODY);
            tip_row(ui, "Research points per day", &format!("+{r_tot:.1}"), RESEARCH);
            let eff = p.tech.effects();
            ui.separator();
            tip_row(ui, "Order cooldown", &format!("{:.1} days", eff.order_cooldown_days), TEXT_BODY);
            tip_row(ui, "Line of sight", &format!("{:.0}%", eff.vision_mult * 100.0), TEXT_BODY);
            tip_row(ui, "Sea reach", &format!("{} km", group_digits(eff.shipping_max_km as f64)), TEXT_BODY);
        });

        let mut toggle_outliner = false;
        if show_forces {
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(forces_w, h), egui::Sense::click());
            let on = self.hud.outliner_open;
            if resp.hovered() {
                ui.painter().rect_filled(rect.shrink2(egui::vec2(0.0, 1.0)), 6.0, rgba(255, 244, 220, 16));
            }
            for (i, (glyph, n)) in forces.into_iter().enumerate() {
                let x = rect.left() + 8.0 + i as f32 * 36.0 * s;
                let cy = rect.center().y;
                let tint = if on { BRASS } else { TEXT_DIM };
                ui.painter().text(egui::pos2(x, cy), Align2::LEFT_CENTER, glyph, font_icon(13.5 * s), tint);
                let col = if n == 0 { TEXT_DIM } else { TEXT_HEAD };
                ui.painter().text(egui::pos2(x + 16.0 * s, cy), Align2::LEFT_CENTER, n, font_bold(12.5 * s), col);
            }
            toggle_outliner = resp
                .on_hover_text(format!("{armies_n} armies, {fleets_n} fleets, {scouts_n} scouts\nShow or hide the forces list [O]"))
                .clicked();
        }
        if tech_resp.clicked() {
            self.hud.tech_open = !self.hud.tech_open;
        }
        if toggle_outliner {
            self.hud.outliner_open = !self.hud.outliner_open;
            self.settings.show_outliner = self.hud.outliner_open;
            self.persist_settings();
            self.record_guided(GuidedEvent::ToggledMapLayer);
        }
        if id_resp.clicked() {
            if let Some((id, la, lo)) = capital {
                self.focus_on(la, lo);
                self.selection = Selection::City(id);
                self.ribbons_dirty = true;
            }
        }
    }

    /// Top bar, left side in Observer Mode: the state of the world.
    fn top_observer(
        &mut self,
        ui: &mut egui::Ui,
        alive: usize,
        wars: &[(usize, usize)],
        leader: Option<(usize, usize)>,
        hotspots: &[(f32, f32, Option<Selection>, String)],
        focus: &mut Option<(f32, f32, Option<Selection>)>,
    ) {
        let s = scale_of(ui);
        let total = self.campaign.polities.len();
        let top_era = self
            .campaign
            .polities
            .iter()
            .enumerate()
            .filter(|(_, p)| p.alive)
            .map(|(i, _)| self.campaign.polity_era(i))
            .max_by_key(|e| e.index())
            .unwrap_or(self.era);
        let theater = fit_text(ui, &self.theater, font_bold(13.5 * s), 170.0 * s);
        let sub = format!("observing · {}", era_short(top_era));
        Stat { glyph: icon::EYE, tint: BRASS, value: &theater, value_col: TEXT_HEAD, sub: &sub, sub_col: TEXT_DIM }.show(ui, false);
        bar_divider(ui);
        if total == 0 {
            return;
        }
        let powers = format!("{alive} of {total}");
        let cell = Stat { glyph: icon::CASTLE_TURRET, tint: TEXT_DIM, value: &powers, value_col: TEXT_HEAD, sub: "powers alive", sub_col: TEXT_DIM };
        if cell.fits(ui) && cell.show(ui, false).on_hover_text("Open Great Powers [L]").clicked() {
            self.hud.ledger_open = true;
            self.hud.ledger_tab = LedgerTab::Powers;
        }
        if let Some((lid, cities)) = leader {
            let lp = &self.campaign.polities[lid];
            let name = ellipsize(&lp.name, 18);
            let sub = format!("leads · {cities} cities");
            let cell = Stat { glyph: icon::CROWN, tint: c32(lighten(lp.color, 0.3), 1.0), value: &name, value_col: TEXT_HEAD, sub: &sub, sub_col: TEXT_DIM };
            if cell.fits(ui) && cell.show(ui, false).on_hover_text("The leading power. Click to view its capital").clicked() {
                if let Some(cap) = self.campaign.cities.iter().find(|c| c.owner == lid && c.is_capital) {
                    *focus = Some((cap.lat, cap.lon, Some(Selection::City(cap.id))));
                }
            }
        }
        let n = hotspots.len();
        let war_txt = match wars.len() {
            0 => "At peace".to_string(),
            1 => "1 war".to_string(),
            w => format!("{w} wars"),
        };
        let sub = if n > 0 { "next front" } else { "no battles yet" };
        let tint = if n > 0 { BAD } else { TEXT_DIM };
        let cell = Stat { glyph: icon::SWORD, tint, value: &war_txt, value_col: TEXT_HEAD, sub, sub_col: if n > 0 { BRASS } else { TEXT_DIM } };
        if cell.fits(ui) {
            let resp = cell.show(ui, false).on_hover_ui(|ui| {
                ui.label(eyebrow("Active wars"));
                if wars.is_empty() {
                    ui.label(RichText::new("Every realm is at peace.").small().color(TEXT_DIM));
                }
                for &(a, b) in wars.iter().take(10) {
                    let line = format!("{} vs {}", self.campaign.polity_name(a), self.campaign.polity_name(b));
                    ui.label(RichText::new(line).small().color(TEXT_BODY));
                }
                if wars.len() > 10 {
                    ui.label(RichText::new(format!("and {} more", wars.len() - 10)).small().color(TEXT_DIM));
                }
                if n > 0 {
                    ui.label(RichText::new("Click to cycle through live battles and sieges").small().color(BRASS));
                }
            });
            if resp.clicked() && n > 0 {
                let (la, lo, sel, label) = &hotspots[self.hud.action_cycle % n];
                self.hud.action_cycle = self.hud.action_cycle.wrapping_add(1);
                *focus = Some((*la, *lo, sel.clone()));
                self.set_toast(label.clone(), true);
            }
        }
    }

    /// Top bar, right side: the big screens. Icons keep their captions unless
    /// the window is too narrow for them.
    fn top_nav(&mut self, ui: &mut egui::Ui, wars_n: usize, props_n: usize) {
        let obs = self.is_observer();
        let roomy = ui.ctx().screen_rect().width() / scale_of(ui) >= 960.0;
        let cap = |l: &'static str| if roomy { l } else { "" };
        let tab_on = |t: &[LedgerTab]| self.hud.ledger_open && t.contains(&self.hud.ledger_tab);
        let on_ledger = tab_on(&[LedgerTab::Powers, LedgerTab::Trade, LedgerTab::Chronicle]);
        let on_cities = tab_on(&[LedgerTab::Cities]);
        let on_rel = tab_on(&[LedgerTab::Relations]);
        let on_dip = tab_on(&[LedgerTab::Diplomacy]);

        // Rendered right to left.
        let spot = self.active_spotlight();
        let led_r = ui.scope(|ui| nav_button(ui, icon::BOOK_OPEN_TEXT, cap("Ledger"), on_ledger, None, "Great powers, trade and chronicle [L]"));
        if spot == Spotlight::TopLedger {
            self.paint_spotlight_rect(ui.painter(), led_r.response.rect.shrink2(egui::vec2(1.0, 2.0)), 5.0);
        }
        if led_r.inner {
            if on_ledger {
                self.hud.ledger_open = false;
            } else {
                let tab = match self.hud.ledger_tab {
                    t @ (LedgerTab::Trade | LedgerTab::Chronicle) => t,
                    _ => LedgerTab::Powers,
                };
                self.hud.ledger_open = false;
                self.toggle_ledger(tab);
            }
        }
        if obs {
            if nav_button(ui, icon::FLASK, cap("Research"), self.hud.tech_open, None, "Inspect any realm's technology [T]") {
                self.hud.tech_open = !self.hud.tech_open;
            }
        } else {
            let cit_r = ui.scope(|ui| nav_button(ui, icon::BUILDINGS, cap("Cities"), on_cities, None, "City upgrades and build queues [B]"));
            if spot == Spotlight::TopCities {
                self.paint_spotlight_rect(ui.painter(), cit_r.response.rect.shrink2(egui::vec2(1.0, 2.0)), 5.0);
            }
            if cit_r.inner {
                self.toggle_ledger(LedgerTab::Cities);
            }
        }
        if nav_button(ui, icon::GRAPH, cap("Relations"), on_rel, None, "Map of friendships and feuds [G]") {
            self.toggle_ledger(LedgerTab::Relations);
        }
        let (glyph, label, badge, tip) = if obs {
            (icon::SWORD, "Wars", (wars_n, BAD), "Active wars, alliances and flashpoints [D]")
        } else {
            (icon::HANDSHAKE, "Diplomacy", (props_n, WARN), "War, peace, alliances and coalitions [D]")
        };
        let dip_r = ui.scope(|ui| nav_button(ui, glyph, cap(label), on_dip, Some(badge), tip));
        if spot == Spotlight::TopDiplomacy {
            self.paint_spotlight_rect(ui.painter(), dip_r.response.rect.shrink2(egui::vec2(1.0, 2.0)), 5.0);
        }
        if dip_r.inner {
            self.toggle_ledger(LedgerTab::Diplomacy);
        }
        if self.is_mp() {
            let players = match &self.net {
                NetSession::Host(h) => h.lobby.players.len(),
                NetSession::Client(cl) => cl.lobby.as_ref().map_or(1, |l| l.players.len()),
                NetSession::Offline => 1,
            };
            let tip = format!("{players} at the table: players, pause votes and AI caretakers");
            if nav_button(ui, icon::USERS, cap("Table"), self.mp.roster_open, None, &tip) {
                self.mp.roster_open = !self.mp.roster_open;
            }
            let unread = (self.mp.chat_unread as usize, GOOD);
            if nav_button(ui, icon::CHAT_CIRCLE_TEXT, cap("Chat"), self.mp.chat_open, Some(unread), "Table chat, private messages and map pings") {
                self.mp.chat_open = !self.mp.chat_open;
                if self.mp.chat_open {
                    self.mp.chat_unread = 0;
                }
            }
        }
    }

    /// Top bar, right side: day counter, pause and speed.
    fn top_clock(&mut self, ui: &mut egui::Ui) {
        let s = scale_of(ui);
        let speeds = self.speed_steps();
        let name = |v: f32| if v < 1.0 { "½×".to_string() } else { format!("{v:.0}×") };
        let on = speeds.iter().position(|v| (self.speed - v).abs() < 0.01);
        let mut want: Option<f32> = None;
        if ui.ctx().screen_rect().width() / s >= 860.0 {
            let labels: Vec<String> = speeds.iter().map(|&v| name(v)).collect();
            want = segmented(ui, "speed", &labels, on, !self.paused).map(|i| speeds[i]);
        } else if ui
            .add(option_button(name(self.speed), !self.paused))
            .on_hover_text("Cycle game speed [+ / −]")
            .clicked()
        {
            want = Some(speeds[on.map_or(0, |i| (i + 1) % speeds.len())]);
        }

        // Pause / resume, with the vote tally in multiplayer.
        let (paused, votes, voted) = match &self.net {
            NetSession::Offline => (self.paused, None, false),
            NetSession::Host(h) => {
                let q = h.pause.quorum_needed(h.active_human_ids().len().max(1));
                let v = h.pause.current_votes().len();
                let txt = match h.pause.resume_countdown_secs {
                    Some(cd) => Some(format!("{:.0}s", cd.ceil().max(1.0))),
                    None => (h.pause.paused || v > 0).then(|| format!("{v}/{q}")),
                };
                (h.pause.paused || h.pause.resume_countdown_secs.is_some(), txt, h.pause.has_voted(HOST_PLAYER_ID))
            }
            NetSession::Client(cl) => {
                let q = cl.pause.quorum_needed(cl.active_human_count());
                let v = cl.pause.current_votes().len();
                let txt = match cl.pause.resume_countdown_secs {
                    Some(cd) => Some(format!("{:.0}s", cd.ceil().max(1.0))),
                    None => (cl.pause.paused || v > 0).then(|| format!("{v}/{q}")),
                };
                let voted = cl.my_player_id.is_some_and(|id| cl.pause.has_voted(id));
                (cl.pause.paused || cl.pause.resume_countdown_secs.is_some(), txt, voted)
            }
        };
        let tip = if self.is_mp() { "Vote to pause or resume [Space]" } else if paused { "Resume [Space]" } else { "Pause [Space]" };
        let vg = votes.map(|t| ui.painter().layout_no_wrap(t, font_bold(10.5 * s), TEXT_HEAD));
        let extra = vg.as_ref().map_or(0.0, |g| g.size().x + 5.0);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(32.0 * s + extra, 25.0 * s), egui::Sense::click());
        let tint = if voted { GOOD } else { BRASS };
        let hot = resp.hovered();
        // Paused is the state that needs an action, so the play button goes solid.
        let (fill, fg) = if paused {
            (if hot { BRASS_BRIGHT } else { tint }, INK)
        } else {
            (if hot { PILL_HOVER } else { PILL_BG }, TEXT_HEAD)
        };
        ui.painter().rect(rect, 6.0, fill, Stroke::new(1.0_f32, if paused || voted { tint } else { EDGE_DIM }));
        if self.active_spotlight() == Spotlight::Clock {
            self.paint_spotlight_rect(ui.painter(), rect, 6.0);
        }
        let glyph = if paused { icon::PLAY } else { icon::PAUSE };
        ui.painter().text(egui::pos2(rect.left() + 16.0 * s, rect.center().y), Align2::CENTER_CENTER, glyph, font_icon(13.5 * s), fg);
        if let Some(g) = vg {
            ui.painter().text(egui::pos2(rect.left() + 28.0 * s, rect.center().y), Align2::LEFT_CENTER, g.text(), font_bold(10.5 * s), fg);
        }
        let toggle = resp.on_hover_text(tip).clicked();

        let day = format!("Day {}", group_digits(self.campaign.sim_days.floor() as f64));
        let (state, col) = if self.campaign.game_over.is_some() {
            ("concluded", TEXT_DIM)
        } else if self.campaign.awaiting_capital {
            ("founding", BRASS)
        } else if self.paused {
            ("paused", WARN)
        } else {
            ("running", GOOD)
        };
        // Reserve the width of a four-digit day so the bar does not jitter as days pass.
        let vg = ui.painter().layout_no_wrap(day, font_bold(13.5 * s), TEXT_HEAD);
        let sg = ui.painter().layout_no_wrap(state.to_string(), font(9.6 * s), col);
        let w = vg.size().x.max(62.0 * s) + 8.0;
        let (rect, _) = ui.allocate_exact_size(egui::vec2(w, ui.available_height()), egui::Sense::hover());
        let hh = vg.size().y + sg.size().y - 3.0;
        let top = rect.center().y - hh * 0.5;
        let r = rect.right() - 6.0;
        ui.painter().galley(egui::pos2(r - sg.size().x, top + vg.size().y - 3.0), sg, col);
        ui.painter().galley(egui::pos2(r - vg.size().x, top), vg, TEXT_HEAD);

        if let Some(v) = want {
            self.request_speed_or_set(v);
        }
        if toggle {
            self.toggle_pause_or_vote();
        }
    }

    /// Urgent matters, just under the top bar: sieges, envoys, choked sea lanes.
    fn alert_strip(
        &mut self,
        ctx: &egui::Context,
        sieges: &[(f32, f32, Selection, String)],
        props: &[(String, ProposalKind)],
        lanes: &[(f32, f32, f32)],
        focus: &mut Option<(f32, f32, Option<Selection>)>,
    ) {
        let over = self.campaign.game_over.is_some() && !self.hud.summary.open;
        if sieges.is_empty() && props.is_empty() && lanes.is_empty() && !over {
            return;
        }
        let pulse = 0.5 + 0.5 * (self.anim_time() * 5.0).sin();
        let pill = |ui: &mut egui::Ui, glyph: &str, text: String, bg: Color32, edge: Color32, tip: &str| {
            let resp = egui::Frame::none()
                .fill(bg)
                .stroke(Stroke::new(1.0_f32, edge))
                .rounding(14.0)
                .inner_margin(egui::Margin::symmetric(11.0, 4.0))
                .show(ui, |ui| ui.label(RichText::new(iconed(glyph, text)).bold().color(TEXT_HEAD)))
                .response;
            resp.interact(egui::Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip).clicked()
        };
        let area = egui::Area::new(egui::Id::new("alert_strip"))
            .anchor(Align2::CENTER_TOP, [0.0, self.hud.top_stack_y])
            .order(egui::Order::Middle)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if let Some(first) = sieges.first() {
                        let text = if sieges.len() == 1 { format!("{} is under siege", first.3) } else { format!("{} cities under siege", sieges.len()) };
                        let bg = Color32::from_rgb((104.0 + 34.0 * pulse) as u8, 30, 30);
                        if pill(ui, icon::SIREN, text, bg, BAD, "Click to go there") {
                            *focus = Some((first.0, first.1, Some(first.2.clone())));
                        }
                    }
                    if let Some((from, kind)) = props.first() {
                        let demand = props.iter().any(|(_, k)| matches!(k, ProposalKind::SubsidyDemand(_)));
                        let text = if props.len() > 1 {
                            format!("{} envoys await an answer", props.len())
                        } else {
                            match kind {
                                ProposalKind::Alliance => format!("{from} offers an alliance"),
                                ProposalKind::Peace => format!("{from} offers peace"),
                                ProposalKind::Coalition(h) => format!("{from} proposes a coalition against {}", self.campaign.polity_name(*h)),
                                ProposalKind::SubsidyDemand(gold) => format!("{from} demands {gold} gold"),
                            }
                        };
                        let (bg, edge) = if demand { (Color32::from_rgb(92, 62, 20), WARN) } else { (Color32::from_rgb(32, 66, 48), GOOD) };
                        if pill(ui, icon::SCROLL, text, bg, edge, "Open Diplomacy to answer [D]") {
                            self.hud.ledger_open = true;
                            self.hud.ledger_tab = LedgerTab::Diplomacy;
                        }
                    }
                    if let Some(&(la, lo, _)) = lanes.iter().min_by(|a, b| a.2.total_cmp(&b.2)) {
                        let text = if lanes.len() == 1 { "A sea lane is choked".to_string() } else { format!("{} sea lanes choked", lanes.len()) };
                        if pill(ui, icon::ANCHOR, text, Color32::from_rgb(82, 58, 22), WARN, "Click to view the worst blockade") {
                            *focus = Some((la, lo, None));
                        }
                    }
                    if over && pill(ui, icon::FLAG_CHECKERED, "Campaign summary".into(), Color32::from_rgb(70, 57, 30), BRASS, "Reopen the final summary and timeline") {
                        self.hud.summary.open = true;
                    }
                });
            });
        self.hud.top_stack_y = area.response.rect.bottom() + 8.0;
    }

    /// Campaign & system menu. Nested sections expand inline on click rather than as
    /// hover submenus, because egui 0.28 opens submenus to the right and clamps them
    /// back over a right-edge menu.
    fn campaign_menu(&mut self, ui: &mut egui::Ui, acts: &mut MenuActs) {
        let obs = self.is_observer();
        let s = scale_of(ui);
        let title = RichText::new(icon::LIST).font(font_icon(17.0 * s)).color(TEXT_HEAD);
        let resp = ui.menu_button(title, |ui| {
            ui.set_width((250.0 * s).min(360.0));
            ui.spacing_mut().item_spacing.y = 1.0;
            let section = self.hud.menu_section;
            let caret = |m: MenuSection| if section == Some(m) { icon::CARET_DOWN } else { icon::CARET_RIGHT };
            let mut flip: Option<MenuSection> = None;

            ui.label(eyebrow("Campaign"));
            if menu_row(ui, icon::MAP_TRIFOLD, "Choose scenario and nation", "", TEXT_BODY)
                .on_hover_text("Return to the start screen")
                .clicked()
            {
                acts.open_scenarios = true;
                ui.close_menu();
            }
            if menu_row(ui, icon::GLOBE_HEMISPHERE_WEST, &format!("Theater: {}", self.theater), caret(MenuSection::Theater), TEXT_BODY).clicked() {
                flip = Some(MenuSection::Theater);
            }
            if section == Some(MenuSection::Theater) {
                ui.indent("menu_theater_list", |ui| {
                    for t in THEATERS {
                        if ui.selectable_label(self.theater == t, t).clicked() {
                            acts.start_theater = Some(t);
                            ui.close_menu();
                        }
                    }
                });
            }
            if menu_row(ui, icon::HOURGLASS, &format!("Epoch: {}", self.era.label()), caret(MenuSection::Era), TEXT_BODY).clicked() {
                flip = Some(MenuSection::Era);
            }
            if section == Some(MenuSection::Era) {
                ui.indent("menu_era_list", |ui| {
                    for era in Era::ALL {
                        if ui.selectable_label(self.era == era, era.label()).clicked() {
                            acts.next_era = Some(era);
                            ui.close_menu();
                        }
                    }
                });
            }
            if menu_row(ui, icon::ARROW_COUNTER_CLOCKWISE, "Restart campaign", "", TEXT_BODY).clicked() {
                acts.restart_same = true;
                ui.close_menu();
            }
            let live = !self.campaign.awaiting_capital && !self.campaign.polities.is_empty();
            if live && obs {
                if menu_row(ui, icon::CROWN, "Take command of a realm", caret(MenuSection::TakeCommand), GOOD).clicked() {
                    flip = Some(MenuSection::TakeCommand);
                }
                if section == Some(MenuSection::TakeCommand) {
                    ui.indent("menu_take_command_list", |ui| {
                        egui::ScrollArea::vertical()
                            .id_source("menu_tc_scroll")
                            .max_height(210.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                for (i, p) in self.campaign.polities.iter().enumerate().filter(|(_, p)| p.alive) {
                                    let col = c32(lighten(p.color, 0.35), 1.0);
                                    if ui.selectable_label(false, RichText::new(&p.name).small().color(col)).clicked() {
                                        acts.do_take_command = Some(i);
                                        ui.close_menu();
                                    }
                                }
                            });
                    });
                }
            } else if live && self.campaign.game_over.is_none() {
                if menu_row(ui, icon::EYE, "Hand over to the AI and observe", "", TEXT_BODY)
                    .on_hover_text("The AI takes control of your realm while you watch the campaign unfold")
                    .clicked()
                {
                    acts.do_enter_observer = true;
                    ui.close_menu();
                }
            }
            if self.campaign.game_over.is_some() {
                if menu_row(ui, icon::FLAG_CHECKERED, "View campaign summary", "", BRASS_BRIGHT).clicked() {
                    self.hud.summary.open = true;
                    ui.close_menu();
                }
            } else if !self.campaign.awaiting_capital {
                if menu_row(ui, icon::FLAG_CHECKERED, "Conclude campaign", caret(MenuSection::Conclude), WARN).clicked() {
                    flip = Some(MenuSection::Conclude);
                }
                if section == Some(MenuSection::Conclude) {
                    ui.indent("menu_conclude_confirm", |ui| {
                        ui.label(RichText::new("End this campaign now and open the final summary?").small().color(TEXT_DIM));
                        ui.horizontal(|ui| {
                            if ui.add(tinted_button("Conclude", WARN)).clicked() {
                                acts.do_resign = true;
                                ui.close_menu();
                            }
                            if ui.add(option_button("Keep playing", false)).clicked() {
                                flip = Some(MenuSection::Conclude);
                            }
                        });
                    });
                }
            }

            ui.add_space(5.0);
            ui.label(eyebrow("Game"));
            if menu_row(ui, icon::FLOPPY_DISK, "Save game", "", TEXT_BODY).clicked() {
                acts.do_save = true;
                ui.close_menu();
            }
            if menu_row(ui, icon::FOLDER_OPEN, "Load game", caret(MenuSection::Load), TEXT_BODY).clicked() {
                if section != Some(MenuSection::Load) {
                    self.hud.cached_saves = telemetry::list_saves();
                }
                flip = Some(MenuSection::Load);
            }
            if section == Some(MenuSection::Load) {
                ui.indent("menu_load_list", |ui| {
                    if self.hud.cached_saves.is_empty() {
                        ui.label(RichText::new("No saves or reports yet").small().color(TEXT_DIM));
                    }
                    egui::ScrollArea::vertical()
                        .id_source("menu_load_scroll")
                        .max_height(220.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for p in self.hud.cached_saves.iter().take(30) {
                                let row = egui::Button::new(RichText::new(telemetry::save_label(p)).small()).truncate();
                                if ui.add(row).on_hover_text(p.display().to_string()).clicked() {
                                    acts.load_path = Some(p.clone());
                                    ui.close_menu();
                                }
                            }
                        });
                });
            }
            let settings_key = if cfg!(target_os = "macos") { "Cmd ," } else { "Ctrl ," };
            if menu_row(ui, icon::GEAR, "Settings", settings_key, TEXT_BODY).clicked() {
                self.hud.settings_open = true;
                ui.close_menu();
            }
            if menu_row(ui, icon::KEYBOARD, "Keyboard shortcuts", "F1", TEXT_BODY).clicked() {
                self.hud.help_open = true;
                ui.close_menu();
            }
            if menu_row(ui, icon::INFO, "Credits and licenses", "", TEXT_BODY).clicked() {
                self.hud.credits_open = true;
                ui.close_menu();
            }

            ui.add_space(5.0);
            ui.label(eyebrow("Diagnostics"));
            if menu_row(ui, icon::CAMERA, "Save report bundle", "F12", TEXT_DIM).clicked() {
                acts.do_report = true;
                ui.close_menu();
            }
            let debug_lbl = if self.debug { "Hide debug inspector" } else { "Debug inspector" };
            if menu_row(ui, icon::BUG, debug_lbl, "F9", TEXT_DIM).clicked() {
                self.debug = !self.debug;
                ui.close_menu();
            }
            ui.add_space(4.0);
            rule(ui);
            ui.add_space(4.0);
            if menu_row(ui, icon::SIGN_OUT, "Quit to desktop", "", WARN).clicked() {
                acts.quit_app = true;
                ui.close_menu();
            }
            if let Some(m) = flip {
                self.hud.menu_section = if section == Some(m) { None } else { Some(m) };
            }
        });
        if resp.inner.is_none() {
            self.hud.menu_section = None;
        }
        resp.response.on_hover_text("Campaign and game menu");
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        let mut focus_site: Option<(f32, f32, Option<Selection>)> = None;

        let obs = self.is_observer();
        let me = self.player();
        // Precompute crisp strategic alerts for the player (skipped in Observer Mode).
        let mut sieges: Vec<(f32, f32, Selection, String)> = Vec::new();
        let mut pending_props: Vec<(String, ProposalKind)> = Vec::new();
        let mut choked_lanes: Vec<(f32, f32, f32)> = Vec::new();
        let (mut armies_n, mut fleets_n, mut scouts_n) = (0usize, 0usize, 0usize);
        if !obs {
            for ci in self.campaign.cities.iter().filter(|c| c.owner == me) {
                if !matches!(
                    self.site_attack_status(ci.owner, ci.lat, ci.lon, ci.siege, ci.siege_by),
                    SiteAttackStatus::Calm
                ) {
                    sieges.push((ci.lat, ci.lon, Selection::City(ci.id), ci.name.clone()));
                }
            }
            pending_props = self
                .campaign
                .proposals
                .iter()
                .filter(|p| p.to == me)
                .map(|p| (self.campaign.polity_name(p.from).to_string(), p.kind))
                .collect();
            choked_lanes = self
                .campaign
                .lanes
                .iter()
                .filter(|l| (l.owner == me || l.partner_owner == Some(me)) && l.throughput < 0.60)
                .filter_map(|l| l.min_security_pos.map(|(la, lo)| (la, lo, l.throughput)))
                .collect();
            armies_n = self.campaign.armies.iter().filter(|a| a.owner == me).count();
            fleets_n = self.campaign.fleets.iter().filter(|f| f.owner == me).count();
            scouts_n = self.campaign.scouts.iter().filter(|s| s.owner == me).count();
        }
        // Precompute world stats & live action spots for Observer Mode.
        let mut obs_wars: Vec<(usize, usize)> = Vec::new();
        let mut obs_hotspots: Vec<(f32, f32, Option<Selection>, String)> = Vec::new();
        let mut obs_leader: Option<(usize, usize)> = None;
        let mut obs_alive = 0usize;
        let obs_total = self.campaign.polities.len();
        if obs {
            let n = obs_total;
            let mut city_counts = vec![0usize; n];
            for ci in &self.campaign.cities {
                if let Some(cnt) = city_counts.get_mut(ci.owner) {
                    *cnt += 1;
                }
                if ci.siege > 0.0 && ci.siege_by.is_some() {
                    obs_hotspots.push((ci.lat, ci.lon, Some(Selection::City(ci.id)), format!("Siege of {}", ci.name)));
                }
            }
            let mut recent_pulses: Vec<&natural_frontiers::campaign::BattlePulse> =
                self.campaign.pulses.iter().collect();
            recent_pulses.sort_by(|a, b| a.age.total_cmp(&b.age));
            for bp in recent_pulses.into_iter().take(12) {
                let kind = if bp.is_naval { "Naval battle" } else { "Field battle" };
                obs_hotspots.push((bp.lat, bp.lon, None, kind.to_string()));
            }
            for i in 0..n {
                if self.campaign.polities[i].alive {
                    obs_alive += 1;
                    for j in (i + 1)..n {
                        if self.campaign.polities[j].alive && self.campaign.are_at_war(i, j) {
                            obs_wars.push((i, j));
                        }
                    }
                }
            }
            obs_leader = (0..n)
                .filter(|&i| self.campaign.polities[i].alive)
                .max_by(|&a, &b| {
                    city_counts[a]
                        .cmp(&city_counts[b])
                        .then_with(|| self.campaign.polities[a].land_mass.total_cmp(&self.campaign.polities[b].land_mass))
                })
                .map(|pid| (pid, city_counts[pid]));
            if obs_hotspots.is_empty() {
                for &(a, b) in obs_wars.iter().take(8) {
                    if let Some(cap) = self.campaign.cities.iter().find(|c| c.owner == a && c.is_capital) {
                        obs_hotspots.push((
                            cap.lat,
                            cap.lon,
                            Some(Selection::City(cap.id)),
                            format!("{} vs {}", self.campaign.polity_name(a), self.campaign.polity_name(b)),
                        ));
                    }
                }
            }
        }

        self.hud.top_stack_y = self.top_bar_h() + 10.0;
        let mut acts = MenuActs::default();
        let top_h = self.top_bar_h();
        egui::TopBottomPanel::top("top")
            .exact_height(top_h)
            .show_separator_line(false)
            .frame(egui::Frame::none().fill(BAR_BG).inner_margin(egui::Margin::symmetric(10.0, 3.0)))
            .show(ctx, |ui| {
                let full = ui.max_rect();
                let edge = Rect::from_min_max(egui::pos2(0.0, full.bottom() + 2.0), egui::pos2(ctx.screen_rect().right(), full.bottom() + 3.0));
                ui.painter().with_clip_rect(ctx.screen_rect()).rect_filled(edge, 0.0, BRASS_DIM);

                // The right cluster is laid out first and the left one gets whatever
                // width remains, so the two can never print over each other.
                let mut right = ui.child_ui_with_id_source(
                    full,
                    egui::Layout::right_to_left(egui::Align::Center),
                    "top_right",
                    None,
                );
                right.spacing_mut().item_spacing.x = 3.0;
                self.campaign_menu(&mut right, &mut acts);
                self.music_menu(&mut right);
                bar_divider(&mut right);
                self.top_nav(&mut right, obs_wars.len(), pending_props.len());
                bar_divider(&mut right);
                self.top_clock(&mut right);

                let mut left_rect = full;
                left_rect.max.x = right.min_rect().left() - 8.0;
                let mut left = ui.child_ui_with_id_source(
                    left_rect,
                    egui::Layout::left_to_right(egui::Align::Center),
                    "top_left",
                    None,
                );
                left.set_clip_rect(left_rect.expand2(egui::vec2(2.0, 4.0)));
                left.spacing_mut().item_spacing.x = 2.0;
                if obs {
                    self.top_observer(&mut left, obs_alive, &obs_wars, obs_leader, &obs_hotspots, &mut focus_site);
                } else {
                    self.top_realm(&mut left, armies_n, fleets_n, scouts_n);
                }
            });
        self.alert_strip(ctx, &sieges, &pending_props, &choked_lanes, &mut focus_site);

        let MenuActs {
            open_scenarios,
            quit_app,
            restart_same,
            load_path,
            start_theater,
            next_era,
            do_save,
            do_report,
            do_resign,
            do_enter_observer,
            do_take_command,
        } = acts;

        if quit_app {
            self.request_leave(ctx, LeaveAction::Quit);
            return;
        }
        if open_scenarios {
            self.request_leave(ctx, LeaveAction::StartScreen);
            return;
        }
        if restart_same {
            let t = self.theater.clone();
            if obs {
                self.start_observer_campaign(&t);
            } else {
                let pidx = self.player_idx;
                self.start_campaign_as(&t, pidx);
            }
        } else if let Some(t) = start_theater {
            if obs {
                self.start_observer_campaign(t);
            } else {
                self.start_campaign(t);
            }
        }
        if do_enter_observer {
            self.enter_observer_mode();
        }
        if let Some(pid) = do_take_command {
            self.take_command_of(pid);
        }
        if let Some(era) = next_era {
            self.set_era(era);
        }
        if let Some((la, lo, sel)) = focus_site {
            self.focus_on(la, lo);
            if let Some(s) = sel {
                self.selection = s;
                self.ribbons_dirty = true;
            }
        }
        if do_save {
            self.save_now();
        }
        if do_resign {
            let _ = self.dispatch_command(CommandAction::Resign);
            self.paused = true;
            self.hud.summary.open = true;
            self.hud.summary.auto_opened_for_game_over = true;
            self.hud.ledger_open = false;
            self.hud.tech_open = false;
            self.log_event("campaign_resigned", json!({ "day": self.campaign.sim_days }));
        }
        if do_report {
            self.request_report(ctx);
        }
        if let Some(p) = load_path {
            if let Err(e) = self.load_from(&p) {
                self.log_event("load_failed", json!({ "path": p.display().to_string(), "error": e }));
                self.set_toast(format!("Load failed: {e}"), false);
            }
        }
    }

    // ---- F9 debug inspector ---------------------------------------------------

    fn debug_panel(&self, ctx: &egui::Context) {
        if !self.debug {
            return;
        }
        let ui_s = self.settings.ui_font_scale;
        let mono = |s: String| RichText::new(s).font(font_code(10.5 * ui_s)).color(TEXT_BODY);
        let bot_off = (54.0 * (1.0 + (ui_s - 1.0) * 0.45)).max(50.0);
        egui::Area::new(egui::Id::new("debug_inspector"))
            .anchor(Align2::RIGHT_BOTTOM, [-14.0, -bot_off])
            .interactable(false)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                card_frame(CARD_BG, EDGE_DIM, egui::Margin::same(10.0)).show(ui, |ui| {
                        ui.set_max_width((340.0 * ui_s.max(1.0)).min(480.0));
                        ui.label(eyebrow("Debug inspector (F9)"));
                        let w = &self.world;
                        let c = &self.campaign;
                        match self.hover {
                            Some((lat, lon)) => {
                                let (x, y) = w.latlon_to_px(lat, lon);
                                let i = w.idx(x, y);
                                let wc = w.water_class[i];
                                ui.label(mono(format!("px ({x}, {y}) of {SIM_W}x{SIM_H}  {}", fmt_latlon(lat, lon, 2))));
                                ui.label(mono(format!("water_class {wc} {}", water_class_name(wc))));
                                ui.label(mono(format!(
                                    "land_comp {}  sea_comp {}",
                                    w.land_component(x, y, self.era),
                                    w.sea_component(x, y, self.era)
                                )));
                                ui.label(mono(format!(
                                    "elev_m {:.0}  rugged {:.2}  arab {:.2}",
                                    w.elev_m[i],
                                    w.ruggedness[i] as f32 / 255.0,
                                    w.arability[i] as f32 / 255.0
                                )));
                                let [fx, fy] = w.river_flow[i];
                                ui.label(mono(format!(
                                    "land_cond {:.2}  river_rank {}  flow ({fx}, {fy})",
                                    w.land_cond[i] as f32 / 255.0,
                                    w.river_rank[i]
                                )));
                                ui.label(mono(format!(
                                    "manpower_health {:.1}%  (snap cell {})",
                                    c.manpower_health_at(lat, lon) * 100.0,
                                    natural_frontiers::campaign::snap_cell_of(lat, lon)
                                )));
                                let (land, sea, src) = match &self.probe {
                                    Some(p) if p.px == (x, y) => (p.land, p.sea, "gpu px fp32"),
                                    _ => (self.snapshot.sample_land(lat, lon), self.snapshot.sample_sea(lat, lon), "snapshot 240x120"),
                                };
                                ui.label(eyebrow(format!("Fields, {src}")));
                                let mut any = false;
                                for (kind, vals) in [("land", land), ("sea ", sea)] {
                                    for (pid, v) in vals.iter() {
                                        if v > 0.0005 {
                                            any = true;
                                            let col = c.polities.get(pid).map_or(TEXT_DIM, |p| c32(lighten(p.color, 0.35), 1.0));
                                            ui.label(mono(format!("{kind} P{pid} {:<14} {v:.3}", truncate(c.polity_name(pid), 14))).color(col));
                                        }
                                    }
                                }
                                if !any {
                                    ui.label(mono("(no polity fields here)".into()).color(TEXT_DIM));
                                }
                            }
                            None => {
                                ui.label(mono("hover the globe for pixel data".into()).color(TEXT_DIM));
                            }
                        }
                        ui.separator();
                        ui.label(mono(format!(
                            "FPS {:.0}  frame {:.1} ms  gpu_frame {:.2} ms",
                            1.0 / self.frame_time.max(1e-3),
                            self.frame_time * 1000.0,
                            self.gpu_ms
                        )));
                        let (ls, ss) = self.gpu.lock().map(|g| g.sim.source_counts()).unwrap_or((0, 0));
                        ui.label(mono(format!(
                            "PDE substeps/frame {}  sources L{ls} S{ss}  bloom {}",
                            self.last_substeps, self.bloom_left
                        )));
                        ui.label(mono(format!(
                            "cities {} ({} ports) lanes {} armies {} fleets {} scouts {}",
                            c.cities.len(),
                            c.cities.iter().filter(|x| x.is_port()).count(),
                            c.lanes.len(),
                            c.armies.len(),
                            c.fleets.len(),
                            c.scouts.len()
                        )));
                        ui.label(mono(format!(
                            "fog {}  vision {:.2} here  intel {} ({} ghosts)",
                            if c.fog_active() { "on" } else { "off" },
                            self.hover.map_or(1.0, |(la, lo)| c.vision_at(la, lo)),
                            c.intel.len(),
                            c.ghost_contacts().count()
                        )));
                        let session = self.recorder.as_ref().map_or_else(
                            || "telemetry off (NF_NO_TELEMETRY)".to_string(),
                            |r| format!("runs/latest -> {}", r.name()),
                        );
                        ui.label(mono(session).color(TEXT_DIM));
                    });
            });
    }

    // ---- Floating Strategy HUD Panels --------------------------------------

    /// Bottom-left card for whatever is selected.
    fn inspector_card(&mut self, ctx: &egui::Context) {
        let c = &self.campaign;
        let head: Option<(String, String, usize)> = match &self.selection {
            Selection::None => None,
            Selection::Army(id) => c.army(*id).map(|a| {
                let kind = if a.is_mustering() { "Army in training" } else { "Army" };
                (kind.to_string(), a.name.clone(), a.owner)
            }),
            Selection::Fleet(id) => c.fleet(*id).map(|f| ("Squadron".to_string(), f.name.clone(), f.owner)),
            Selection::Scout(id) => c.scout(*id).map(|s| ("Scouts".to_string(), s.name.clone(), s.owner)),
            Selection::City(id) => c.city(*id).map(|ci| {
                let mut kind = ci.tier_label().to_string();
                if ci.is_capital {
                    kind.push_str(" · capital");
                }
                if ci.is_port() {
                    kind.push_str(" · port");
                }
                (kind, ci.name.clone(), ci.owner)
            }),
            Selection::Contact(id) => c
                .ghost_contacts()
                .find(|g| g.entity_id == *id)
                .map(|g| ("Last sighting".to_string(), g.name.clone(), g.owner)),
            Selection::Group(units) => Some(("Selected together".to_string(), summarize_unit_counts(units), self.player())),
        };
        let Some((kind, title, owner)) = head else { return };
        let Some((realm, color)) = c.polities.get(owner).map(|p| (p.name.clone(), p.color)) else { return };
        let mut close = false;
        let area = egui::Area::new(egui::Id::new("inspector_card"))
            .anchor(Align2::LEFT_BOTTOM, [14.0, -12.0])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                let border = c32(lighten(color, 0.25), 0.55);
                card_frame(CARD_BG, border, egui::Margin::same(12.0)).show(ui, |ui| {
                    let s = scale_of(ui);
                    let screen = ctx.screen_rect();
                    ui.set_width((296.0 * (1.0 + (s - 1.0) * 0.8)).clamp(280.0, (screen.width() * 0.36).max(280.0)));
                    ui.horizontal(|ui| {
                        crest(ui, 12.0 * s, c32(color, 1.0));
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            let w = ui.available_width() - 26.0 * s;
                            let name = fit_text(ui, &title, font_display(17.0 * s), w);
                            ui.label(RichText::new(name).font(font_display(17.0 * s)).color(TEXT_HEAD));
                            ui.label(RichText::new(format!("{realm} · {kind}")).small().color(c32(lighten(color, 0.45), 1.0)));
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                            close = icon_button(ui, icon::X, "Deselect [Esc]").clicked();
                        });
                    });
                    rule(ui);
                    let max_h = (screen.height() * 0.66 - 60.0 * s).clamp(230.0, 620.0);
                    egui::ScrollArea::vertical()
                        .id_source("inspector_scroll")
                        .max_height(max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| self.inspector_section(ui));
                });
            });
        self.hud.inspector_right = area.response.rect.right();
        if close {
            self.selection = Selection::None;
            self.ribbons_dirty = true;
        }
    }

    /// Banner for the active build mode plus the bottom-center command dock.
    fn command_dock(&mut self, ctx: &egui::Context) {
        if self.campaign.awaiting_capital || self.is_observer() {
            self.hud.dock_rect = Rect::NOTHING;
            return;
        }
        let me = self.player();
        let treasury = self.campaign.player().map_or(0.0, |p| p.treasury);

        // An unmistakable banner while a build mode is active (with the arability legend).
        if self.tool != Tool::Command {
            let accent = self.tool.accent();
            let mut exit_mode = false;
            // Leave room for the top-left tutorial card (if open) and the outliner on the right.
            let screen = ctx.screen_rect();
            let left_bound = (self.hud.tutorial_right + 10.0).max(screen.left() + 14.0);
            let right_bound = (self.hud.outliner_left - 10.0).min(screen.right() - 14.0);
            let avail = (right_bound - left_bound).max(260.0);
            let max_w = avail.min(700.0 * self.settings.ui_font_scale.max(1.0));
            let cx = if self.hud.tutorial_right > 0.0 {
                (left_bound + right_bound) * 0.5
            } else {
                screen.center().x
            };
            let area = egui::Area::new(egui::Id::new("active_mode_banner"))
                .pivot(Align2::CENTER_TOP)
                .fixed_pos(egui::pos2(cx, self.hud.top_stack_y))
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    card_frame(CARD_BG, accent, egui::Margin::symmetric(14.0, 9.0)).show(ui, |ui| {
                        ui.set_max_width(max_w);
                        let s = scale_of(ui);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(self.tool.glyph()).font(font_icon(20.0 * s)).color(accent));
                            ui.label(RichText::new(self.tool.mode_title()).font(font_display(16.0 * s)).color(TEXT_HEAD));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                exit_mode = ui.add(option_button("Done", false)).on_hover_text("Back to Command [Esc]").clicked();
                            });
                        });
                        ui.label(RichText::new(self.tool.hint()).color(TEXT_BODY));
                        if self.tool == Tool::FoundCity {
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                for (lbl, rgb) in [
                                    ("Barren", Color32::from_rgb(95, 65, 52)),
                                    ("Marginal", Color32::from_rgb(194, 108, 46)),
                                    ("Fair", Color32::from_rgb(235, 199, 62)),
                                    ("Fertile", Color32::from_rgb(87, 199, 72)),
                                    ("Prime", Color32::from_rgb(36, 240, 138)),
                                ] {
                                    let (r, _) = ui.allocate_exact_size(egui::vec2(12.0 * s, 9.0 * s), egui::Sense::hover());
                                    ui.painter().rect_filled(r, 2.0, rgb);
                                    ui.label(RichText::new(lbl).small().color(TEXT_DIM));
                                    ui.add_space(3.0);
                                }
                                ui.label(RichText::new("Bright outline marks land you can settle").small().color(TEXT_DIM));
                            });
                        }
                    });
                });
            self.hud.top_stack_y = area.response.rect.bottom() + 8.0;
            if exit_mode {
                self.tool = Tool::Command;
                self.hud.road_from = None;
            }
        }

        // Centered, but nudged clear of the inspector when the window is narrow.
        let screen = ctx.screen_rect();
        let half = self.hud.dock_rect.width().max(0.0) * 0.5;
        let clear_of = if self.selection == Selection::None { 0.0 } else { self.hud.inspector_right + 10.0 };
        let cx = screen.center().x.max(clear_of + half).min((screen.right() - 10.0 - half).max(half));
        let area = egui::Area::new(egui::Id::new("command_dock"))
            .pivot(Align2::CENTER_BOTTOM)
            .fixed_pos(egui::pos2(cx, screen.bottom() - 12.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                card_frame(CARD_BG, EDGE_DIM, egui::Margin::same(5.0)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let road_tier = self.campaign.polity_effects(me).max_road_tier;
                        let (road_name, road_glyph) = match road_tier {
                            Some(RoadTier::Rail) => ("Railway", icon::TRAIN_SIMPLE),
                            _ => ("Road", icon::ROAD_HORIZON),
                        };
                        let gold = |c: f32| format!("{c:.0} gold");
                        let city = self.campaign.city_price(me);
                        let fleet = self.campaign.fleet_price(me);
                        let specs = [
                            (Tool::Command, "1", "Command", "orders".to_string(), 0.0, true),
                            (Tool::FoundCity, "2", "City", gold(city), city, true),
                            (Tool::RaiseArmy, "3", "Army", format!("{ARMY_GOLD_PER_K:.0} per 1k"), ARMY_MUSTER_START_GOLD, true),
                            (Tool::BuildFleet, "4", "Fleet", gold(fleet), fleet, true),
                            (Tool::RaiseScout, "5", "Scout", gold(SCOUT_COST), SCOUT_COST, true),
                            (
                                Tool::BuildRoad,
                                "6",
                                road_name,
                                if road_tier.is_some() { "by length".into() } else { "needs tech".into() },
                                0.0,
                                road_tier.is_some(),
                            ),
                        ];
                        for (tool, key, name, sub, cost, unlocked) in specs {
                            let tile = DockTile {
                                glyph: if tool == Tool::BuildRoad { road_glyph } else { tool.glyph() },
                                name,
                                sub: &sub,
                                key,
                                on: self.tool == tool,
                                unlocked,
                                affordable: treasury >= cost,
                                accent: tool.accent(),
                            };
                            let resp = tile.show(ui).on_hover_ui(|ui| {
                                ui.set_max_width(300.0 * scale_of(ui));
                                ui.label(RichText::new(tool.mode_title()).bold().color(TEXT_HEAD));
                                ui.label(RichText::new(tool.hint()).small().color(TEXT_BODY));
                                if !unlocked {
                                    ui.label(RichText::new("Research Imperial Highways first [T]").small().color(WARN));
                                } else if treasury < cost {
                                    ui.label(RichText::new(format!("You need {cost:.0} gold and have {treasury:.0}")).small().color(BAD));
                                }
                            });
                            let slot_num: u8 = key.parse().unwrap_or(0);
                            if self.active_spotlight() == Spotlight::Dock(slot_num) && self.tool != tool {
                                self.paint_spotlight_rect(ui.painter(), resp.rect, 6.0);
                            }
                            if resp.clicked() && unlocked {
                                self.tool = tool;
                                if tool != Tool::BuildRoad {
                                    self.hud.road_from = None;
                                }
                            }
                        }
                    });
                });
            });
        self.hud.dock_rect = area.response.rect;
    }

    /// Top-right list of forces and cities (world standings in Observer Mode).
    /// Click selects & pans the camera; Shift-click adds units to the selection.
    fn outliner_panel(&mut self, ctx: &egui::Context) {
        if self.campaign.awaiting_capital {
            return;
        }
        let obs = self.is_observer();
        let top_off = self.top_bar_h() + 10.0;
        let title = if obs { "World standings" } else { "Forces and cities" };
        let mut set_open = self.hud.outliner_open;
        let mut focus_pick: Option<(f32, f32, Selection, bool)> = None;
        let screen = ctx.screen_rect();
        let w = (256.0 * (1.0 + (self.settings.ui_font_scale - 1.0) * 0.8)).clamp(240.0, (screen.width() * 0.36).max(240.0));
        // Stop short of whatever stands in the bottom-right corner.
        let floor = self.hud.right_floor.min(screen.bottom() - 60.0);
        let max_h = (floor - top_off - 70.0).clamp(130.0, 560.0);
        let area = egui::Area::new(egui::Id::new("outliner_panel"))
            .anchor(Align2::RIGHT_TOP, [-14.0, top_off])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                card_frame(CARD_BG, EDGE_DIM, egui::Margin::symmetric(8.0, 7.0)).show(ui, |ui| {
                    let s = scale_of(ui);
                    if !self.hud.outliner_open {
                        let btn = egui::Button::new(RichText::new(iconed(icon::LIST_BULLETS, title)).color(TEXT_BODY)).frame(false);
                        set_open = ui.add(btn).on_hover_text("Show the list [O]").clicked();
                        return;
                    }
                    ui.set_width(w);
                    ui.horizontal(|ui| {
                        ui.add_space(4.0);
                        ui.label(RichText::new(title).font(font_display(15.0 * s)).color(TEXT_HEAD));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if icon_button(ui, icon::MINUS, "Hide this list [O]").clicked() {
                                set_open = false;
                            }
                        });
                    });
                    rule(ui);
                    egui::ScrollArea::vertical().id_source("outliner_scroll").max_height(max_h).show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        if obs {
                            self.standings_rows(ui, &mut focus_pick);
                        } else {
                            self.forces_rows(ui, &mut focus_pick);
                        }
                    });
                });
            });
        self.hud.outliner_left = area.response.rect.left();
        if set_open != self.hud.outliner_open {
            self.hud.outliner_open = set_open;
            self.settings.show_outliner = set_open;
            self.persist_settings();
        }
        if let Some((la, lo, sel, is_unit)) = focus_pick {
            let shift = ctx.input(|i| i.modifiers.shift);
            let me = self.player();
            if shift && is_unit && !obs {
                if let Some(u) = sel.unit() {
                    let c = &self.campaign;
                    self.selection.toggle_player_unit(u, |x| c.target_info(x).is_some_and(|i| i.0 == me));
                }
            } else {
                self.selection = sel;
                self.focus_on(la, lo);
            }
            self.ribbons_dirty = true;
        }
    }

    /// Observer outliner: live sieges, then every realm by rank.
    fn standings_rows(&mut self, ui: &mut egui::Ui, pick: &mut Option<(f32, f32, Selection, bool)>) {
        let s = scale_of(ui);
        let sel_owner = self.selected_owner();
        let c = &self.campaign;
        let n = c.polities.len();
        let mut city_cnt = vec![0usize; n];
        let mut men_tot = vec![0.0f32; n];
        let mut sieges: Vec<(&natural_frontiers::campaign::City, usize)> = Vec::new();
        for ci in &c.cities {
            if let Some(x) = city_cnt.get_mut(ci.owner) {
                *x += 1;
            }
            if let Some(att) = ci.siege_by.filter(|_| ci.siege > 0.0) {
                sieges.push((ci, att));
            }
        }
        for a in &c.armies {
            if let Some(x) = men_tot.get_mut(a.owner) {
                *x += a.men_k;
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            c.polities[b]
                .alive
                .cmp(&c.polities[a].alive)
                .then_with(|| city_cnt[b].cmp(&city_cnt[a]))
                .then_with(|| c.polities[b].land_mass.total_cmp(&c.polities[a].land_mass))
        });

        let mut flip = false;
        if !sieges.is_empty() {
            flip = group_header(ui, self.hud.observer_fronts_open, icon::SIREN, "Sieges", &sieges.len().to_string(), BAD);
            if self.hud.observer_fronts_open {
                for (ci, att) in sieges.iter().take(6) {
                    let row = ListRow { glyph: icon::CASTLE_TURRET, tint: BAD, name: &ci.name, status: c.polity_name(*att), status_col: TEXT_DIM, ..Default::default() };
                    if row.show(ui).on_hover_text("Click to go there").clicked() {
                        *pick = Some((ci.lat, ci.lon, Selection::City(ci.id), false));
                    }
                }
            }
            ui.add_space(5.0);
        }

        // Column captions, aligned with the figures below.
        let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 15.0 * s), egui::Sense::hover());
        let (men_x, city_x) = (rect.right() - 24.0 * s, rect.right() - 72.0 * s);
        for (x, l) in [(men_x, "men"), (city_x, "cities")] {
            ui.painter().text(egui::pos2(x, rect.center().y), Align2::RIGHT_CENTER, l, font(9.0 * s), TEXT_DIM);
        }
        for (rank, pid) in order.into_iter().enumerate() {
            let p = &c.polities[pid];
            let at_war = p.alive && (0..n).any(|j| j != pid && c.polities[j].alive && c.are_at_war(pid, j));
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 22.0 * s), egui::Sense::click());
            if ui.is_rect_visible(rect) {
                paint_row_bg(ui.painter(), rect, resp.hovered(), sel_owner == Some(pid));
                let cy = rect.center().y;
                let head = if p.alive { TEXT_HEAD } else { with_alpha(TEXT_DIM, 140) };
                ui.painter().text(egui::pos2(rect.left() + 18.0 * s, cy), Align2::RIGHT_CENTER, rank + 1, font(10.0 * s), if rank == 0 { BRASS } else { TEXT_DIM });
                paint_crest(ui.painter(), egui::pos2(rect.left() + 29.0 * s, cy), 5.5 * s, c32(p.color, if p.alive { 1.0 } else { 0.3 }), with_alpha(TEXT_HEAD, if p.alive { 150 } else { 50 }));
                let name = fit_text(ui, &p.name, font(11.5 * s), city_x - 26.0 * s - (rect.left() + 40.0 * s));
                ui.painter().text(egui::pos2(rect.left() + 40.0 * s, cy), Align2::LEFT_CENTER, name, font(11.5 * s), head);
                if p.alive {
                    ui.painter().text(egui::pos2(city_x, cy), Align2::RIGHT_CENTER, city_cnt[pid], font_bold(11.0 * s), TEXT_HEAD);
                    ui.painter().text(egui::pos2(men_x, cy), Align2::RIGHT_CENTER, fmt_men(men_tot[pid]), font(11.0 * s), TEXT_DIM);
                    if at_war {
                        ui.painter().text(egui::pos2(rect.right() - 10.0 * s, cy), Align2::CENTER_CENTER, icon::SWORD, font_icon(11.0 * s), BAD);
                    }
                } else {
                    ui.painter().text(egui::pos2(men_x, cy), Align2::RIGHT_CENTER, "fallen", font(10.0 * s), TEXT_DIM);
                }
            }
            if resp.on_hover_text(if at_war { "At war. Click to view the capital" } else { "Click to view the capital" }).clicked() {
                let cap = c.cities.iter().find(|ci| ci.owner == pid && ci.is_capital).or_else(|| c.cities.iter().find(|ci| ci.owner == pid));
                if let Some(cap) = cap {
                    *pick = Some((cap.lat, cap.lon, Selection::City(cap.id), false));
                }
            }
        }
        if flip {
            self.hud.observer_fronts_open = !self.hud.observer_fronts_open;
        }
    }

    /// Player outliner: armies, fleets, scouts and cities with their state in plain words.
    fn forces_rows(&mut self, ui: &mut egui::Ui, pick: &mut Option<(f32, f32, Selection, bool)>) {
        let me = self.player();
        let c = &self.campaign;
        let hold = |p: UnitPosture| {
            if p == UnitPosture::Hold {
                (icon::SHIELD, posture_color(p), "Holding ground")
            } else {
                (icon::SWORD, posture_color(p), "Will engage")
            }
        };
        let (mut f_arm, mut f_flt, mut f_sct, mut f_city) = (false, false, false, false);
        let empty = |ui: &mut egui::Ui, text: &str| {
            ui.horizontal(|ui| {
                ui.add_space(30.0 * scale_of(ui));
                ui.label(RichText::new(text).small().color(TEXT_DIM));
            });
        };

        let armies: Vec<_> = c.armies.iter().filter(|a| a.owner == me).collect();
        f_arm |= group_header(ui, self.hud.outliner_armies, icon::SWORD, "Armies", &armies.len().to_string(), TEXT_HEAD);
        if self.hud.outliner_armies {
            if armies.is_empty() {
                empty(ui, "None yet. Press 3 to raise one.");
            }
            for a in &armies {
                let (status, col) = army_status(a);
                let men = fmt_men(a.men_k);
                let target = a.muster.as_ref().map_or(TARGET_ARMY_LEVY_K, |m| m.target_men_k).max(1.0);
                let row = ListRow {
                    glyph: hold(a.posture).0,
                    tint: hold(a.posture).1,
                    name: &a.name,
                    status,
                    status_col: col,
                    value: &men,
                    bar: Some(a.men_k / target).filter(|f| *f < 0.97).map(|f| (f, health_color(f))),
                    selected: self.selection.is_unit_selected(PursuitTarget::Army(a.id)),
                };
                let tip = format!("{}\n{status}, {men} men. {}", a.name, hold(a.posture).2);
                if row.show(ui).on_hover_text(tip).clicked() {
                    *pick = Some((a.lat, a.lon, Selection::Army(a.id), true));
                }
            }
        }

        ui.add_space(4.0);
        let fleets: Vec<_> = c.fleets.iter().filter(|f| f.owner == me).collect();
        f_flt |= group_header(ui, self.hud.outliner_fleets, icon::SAILBOAT, "Fleets", &fleets.len().to_string(), TEXT_HEAD);
        if self.hud.outliner_fleets {
            if fleets.is_empty() {
                empty(ui, "None yet. Press 4 to launch one.");
            }
            for f in &fleets {
                let (status, col) = fleet_status(f);
                let hull = format!("{:.0}%", f.strength);
                let row = ListRow {
                    glyph: hold(f.posture).0,
                    tint: hold(f.posture).1,
                    name: &f.name,
                    status,
                    status_col: col,
                    value: &hull,
                    bar: Some(f.strength / 100.0).filter(|f| *f < 0.97).map(|f| (f, health_color(f))),
                    selected: self.selection.is_unit_selected(PursuitTarget::Fleet(f.id)),
                };
                let tip = format!("{}\n{status}, hull {hull}. {}", f.name, hold(f.posture).2);
                if row.show(ui).on_hover_text(tip).clicked() {
                    *pick = Some((f.lat, f.lon, Selection::Fleet(f.id), true));
                }
            }
        }

        let scouts: Vec<_> = c.scouts.iter().filter(|s| s.owner == me).collect();
        if !scouts.is_empty() {
            ui.add_space(4.0);
            f_sct |= group_header(ui, self.hud.outliner_scouts, icon::BINOCULARS, "Scouts", &scouts.len().to_string(), TEXT_HEAD);
            if self.hud.outliner_scouts {
                for sc in &scouts {
                    let (status, col) = scout_status(sc);
                    let row = ListRow {
                        glyph: icon::EYE,
                        tint: TEXT_DIM,
                        name: &sc.name,
                        status,
                        status_col: col,
                        selected: self.selection.is_unit_selected(PursuitTarget::Scout(sc.id)),
                        ..Default::default()
                    };
                    if row.show(ui).clicked() {
                        *pick = Some((sc.lat, sc.lon, Selection::Scout(sc.id), true));
                    }
                }
            }
        }

        ui.add_space(4.0);
        let cities: Vec<_> = c.cities.iter().filter(|ci| ci.owner == me).collect();
        f_city |= group_header(ui, self.hud.outliner_sites, icon::CASTLE_TURRET, "Cities", &cities.len().to_string(), TEXT_HEAD);
        if self.hud.outliner_sites {
            for ci in &cities {
                let (glyph, tint) = if ci.is_capital {
                    (icon::CROWN, GOLD)
                } else if ci.is_port() {
                    (icon::ANCHOR, SEA)
                } else {
                    (icon::CASTLE_TURRET, TEXT_DIM)
                };
                let queue = ci.building_queue.len() + 1;
                let building = format!("Building {queue}");
                let (status, col) = if ci.siege > 0.0 {
                    ("Under siege", BAD)
                } else if ci.harbour.as_ref().is_some_and(|h| h.blockade > 0.35) {
                    ("Blockaded", WARN)
                } else if !ci.building_queue.is_empty() {
                    (building.as_str(), BRASS)
                } else {
                    ("", TEXT_DIM)
                };
                let sel = Selection::City(ci.id);
                let row = ListRow { glyph, tint, name: &ci.name, status, status_col: col, selected: self.selection == sel, ..Default::default() };
                if row.show(ui).clicked() {
                    *pick = Some((ci.lat, ci.lon, sel, false));
                }
            }
        }
        self.hud.outliner_armies ^= f_arm;
        self.hud.outliner_fleets ^= f_flt;
        self.hud.outliner_scouts ^= f_sct;
        self.hud.outliner_sites ^= f_city;
    }

    // ---- Danger alerts ------------------------------------------------------

    /// Tail new campaign alerts into HUD toasts, auto-pausing on emergencies,
    /// and refresh the live threat board.
    fn ingest_alerts(&mut self, real_dt: f32) {
        if self.is_observer() || self.campaign.awaiting_capital {
            self.hud.threats.clear();
            return;
        }
        let me = self.player();
        self.alert_tracker.update(&self.campaign, &self.snapshot, me);
        let seq = self.alert_tracker.seq();
        if seq < self.hud.alert_cursor {
            // New / loaded campaign: the feed restarted.
            self.hud.alert_cursor = 0;
            self.hud.alert_toasts.clear();
        }
        if seq > self.hud.alert_cursor {
            let cursor = self.hud.alert_cursor;
            let fresh: Vec<Alert> = self.alert_tracker.alerts.iter().filter(|a| a.seq > cursor).cloned().collect();
            self.hud.alert_cursor = seq;
            let mut pause_for: Option<Alert> = None;
            for a in fresh {
                self.play_sfx(sfx_for_alert(a.kind));
                let wants_pause = (a.kind.is_emergency() && self.settings.pause_on_siege)
                    || (a.kind.is_invasion() && self.settings.pause_on_invasion);
                if wants_pause && pause_for.as_ref().map_or(true, |p| a.level() > p.level()) {
                    pause_for = Some(a.clone());
                }
                self.hud.alert_toasts.push((a, 0.0));
            }
            let excess = self.hud.alert_toasts.len().saturating_sub(MAX_ALERT_TOASTS);
            self.hud.alert_toasts.drain(0..excess);
            if let Some(a) = pause_for {
                if !self.paused && self.campaign.game_over.is_none() {
                    self.paused = true;
                    self.log_event(
                        "alert_autopause",
                        json!({ "day": self.campaign.sim_days, "kind": format!("{:?}", a.kind), "text": a.text }),
                    );
                }
            }
        }
        // Age toasts only while time runs, so a pause gives time to read them.
        if !self.paused {
            for (_, age) in &mut self.hud.alert_toasts {
                *age += real_dt;
            }
        }
        self.hud.alert_toasts.retain(|(a, age)| *age < alert_toast_secs(a.level()));
        self.hud.threats = AlertTracker::threats(&self.campaign, &self.world, &self.snapshot, me);
    }

    fn alert_selection(site: Option<AlertSite>) -> Option<Selection> {
        match site? {
            AlertSite::City(id) => Some(Selection::City(id)),
            AlertSite::Army(id) => Some(Selection::Army(id)),
        }
    }

    /// Top-left war room: live threat board + recent danger toasts. Click to jump.
    fn war_room(&mut self, ctx: &egui::Context) {
        if self.debug || self.campaign.awaiting_capital || self.is_observer() {
            return;
        }
        let show_board = self.settings.show_threat_board && !self.hud.threats.is_empty();
        if !show_board && self.hud.alert_toasts.is_empty() {
            return;
        }
        let ui_s = self.settings.ui_font_scale;
        let top_off = (self.top_bar_h() + 10.0).max(self.hud.tutorial_bottom);
        let w = (270.0 * (1.0 + (ui_s - 1.0) * 0.7)).clamp(260.0, 420.0);
        let pulse = 0.5 + 0.5 * (self.anim_time() * 5.0).sin();
        let mut jump: Option<(f32, f32, Option<Selection>)> = None;
        let mut dismiss: Option<u64> = None;
        let mut toggle_collapse = false;
        let c = &self.campaign;
        let realm_col = |p: usize| c.polities.get(p).map_or(TEXT_DIM, |p| c32(lighten(p.color, 0.45), 1.0));
        egui::Area::new(egui::Id::new("war_room"))
            .anchor(Align2::LEFT_TOP, [14.0, top_off])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_max_width(w);
                ui.spacing_mut().item_spacing.y = 5.0;
                if show_board {
                    let threats = &self.hud.threats;
                    let sieges = threats.iter().filter(|t| matches!(t.kind, ThreatKind::Siege { .. })).count();
                    let edge = if sieges > 0 { with_alpha(BAD, (120.0 + 115.0 * pulse) as u8) } else { with_alpha(WARN, 150) };
                    card_frame(CARD_BG, edge, egui::Margin::symmetric(10.0, 7.0)).show(ui, |ui| {
                        ui.set_width(w);
                        let head = match (sieges, threats.len() - sieges) {
                            (0, 1) => "1 city threatened".to_string(),
                            (0, n) => format!("{n} cities threatened"),
                            (s, 0) => format!("{s} under siege"),
                            (s, n) => format!("{s} under siege, {n} threatened"),
                        };
                        let col = if sieges > 0 { BAD } else { WARN };
                        toggle_collapse = group_header(ui, !self.hud.threats_collapsed, icon::SHIELD_WARNING, &head, "", col);
                        if self.hud.threats_collapsed {
                            return;
                        }
                        for t in threats.iter().take(MAX_THREAT_ROWS) {
                            let force = if t.armies > 1 {
                                format!("{} armies, {:.0}k men", t.armies, t.men_k)
                            } else {
                                format!("{:.0}k men", t.men_k)
                            };
                            let (glyph, col, detail) = match t.kind {
                                ThreatKind::Siege { eta_days, .. } => (
                                    icon::SIREN,
                                    BAD,
                                    eta_days.map_or("siege stalled".to_string(), |e| format!("falls in {e:.0} days")),
                                ),
                                ThreatKind::Approach { dist_km, eta_days } => (
                                    icon::SWORD,
                                    WARN,
                                    match eta_days {
                                        Some(e) => format!("{e:.0} days out"),
                                        None => format!("{dist_km:.0} km away"),
                                    },
                                ),
                            };
                            let resp = ui
                                .vertical(|ui| {
                                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 1.0);
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(glyph).color(col));
                                        ui.label(RichText::new(&t.name).bold().color(TEXT_HEAD));
                                        if t.is_capital {
                                            ui.label(RichText::new(icon::CROWN).small().color(GOLD)).on_hover_text("Your capital");
                                        }
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.label(RichText::new(detail).small().bold().color(col));
                                        });
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(c.polity_name(t.enemy)).small().color(realm_col(t.enemy)));
                                        ui.label(RichText::new(force).small().color(TEXT_DIM));
                                    });
                                    if let ThreatKind::Siege { progress, .. } = t.kind {
                                        ui.add_space(1.0);
                                        meter(ui, progress, 4.0, BAD);
                                    }
                                })
                                .response;
                            let resp = resp
                                .interact(egui::Sense::click())
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .on_hover_text("Click to go there");
                            if resp.clicked() {
                                jump = Some((t.lat, t.lon, Self::alert_selection(Some(t.site))));
                            }
                        }
                        if threats.len() > MAX_THREAT_ROWS {
                            ui.label(RichText::new(format!("and {} more", threats.len() - MAX_THREAT_ROWS)).small().color(TEXT_DIM));
                        }
                    });
                }
                // Recent alert toasts, newest first.
                for (a, age) in self.hud.alert_toasts.iter().rev() {
                    let age = *age;
                    let life = alert_toast_secs(a.level());
                    let fade = ((life - age) / 1.0).clamp(0.0, 1.0);
                    let (glyph, col) = match a.level() {
                        AlertLevel::Critical => (icon::WARNING_OCTAGON, BAD),
                        AlertLevel::Warning => (icon::WARNING, WARN),
                        AlertLevel::Info => (icon::INFO, GOOD),
                    };
                    let fresh = age < 2.5 && a.level() == AlertLevel::Critical;
                    let edge_a = if fresh { 120.0 + 135.0 * pulse } else { 110.0 } * fade;
                    let bg = Color32::from_rgba_unmultiplied(14, 19, 27, (240.0 * fade) as u8);
                    card_frame(bg, with_alpha(col, edge_a as u8), egui::Margin::symmetric(10.0, 6.0)).show(ui, |ui| {
                        ui.set_width(w);
                        ui.multiply_opacity(fade);
                        let resp = ui
                            .horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = 7.0;
                                ui.label(RichText::new(glyph).color(col));
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 0.0;
                                    ui.add(egui::Label::new(RichText::new(&a.text).color(TEXT_BODY)).wrap());
                                    ui.label(RichText::new(format!("Day {:.0}", a.day)).small().color(TEXT_DIM));
                                });
                            })
                            .response;
                        let resp = resp.interact(egui::Sense::click());
                        let resp = if a.at.is_some() {
                            resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Click to go there, right-click to dismiss")
                        } else {
                            resp
                        };
                        if resp.clicked() {
                            if let Some((la, lo)) = a.at {
                                jump = Some((la, lo, Self::alert_selection(a.site)));
                            }
                            dismiss = Some(a.seq);
                        } else if resp.secondary_clicked() {
                            dismiss = Some(a.seq);
                        }
                    });
                }
            });
        if toggle_collapse {
            self.hud.threats_collapsed = !self.hud.threats_collapsed;
        }
        if let Some(seq) = dismiss {
            self.hud.alert_toasts.retain(|(a, _)| a.seq != seq);
        }
        if let Some((la, lo, sel)) = jump {
            self.focus_on(la, lo);
            if let Some(s) = sel {
                // Lost sites are still selectable (they show the new owner).
                self.selection = s;
                self.ribbons_dirty = true;
            }
        }
    }

    /// Pulsing rings on the globe around the player's threatened sites.
    fn paint_threat_rings(&self, painter: &egui::Painter, rect: Rect) {
        if self.hud.threats.is_empty() || self.campaign.awaiting_capital {
            return;
        }
        let t = self.anim_time();
        for th in &self.hud.threats {
            let Some(p) = self.screen(th.lat, th.lon, rect) else { continue };
            let (col, speed) = match th.kind {
                ThreatKind::Siege { .. } => (BAD, 1.6),
                ThreatKind::Approach { .. } => (WARN, 0.9),
            };
            for k in 0..2 {
                let phase = (t * speed + k as f32 * 0.5).fract();
                let r = 10.0 + 26.0 * phase;
                let a = ((1.0 - phase) * 220.0) as u8;
                painter.circle_stroke(p, r, Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), a)));
            }
        }
    }

    /// Bottom-right chronicle: the last few world events, above the map layers.
    fn event_ticker(&mut self, ctx: &egui::Context) {
        self.hud.right_floor = self.hud.layers_rect.top();
        if self.debug || !self.hud.ticker_open || self.campaign.log.is_empty() {
            return;
        }
        let screen = ctx.screen_rect();
        let ui_s = self.settings.ui_font_scale;
        let w = (270.0 * (1.0 + (ui_s - 1.0) * 0.7)).clamp(250.0, 420.0);
        // Sit on the layer bar, or on the dock too when the window is narrow.
        let mut floor = self.hud.layers_rect.top().min(screen.bottom() - 12.0);
        if self.hud.dock_rect.right() > screen.right() - 14.0 - w - 20.0 {
            floor = floor.min(self.hud.dock_rect.top());
        }
        let area = egui::Area::new(egui::Id::new("event_ticker"))
            .anchor(Align2::RIGHT_BOTTOM, [-14.0, floor - screen.bottom() - 8.0])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                card_frame(CARD_BG_SOFT, EDGE_DIM, egui::Margin::symmetric(10.0, 8.0)).show(ui, |ui| {
                    ui.set_width(w);
                    ui.spacing_mut().item_spacing.y = 4.0;
                    let s = scale_of(ui);
                    let c = &self.campaign;
                    let recent: Vec<_> = c.log.iter().rev().take(4).collect();
                    let n = recent.len();
                    for (k, e) in recent.into_iter().rev().enumerate() {
                        let realm = e.polity.and_then(|p| c.polities.get(p)).map(|p| p.color);
                        // The newest line is brightest; older ones recede.
                        let fresh = k + 1 == n;
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 7.0;
                            let (r, _) = ui.allocate_exact_size(egui::vec2(3.0, 13.0 * s), egui::Sense::hover());
                            ui.painter().rect_filled(r, 1.5, realm.map_or(TEXT_DIM, |c| c32(lighten(c, 0.2), 1.0)));
                            ui.add(egui::Label::new(RichText::new(&e.text).small().color(if fresh { TEXT_HEAD } else { TEXT_DIM })).wrap())
                                .on_hover_text(format!("Day {:.0}", e.day));
                        });
                    }
                });
            });
        self.hud.right_floor = area.response.rect.top();
    }

    /// Bottom-right map layer switches.
    fn map_layers_bar(&mut self, ctx: &egui::Context) {
        let screen = ctx.screen_rect();
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let captions = screen.width() / s >= 1040.0;
        // Step above the dock if the two would meet in a narrow window.
        let collide = self.hud.dock_rect.right() > screen.right() - 14.0 - self.hud.layers_rect.width().max(0.0) - 6.0;
        let lift = if collide && self.hud.dock_rect.is_positive() { screen.bottom() - self.hud.dock_rect.top() + 8.0 } else { 12.0 };
        let area = egui::Area::new(egui::Id::new("map_layers_bar"))
            .anchor(Align2::RIGHT_BOTTOM, [-14.0, -lift])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                card_frame(CARD_BG, EDGE_DIM, egui::Margin::same(4.0)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 1.0;
                        let cap = |l: &'static str| if captions { l } else { "" };
                        let fog_tip = if self.is_observer() {
                            "Fog of war for the AI realms\nYou always see the whole map; this decides whether they have to scout"
                        } else {
                            "Military fog of war"
                        };
                        if layer_toggle(ui, icon::CLOUD_FOG, cap("Fog"), self.campaign.fog_enabled, fog_tip) {
                            let fog = !self.campaign.fog_enabled;
                            self.campaign.fog_enabled = fog;
                            self.campaign.refresh_vision();
                            self.ribbons_dirty = true;
                            self.record_guided(GuidedEvent::ToggledMapLayer);
                            self.log_event("fog_toggle", json!({ "fog_enabled": fog }));
                        }
                        let mut prefs_changed = false;
                        if layer_toggle(ui, icon::WAVES, cap("Sea"), self.overlays.sea, "Sea control") {
                            self.overlays.sea = !self.overlays.sea;
                            self.settings.show_sea_overlay = self.overlays.sea;
                            self.record_guided(GuidedEvent::ToggledMapLayer);
                            prefs_changed = true;
                        }
                        if layer_toggle(ui, icon::BOAT, cap("Lanes"), self.overlays.lanes, "Shipping lanes") {
                            self.overlays.lanes = !self.overlays.lanes;
                            self.settings.show_shipping_lanes = self.overlays.lanes;
                            self.ribbons_dirty = true;
                            self.record_guided(GuidedEvent::ToggledMapLayer);
                            prefs_changed = true;
                        }
                        if layer_toggle(ui, icon::ROAD_HORIZON, cap("Roads"), self.overlays.roads, "Highways and railways") {
                            self.overlays.roads = !self.overlays.roads;
                            self.settings.show_roads = self.overlays.roads;
                            self.ribbons_dirty = true;
                            self.record_guided(GuidedEvent::ToggledMapLayer);
                            prefs_changed = true;
                        }
                        if layer_toggle(ui, icon::MAP_PIN, cap("Names"), self.overlays.ref_cities, "World place names") {
                            self.overlays.ref_cities = !self.overlays.ref_cities;
                            self.settings.show_place_names = self.overlays.ref_cities;
                            self.record_guided(GuidedEvent::ToggledMapLayer);
                            prefs_changed = true;
                        }
                        if layer_toggle(ui, icon::SCROLL, cap("Events"), self.hud.ticker_open, "Recent world events") {
                            self.hud.ticker_open = !self.hud.ticker_open;
                            self.settings.show_event_ticker = self.hud.ticker_open;
                            self.record_guided(GuidedEvent::ToggledMapLayer);
                            prefs_changed = true;
                        }
                        ui.menu_button(RichText::new(icon::STACK).font(font_icon(15.0 * scale_of(ui))).color(TEXT_DIM), |ui| {
                            ui.label(eyebrow("Map lines"));
                            if ui.checkbox(&mut self.overlays.rivers, "Rivers").changed() {
                                self.settings.show_rivers = self.overlays.rivers;
                                prefs_changed = true;
                            }
                            if ui.checkbox(&mut self.overlays.coasts, "Coastlines").changed() {
                                self.settings.show_coasts = self.overlays.coasts;
                                prefs_changed = true;
                            }
                            if ui.checkbox(&mut self.settings.show_realm_names, "Realm names").changed() {
                                prefs_changed = true;
                            }
                            if ui.checkbox(&mut self.overlays.borders, "Modern borders").changed() {
                                self.settings.show_borders = self.overlays.borders;
                                prefs_changed = true;
                            }
                        })
                        .response
                        .on_hover_text("Rivers, coastlines and borders");
                        if prefs_changed {
                            self.persist_settings();
                        }
                    });
                });
            });
        if self.active_spotlight() == Spotlight::MapLayers {
            self.paint_spotlight_rect(&ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("map_layers_spot"))), area.response.rect, 7.0);
        }
        self.hud.layers_rect = area.response.rect;
    }

    /// Keyboard and mouse reference (F1).
    fn help_window(&mut self, ctx: &egui::Context) {
        if !self.hud.help_open {
            return;
        }
        let screen = ctx.screen_rect();
        let s = self.settings.ui_font_scale.clamp(0.8, 1.8);
        let w = (720.0 * s).min(screen.width() - 80.0);
        let groups: [(&str, &str, &[(&str, &str)]); 6] = [
            (
                icon::MOUSE,
                "Map",
                &[
                    ("Drag", "Turn the globe"),
                    ("Scroll", "Zoom"),
                    ("Click", "Select a unit or city"),
                    ("Shift click", "Add to the selection"),
                    ("Shift drag", "Select everything in a box"),
                    ("Double click", "Select units nearby"),
                ],
            ),
            (
                icon::FLAG,
                "Orders",
                &[
                    (if cfg!(target_os = "macos") { "Right or Control click" } else { "Right click" }, "March, sail or pursue"),
                    ("Shift right click", "Queue multi-waypoint route"),
                    (if cfg!(target_os = "macos") { "Option right click" } else { "Alt right click" }, "March overland only"),
                    ("S", "Split army"),
                    ("M", "Merge armies"),
                    ("H", "Halt"),
                    ("P", "Engage or hold"),
                    ("X", "Disband"),
                ],
            ),
            (
                icon::HAMMER,
                "Build",
                &[("1", "Command"), ("2", "City"), ("3", "Army"), ("4", "Fleet"), ("5", "Scout"), ("6", "Road or railway")],
            ),
            (
                icon::BOOK_OPEN_TEXT,
                "Screens",
                &[
                    ("D", "Diplomacy"),
                    ("G", "Relations"),
                    ("B", "Cities"),
                    ("T", "Research"),
                    ("L", "Ledger"),
                    ("O", "Forces list"),
                    ("Esc", "Close or deselect"),
                ],
            ),
            (icon::CLOCK, "Time", &[("Space", "Pause or resume"), ("+", "Faster"), ("−", "Slower")]),
            (
                icon::GEAR,
                "Game",
                &[
                    (if cfg!(target_os = "macos") { "Cmd ," } else { "Ctrl ," }, "Settings"),
                    (if cfg!(target_os = "macos") { "Cmd + −" } else { "Ctrl + −" }, "Text size"),
                    ("F1", "This sheet"),
                    ("F12", "Save a bug report"),
                ],
            ),
        ];
        let mut close = false;
        modal("help_window").show(ctx, |ui| {
            ui.set_width(w);
            close = modal_header(ui, icon::KEYBOARD, "Keyboard and mouse", Some("F1"));
            egui::ScrollArea::vertical().min_scrolled_height(screen.height() - 130.0).max_height(screen.height() - 130.0).show(ui, |ui| {
                for row in groups.chunks(3) {
                    ui.columns(3, |cols| {
                        for (ui, (glyph, title, keys)) in cols.iter_mut().zip(row) {
                            ui.label(RichText::new(iconed(glyph, title)).bold().color(BRASS));
                            ui.add_space(2.0);
                            for (key, what) in keys.iter() {
                                ui.horizontal(|ui| {
                                    keycap(ui, key);
                                    ui.label(RichText::new(*what).color(TEXT_BODY));
                                });
                            }
                        }
                    });
                    ui.add_space(12.0);
                }
            });
        });
        if close {
            self.hud.help_open = false;
        }
    }

    /// Staging for `NF_DEMO_TABLE` captures.
    fn demo_table(&mut self, what: &str) {
        let Ok(endpoint) = HostEndpoint::bind_direct("127.0.0.1:0") else { return };
        self.open_table(endpoint, None);
        let NetSession::Host(h) = &mut self.net else { return };
        if what == "play" {
            let _ = h.start_match(&mut self.campaign, &self.world, &self.snapshot);
            h.local_send_chat(ChatChannel::Table, "Shall we leave Vienna alone until spring?".into(), 0.0);
            h.local_send_ping(ChatChannel::Table, 48.2f32.to_radians(), 16.4f32.to_radians(), "Vienna".into(), 0.0);
            self.screen = Screen::Playing;
            self.player_idx = h.local_polity().unwrap_or(0);
            self.needs_warmup = true;
            self.mp.roster_open = true;
            self.mp.chat_open = true;
        }
    }

    /// Staging for `NF_DEMO_STAKES` captures.
    fn demo_stakes(&mut self, what: &str) {
        let me = self.player();
        let Some(foe) = (0..self.campaign.polities.len()).find(|&p| p != me && self.campaign.cities.iter().any(|c| c.owner == p)) else {
            return;
        };
        let _ = self.campaign.declare_war(me, foe);
        let c = &mut self.campaign;
        if let Some(x) = c.cities.iter_mut().find(|x| x.owner == foe && !x.is_capital) {
            x.owner = me;
            x.unrest = 0.8;
            self.selection = Selection::City(x.id);
        }
        if let Some(a) = c.armies.iter_mut().find(|a| a.owner == me) {
            a.morale = 0.2;
            if what == "army" {
                self.selection = Selection::Army(a.id);
            }
        }
        c.supremacy = Some(SupremacyClaim {
            polity: if what == "claim" { me } else { foe },
            started_day: c.sim_days,
            progress_days: 90.0,
        });
        if what == "treaty" {
            self.hud.treaty_draft = Some((foe, self.campaign.suggest_peace_terms(me, foe)));
        }
    }

    /// Countdowns shown to everyone while a realm bids for supremacy, trade hegemony, or Nuclear Weapons.
    fn supremacy_banner(&mut self, ctx: &egui::Context) {
        let c = &self.campaign;
        if c.game_over.is_some() {
            return;
        }
        let mut active_clocks: Vec<(f32, String)> = Vec::new();
        if let Some(cl) = c.supremacy.filter(|cl| cl.polity < c.polities.len()) {
            active_clocks.push((cl.days_left(), format!("{} Supremacy", c.polity_name(cl.polity))));
        }
        if let Some(cl) = c.trade_hegemony.filter(|cl| cl.polity < c.polities.len()) {
            active_clocks.push((cl.days_left(), format!("{} Trade", c.polity_name(cl.polity))));
        }
        for (pid, frac) in c.nuclear_programs() {
            let rem_rp = (TechId::NuclearWeapons.cost_rp() * (1.0 - frac)).max(0.0);
            let (rb, ru, rf) = c.polity_research_rate(pid);
            let eta = rem_rp / (rb + ru + rf).max(0.1);
            active_clocks.push((eta, format!("{} Nuclear", c.polity_name(pid))));
        }
        if active_clocks.len() >= 2 {
            active_clocks.sort_by(|a, b| a.0.total_cmp(&b.0));
            let delta = (active_clocks[1].0 - active_clocks[0].0).max(0.0);
            let area = egui::Area::new(egui::Id::new("victory_race_banner"))
                .anchor(Align2::CENTER_TOP, [0.0, self.hud.top_stack_y])
                .order(egui::Order::Middle)
                .show(ctx, |ui| {
                    card_frame(CARD_BG, BRASS_BRIGHT, egui::Margin::symmetric(14.0, 5.0)).show(ui, |ui| {
                        let s = scale_of(ui);
                        let line = format!(
                            "Victory Race: {} (~{:.0}d) leads {} (~{:.0}d) by ~{:.0}d",
                            active_clocks[0].1, active_clocks[0].0, active_clocks[1].1, active_clocks[1].0, delta
                        );
                        ui.label(RichText::new(line).font(font_bold(11.5 * s)).color(BRASS_BRIGHT));
                    });
                });
            self.hud.top_stack_y = area.response.rect.bottom() + 6.0;
        }

        if let Some(claim) = c.supremacy.filter(|cl| cl.polity < c.polities.len()) {
            let mine = !self.is_observer() && claim.polity == self.player();
            let share = c.polity_power_shares().get(claim.polity).copied().unwrap_or(0.0) * 100.0;
            let bar = c.supremacy_bar() * 100.0;
            let area = egui::Area::new(egui::Id::new("supremacy_banner"))
                .anchor(Align2::CENTER_TOP, [0.0, self.hud.top_stack_y])
                .order(egui::Order::Middle)
                .show(ctx, |ui| {
                    let col = if mine { BRASS } else { BAD };
                    card_frame(CARD_BG, col, egui::Margin::symmetric(16.0, 9.0)).show(ui, |ui| {
                        let s = scale_of(ui);
                        let days = claim.days_left().ceil();
                        let head = if mine {
                            format!("Your supremacy: hold on for {days:.0} more days")
                        } else {
                            format!("{} wins by supremacy in {days:.0} days", c.polity_name(claim.polity))
                        };
                        let g = ui.painter().layout_no_wrap(head, font_display(15.5 * s), TEXT_HEAD);
                        ui.set_width((g.size().x + 26.0 * s).max(280.0 * s));
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(icon::CROWN).font(font_icon(17.0 * s)).color(if mine { GOLD } else { BAD }));
                            ui.label(g);
                        });
                        meter(ui, claim.progress_days / SUPREMACY_DAYS, 5.0, col);
                        ui.label(
                            RichText::new(format!("{share:.0}% of world power, claim needs {bar:.0}%"))
                                .small()
                                .color(TEXT_DIM),
                        );
                    })
                    .response
                    .on_hover_text("Take its cities or destroy its armies to push it below the mark; the countdown then runs backwards.");
                });
            self.hud.top_stack_y = area.response.rect.bottom() + 8.0;
        }

        if let Some(claim) = c.trade_hegemony.filter(|cl| cl.polity < c.polities.len()) {
            let mine = !self.is_observer() && claim.polity == self.player();
            let (t_shares, _) = c.polity_trade_shares();
            let share = t_shares.get(claim.polity).copied().unwrap_or(0.0) * 100.0;
            let bar = c.trade_hegemony_bar() * 100.0;
            let area = egui::Area::new(egui::Id::new("trade_hegemony_banner"))
                .anchor(Align2::CENTER_TOP, [0.0, self.hud.top_stack_y])
                .order(egui::Order::Middle)
                .show(ctx, |ui| {
                    let col = if mine { GOLD } else { BAD };
                    card_frame(CARD_BG, col, egui::Margin::symmetric(16.0, 9.0)).show(ui, |ui| {
                        let s = scale_of(ui);
                        let days = claim.days_left().ceil();
                        let head = if mine {
                            format!("Your trade hegemony: hold for {days:.0} more days")
                        } else {
                            format!("{} wins by trade hegemony in {days:.0} days", c.polity_name(claim.polity))
                        };
                        let g = ui.painter().layout_no_wrap(head, font_display(15.5 * s), TEXT_HEAD);
                        ui.set_width((g.size().x + 26.0 * s).max(280.0 * s));
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(icon::COINS).font(font_icon(17.0 * s)).color(col));
                            ui.label(g);
                        });
                        meter(ui, claim.progress_days / TRADE_HEGEMONY_DAYS, 5.0, col);
                        ui.label(
                            RichText::new(format!("{share:.0}% of global trade, claim needs {bar:.0}%"))
                                .small()
                                .color(TEXT_DIM),
                        );
                    })
                    .response
                    .on_hover_text("Blockade its ports, raid its shipping lanes, or out-trade it to push its share below the bar.");
                });
            self.hud.top_stack_y = area.response.rect.bottom() + 8.0;
        }

        if let Some((pid, frac)) = c.nuclear_programs().into_iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            let mine = !self.is_observer() && pid == self.player();
            let rem_rp = (TechId::NuclearWeapons.cost_rp() * (1.0 - frac)).max(0.0);
            let (rb, ru, rf) = c.polity_research_rate(pid);
            let rate = (rb + ru + rf).max(0.1);
            let eta_days = (rem_rp / rate).ceil();
            let area = egui::Area::new(egui::Id::new("nuclear_program_banner"))
                .anchor(Align2::CENTER_TOP, [0.0, self.hud.top_stack_y])
                .order(egui::Order::Middle)
                .show(ctx, |ui| {
                    let col = if mine { RESEARCH } else { BAD };
                    card_frame(CARD_BG, col, egui::Margin::symmetric(16.0, 9.0)).show(ui, |ui| {
                        let s = scale_of(ui);
                        let head = if mine {
                            format!("Nuclear Weapons: {:.0}% (~{eta_days:.0}d left)", frac * 100.0)
                        } else {
                            format!("{} building Nuclear Weapons: {:.0}% (~{eta_days:.0}d)", c.polity_name(pid), frac * 100.0)
                        };
                        let g = ui.painter().layout_no_wrap(head, font_display(15.5 * s), TEXT_HEAD);
                        ui.set_width((g.size().x + 26.0 * s).max(280.0 * s));
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(icon::FLASK).font(font_icon(17.0 * s)).color(col));
                            ui.label(g);
                        });
                        meter(ui, frac, 5.0, col);
                        ui.label(
                            RichText::new("Completing Nuclear Weapons wins the campaign immediately")
                                .small()
                                .color(TEXT_DIM),
                        );
                    })
                    .response
                    .on_hover_text("Capture its Universities and cities to cripple research before completion.");
                });
            self.hud.top_stack_y = area.response.rect.bottom() + 8.0;
        }
    }

    /// Top-center styled banner for Custom Start or Victory/Defeat (with Restart action).
    /// Card under the top bar asking for one thing. Returns true when its button is pressed.
    fn prompt_card(&mut self, ctx: &egui::Context, glyph: &str, title: &str, body: &str, button: Option<&str>) -> bool {
        let mut pressed = false;
        let area = egui::Area::new(egui::Id::new("prompt_card"))
            .anchor(Align2::CENTER_TOP, [0.0, self.hud.top_stack_y])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                card_frame(CARD_BG, BRASS, egui::Margin::symmetric(16.0, 10.0)).show(ui, |ui| {
                    let s = scale_of(ui);
                    ui.set_max_width(460.0 * s);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(glyph).font(font_icon(18.0 * s)).color(BRASS));
                        ui.label(RichText::new(title).font(font_display(16.0 * s)).color(TEXT_HEAD));
                    });
                    ui.label(RichText::new(body).color(TEXT_BODY));
                    if let Some(label) = button {
                        ui.add_space(4.0);
                        pressed = ui.add(primary_button(label).min_size(egui::vec2(110.0 * s, 26.0 * s))).clicked();
                    }
                });
            });
        self.hud.top_stack_y = area.response.rect.bottom() + 8.0;
        pressed
    }

    fn campaign_banners(&mut self, ctx: &egui::Context) {
        if self.campaign.awaiting_capital {
            if self.is_mp() {
                let (has_pin, is_ready, ready_n, total_n) = match &self.net {
                    NetSession::Host(_) => {
                        let pin = self.campaign.placement.pins.iter().find(|p| p.player_id == HOST_PLAYER_ID);
                        let has = pin.is_some_and(|p| p.lat.is_finite() && p.lon.is_finite());
                        let rdy = pin.is_some_and(|p| p.ready);
                        let rn = self.campaign.placement.pins.iter().filter(|p| p.ready).count();
                        (has, rdy, rn, self.campaign.placement.pins.len().max(1))
                    }
                    NetSession::Client(cl) => {
                        let has = cl
                            .own_placement_pin
                            .as_ref()
                            .is_some_and(|p| p.lat.is_finite() && p.lon.is_finite());
                        let rdy = cl.own_placement_pin.as_ref().is_some_and(|p| p.ready);
                        (has, rdy, cl.placement_ready_players.len(), cl.placement_total.max(1))
                    }
                    NetSession::Offline => unreachable!(),
                };
                let title = format!("Choose your capital in secret, {ready_n} of {total_n} ready");
                let body = if has_pin {
                    "Your pin is hidden from the others. Click elsewhere to move it. All capitals are revealed together once everyone is ready."
                } else {
                    "Click any land on the globe to place your capital. Nobody sees it until everyone is ready."
                };
                let button = has_pin.then_some(if is_ready { "Not ready" } else { "Ready" });
                let toggle_ready = self.prompt_card(ctx, icon::MAP_PIN, &title, body, button).then_some(!is_ready);
                if let Some(next_rdy) = toggle_ready {
                    let res = match &mut self.net {
                        NetSession::Host(h) => {
                            let r = h.local_set_placement_ready(&mut self.campaign, &self.world, &self.snapshot, next_rdy);
                            if matches!(r, Ok(true)) {
                                self.needs_warmup = true;
                                self.ribbons_dirty = true;
                                if let Some(pid) = h.local_polity() {
                                    self.player_idx = pid;
                                }
                            }
                            r.map(|_| ())
                        }
                        NetSession::Client(cl) => cl.set_placement_ready(next_rdy),
                        NetSession::Offline => Ok(()),
                    };
                    if let Err(e) = res {
                        self.set_toast(e, false);
                    }
                }
                return;
            }
            let (title, body) = if self.is_observer() {
                ("Choose a region", "Click any land on the globe. Six rival realms will rise around that spot.")
            } else {
                ("Found your capital", "Click any land on the globe. Rival realms will rise around it.")
            };
            self.prompt_card(ctx, icon::MAP_PIN, title, body, None);
        }
        if self.campaign.game_over.is_some() {
            if !self.hud.summary.auto_opened_for_game_over {
                self.hud.summary.auto_opened_for_game_over = true;
                self.hud.summary.open = true;
                self.hud.ledger_open = false;
                self.hud.tech_open = false;
                self.paused = true;
            }
            if let Some(act) = summary_ui::show_campaign_summary(
                ctx,
                &self.campaign,
                &self.theater,
                &mut self.hud.summary,
                self.settings.ui_font_scale,
            ) {
                match act {
                    summary_ui::SummaryAction::ReturnToMap => {
                        self.hud.summary.open = false;
                    }
                    summary_ui::SummaryAction::SaveArchive => {
                        self.save_now();
                    }
                    summary_ui::SummaryAction::StartNewCampaign(t) => {
                        if self.is_observer() {
                            self.start_observer_campaign(t);
                        } else {
                            self.start_campaign(t);
                        }
                    }
                }
            }
        }
    }

    fn inspector_section(&mut self, ui: &mut egui::Ui) {
        let obs = self.is_observer();
        let me = self.player();
        let human = self.campaign.live_player();
        let owned = |owner: usize| human == Some(owner);
        let c = &self.campaign;
        let snap = &self.snapshot;
        let mut action: Option<UnitAction> = None;
        let mut next_selection: Option<Selection> = None;
        let mut remove_from_group: Option<PursuitTarget> = None;
        let mut mark_target: Option<(f32, f32, String)> = None;
        let mut clear_target = false;
        let mut open_diplomacy = false;
        let mut declare_war_on: Option<usize> = None;
        let mut build_city_b: Option<(u32, CityBuilding)> = None;
        let mut cancel_city_b: Option<u32> = None;
        let mut cancel_queued_city_b: Option<(u32, usize)> = None;
        let mut demolish_b: Option<(u32, CityBuilding)> = None;
        let mut muster_pause: Option<(u32, bool)> = None;
        let mut muster_deploy: Option<u32> = None;
        let mut muster_cancel: Option<u32> = None;
        let mut build_road_link: Option<(SiteRef, SiteRef, RoadTier)> = None;
        let mut cancel_road_id: Option<u32> = None;
        let mut obs_take_command: Option<usize> = None;
        let mut obs_open_tech: Option<usize> = None;
        match self.selection.clone() {
            Selection::Army(id) => {
                let Some(a) = c.army(id) else { return };
                let (status, scol) = army_status(a);
                ui.horizontal_wrapped(|ui| {
                    chip(ui, status, scol);
                    if a.landing_penalty_days > 0.0 {
                        let label = if a.is_beach_exposed() {
                            format!("Beachhead, {:.0}d · Exposed", a.landing_penalty_days.ceil())
                        } else {
                            format!("Disembarking, {:.0}d", a.landing_penalty_days.ceil())
                        };
                        let resp = chip(ui, &label, WARN);
                        if a.is_beach_exposed() {
                            resp.on_hover_text("Storming an open beach: -35% firepower, +45% damage taken, faster morale shock.");
                        }
                    }
                    if a.fording_days > 0.0 {
                        chip(ui, &format!("Fording, {:.1}d · Exposed", a.fording_days), WARN).on_hover_text(
                            "Crossing an unbridged river: 30% march speed, -35% firepower, +50% damage taken, +35% morale shock. \
                             Cross at a friendly city or over a Stone Highway / Railway to avoid exposure.",
                        );
                    }
                    if a.in_combat && a.flanked {
                        chip(ui, "Flanked", BAD).on_hover_text(
                            "Attacked from widely separated angles (≥100°): +25% damage taken and +35% morale shock.",
                        );
                    }
                    if a.outranged {
                        chip(ui, "Outranged", BAD).on_hover_text(
                            "Taking long-range fire without being able to reply — close the distance or pull outside the enemy's engagement ring.",
                        );
                    }
                    if a.in_combat && a.combat_elev_diff_m >= 200.0 {
                        let pct = (22.0 * (a.combat_elev_diff_m / 1200.0).min(1.0)).round();
                        chip(ui, &format!("High ground +{pct:.0}%"), GOOD).on_hover_text(
                            format!(
                                "Firing downhill (+{:.0} m above enemy): +{pct:.0}% firepower and extra defense against uphill assaults.",
                                a.combat_elev_diff_m
                            ),
                        );
                    } else if a.in_combat && a.combat_elev_diff_m <= -200.0 {
                        let pct = (22.0 * (-a.combat_elev_diff_m / 1200.0).min(1.0)).round();
                        chip(ui, &format!("Uphill -{pct:.0}%"), WARN).on_hover_text(
                            format!(
                                "Fighting uphill ({:.0} m below enemy): -{pct:.0}% firepower against high-ground cover.",
                                -a.combat_elev_diff_m
                            ),
                        );
                    }
                    if a.in_combat && a.combat_river_rank > 0 && !a.is_fording() && !a.is_routing() {
                        let bonus = natural_frontiers::continuum::river_defense_bonus(a.combat_river_rank)
                            * if a.vel_km_per_day <= 1.0 { 1.0 } else { 0.5 };
                        chip(ui, &format!("River line +{bonus:.2} def"), SEA).on_hover_text(
                            "Engaged across a major river: stationary defenders on the far bank gain heavy cover.",
                        );
                    }
                    if a.is_routing() {
                        chip(ui, &format!("Rallies in {:.0} days", a.routing_days.ceil()), WARN);
                    }
                    order_chip(ui, c, PursuitTarget::Army(id));
                });
                if let Some(m) = a.muster {
                    let rate = c.city_muster_rate_k_per_day(a.owner, m.city_id);
                    let eta_d = ((m.target_men_k - a.men_k).max(0.0) / rate.max(0.05)).ceil();
                    let city_name = c.city(m.city_id).map_or("city", |ci| ci.name.as_str());
                    let fill = if m.stalled { BAD } else if m.paused { TEXT_DIM } else { BRASS };
                    let value = format!("{} of {}", fmt_men(a.men_k), fmt_men(m.target_men_k));
                    labelled_meter(ui, &format!("Raising at {city_name}"), &value, a.muster_progress(), fill);
                    if m.stalled {
                        note(ui, "Stalled: the city is besieged, the treasury is empty, or the countryside has no men left.", BAD);
                    }
                    tip_row(ui, "Pace", &format!("{rate:.2}k men a day, {eta_d:.0} days left"), TEXT_BODY);
                    tip_row(ui, "Cost", &format!("{:.2} gold a day, {:.0} spent", rate * m.gold_per_k, m.gold_spent), TEXT_BODY);
                    if owned(a.owner) {
                        ui.add_space(3.0);
                        ui.horizontal_wrapped(|ui| {
                            if m.paused {
                                if action_button(ui, true, icon::PLAY, "Resume", "", GOOD).on_hover_text("Resume drawing men and gold").clicked() {
                                    muster_pause = Some((a.id, false));
                                }
                            } else if action_button(ui, true, icon::PAUSE, "Pause", "", TEXT_BODY)
                                .on_hover_text("Stop drawing men and gold for now")
                                .clicked()
                            {
                                muster_pause = Some((a.id, true));
                            }
                            if action_button(ui, a.men_k > 1.1, icon::FLAG, "Deploy now", "", BRASS_BRIGHT)
                                .on_hover_text(format!("Field the army with the {} men raised so far", fmt_men(a.men_k)))
                                .clicked()
                            {
                                muster_deploy = Some(a.id);
                            }
                            let refund = (m.gold_spent * 0.5).round();
                            if action_button(ui, true, icon::X, "Cancel", "", BAD)
                                .on_hover_text(format!("Send {} men home and recover {refund:.0} gold (half of what was spent)", fmt_men(a.men_k)))
                                .clicked()
                            {
                                muster_cancel = Some(a.id);
                            }
                        });
                    }
                } else {
                    men_bar(ui, a.men_k);
                    let mcol = if a.morale < 0.45 {
                        BAD
                    } else if a.morale < 0.75 {
                        WARN
                    } else {
                        GOOD
                    };
                    labelled_meter(ui, "Morale", &format!("{:.0}%", a.morale * 100.0), a.morale, mcol).on_hover_text(
                        "Falls with losses, faster when flanked or cut off. Below 25% the army breaks and runs; \
                         a surrounded army surrenders. Rest in supply to recover.",
                    );
                }
                if a.sea_supplied {
                    chip(ui, "Supplied by sea", SEA).on_hover_text(
                        "Over-the-beach supply from friendly sea control within port reach. \
                         Keep rival fleets off the coast, and capture a port to reinforce or push inland.",
                    );
                }
                supply_meter(ui, &a.supply);
                if !a.embarked && a.entrenchment > 0.01 {
                    let value = format!("+{:.2} defense", c.army_entrench_bonus(a));
                    labelled_meter(ui, "Trenches", &value, a.entrenchment, BRASS);
                }
                if !a.waypoints.is_empty() {
                    let (km, eta_days) = c
                        .estimate_route_days(&self.world, PursuitTarget::Army(id))
                        .unwrap_or((0.0, 0.0));
                    let how = if a.waypoints.iter().any(|w| w.2) { ", partly by sea" } else { "" };
                    let legs = if a.queued_stops.len() > 1 {
                        format!(", {} legs", a.queued_stops.len())
                    } else {
                        String::new()
                    };
                    let (unbridged, bridged) = self.with_cached_route_crossings(a, |xings| {
                        let u = xings.iter().filter(|x| !x.bridged).count();
                        (u, xings.len() - u)
                    });
                    let river_note = if unbridged > 0 {
                        let s = if unbridged == 1 { "unbridged ford" } else { "unbridged fords" };
                        format!(", {unbridged} {s}")
                    } else if bridged > 0 {
                        let s = if bridged == 1 { "bridged crossing" } else { "bridged crossings" };
                        format!(", {bridged} {s}")
                    } else {
                        String::new()
                    };
                    let row_col = if unbridged > 0 { WARN } else { TEXT_BODY };
                    tip_row(
                        ui,
                        "On the road",
                        &format!("{} km (~{eta_days:.1}d{legs}){how}{river_note}", group_digits(km as f64)),
                        row_col,
                    );
                }
                pursuit_line(ui, c, a.pursue);
                if let Some(t) = a.merge_into.and_then(|tid| c.army(tid)) {
                    note(ui, &format!("Marching to join {} ({})", t.name, fmt_men(t.men_k)), MERGE);
                }
                let cap = a.target_men_k.clamp(1.0, MAX_CORPS_MEN_K);
                tip_row(ui, "Upkeep", &format!("{:.2} gold a day", a.upkeep() + a.reinforce_k_per_day), TEXT_BODY);
                if (cap - TARGET_ARMY_LEVY_K).abs() > 0.4 {
                    tip_row(ui, "Full strength", &fmt_men(cap), TEXT_BODY);
                }
                if a.reinforce_k_per_day > 0.0 {
                    tip_row(ui, "Replacements", &format!("{:.2}k a day", a.reinforce_k_per_day), GOOD);
                } else if a.men_k < cap - 0.05 && matches!(a.supply, SupplyStatus::Supplied(_)) && !a.in_combat && !a.embarked {
                    let reason = if a.sea_supplied { "capture a port to reinforce" } else { "no men left nearby" };
                    tip_row(ui, "Replacements", reason, WARN);
                }
                if !a.embarked {
                    let base_km = c.army_engage_km(a.owner);
                    let eng_km = c.army_fire_max_km(a.owner, a.lat, a.lon);
                    let high = eng_km > base_km + 3.0;
                    tip_row(
                        ui,
                        "Combat range",
                        &format!("{eng_km:.0} km{}", if high { " (high ground)" } else { "" }),
                        if high { GOOD } else { BRASS_BRIGHT },
                    );
                }
                let vis_km = c.unit_vision_km(PursuitTarget::Army(id), a.lat, a.lon);
                tip_row(ui, "Sight", &format!("{vis_km:.0} km"), TEXT_BODY);
                if owned(a.owner) {
                    ui.add_space(3.0);
                    if let Some(p) = posture_row(
                        ui,
                        Some(a.posture),
                        "Keeps to its orders and holds its trenches without chasing passing rivals",
                        "Goes after hostile units it can see within engagement range",
                    ) {
                        action = Some(UnitAction::SetPosture(vec![PursuitTarget::Army(id)], p));
                    }
                    ui.horizontal_wrapped(|ui| {
                        if (!a.waypoints.is_empty() || a.pursue.is_some() || a.merge_into.is_some())
                            && action_button(ui, true, icon::HAND_PALM, "Halt", "H", TEXT_BODY).clicked()
                        {
                            action = Some(UnitAction::HaltUnits(vec![PursuitTarget::Army(id)]));
                        }
                        match c.can_split_army(id, 0.5) {
                            Ok((keep, det)) => {
                                let tip = format!("Split into two armies of {} and {}", fmt_men(keep), fmt_men(det));
                                if action_button(ui, true, icon::ARROWS_SPLIT, "Split", "S", TEXT_BODY).on_hover_text(tip).clicked() {
                                    action = Some(UnitAction::SplitArmies(vec![id]));
                                }
                            }
                            Err(e) => {
                                action_button(ui, false, icon::ARROWS_SPLIT, "Split", "S", TEXT_BODY).on_hover_text(e);
                            }
                        }
                        for (idx, other) in c.merge_candidates(id).into_iter().enumerate() {
                            let Some(b) = c.army(other) else { continue };
                            let total = (a.men_k + b.men_k).min(MAX_CORPS_MEN_K);
                            let full = a.men_k >= MAX_CORPS_MEN_K - 0.05;
                            let tip = if full {
                                format!("Already at the {MAX_CORPS_MEN_K:.0}k limit for one army")
                            } else {
                                format!("Absorb {} ({}) for {} men in all", b.name, fmt_men(b.men_k), fmt_men(total))
                            };
                            let label = format!("Merge {}", ellipsize(&b.name, 16));
                            if action_button(ui, !full, icon::ARROWS_MERGE, &label, if idx == 0 { "M" } else { "" }, TEXT_BODY)
                                .on_hover_text(tip)
                                .clicked()
                            {
                                action = Some(UnitAction::Merge(id, other));
                            }
                        }
                        let (ok, tip) = match c.disband_army_preview(snap, id) {
                            Ok(k) if k > 0.0 => (true, format!("About {} men go home", fmt_men(k))),
                            Ok(_) => (true, "On hostile land: the men scatter and are lost".to_string()),
                            Err(e) => (false, e.to_string()),
                        };
                        if action_button(ui, ok, icon::TRASH, "Disband", "X", BAD).on_hover_text(tip).clicked() {
                            action = Some(UnitAction::DisbandArmy(id));
                        }
                    });
                    note(ui, "Right-click to march or pursue. Shift+right-click chains waypoints; Option/Alt forces overland.", TEXT_DIM);
                }
            }
            Selection::Fleet(id) => {
                let Some(f) = c.fleet(id) else { return };
                let (status, scol) = fleet_status(f);
                ui.horizontal_wrapped(|ui| {
                    chip(ui, status, scol);
                    if f.outranged {
                        chip(ui, "Outranged", BAD).on_hover_text(
                            "Taking long-range naval fire without being able to reply — close in or disengage outside the enemy's firing ring.",
                        );
                    }
                    order_chip(ui, c, PursuitTarget::Fleet(id));
                });
                strength_bar(ui, f.strength);
                supply_meter(ui, &f.supply);
                if !f.waypoints.is_empty() {
                    let (km, eta_days) = c
                        .estimate_route_days(&self.world, PursuitTarget::Fleet(id))
                        .unwrap_or((0.0, 0.0));
                    let legs = if f.queued_stops.len() > 1 {
                        format!(", {} legs", f.queued_stops.len())
                    } else {
                        String::new()
                    };
                    tip_row(ui, "Under sail", &format!("{} km (~{eta_days:.1}d{legs})", group_digits(km as f64)), TEXT_BODY);
                }
                pursuit_line(ui, c, f.pursue);
                tip_row(ui, "Crew", &format!("{} of {FLEET_CREW_K}k sailors", fmt_men(f.crew_k())), TEXT_BODY);
                tip_row(ui, "Upkeep", &format!("{:.2} gold a day", f.upkeep()), TEXT_BODY);
                let eng_km = c.fleet_engage_km(f.owner);
                tip_row(ui, "Combat range", &format!("{eng_km:.0} km"), BRASS_BRIGHT);
                let vis_km = c.unit_vision_km(PursuitTarget::Fleet(id), f.lat, f.lon);
                tip_row(ui, "Sight", &format!("{vis_km:.0} km"), TEXT_BODY);
                if owned(f.owner) {
                    ui.add_space(3.0);
                    if let Some(p) = posture_row(
                        ui,
                        Some(f.posture),
                        "Keeps to its orders and its station without chasing passing rivals",
                        "Intercepts hostile squadrons and convoys within engagement range",
                    ) {
                        action = Some(UnitAction::SetPosture(vec![PursuitTarget::Fleet(id)], p));
                    }
                    ui.horizontal_wrapped(|ui| {
                        if (!f.waypoints.is_empty() || f.pursue.is_some())
                            && action_button(ui, true, icon::HAND_PALM, "Halt", "H", TEXT_BODY).clicked()
                        {
                            action = Some(UnitAction::HaltUnits(vec![PursuitTarget::Fleet(id)]));
                        }
                        let (ok, label, tip) = match c.disband_fleet_preview(id) {
                            Ok((Some(port), k)) => (true, "Decommission", format!("About {} sailors go home to {port}", fmt_men(k))),
                            Ok((None, _)) => (true, "Scuttle", "Too far from port: the crews are lost. Sail within 300 km of your port to save them".to_string()),
                            Err(e) => (false, "Decommission", e.to_string()),
                        };
                        if action_button(ui, ok, icon::TRASH, label, "X", BAD).on_hover_text(tip).clicked() {
                            action = Some(UnitAction::DisbandFleet(id));
                        }
                    });
                    note(ui, "Right-click water to sail (Shift+right-click chains waypoints). Refit within 300 km of your port.", TEXT_DIM);
                }
            }
            Selection::Scout(id) => {
                let Some(sc) = c.scout(id) else { return };
                let (status, scol) = scout_status(sc);
                ui.horizontal_wrapped(|ui| {
                    chip(ui, status, scol);
                    if sc.embarked {
                        chip(ui, "In boats", SEA);
                    }
                    order_chip(ui, c, PursuitTarget::Scout(id));
                });
                let frac = (sc.health / 100.0).clamp(0.0, 1.0);
                labelled_meter(ui, "Health", &format!("{:.0}%", sc.health), frac, health_color(frac));
                if !sc.waypoints.is_empty() {
                    let (km, eta_days) = c
                        .estimate_route_days(&self.world, PursuitTarget::Scout(id))
                        .unwrap_or((0.0, 0.0));
                    let legs = if sc.queued_stops.len() > 1 {
                        format!(", {} legs", sc.queued_stops.len())
                    } else {
                        String::new()
                    };
                    tip_row(ui, "Riding", &format!("{} km (~{eta_days:.1}d{legs})", group_digits(km as f64)), TEXT_BODY);
                }
                pursuit_line(ui, c, sc.pursue);
                let eff_sight = if sc.embarked {
                    SCOUT_VISION_KM
                } else {
                    c.effective_vision_km(sc.lat, sc.lon, SCOUT_VISION_KM)
                };
                let high = eff_sight > SCOUT_VISION_KM + 15.0;
                tip_row(ui, "Sight", &format!("{eff_sight:.0} km{}", if high { ", from high ground" } else { "" }), if high { GOOD } else { TEXT_BODY });
                tip_row(ui, "Riders", &fmt_men(SCOUT_MEN_K), TEXT_BODY);
                tip_row(ui, "Upkeep", &format!("{SCOUT_UPKEEP:.2} gold a day"), TEXT_BODY);
                if owned(sc.owner) {
                    ui.add_space(3.0);
                    if let Ok(k) = c.disband_scout_preview(snap, id) {
                        let (label, tip) = if k > 0.0 {
                            ("Recall", format!("About {} riders go home", fmt_men(k)))
                        } else {
                            ("Disband", "Far from home: the riders scatter".to_string())
                        };
                        if action_button(ui, true, icon::TRASH, label, "X", BAD).on_hover_text(tip).clicked() {
                            action = Some(UnitAction::DisbandScout(id));
                        }
                    }
                    note(ui, "Right-click to ride or shadow (Shift+right-click chains waypoints). Scouts never hold land.", TEXT_DIM);
                }
            }
            Selection::Contact(id) => {
                let Some(g) = c.ghost_contacts().find(|g| g.entity_id == id) else { return };
                let size = match g.kind {
                    ContactKind::Army => format!("about {} men", fmt_men(g.size_val)),
                    ContactKind::Fleet => format!("squadron, hull about {:.0}%", g.size_val),
                    ContactKind::Scout => "scouts".to_string(),
                };
                tip_row(ui, "Seen", &format!("{:.0} days ago", g.age_days(c.sim_days).floor()), TEXT_BODY);
                tip_row(ui, "Strength", &size, TEXT_BODY);
                tip_row(ui, "Position", &fmt_latlon(g.lat, g.lon, 1), TEXT_BODY);
                let left = (INTEL_FADE_DAYS as f32 - g.age_days(c.sim_days)).max(0.0);
                tip_row(ui, "Report expires", &format!("in {left:.0} days"), TEXT_DIM);
                note(ui, "Send scouts, a fleet or an army to refresh the sighting.", TEXT_DIM);
            }
            Selection::City(id) => {
                let Some(ci) = c.cities.iter().find(|x| x.id == id) else { return };
                let mine = owned(ci.owner);
                let seen = mine || c.is_visible_to_player(ci.lat, ci.lon);
                let s = scale_of(ui);

                if !obs && ci.owner != me {
                    let st = c.dip_state(me, ci.owner);
                    ui.horizontal_wrapped(|ui| {
                        match st {
                            DipState::War => chip(ui, "At war", BAD),
                            DipState::Alliance => chip(ui, "Allied", GOOD).on_hover_text("You share vision, supply and trade lanes"),
                            DipState::Peace => chip(ui, "At peace", TEXT_DIM),
                        };
                        if st == DipState::War && !c.allies_of(me).is_empty() {
                            let is_cur = c
                                .war_target_of(me)
                                .is_some_and(|wt| great_circle_km(wt.lat, wt.lon, ci.lat, ci.lon) < 50.0);
                            if is_cur {
                                if action_button(ui, true, icon::X, "Clear target", "", TEXT_BODY).clicked() {
                                    clear_target = true;
                                }
                            } else if action_button(ui, true, icon::CROSSHAIR, "Mark for allies", "", BRASS_BRIGHT)
                                .on_hover_text("Ask allied armies to converge on this city")
                                .clicked()
                            {
                                mark_target = Some((ci.lat, ci.lon, ci.name.clone()));
                            }
                        } else if st == DipState::Peace {
                            let war_ok = c.can_declare_war(me, ci.owner);
                            let tip = match &war_ok {
                                Ok(_) => format!("Declare war on {}. Its allies may answer the call", c.polity_name(ci.owner)),
                                Err(why) => why.to_string(),
                            };
                            if action_button(ui, war_ok.is_ok(), icon::SWORD, "Declare war", "", BAD).on_hover_text(tip).clicked() {
                                declare_war_on = Some(ci.owner);
                            }
                        }
                        if action_button(ui, true, icon::HANDSHAKE, "Diplomacy", "D", TEXT_BODY).clicked() {
                            open_diplomacy = true;
                        }
                    });
                    ui.add_space(2.0);
                }

                if seen {
                    let atk = self.site_attack_status(ci.owner, ci.lat, ci.lon, ci.siege, ci.siege_by);
                    render_site_attack_panel(ui, c, atk);
                } else {
                    note(ui, "Out of sight: its garrison and any siege are unknown.", TEXT_DIM);
                }
                if ci.is_under_construction() && seen {
                    let halted = ci.siege > 0.0 || (ci.is_port() && ci.shipyard_halted());
                    let what = if ci.is_port() { "Founding port city" } else { "Founding settlement" };
                    let value = format!("{:.0} days left", ci.build_remaining.ceil());
                    labelled_meter(ui, what, &value, ci.build_progress(), if halted { BAD } else { BRASS });
                    if halted {
                        note(ui, if ci.siege > 0.0 { "Work has stopped: the city is under siege." } else { "Work has stopped: the port is blockaded." }, BAD);
                    }
                }

                let growing = ci.target_size > ci.size + 0.05;
                let shrinking = ci.target_size + 0.05 < ci.size;
                let b = c.basin_manpower(snap, ci.owner, ci.lat, ci.lon, LEVY_RADIUS_KM);
                let raise_k = c.city_raiseable_army_k(snap, ci.owner, ci.id).map_or(0.0, |x| x.0);
                let hold = (ci.local_influence / 1.25 * 100.0).min(100.0);
                let mut cells: Vec<(&str, String, Color32, String)> = vec![
                    (
                        if growing { "Size, growing" } else if shrinking { "Size, shrinking" } else { "Size" },
                        if growing || shrinking { format!("{:.2} → {:.2}", ci.size, ci.target_size) } else { format!("{:.2}", ci.size) },
                        if growing { GOOD } else if shrinking { WARN } else { TEXT_HEAD },
                        format!("{}. Fertile, well-held land makes a city grow", ci.tier_label()),
                    ),
                    (
                        "Your hold",
                        format!("{hold:.0}%"),
                        if hold > 60.0 { GOOD } else if hold > 25.0 { WARN } else { BAD },
                        "How firmly the owner's influence covers the city".into(),
                    ),
                    ("Farmland", format!("{:.1}", ci.basin_wealth), TEXT_HEAD, "Wealth of the surrounding land".into()),
                    (
                        "Levies",
                        fmt_men(b.available_k),
                        health_color(b.avg_health),
                        format!("{} of {} men nearby can be called up ({:.0}%)", fmt_men(b.available_k), fmt_men(b.max_k), b.avg_health * 100.0),
                    ),
                    ("Can raise", fmt_men(raise_k), if raise_k > 0.0 { TEXT_HEAD } else { TEXT_DIM }, "Largest army this city could muster now".into()),
                ];
                if !mine {
                    cells[1].0 = "Its hold";
                }
                if ci.road_trade > 0.005 || ci.road_transit > 0.005 {
                    cells.push((
                        "Road trade",
                        format!("+{:.2}", ci.road_trade + ci.road_transit),
                        GOOD,
                        format!("Gold a day: {:.2} of its own, {:.2} passing through", ci.road_trade, ci.road_transit),
                    ));
                }
                if let Some(h) = &ci.harbour {
                    let rich = h.export_wealth >= TRUNK_MIN_WEALTH;
                    cells.push((
                        "Sea trade",
                        format!("+{:.2}", h.own_trade + h.transit_cargo),
                        if h.own_trade + h.transit_cargo > 0.005 { GOOD } else { TEXT_DIM },
                        format!(
                            "Gold a day: {:.2} of its own, {:.2} passing through.\nExports {:.2}{}",
                            h.own_trade,
                            h.transit_cargo,
                            h.export_wealth,
                            if rich { "" } else { " (too little to open a trade trunk)" }
                        ),
                    ));
                    let sb = c.basin_manpower(snap, ci.owner, ci.lat, ci.lon, SAILOR_RADIUS_KM);
                    cells.push(("Sailors", fmt_men(sb.available_k), health_color(sb.avg_health), "Coastal men who could crew a fleet".into()));
                    let (yard, ycol) = if ci.shipyard_halted() {
                        ("Halted".to_string(), BAD)
                    } else if h.shipyard_cooldown > 0.0 {
                        (format!("{:.0} days", h.shipyard_cooldown.ceil()), WARN)
                    } else {
                        ("Ready".to_string(), GOOD)
                    };
                    cells.push(("Shipyard", yard, ycol, "A shipyard builds one fleet at a time and stops while blockaded".into()));
                    if h.blockade > 0.02 {
                        cells.push((
                            "Blockade",
                            format!("{:.0}%", h.blockade * 100.0),
                            if h.blockade > 0.3 { BAD } else { WARN },
                            "Hostile control of the waters off this port".into(),
                        ));
                    }
                }
                stat_grid(ui, 3, &cells);
                if ci.is_entrepot() {
                    note(ui, "Maritime waystation: long sea lanes stop here.", GOOD);
                }
                if ci.unrest > 0.0 {
                    let native = ci.native_owner.map_or("their old rulers", |n| c.polity_name(n));
                    let col = if ci.is_restless() { BAD } else { WARN };
                    let value = if mine {
                        format!("garrison {} of {}", fmt_men(c.garrison_men_k(ci)), fmt_men(ci.garrison_needed_k()))
                    } else {
                        format!("{:.0}%", ci.unrest * 100.0)
                    };
                    labelled_meter(ui, &format!("Unrest, loyal to {native}"), &value, ci.unrest, col).on_hover_text(
                        "Unrest cuts income, power and exports. At 50% or more the city cannot build or recruit, \
                         and it revolts if fewer than half the needed soldiers stay nearby. It fades with time, \
                         faster under a full garrison.",
                    );
                }
                if let Some((ref hub, hub_owner)) = c.city_shadow(ci.id) {
                    let who = if hub_owner == ci.owner { hub.clone() } else { format!("{hub} ({})", c.polity_name(hub_owner)) };
                    note(ui, &format!("Overshadowed by {who}, so it grows slowly."), WARN);
                }
                if mine {
                    if let Some((ma, m)) = c.city_active_muster(ci.id).and_then(|ma| ma.muster.map(|m| (ma, m))) {
                        let fill = if m.stalled { BAD } else if m.paused { TEXT_DIM } else { BRASS };
                        let state = if m.paused { ", paused" } else if m.stalled { ", stalled" } else { "" };
                        let value = format!("{} of {}", fmt_men(ma.men_k), fmt_men(m.target_men_k));
                        labelled_meter(ui, &format!("Raising {}{state}", ma.name), &value, ma.muster_progress(), fill);
                        ui.horizontal_wrapped(|ui| {
                            if m.paused {
                                if action_button(ui, true, icon::PLAY, "Resume", "", GOOD).clicked() {
                                    muster_pause = Some((ma.id, false));
                                }
                            } else if action_button(ui, true, icon::PAUSE, "Pause", "", TEXT_BODY).clicked() {
                                muster_pause = Some((ma.id, true));
                            }
                            if ma.men_k > 1.1 && action_button(ui, true, icon::FLAG, "Deploy now", "", BRASS_BRIGHT).clicked() {
                                muster_deploy = Some(ma.id);
                            }
                            if action_button(ui, true, icon::X, "Cancel", "", BAD).clicked() {
                                muster_cancel = Some(ma.id);
                            }
                        });
                    }
                }
                if seen && !mine && !ci.buildings.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        for b in &ci.buildings {
                            chip(ui, &iconed(building_glyph(*b), b.label()), TEXT_BODY).on_hover_text(b.summary());
                        }
                    });
                }

                if mine && !ci.is_under_construction() {
                    if let Some(proj) = &ci.building_in_progress {
                        let halted = ci.siege > 0.0 || (proj.item.requires_port() && ci.shipyard_halted());
                        let value = format!("{:.0} days left", proj.remaining_days.ceil());
                        ui.horizontal(|ui| {
                            let btn = 20.0 * s + 6.0;
                            ui.vertical(|ui| {
                                ui.set_width(ui.available_width() - btn);
                                let label = iconed(building_glyph(proj.item), format!("Building {}", proj.item.label()));
                                labelled_meter(ui, &label, &value, proj.progress(), if halted { BAD } else { BRASS });
                            });
                            if ci.siege <= 0.0 && icon_button(ui, icon::X, "Cancel and recover half of the remaining cost").clicked() {
                                cancel_city_b = Some(ci.id);
                            }
                        });
                        if halted {
                            note(ui, if ci.siege > 0.0 { "Work has stopped: the city is under siege." } else { "Work has stopped: the port is blockaded." }, BAD);
                        }
                    }
                    for (qidx, &qb) in ci.building_queue.iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("{}.  {}", qidx + 1, iconed(building_glyph(qb), qb.label()))).small().color(TEXT_BODY));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if icon_button(ui, icon::X, &format!("Remove and recover all {:.0} gold", ci.paid_for(qb))).clicked() {
                                    cancel_queued_city_b = Some((ci.id, qidx));
                                }
                                ui.label(RichText::new(format!("{:.0} days", qb.build_days())).small().color(TEXT_DIM));
                            });
                        });
                    }

                    ui.add_space(3.0);
                    let extra_slots = c.polity_effects(me).extra_slots;
                    let (used, slots) = (ci.used_slots(), ci.building_slots(extra_slots));
                    ui.horizontal(|ui| {
                        ui.label(eyebrow("Buildings"));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            slot_pips(ui, used as usize, slots as usize);
                        })
                        .response
                        .on_hover_text(format!(
                            "{used} of {slots} slots used.\nVillage 1, Town 2, City 3, Metropolis 4, one more for the capital, \
                             plus Administration techs. A Bastion shares its Fortress's slot.",
                        ));
                    });
                    let gap = 5.0;
                    let tile_w = (ui.available_width() - gap) * 0.5;
                    let mut tiles: Vec<(CityBuilding, bool)> = ci.buildings.iter().map(|&b| (b, true)).collect();
                    tiles.extend(
                        CityBuilding::ALL
                            .iter()
                            .filter(|b| !(b.requires_port() && !ci.is_port()) && !ci.has_or_queued(**b))
                            .map(|&b| (b, false)),
                    );
                    for row in tiles.chunks(2) {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for &(b, built) in row {
                                if built {
                                    let resp = building_tile(ui, tile_w, building_glyph(b), b.label(), "built", TileState::Built);
                                    let resp = resp.on_hover_text(format!(
                                        "{}\nUpkeep {:.2} gold a day.\nRight-click to demolish",
                                        b.summary(),
                                        b.upkeep()
                                    ));
                                    resp.context_menu(|ui| {
                                        ui.label(RichText::new(format!("Tear down the {}?", b.label())).color(TEXT_HEAD));
                                        ui.label(RichText::new("This frees its slot. There is no refund.").small().color(TEXT_DIM));
                                        if ui.add(tinted_button("Demolish", BAD)).clicked() {
                                            demolish_b = Some((ci.id, b));
                                            ui.close_menu();
                                        }
                                    });
                                    continue;
                                }
                                let res = c.can_build_city_upgrade(me, ci.id, b);
                                let sub = format!("{:.0} gold · {:.0} days", c.upgrade_price(me, b), b.build_days());
                                let state = if res.is_ok() { TileState::Ready } else { TileState::Blocked };
                                let resp = building_tile(ui, tile_w, building_glyph(b), b.label(), &sub, state);
                                let upkeep = format!("Upkeep {:.2} gold a day", b.upkeep());
                                let tip = match &res {
                                    Ok(_) => format!("{}\n{upkeep}", b.summary()),
                                    Err(why) => format!("{}\n{upkeep}\n\n{why}", b.summary()),
                                };
                                if resp.on_hover_text(tip).clicked() && res.is_ok() {
                                    build_city_b = Some((ci.id, b));
                                }
                            }
                        });
                    }

                    let from = SiteRef::City(ci.id);
                    let active_roads: Vec<_> = c
                        .roads
                        .iter()
                        .filter(|r| !r.is_complete() && r.owner == me && (r.from == from || r.to == from))
                        .collect();
                    let cands = match c.polity_effects(me).max_road_tier {
                        Some(tier) => c.road_candidates_from(&self.world, me, from, tier).into_iter().take(4).map(|x| (tier, x)).collect(),
                        None => Vec::new(),
                    };
                    if !active_roads.is_empty() || !cands.is_empty() {
                        ui.add_space(4.0);
                        ui.label(eyebrow("Roads"));
                    }
                    for r in active_roads {
                        let other = if r.from == from { r.to } else { r.from };
                        let oname = c.site_info(other).map_or_else(|| "?".into(), |x| x.3);
                        let verb = if r.is_upgrading() { "Upgrading to" } else { "Laying" };
                        let stall = if r.build_stalled { ", stalled" } else { "" };
                        ui.horizontal(|ui| {
                            let btn = 20.0 * s + 6.0;
                            ui.vertical(|ui| {
                                ui.set_width(ui.available_width() - btn);
                                let label = format!("{oname}: {verb} {}{stall}", r.tier.label());
                                let value = format!("{:.0} days left", r.remaining_days().ceil());
                                labelled_meter(ui, &label, &value, r.built_frac, if r.build_stalled { BAD } else { BRASS });
                            });
                            if icon_button(ui, icon::X, "Cancel and recover half of the remaining cost").clicked() {
                                cancel_road_id = Some(r.id);
                            }
                        });
                    }
                    for (tier, (to, name, cost, km, is_upg, est_tr)) in cands {
                        let afford = c.polities[me].treasury >= cost;
                        let est_days = if is_upg { tier.upgrade_days(km) } else { tier.build_days(km * 1.12) };
                        let glyph = if tier == RoadTier::Rail { icon::TRAIN_SIMPLE } else { icon::ROAD_HORIZON };
                        let sub = if est_tr >= 0.02 {
                            format!("{cost:.0} gold · {est_days:.0} days · trade +{est_tr:.2}")
                        } else {
                            format!("{cost:.0} gold · {est_days:.0} days")
                        };
                        let label = if is_upg { format!("Upgrade road to {name}") } else { format!("To {name}") };
                        let speed = match tier {
                            RoadTier::Road => "Every realm marches twice as fast on it",
                            RoadTier::Rail => "Armies move 7.5 times faster by rail (needs the Railways tech)",
                        };
                        let tip = format!("{}, {km:.0} km\n{speed}\nUpkeep {:.2} gold a day", tier.label(), tier.upkeep());
                        let state = if afford { TileState::Ready } else { TileState::Blocked };
                        let w = ui.available_width();
                        if building_tile(ui, w, glyph, &label, &sub, state).on_hover_text(tip).clicked() && afford {
                            build_road_link = Some((from, to, tier));
                        }
                    }
                }
            }
            Selection::Group(units) => {
                let army_ids: Vec<u32> = units
                    .iter()
                    .filter_map(|&u| match u {
                        PursuitTarget::Army(id) => Some(id),
                        _ => None,
                    })
                    .collect();
                let fleet_ids: Vec<u32> = units
                    .iter()
                    .filter_map(|&u| match u {
                        PursuitTarget::Fleet(id) => Some(id),
                        _ => None,
                    })
                    .collect();
                let scout_ids: Vec<u32> = units
                    .iter()
                    .filter_map(|&u| match u {
                        PursuitTarget::Scout(id) => Some(id),
                        _ => None,
                    })
                    .collect();
                let total_men: f32 = army_ids.iter().filter_map(|&id| c.army(id)).map(|a| a.men_k).sum();
                let total_upkeep: f32 = army_ids
                    .iter()
                    .filter_map(|&id| c.army(id))
                    .map(|a| a.upkeep() + a.reinforce_k_per_day)
                    .sum::<f32>()
                    + fleet_ids.iter().filter_map(|&id| c.fleet(id)).map(|f| f.upkeep()).sum::<f32>()
                    + scout_ids.len() as f32 * SCOUT_UPKEEP;
                if !army_ids.is_empty() {
                    tip_row(ui, "Soldiers", &fmt_men(total_men), TEXT_BODY);
                }
                if !fleet_ids.is_empty() {
                    let avg_str: f32 =
                        fleet_ids.iter().filter_map(|&id| c.fleet(id)).map(|f| f.strength).sum::<f32>() / fleet_ids.len() as f32;
                    tip_row(ui, "Average hull", &format!("{avg_str:.0}%"), TEXT_BODY);
                }
                tip_row(ui, "Upkeep", &format!("{total_upkeep:.2} gold a day"), TEXT_BODY);
                ui.add_space(3.0);

                // Type filter pills when mixed unit types are selected.
                let kinds_present = usize::from(!army_ids.is_empty()) + usize::from(!fleet_ids.is_empty()) + usize::from(!scout_ids.is_empty());
                if kinds_present > 1 {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Keep only").small().color(TEXT_DIM));
                        if !army_ids.is_empty() && ui.add(option_button(format!("{} armies", army_ids.len()), false)).clicked() {
                            next_selection = Some(Selection::from_units(army_ids.iter().copied().map(PursuitTarget::Army)));
                        }
                        if !fleet_ids.is_empty() && ui.add(option_button(format!("{} fleets", fleet_ids.len()), false)).clicked() {
                            next_selection = Some(Selection::from_units(fleet_ids.iter().copied().map(PursuitTarget::Fleet)));
                        }
                        if !scout_ids.is_empty() && ui.add(option_button(format!("{} scouts", scout_ids.len()), false)).clicked() {
                            next_selection = Some(Selection::from_units(scout_ids.iter().copied().map(PursuitTarget::Scout)));
                        }
                    });
                }

                // Group action bar: Combine [M], Split [S], Hold [H].
                ui.horizontal_wrapped(|ui| {
                    let land_armies: Vec<&natural_frontiers::campaign::Army> = army_ids
                        .iter()
                        .filter_map(|&id| c.army(id))
                        .filter(|a| !a.embarked)
                        .collect();
                    if land_armies.len() >= 2 {
                        let lead = land_armies
                            .iter()
                            .copied()
                            .max_by(|a, b| a.men_k.total_cmp(&b.men_k).then_with(|| b.id.cmp(&a.id)))
                            .unwrap();
                        let all_near = land_armies
                            .iter()
                            .all(|a| great_circle_km(lead.lat, lead.lon, a.lat, a.lon) <= MERGE_RADIUS_KM);
                        let target_corps = (total_men / MAX_CORPS_MEN_K).ceil().max(1.0) as usize;
                        let label = if all_near { "Merge" } else { "Rally and merge" };
                        let tip = if all_near {
                            format!("Pack them into {target_corps} {} of up to {MAX_CORPS_MEN_K:.0}k men", if target_corps == 1 { "army" } else { "armies" })
                        } else {
                            format!("Merge the near ones now; the rest march to join {}", lead.name)
                        };
                        if action_button(ui, true, icon::ARROWS_MERGE, label, "M", TEXT_BODY).on_hover_text(tip).clicked() {
                            action = Some(UnitAction::CombineArmies(army_ids.clone()));
                        }
                    }
                    let splittable: Vec<u32> = army_ids
                        .iter()
                        .copied()
                        .filter(|&id| c.can_split_army(id, 0.5).is_ok())
                        .collect();
                    if !splittable.is_empty() {
                        let label = if splittable.len() == 1 { "Split one".to_string() } else { format!("Split {}", splittable.len()) };
                        if action_button(ui, true, icon::ARROWS_SPLIT, &label, "S", TEXT_BODY)
                            .on_hover_text("Split each army in half and select the new halves")
                            .clicked()
                        {
                            action = Some(UnitAction::SplitArmies(splittable));
                        }
                    }
                    let any_moving = units.iter().any(|&u| match u {
                        PursuitTarget::Army(id) => c
                            .army(id)
                            .is_some_and(|a| !a.waypoints.is_empty() || a.pursue.is_some() || a.merge_into.is_some()),
                        PursuitTarget::Fleet(id) => c.fleet(id).is_some_and(|f| !f.waypoints.is_empty() || f.pursue.is_some()),
                        PursuitTarget::Scout(id) => c.scout(id).is_some_and(|s| !s.waypoints.is_empty() || s.pursue.is_some()),
                    });
                    if any_moving && action_button(ui, true, icon::HAND_PALM, "Halt all", "H", TEXT_BODY).clicked() {
                        action = Some(UnitAction::HaltUnits(units.clone()));
                    }
                });
                let posture_units: Vec<PursuitTarget> = units
                    .iter()
                    .copied()
                    .filter(|u| matches!(u, PursuitTarget::Army(_) | PursuitTarget::Fleet(_)))
                    .collect();
                if !posture_units.is_empty() {
                    let all = |p: UnitPosture| posture_units.iter().all(|&u| c.unit_posture(u) == Some(p));
                    let now = [UnitPosture::Hold, UnitPosture::Engage].into_iter().find(|&p| all(p));
                    if let Some(p) = posture_row(
                        ui,
                        now,
                        "Keep to their orders without chasing passing rivals",
                        "Go after hostile units they can see within engagement range",
                    ) {
                        action = Some(UnitAction::SetPosture(posture_units, p));
                    }
                }
                note(ui, "Right-click the map to move them all, or a rival to pursue it.", TEXT_DIM);

                // Compact roster (click a name to focus it, x to drop it from the selection).
                for &u in &units {
                    let Some((glyph, name, value, (status, col))) = (match u {
                        PursuitTarget::Army(id) => c.army(id).map(|a| (icon::SWORD, a.name.as_str(), fmt_men(a.men_k), army_status(a))),
                        PursuitTarget::Fleet(id) => {
                            c.fleet(id).map(|f| (icon::SAILBOAT, f.name.as_str(), format!("{:.0}%", f.strength), fleet_status(f)))
                        }
                        PursuitTarget::Scout(id) => c.scout(id).map(|s| (icon::BINOCULARS, s.name.as_str(), String::new(), scout_status(s))),
                    }) else {
                        continue;
                    };
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        let tint = c.unit_posture(u).map_or(TEXT_DIM, posture_color);
                        let row = ListRow { glyph, tint, name, status, status_col: col, value: &value, ..Default::default() };
                        let w = ui.available_width() - 22.0 * scale_of(ui);
                        let resp = ui.allocate_ui(egui::vec2(w, 24.0), |ui| {
                            ui.set_width(w);
                            row.show(ui)
                        });
                        if resp.inner.clicked() {
                            next_selection = Some(Selection::of_unit(u));
                        }
                        if icon_button(ui, icon::X, "Remove from the selection").clicked() {
                            remove_from_group = Some(u);
                        }
                    });
                }
            }
            Selection::None => {
                ui.label(RichText::new("Nothing selected. Click a unit, city or port (Shift-drag to box-select).").small().color(TEXT_DIM));
            }
        }
        if let Some(sel) = next_selection {
            self.selection = sel;
            self.ribbons_dirty = true;
        }
        if let Some(u) = remove_from_group {
            self.selection.remove_unit(u);
            self.ribbons_dirty = true;
        }
        if let Some((la, lo, lbl)) = mark_target {
            match self.dispatch_command_as(
                me,
                CommandAction::SetWarTarget {
                    lat: la,
                    lon: lo,
                    label: lbl,
                },
            ) {
                Ok(ack) => self.set_toast(ack.message, true),
                Err(e) => self.set_toast(e, false),
            }
        }
        if clear_target {
            match self.dispatch_command_as(me, CommandAction::ClearWarTarget) {
                Ok(ack) => self.set_toast(ack.message, true),
                Err(e) => self.set_toast(e, false),
            }
        }
        if open_diplomacy {
            self.hud.ledger_open = true;
            self.hud.ledger_tab = LedgerTab::Diplomacy;
        }
        if let Some(target) = declare_war_on {
            let r = self
                .dispatch_command_as(me, CommandAction::DeclareWar { target })
                .map(|ack| ack.message);
            self.log_action("diplomacy", None, &r);
            match r {
                Ok(m) => {
                    self.ribbons_dirty = true;
                    self.set_toast(m, true);
                }
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some((cid, b)) = build_city_b {
            let r = self
                .dispatch_command_as(me, CommandAction::BuildCityUpgrade { city_id: cid, building: b })
                .map(|ack| ack.message);
            self.log_action("build_city_upgrade", None, &r);
            match r {
                Ok(m) => {
                    self.sources_dirty = true;
                    self.set_toast(m, true);
                }
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some((city_id, building)) = demolish_b {
            let r = self
                .dispatch_command_as(me, CommandAction::DemolishCityUpgrade { city_id, building })
                .map(|ack| ack.message);
            self.log_action("demolish_city_upgrade", None, &r);
            match r {
                Ok(m) => self.set_toast(m, true),
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some(cid) = cancel_city_b {
            let r = self
                .dispatch_command_as(me, CommandAction::CancelCityUpgrade { city_id: cid })
                .map(|ack| ack.message);
            self.log_action("cancel_city_upgrade", None, &r);
            match r {
                Ok(m) => self.set_toast(m, true),
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some((cid, qidx)) = cancel_queued_city_b {
            let r = self
                .dispatch_command_as(
                    me,
                    CommandAction::CancelQueuedCityUpgrade {
                        city_id: cid,
                        queue_idx: qidx,
                    },
                )
                .map(|ack| ack.message);
            self.log_action("cancel_queued_city_upgrade", None, &r);
            match r {
                Ok(m) => self.set_toast(m, true),
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some((aid, pause)) = muster_pause {
            let r = self
                .dispatch_command_as(
                    me,
                    CommandAction::SetArmyMusterPaused {
                        army_id: aid,
                        paused: pause,
                    },
                )
                .map(|ack| ack.message);
            self.log_action("army_muster_pause", None, &r);
            match r {
                Ok(m) => self.set_toast(m, true),
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some(aid) = muster_deploy {
            let r = self
                .dispatch_command_as(me, CommandAction::DeployMusteringArmy { army_id: aid })
                .map(|ack| ack.message);
            self.log_action("deploy_mustering_army", None, &r);
            match r {
                Ok(m) => {
                    self.sources_dirty = true;
                    self.set_toast(m, true);
                }
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some(aid) = muster_cancel {
            let r = self
                .dispatch_command_as(me, CommandAction::CancelArmyMuster { army_id: aid })
                .map(|ack| ack.message);
            self.log_action("cancel_army_muster", None, &r);
            match r {
                Ok(m) => {
                    if self.selection == Selection::Army(aid) {
                        self.selection = Selection::None;
                    }
                    self.sources_dirty = true;
                    self.ribbons_dirty = true;
                    self.set_toast(m, true);
                }
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some((from, to, tier)) = build_road_link {
            let r = self
                .dispatch_command_as(me, CommandAction::BuildRoad { from, to, tier })
                .map(|ack| ack.message);
            self.log_action("build_road", None, &r);
            match r {
                Ok(m) => {
                    self.ribbons_dirty = true;
                    self.set_toast(m, true);
                }
                Err(e) => self.set_toast(e, false),
            }
        }
        if let Some(rid) = cancel_road_id {
            let r = self
                .dispatch_command_as(me, CommandAction::CancelRoadConstruction { road_id: rid })
                .map(|ack| ack.message);
            self.log_action("cancel_road_construction", None, &r);
            match r {
                Ok(m) => {
                    self.ribbons_dirty = true;
                    self.set_toast(m, true);
                }
                Err(e) => self.set_toast(e, false),
            }
        }
        if obs {
            if let Some(pid) = self.selected_owner() {
                if let Some(pol) = self.campaign.polities.get(pid) {
                    ui.add_space(4.0);
                    ui.separator();
                    let net_col = if pol.net_income >= 0.0 { GOOD } else { BAD };
                    let wars_n = (0..self.campaign.polities.len())
                        .filter(|&j| j != pid && self.campaign.polities[j].alive && self.campaign.are_at_war(pid, j))
                        .count();
                    ui.label(eyebrow(pol.name.to_uppercase()));
                    let cells = [
                        ("Treasury", group_digits(pol.treasury as f64), GOLD, "Gold in hand".to_string()),
                        ("Income", format!("{:+.1}", pol.net_income).replace('-', "−"), net_col, "Net gold a day".to_string()),
                        ("Techs", format!("{} of {}", pol.tech.unlocked.len(), TechId::ALL.len()), RESEARCH, "Technologies known".to_string()),
                        ("Wars", wars_n.to_string(), if wars_n > 0 { BAD } else { TEXT_DIM }, "Realms it is fighting".to_string()),
                    ];
                    stat_grid(ui, 4, &cells);
                    if pol.alive {
                        ui.horizontal_wrapped(|ui| {
                            if action_button(ui, true, icon::FLASK, "Research", "T", TEXT_BODY).clicked() {
                                obs_open_tech = Some(pid);
                            }
                            if action_button(ui, true, icon::CROWN, "Take command", "", BRASS_BRIGHT)
                                .on_hover_text(format!("Leave Observer Mode and rule {} yourself", pol.name))
                                .clicked()
                            {
                                obs_take_command = Some(pid);
                            }
                        });
                    }
                }
            }
        }
        if let Some(act) = action {
            self.apply_unit_action(act);
        }
        if let Some(pid) = obs_open_tech {
            self.hud.observer_tech_pid = Some(pid);
            self.hud.tech_open = true;
        }
        if let Some(pid) = obs_take_command {
            self.take_command_of(pid);
            return;
        }
        self.nearby_stack_chips(ui);
    }

    fn nearby_stack_chips(&mut self, ui: &mut egui::Ui) {
        let origin = match &self.selection {
            Selection::Army(id) => self.campaign.army(*id).map(|a| (a.lat, a.lon)),
            Selection::Fleet(id) => self.campaign.fleet(*id).map(|f| (f.lat, f.lon)),
            Selection::City(id) => self.campaign.cities.iter().find(|c| c.id == *id).map(|c| (c.lat, c.lon)),
            Selection::Scout(id) => self.campaign.scout(*id).map(|s| (s.lat, s.lon)),
            Selection::Group(_) | Selection::Contact(_) | Selection::None => None,
        };
        let human = self.campaign.live_player();
        let seen = |owner: usize, la: f32, lo: f32| human == Some(owner) || self.campaign.is_visible_to_player(la, lo);
        let Some((lat, lon)) = origin else { return };
        let radius_km = 145.0;
        let mut items: Vec<(Selection, String, [f32; 3], bool)> = Vec::new();
        let mut own_armies_here: Vec<PursuitTarget> = Vec::new();
        for ci in &self.campaign.cities {
            if great_circle_km(lat, lon, ci.lat, ci.lon) <= radius_km {
                let glyph = if ci.is_port() { icon::ANCHOR } else { icon::CASTLE_TURRET };
                items.push((Selection::City(ci.id), iconed(glyph, &ci.name), self.campaign.polities[ci.owner].color, false));
            }
        }
        for a in &self.campaign.armies {
            if great_circle_km(lat, lon, a.lat, a.lon) <= radius_km && seen(a.owner, a.lat, a.lon) {
                if human == Some(a.owner) {
                    own_armies_here.push(PursuitTarget::Army(a.id));
                }
                items.push((
                    Selection::Army(a.id),
                    iconed(icon::SWORD, format!("{} {}", a.name, fmt_men(a.men_k))),
                    self.campaign.polities[a.owner].color,
                    human == Some(a.owner),
                ));
            }
        }
        for f in &self.campaign.fleets {
            if great_circle_km(lat, lon, f.lat, f.lon) <= radius_km && seen(f.owner, f.lat, f.lon) {
                items.push((
                    Selection::Fleet(f.id),
                    iconed(icon::SAILBOAT, format!("{} {:.0}%", f.name, f.strength)),
                    self.campaign.polities[f.owner].color,
                    human == Some(f.owner),
                ));
            }
        }
        for sc in &self.campaign.scouts {
            if great_circle_km(lat, lon, sc.lat, sc.lon) <= radius_km && seen(sc.owner, sc.lat, sc.lon) {
                items.push((
                    Selection::Scout(sc.id),
                    iconed(icon::BINOCULARS, &sc.name),
                    self.campaign.polities[sc.owner].color,
                    human == Some(sc.owner),
                ));
            }
        }
        if items.len() <= 1 {
            return;
        }
        let shift = ui.input(|i| i.modifiers.shift);
        ui.add_space(4.0);
        ui.label(eyebrow("Also here"));
        ui.horizontal_wrapped(|ui| {
            if own_armies_here.len() >= 2
                && ui
                    .add(option_button(format!("Select all {} armies", own_armies_here.len()), false))
                    .on_hover_text("Select all of your armies here together")
                    .clicked()
            {
                self.selection = Selection::from_units(own_armies_here.clone());
                self.ribbons_dirty = true;
            }
            for (sel, label, col, own_unit) in items {
                let active = self.selection.contains_single(&sel);
                let text = RichText::new(label).small().color(if active { Color32::WHITE } else { c32(lighten(col, 0.38), 1.0) });
                if ui.selectable_label(active, text).clicked() {
                    if shift && own_unit {
                        if let Some(u) = sel.unit() {
                            let c = &self.campaign;
                            self.selection.toggle_player_unit(u, |x| c.target_info(x).is_some_and(|i| human == Some(i.0)));
                        }
                    } else {
                        self.selection = sel;
                    }
                    self.ribbons_dirty = true;
                }
            }
        });
    }

    // ---- Globe + markers ----------------------------------------------------

    fn central(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(Color32::from_rgb(6, 9, 15)))
            .show(ctx, |ui| {
                let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
                let (modifiers, press_origin, latest_pos) = ui.input(|i| (i.modifiers, i.pointer.press_origin(), i.pointer.latest_pos()));
                let pointer_pos = response.interact_pointer_pos().or(latest_pos);
                // Shift (or Cmd/Ctrl) + Primary drag draws a marquee selection box instead of orbiting.
                if response.drag_started_by(egui::PointerButton::Primary)
                    && self.tool == Tool::Command
                    && (modifiers.shift || modifiers.command || modifiers.ctrl)
                {
                    if let Some(p) = pointer_pos {
                        let start = press_origin.unwrap_or(p);
                        self.box_select = Some((start, p));
                    }
                }
                if let Some((start, _)) = self.box_select {
                    if response.dragged_by(egui::PointerButton::Primary) {
                        if let Some(p) = pointer_pos {
                            self.box_select = Some((start, p));
                        }
                    } else {
                        let end = pointer_pos.unwrap_or(start);
                        let box_rect = Rect::from_two_pos(start, end);
                        self.box_select = None;
                        if box_rect.width().max(box_rect.height()) >= 8.0 {
                            let badges = self.layout_units(rect);
                            self.finish_box_select(box_rect, &badges);
                        }
                    }
                } else if response.dragged_by(egui::PointerButton::Primary) || response.dragged_by(egui::PointerButton::Middle) {
                    self.hud.camera_target = None;
                    self.hud.camera_dist_target = None;
                    let d = response.drag_delta();
                    if d.length_sq() > 1.0 {
                        self.record_guided(GuidedEvent::MovedCamera);
                    }
                    self.camera.orbit_drag(d.x, d.y, rect.height());
                }
                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.01 {
                        self.hud.camera_dist_target = None;
                        self.camera.zoom(scroll);
                        self.record_guided(GuidedEvent::MovedCamera);
                    }
                }
                let aspect = rect.width() / rect.height().max(1.0);
                let hover_pos = response.hover_pos().or(self.demo_hover.map(|(x, y)| rect.lerp_inside(egui::vec2(x, y))));
                self.hover = hover_pos.and_then(|pos| {
                    let ndc_x = (pos.x - rect.left()) / rect.width() * 2.0 - 1.0;
                    let ndc_y = 1.0 - (pos.y - rect.top()) / rect.height() * 2.0;
                    self.camera.pick_sphere(ndc_x, ndc_y, aspect)
                });
                if response.clicked_by(egui::PointerButton::Primary) {
                    if self.is_mp() && (self.mp.ping_mode || modifiers.alt) {
                        if let Some((la, lo)) = self.hover {
                            let lbl = if self.mp.ping_label.trim().is_empty() {
                                "Ping".to_string()
                            } else {
                                self.mp.ping_label.trim().to_string()
                            };
                            let ch = self.mp.chat_channel.clone();
                            let day = self.campaign.sim_days as f32;
                            match &mut self.net {
                                NetSession::Host(h) => {
                                    h.local_send_ping(ch, la, lo, lbl, day);
                                }
                                NetSession::Client(cl) => {
                                    let _ = cl.send_map_ping(ch, la, lo, lbl);
                                }
                                NetSession::Offline => {}
                            }
                            self.mp.ping_mode = false;
                            self.mp.ping_label.clear();
                        }
                    } else if let Some(pos) = response.interact_pointer_pos() {
                        self.primary_click(pos, rect, modifiers.shift);
                    }
                }
                if response.clicked_by(egui::PointerButton::Secondary) {
                    self.secondary_click(response.interact_pointer_pos(), rect, modifiers.alt, modifiers.shift);
                }

                let p = self.era.params();
                let show_heatmap = self.tool == Tool::FoundCity || self.campaign.awaiting_capital;
                let heatmap_player = if self.campaign.awaiting_capital || self.is_observer() {
                    -1
                } else {
                    self.player() as i32
                };
                if response.hovered() && (self.tool != Tool::Command || self.campaign.awaiting_capital) {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                }
                let opts = GlobePaintOptions {
                    show_coasts: self.overlays.coasts,
                    show_rivers: self.overlays.rivers,
                    show_borders: self.overlays.borders,
                    land_alpha: 0.72,
                    sea_overlay_alpha: if self.overlays.sea { 0.65 } else { 0.0 },
                    time: self.anim_time(),
                    suez_open: p.suez_open,
                    panama_open: p.panama_open,
                    fog_enabled: self.campaign.fog_active(),
                    arability_heatmap_alpha: if show_heatmap { 1.0 } else { 0.0 },
                    heatmap_player_id: heatmap_player,
                };
                self.show_globe(ui, rect, opts);

                let painter = ui.painter_at(rect);
                let _s = bench::scope("ui: map markers");
                let mut badges = self.layout_units(rect);
                if let Some(f) = self.film.as_mut() {
                    f.map_rect = rect;
                    if f.shot.hide.iter().any(|h| h == "units") {
                        badges.clear();
                    }
                }
                if self.film.as_ref().map_or(true, |f| !f.shot.hide.iter().any(|h| h == "markers")) {
                    self.paint_markers(&painter, rect, &badges);
                    self.paint_overlays(&painter, rect, hover_pos, &badges);
                }
                drop(_s);
                self.paint_mp_pings(&painter, rect);
                // Crisp colored viewport border when in a non-Command tool mode so the active mode is unmistakable.
                if !self.is_observer() && !self.campaign.awaiting_capital && self.tool != Tool::Command {
                    let accent = self.tool.accent();
                    let pulse = 0.72 + 0.28 * (self.anim_time() * 3.0).sin();
                    let col = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), (175.0 * pulse) as u8);
                    painter.rect_stroke(rect.shrink(1.5), 0.0, Stroke::new(3.0_f32, col));
                }
            });
    }

    /// Put the globe behind whatever is painted next; it is drawn at the end of the
    /// update, before egui's own rendering starts.
    fn show_globe(&mut self, ui: &egui::Ui, rect: Rect, opts: GlobePaintOptions) {
        self.globe_view = Some(GlobeView::new(self.camera, rect, ui.ctx().pixels_per_point(), opts));
        let gpu = Arc::clone(&self.gpu);
        ui.painter().add(egui::PaintCallback {
            rect,
            callback: Arc::new(eframe::egui_glow::CallbackFn::new(move |_info, painter| {
                if let Ok(g) = gpu.lock() {
                    let _s = bench::scope("gl: globe composite");
                    g.globe.composite(painter.gl());
                    bench::gpu_fence(painter.gl());
                }
            })),
        });
    }

    /// Realm names lettered across their lands, as in a printed atlas. They fade
    /// out as the camera closes in and individual cities take over.
    fn paint_realm_names(&self, painter: &egui::Painter, rect: Rect, proj: &CameraProjector, map_s: f32) {
        if !self.settings.show_realm_names {
            return;
        }
        let fade = ((self.camera.distance - 1.55) / 0.35).clamp(0.0, 1.0);
        if fade <= 0.02 {
            return;
        }
        let c = &self.campaign;
        struct Name<'a> {
            text: String,
            pol: &'a natural_frontiers::campaign::Polity,
            weight: f32,
            center: Pos2,
            angle: f32,
            size: f32,
        }
        // Rough footprint of the city markers, and of the names shown beside them at this zoom.
        let town_labels: Vec<Rect> = c
            .cities
            .iter()
            .filter_map(|ci| {
                let p = self.screen_with(proj, ci.lat, ci.lon)?;
                let dot = Rect::from_center_size(p, Vec2::splat(13.0));
                let w = 12.0 + ci.name.chars().count() as f32 * 6.4 * map_s;
                let name = Rect::from_min_max(p + egui::vec2(-7.0, -17.0 * map_s), p + egui::vec2(w, 4.0));
                Some(if ci.is_capital || self.camera.distance < 1.9 { dot.union(name) } else { dot })
            })
            .collect();
        let mut names: Vec<Name<'_>> = Vec::new();
        for (pid, pol) in c.polities.iter().enumerate().filter(|(_, p)| p.alive) {
            let home = c.cities.iter().find(|ci| ci.owner == pid && ci.is_capital);
            let Some(home) = home.or_else(|| c.cities.iter().find(|ci| ci.owner == pid)) else { continue };
            // Letter the heartland only: distant colonies would drag the name out to sea.
            let mut near: Vec<(f32, Pos2, f32)> = c
                .cities
                .iter()
                .filter(|ci| ci.owner == pid)
                .filter_map(|ci| {
                    let sp = self.screen_with(proj, ci.lat, ci.lon)?;
                    Some((great_circle_km(home.lat, home.lon, ci.lat, ci.lon), sp, 0.6 + ci.size))
                })
                .collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            if near.len() < 3 {
                continue;
            }
            let reach = (near[near.len() / 2].0 * 1.9).max(350.0);
            near.retain(|n| n.0 <= reach);
            let total: f32 = near.iter().map(|n| n.2).sum();
            let mean = near.iter().fold(Vec2::ZERO, |a, (_, p, w)| a + p.to_vec2() * *w) / total;
            let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
            for (_, p, w) in &near {
                let d = p.to_vec2() - mean;
                xx += w * d.x * d.x / total;
                yy += w * d.y * d.y / total;
                xy += w * d.x * d.y / total;
            }
            // Follow the long axis of the land, unless it runs steeper than text can.
            let axis = 0.5 * (2.0 * xy).atan2(xx - yy);
            let angle = if axis.abs() < 0.7 { axis.clamp(-0.3, 0.3) } else { 0.0 };
            let along = xx.sqrt().max(yy.sqrt() * 0.75);
            let text = pol.name.to_uppercase();
            let n = text.chars().count().max(1) as f32;
            let size = (along * 3.0 / (n * 0.86)).min(32.0) * map_s.min(1.2);
            if size >= 10.5 && rect.expand(40.0).contains(mean.to_pos2()) {
                names.push(Name { text, pol, weight: total, center: mean.to_pos2(), angle, size });
            }
        }
        names.sort_by(|a, b| b.weight.total_cmp(&a.weight));
        let mut placed: Vec<Rect> = Vec::new();
        for nm in names {
            let layout = |size: f32, col: Color32| {
                let mut job = egui::text::LayoutJob::default();
                let fmt = egui::TextFormat { font_id: font_display(size), extra_letter_spacing: size * 0.22, color: col, ..Default::default() };
                job.append(&nm.text, 0.0, fmt);
                painter.layout_job(job)
            };
            // Bigger realms claim their space first; a crowded name shrinks once, then yields.
            let (sin, cos) = nm.angle.sin_cos();
            let spot = [1.0, 0.72].into_iter().map(|k| nm.size * k).filter(|z| *z >= 10.5).find_map(|z| {
                let ink = layout(z, Color32::from_black_alpha((150.0 * fade) as u8));
                let sz = ink.size();
                let bounds = Rect::from_center_size(nm.center, egui::vec2(sz.x * cos + sz.y * sin.abs(), sz.y * cos + sz.x * sin.abs()));
                (!placed.iter().any(|r| r.intersects(bounds.shrink(3.0)))).then_some((z, ink, bounds))
            });
            let Some((z, ink, bounds)) = spot else { continue };
            // Slide off the line of cities when that clears a good part of the lettering.
            let covered = |dy: f32| -> f32 {
                let b = bounds.translate(egui::vec2(0.0, dy));
                town_labels.iter().map(|r| r.intersect(b)).filter(|r| r.is_positive()).map(|r| r.area()).sum()
            };
            let line = ink.size().y;
            let shift = [0.0, 0.5, -0.5, 0.9, -0.9]
                .into_iter()
                .map(|k| k * line)
                .filter(|dy| *dy == 0.0 || !placed.iter().any(|r| r.intersects(bounds.translate(egui::vec2(0.0, *dy)).shrink(3.0))))
                .map(|dy| (dy, covered(dy) + dy.abs() * line * 0.6))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0.0, |x| x.0);
            let center = nm.center + egui::vec2(0.0, shift);
            placed.push(bounds.translate(egui::vec2(0.0, shift)));
            // `TextShape` turns about its top-left corner, so step back from the center.
            let half = ink.size() * 0.5;
            let origin = center - egui::vec2(half.x * cos - half.y * sin, half.x * sin + half.y * cos);
            let put = |g: Arc<egui::Galley>, off: Vec2| {
                painter.add(egui::epaint::TextShape::new(origin + off, g, Color32::WHITE).with_angle(nm.angle));
            };
            put(ink.clone(), egui::vec2(1.1, 1.3));
            put(ink, egui::vec2(-0.7, -0.5));
            put(layout(z, with_alpha(c32(lighten(nm.pol.color, 0.78), 1.0), (235.0 * fade) as u8)), Vec2::ZERO);
        }
    }

    fn with_cached_route_crossings<R>(&self, a: &Army, f: impl FnOnce(&[RouteRiverCrossing]) -> R) -> R {
        let c = &self.campaign;
        let first = a.waypoints.first().copied().unwrap_or((0.0, 0.0, false));
        let mid = a.waypoints.get(a.waypoints.len() / 2).copied().unwrap_or((0.0, 0.0, false));
        let last = a.waypoints.last().copied().unwrap_or((0.0, 0.0, false));
        let key = RouteXingsKey {
            owner: a.owner,
            lat_bits: a.lat.to_bits(),
            lon_bits: a.lon.to_bits(),
            wp_len: a.waypoints.len(),
            first_wp: (first.0.to_bits(), first.1.to_bits(), first.2),
            mid_wp: (mid.0.to_bits(), mid.1.to_bits(), mid.2),
            last_wp: (last.0.to_bits(), last.1.to_bits(), last.2),
            sim_days_bits: c.sim_days.to_bits(),
            roads_len: c.roads.len(),
            cities_len: c.cities.len(),
            log_seq: c.log_seq(),
        };
        let mut cache = self.hud.route_xings_cache.borrow_mut();
        if let Some(pos) = cache.iter().position(|(id, _, _)| *id == a.id) {
            if cache[pos].1 != key {
                cache[pos].1 = key;
                cache[pos].2 = c.route_river_crossings(&self.world, a.owner, (a.lat, a.lon), &a.waypoints);
            }
            return f(&cache[pos].2);
        }
        let xings = c.route_river_crossings(&self.world, a.owner, (a.lat, a.lon), &a.waypoints);
        if cache.len() >= 8 {
            cache.remove(0);
        }
        cache.push((a.id, key, xings));
        f(&cache.last().unwrap().2)
    }

    fn paint_markers(&self, painter: &egui::Painter, rect: Rect, badges: &[UnitBadge]) {
        let c = &self.campaign;
        let zoomed = self.camera.distance < 1.9;
        let t_anim = self.anim_time();
        let map_s = self.settings.map_font_scale;
        let badge_s = (1.0 + (map_s - 1.0) * 0.55).clamp(0.85, 1.35);
        let supply_rim = |s: &SupplyStatus| match s {
            SupplyStatus::Supplied(_) => Color32::from_rgb(247, 240, 224),
            SupplyStatus::Strained(_) => WARN,
            SupplyStatus::CutOff => BAD,
        };
        // Badge plate with a soft drop shadow so it lifts off the terrain.
        let plate = |pts: Vec<Pos2>, fill: Color32, rim: Stroke| {
            let shade = pts.iter().map(|p| *p + egui::vec2(0.6, 1.8)).collect();
            painter.add(egui::Shape::convex_polygon(shade, Color32::from_black_alpha(95), Stroke::new(2.6_f32, Color32::from_black_alpha(55))));
            painter.add(egui::Shape::convex_polygon(pts, fill, rim));
        };
        let ring = |c: Pos2, r: f32, boxed: bool| {
            painter.circle_stroke(c, r, Stroke::new(4.0_f32, Color32::from_black_alpha(110)));
            painter.circle_stroke(c, r, Stroke::new(2.0_f32, if boxed { SEA } else { BRASS_BRIGHT }));
        };
        let human = self.campaign.live_player();
        let fog = c.fog_active();
        // Rival sites outside live vision: dimmed rumor, no siege intel.
        let fogged = |owner: usize, lat: f32, lon: f32| fog && human != Some(owner) && !c.is_visible_to_player(lat, lon);

        let proj = self.camera.projector(rect);
        self.paint_realm_names(painter, rect, &proj, map_s);
        if self.overlays.ref_cities {
            // Real-world places (`data/places.bin`); smaller towns appear as
            // the camera closes in.
            let alt = self.camera.distance - 1.0;
            let min_rank = if alt > 0.9 { 8 } else if alt > 0.5 { 6 } else if alt > 0.25 { 4 } else { 0 };
            for city in self.world.places.iter().filter(|p| p.pop_rank >= min_rank) {
                if let Some(sp) = self.screen_with(&proj, city.lat_rad, city.lon_rad) {
                    painter.circle(sp, 1.7, rgba(235, 230, 210, 190), Stroke::new(1.0_f32, Color32::from_black_alpha(110)));
                    let h = 12.0 * map_s;
                    halo_text(painter, sp + egui::vec2(5.0, -h), &city.name, font(9.6 * map_s), rgba(232, 228, 216, 185), 90);
                }
            }
        }

        // Pass 1: Battle pulses (under sites and units).
        for b in &c.pulses {
            if !c.is_visible_to_player(b.lat, b.lon) {
                continue;
            }
            if let Some(sp) = self.screen_with(&proj, b.lat, b.lon) {
                let t = b.progress();
                let col = if b.is_naval { [0.45, 0.85, 1.0] } else { [1.0, 0.62, 0.25] };
                painter.circle_stroke(sp, 6.0 + 26.0 * t, Stroke::new(2.5 * (1.0 - t) + 0.5, c32(col, 0.9 * (1.0 - t))));
                painter.circle_filled(sp, 4.0 * (1.0 - t), c32(col, 0.8 * (1.0 - t)));
            }
        }

        // Pass 2: Port and City markers (without text labels yet — labels go in Pass 5 with collision avoidance).
        let draw_progress_arc = |center: Pos2, radius: f32, frac: f32, col: Color32, width: f32| {
            let f = frac.clamp(0.02, 1.0);
            let segs = ((f * 24.0).ceil() as usize).max(2);
            let pts: Vec<Pos2> = (0..=segs)
                .map(|k| {
                    let ang = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * f * (k as f32 / segs as f32);
                    center + egui::vec2(ang.cos() * radius, ang.sin() * radius)
                })
                .collect();
            painter.add(egui::Shape::line(pts, Stroke::new(width, col)));
        };
        let mut active_sites: Vec<(Pos2, SiteAttackStatus)> = Vec::new();
        for ci in &c.cities {
            let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) else { continue };
            let hidden = fogged(ci.owner, ci.lat, ci.lon);
            let building_site = ci.is_under_construction();
            let (alpha, rim) = if hidden {
                (0.6, Color32::from_white_alpha(130))
            } else if building_site {
                (0.45, BRASS)
            } else {
                (1.0, Color32::WHITE)
            };
            let col = c32(lighten(c.polities[ci.owner].color, if hidden { 0.3 } else { 0.1 }), alpha);
            if !hidden && !building_site {
                let fl = ci.fort_level();
                if fl >= 1 {
                    let r = if ci.is_capital { 10.5 } else { 6.2 + 1.6 * ci.size };
                    painter.circle_stroke(sp, r, Stroke::new(1.4_f32, BRASS));
                    if fl >= 2 {
                        painter.circle_stroke(sp, r + 2.8, Stroke::new(1.3_f32, Color32::from_rgb(245, 215, 130)));
                    }
                }
            }
            // Coastal port city accent: crisp harbour diamond halo behind the city badge.
            if ci.is_port() {
                let hr = if ci.is_capital { 10.2 } else { 5.4 + 1.4 * ci.size };
                let hpts = vec![
                    sp + egui::vec2(0.0, -hr),
                    sp + egui::vec2(hr, 0.0),
                    sp + egui::vec2(0.0, hr),
                    sp + egui::vec2(-hr, 0.0),
                ];
                let hcol = Color32::from_rgba_unmultiplied(120, 210, 250, if hidden { 110 } else { 215 });
                painter.add(egui::Shape::closed_line(hpts, Stroke::new(1.3_f32, hcol)));
            }
            if ci.is_capital {
                painter.circle_filled(sp + egui::vec2(0.0, 0.8), 7.0, Color32::from_black_alpha(70));
                let pts = star(sp, 8.6, 3.9);
                painter.add(egui::Shape::convex_polygon(star(sp, 3.9, 3.9), col, Stroke::NONE));
                for k in 0..5 {
                    let tri = vec![pts[2 * k], pts[(2 * k + 1) % 10], sp, pts[(2 * k + 9) % 10]];
                    painter.add(egui::Shape::convex_polygon(tri, col, Stroke::NONE));
                }
                painter.add(egui::Shape::closed_line(pts, Stroke::new(1.2_f32, rim)));
            } else {
                let r = 3.2 + 1.6 * ci.size;
                painter.circle_filled(sp + egui::vec2(0.4, 1.2), r + 1.6, Color32::from_black_alpha(80));
                painter.circle(sp, r, col, Stroke::new(1.3_f32, rim));
            }
            if !hidden {
                if building_site {
                    let r_arc = 6.2 + 1.6 * ci.size;
                    painter.circle_stroke(sp, r_arc, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(230, 196, 118, 70)));
                    draw_progress_arc(sp, r_arc, ci.build_progress(), BRASS, 2.0);
                } else if let Some(proj) = &ci.building_in_progress {
                    if human == Some(ci.owner) || c.is_observer() {
                        let r_arc = if ci.is_capital { 12.0 } else { 7.8 + 1.6 * ci.size };
                        draw_progress_arc(sp, r_arc, proj.progress(), BRASS, 1.8);
                    }
                }
                if let Some(h) = &ci.harbour {
                    if h.blockade > 0.3 {
                        let pulse = 0.5 + 0.5 * (t_anim * 5.0).sin();
                        let a = (120.0 + 120.0 * h.blockade) as u8;
                        painter.circle_stroke(sp, 10.5 + 2.0 * pulse, Stroke::new(1.8_f32, Color32::from_rgba_unmultiplied(255, 70, 50, a)));
                    }
                }
            }
            if self.tool == Tool::BuildRoad && self.hud.road_from == Some(SiteRef::City(ci.id)) {
                painter.circle_stroke(sp, 13.0, Stroke::new(2.2_f32, BRASS));
            }
            let atk = self.site_attack_status(ci.owner, ci.lat, ci.lon, ci.siege, ci.siege_by);
            if !hidden && !matches!(atk, SiteAttackStatus::Calm) {
                active_sites.push((sp, atk));
            }
            if self.selection == Selection::City(ci.id) {
                ring(sp, 12.0, false);
            }
        }

        // Active road/railway construction heads (creeping railhead markers on the map).
        if self.overlays.roads {
            let pulse = 0.5 + 0.5 * (t_anim * 4.5).sin();
            for r in c.roads.iter().filter(|r| !r.is_complete()) {
                let Some((hla, hlo)) = r.head_pos() else { continue };
                if fogged(r.owner, hla, hlo) {
                    continue;
                }
                let Some(sp) = self.screen_with(&proj, hla, hlo) else { continue };
                let head_col = if r.build_stalled { BAD } else { BRASS };
                painter.circle_filled(sp, 3.2, head_col);
                painter.circle_stroke(
                    sp,
                    5.0 + 2.0 * pulse,
                    Stroke::new(
                        1.4_f32,
                        Color32::from_rgba_unmultiplied(head_col.r(), head_col.g(), head_col.b(), (130.0 + 90.0 * (1.0 - pulse)) as u8),
                    ),
                );
            }
        }

        // Pass 2b: Last-seen ghost contacts (fading translucent outlines).
        for g in c.ghost_contacts() {
            let Some(sp) = self.screen_with(&proj, g.lat, g.lon) else { continue };
            let a = 0.15 + 0.50 * g.freshness(c.sim_days);
            let col = c32(lighten(c.polities[g.owner].color, 0.45), a);
            let fill = rgba(12, 16, 24, (a * 210.0) as u8);
            let stroke = Stroke::new(1.4_f32, col);
            let outline = match g.kind {
                ContactKind::Army => vec![
                    sp + egui::vec2(-12.0, -9.0) * badge_s,
                    sp + egui::vec2(12.0, -9.0) * badge_s,
                    sp + egui::vec2(12.0, 2.0) * badge_s,
                    sp + egui::vec2(0.0, 10.0) * badge_s,
                    sp + egui::vec2(-12.0, 2.0) * badge_s,
                ],
                ContactKind::Fleet => vec![
                    sp + egui::vec2(-13.0, -5.0) * badge_s,
                    sp + egui::vec2(13.0, -5.0) * badge_s,
                    sp + egui::vec2(8.0, 6.0) * badge_s,
                    sp + egui::vec2(-8.0, 6.0) * badge_s,
                ],
                ContactKind::Scout => vec![
                    sp + egui::vec2(0.0, -9.0) * badge_s,
                    sp + egui::vec2(8.0, 0.0) * badge_s,
                    sp + egui::vec2(0.0, 9.0) * badge_s,
                    sp + egui::vec2(-8.0, 0.0) * badge_s,
                ],
            };
            painter.add(egui::Shape::convex_polygon(outline, fill, stroke));
            let tag = match g.kind {
                ContactKind::Army => format!("~{}", fmt_men(g.size_val)),
                ContactKind::Fleet => format!("~{:.0}", g.size_val),
                ContactKind::Scout => "?".to_string(),
            };
            painter.text(sp + egui::vec2(0.0, -1.5 * badge_s), Align2::CENTER_CENTER, tag, font_bold(9.2 * badge_s), col);
            let age = format!("{:.0}d", g.age_days(c.sim_days).floor());
            let aw = painter.layout_no_wrap(age.clone(), font(9.0 * badge_s), col).size().x;
            halo_text(painter, sp + egui::vec2(-aw * 0.5, 11.5 * badge_s), &age, font(9.0 * badge_s), col, (a * 150.0) as u8);
            if self.selection == Selection::Contact(g.entity_id) {
                ring(sp, 16.0, false);
            }
        }

        // Pass 2c: Terrain-clipped live sight contour of the selected unit(s) (fog only).
        if fog {
            let sel_units = self.selection.units();
            let alpha = if sel_units.len() > 1 { 0.34 } else { 0.55 };
            for unit in sel_units.into_iter().take(4) {
                if let Some((owner, lat, lon, _, embarked)) = c.target_info(unit).filter(|i| human == Some(i.0)) {
                    let base_r = Campaign::sight_km(unit) * c.polity_effects(owner).vision_mult;
                    let hg = !embarked && !matches!(unit, PursuitTarget::Fleet(_));
                    let n = 96;
                    let mut radii: Vec<f32> = (0..n)
                        .map(|k| {
                            let b = k as f32 / n as f32 * std::f32::consts::TAU;
                            c.horizon_distance_km(lat, lon, b, base_r, hg)
                        })
                        .collect();
                    // Two circular 3-point smoothing passes keep ridge shadows legible without radial zig-zags.
                    for _ in 0..2 {
                        let prev = radii.clone();
                        for k in 0..n {
                            let a = prev[(k + n - 1) % n];
                            let m = prev[k];
                            let d = prev[(k + 1) % n];
                            radii[k] = 0.25 * a + 0.5 * m + 0.25 * d;
                        }
                    }
                    let pts: Vec<Option<Pos2>> = (0..=n)
                        .map(|k| {
                            let idx = k % n;
                            let b = idx as f32 / n as f32 * std::f32::consts::TAU;
                            let (la, lo) = destination(lat, lon, b, radii[idx]);
                            self.screen(la, lo, rect)
                        })
                        .collect();
                    let col = c32(lighten(c.polities[owner].color, 0.6), alpha);
                    for k in (0..n).step_by(2) {
                        if let (Some(a), Some(b)) = (pts[k], pts[k + 1]) {
                            painter.line_segment([a, b], Stroke::new(1.2_f32, col));
                        }
                    }
                }
            }
        }

        // Pass 2c-ii: Tech-scaled, mountain-ridge LoS-clipped engagement contours (own + nearby
        // visible enemies) and the golden >=100° Flank zone arc around pinned enemy armies.
        {
            let paint_geo_ring = |lat: f32, lon: f32, radius_km: f32, stroke: Stroke, dashed: bool| {
                let n = 72usize;
                let pts: Vec<Option<Pos2>> = (0..=n)
                    .map(|k| {
                        let b = (k % n) as f32 / n as f32 * std::f32::consts::TAU;
                        let (la, lo) = destination(lat, lon, b, radius_km);
                        self.screen_with(&proj, la, lo)
                    })
                    .collect();
                let step = if dashed { 2 } else { 1 };
                for k in (0..n).step_by(step) {
                    if let (Some(a), Some(b)) = (pts[k], pts[k + 1]) {
                        painter.line_segment([a, b], stroke);
                    }
                }
            };
            let paint_fire_contour = |owner: usize, lat: f32, lon: f32, stroke: Stroke, dashed: bool| {
                let n = 72usize;
                let pts: Vec<Option<Pos2>> = (0..=n)
                    .map(|k| {
                        let b = (k % n) as f32 / n as f32 * std::f32::consts::TAU;
                        let r = c.fire_horizon_distance_km(owner, lat, lon, b);
                        let (la, lo) = destination(lat, lon, b, r);
                        self.screen_with(&proj, la, lo)
                    })
                    .collect();
                let step = if dashed { 2 } else { 1 };
                for k in (0..n).step_by(step) {
                    if let (Some(a), Some(b)) = (pts[k], pts[k + 1]) {
                        painter.line_segment([a, b], stroke);
                    }
                }
            };

            let sel_units = self.selection.units();
            let mut own_land_sel: Vec<(u32, usize, f32, f32)> = Vec::new();
            let mut own_sea_sel: Vec<(usize, f32, f32)> = Vec::new();
            let mut drawn_enemies: Vec<PursuitTarget> = Vec::new();

            for &unit in sel_units.iter().take(4) {
                let Some((owner, lat, lon, _, embarked)) = c.target_info(unit) else { continue };
                let is_mine = human == Some(owner);
                if !is_mine && !c.target_visible(unit) {
                    continue;
                }
                match unit {
                    PursuitTarget::Army(_) if !embarked => {
                        if is_mine {
                            let a = if sel_units.len() > 1 { 95 } else { 150 };
                            paint_fire_contour(owner, lat, lon, Stroke::new(1.35_f32, rgba(242, 184, 92, a)), false);
                        } else {
                            paint_fire_contour(owner, lat, lon, Stroke::new(1.5_f32, rgba(235, 92, 74, 175)), true);
                            drawn_enemies.push(unit);
                        }
                    }
                    PursuitTarget::Fleet(_) => {
                        let eng_km = c.fleet_engage_km(owner);
                        if is_mine {
                            let a = if sel_units.len() > 1 { 95 } else { 150 };
                            paint_geo_ring(lat, lon, eng_km, Stroke::new(1.35_f32, rgba(242, 184, 92, a)), false);
                        } else {
                            paint_geo_ring(lat, lon, eng_km, Stroke::new(1.5_f32, rgba(235, 92, 74, 175)), true);
                            drawn_enemies.push(unit);
                        }
                    }
                    _ => {}
                }
                if is_mine {
                    match unit {
                        PursuitTarget::Army(id) if !embarked => own_land_sel.push((id, owner, lat, lon)),
                        PursuitTarget::Army(_) | PursuitTarget::Fleet(_) => own_sea_sel.push((owner, lat, lon)),
                        PursuitTarget::Scout(_) => {}
                    }
                }
            }

            // Nearby visible enemy land armies (and live golden Flank zone when pinned by another friendly corps).
            if let Some(&(_, me, _, _)) = own_land_sel.first() {
                for ea in c.armies.iter().filter(|a| !a.embarked && c.are_at_war(me, a.owner)) {
                    let target = PursuitTarget::Army(ea.id);
                    if !c.target_visible(target) {
                        continue;
                    }
                    let near = own_land_sel
                        .iter()
                        .any(|&(_, _, sl, so)| great_circle_km(sl, so, ea.lat, ea.lon) <= 500.0);
                    if !near {
                        continue;
                    }
                    if !drawn_enemies.contains(&target) {
                        paint_fire_contour(ea.owner, ea.lat, ea.lon, Stroke::new(1.3_f32, rgba(235, 92, 74, 145)), true);
                        drawn_enemies.push(target);
                    }
                    // Highlight the >=100° rear/flank arc whenever another friendly corps is already pinning `ea`.
                    let mut pinner_dirs: Vec<(f32, f32)> = Vec::new();
                    for fa in c.armies.iter().filter(|a| {
                        !a.embarked
                            && !a.is_routing()
                            && c.is_friendly(me, a.owner)
                            && !own_land_sel.iter().any(|&(sid, ..)| sid == a.id)
                    }) {
                        if c.army_can_fire_at(fa.owner, fa.lat, fa.lon, ea.lat, ea.lon) {
                            let mut dlon = fa.lon - ea.lon;
                            if dlon > std::f32::consts::PI {
                                dlon -= std::f32::consts::TAU;
                            } else if dlon < -std::f32::consts::PI {
                                dlon += std::f32::consts::TAU;
                            }
                            let (x, y) = (dlon * ea.lat.cos(), fa.lat - ea.lat);
                            let len = x.hypot(y);
                            if len > 1e-3 {
                                pinner_dirs.push((x / len, y / len));
                            }
                        }
                    }
                    if !pinner_dirs.is_empty() && !ea.flanked {
                        let n = 72usize;
                        let mut arc_mid: Option<Pos2> = None;
                        let mut best_rear_dot = 1.0f32;
                        let pts: Vec<(Option<Pos2>, bool)> = (0..=n)
                            .map(|k| {
                                let b = (k % n) as f32 / n as f32 * std::f32::consts::TAU;
                                let (bx, by) = (b.sin(), b.cos());
                                let is_flank = pinner_dirs
                                    .iter()
                                    .any(|&(px, py)| px * bx + py * by <= -0.17);
                                let r = c.fire_horizon_distance_km(me, ea.lat, ea.lon, b);
                                let (la, lo) = destination(ea.lat, ea.lon, b, r);
                                let sp = self.screen_with(&proj, la, lo);
                                if is_flank {
                                    let min_dot = pinner_dirs
                                        .iter()
                                        .map(|&(px, py)| px * bx + py * by)
                                        .fold(1.0_f32, f32::min);
                                    if min_dot < best_rear_dot {
                                        best_rear_dot = min_dot;
                                        arc_mid = sp;
                                    }
                                }
                                (sp, is_flank)
                            })
                            .collect();
                        let glow = rgba(255, 212, 92, 220);
                        let halo = Color32::from_black_alpha(150);
                        for k in 0..n {
                            if pts[k].1 && pts[k + 1].1 {
                                if let (Some(a), Some(b)) = (pts[k].0, pts[k + 1].0) {
                                    painter.line_segment([a, b], Stroke::new(4.2_f32, halo));
                                    painter.line_segment([a, b], Stroke::new(2.2_f32, glow));
                                }
                            }
                        }
                        if let Some(mp) = arc_mid {
                            let tag = "Flank zone";
                            let w = painter.layout_no_wrap(tag.into(), font_bold(9.5 * badge_s), glow).size().x;
                            halo_text(painter, mp + egui::vec2(-w * 0.5, -14.0), tag, font_bold(9.5 * badge_s), glow, 200);
                        }
                    }
                }
            }

            // Nearby visible enemy fleets when commanding a fleet or embarked troop convoy.
            if let Some(&(me, _, _)) = own_sea_sel.first() {
                for ef in c.fleets.iter().filter(|f| c.are_at_war(me, f.owner)) {
                    let target = PursuitTarget::Fleet(ef.id);
                    if !c.target_visible(target) || drawn_enemies.contains(&target) {
                        continue;
                    }
                    let near = own_sea_sel
                        .iter()
                        .any(|&(_, sl, so)| great_circle_km(sl, so, ef.lat, ef.lon) <= 700.0);
                    if near {
                        let e_km = c.fleet_engage_km(ef.owner);
                        paint_geo_ring(ef.lat, ef.lon, e_km, Stroke::new(1.3_f32, rgba(235, 92, 74, 145)), true);
                        drawn_enemies.push(target);
                    }
                }
            }
        }

        // Pass 2d: River crossing markers along selected army route(s) (amber diamond = unbridged ford, brass dot = bridge).
        for unit in self.selection.units().into_iter().take(4) {
            let PursuitTarget::Army(aid) = unit else { continue };
            let Some(a) = c.army(aid) else { continue };
            if a.waypoints.is_empty() || (human != Some(a.owner) && !c.is_visible_to_player(a.lat, a.lon)) {
                continue;
            }
            self.with_cached_route_crossings(a, |xings| {
                for x in xings {
                    let Some(sp) = self.screen_with(&proj, x.lat, x.lon) else { continue };
                    if x.bridged {
                        painter.circle_filled(sp, 3.6 * badge_s, Color32::from_rgba_unmultiplied(150, 215, 165, 220));
                        painter.circle_stroke(sp, 3.6 * badge_s, Stroke::new(1.0_f32, Color32::from_black_alpha(190)));
                    } else {
                        let r = 5.2 * badge_s;
                        let dia = vec![
                            sp + egui::vec2(0.0, -r),
                            sp + egui::vec2(r, 0.0),
                            sp + egui::vec2(0.0, r),
                            sp + egui::vec2(-r, 0.0),
                        ];
                        painter.add(egui::Shape::convex_polygon(
                            dia,
                            Color32::from_rgba_unmultiplied(235, 155, 55, 225),
                            Stroke::new(1.2_f32, Color32::from_rgb(45, 22, 10)),
                        ));
                    }
                }
            });
        }

        // Pass 2d-ii: Numbered multi-waypoint pins & route ETA day badges for selected own units
        // (lets commanders coordinate timed pincers directly on the globe).
        for unit in self.selection.units().into_iter().take(6) {
            let Some((owner, stops, dest)) = (match unit {
                PursuitTarget::Army(id) => c
                    .army(id)
                    .map(|a| (a.owner, a.queued_stops.as_slice(), a.waypoints.last().map(|w| (w.0, w.1)))),
                PursuitTarget::Fleet(id) => c
                    .fleet(id)
                    .map(|f| (f.owner, f.queued_stops.as_slice(), f.waypoints.last().copied())),
                PursuitTarget::Scout(id) => c
                    .scout(id)
                    .map(|s| (s.owner, s.queued_stops.as_slice(), s.waypoints.last().map(|w| (w.0, w.1)))),
            }) else {
                continue;
            };
            if human != Some(owner) {
                continue;
            }
            let Some((dlat, dlon)) = dest else { continue };
            if stops.len() > 1 {
                for (idx, &(slat, slon)) in stops.iter().enumerate() {
                    let Some(sp) = self.screen_with(&proj, slat, slon) else { continue };
                    let r = 6.2 * badge_s;
                    painter.circle_filled(sp, r, Color32::from_rgba_unmultiplied(32, 26, 18, 225));
                    painter.circle_stroke(sp, r, Stroke::new(1.4_f32, rgba(242, 198, 108, 235)));
                    painter.text(
                        sp,
                        Align2::CENTER_CENTER,
                        format!("{}", idx + 1),
                        font_bold(8.5 * badge_s),
                        rgba(255, 236, 186, 255),
                    );
                }
            } else if let Some(sp) = self.screen_with(&proj, dlat, dlon) {
                painter.circle_filled(sp, 3.2 * badge_s, rgba(242, 198, 108, 225));
                painter.circle_stroke(sp, 3.2 * badge_s, Stroke::new(1.0_f32, Color32::from_black_alpha(190)));
            }
            if let Some((_, eta_days)) = c.estimate_route_days(&self.world, unit) {
                if let Some(sp) = self.screen_with(&proj, dlat, dlon) {
                    let tag = format!("~{eta_days:.1}d");
                    let col = rgba(255, 234, 178, 240);
                    let w = painter.layout_no_wrap(tag.clone(), font_bold(9.5 * badge_s), col).size().x;
                    halo_text(
                        painter,
                        sp + egui::vec2(-w * 0.5, 9.0 * badge_s),
                        &tag,
                        font_bold(9.5 * badge_s),
                        col,
                        215,
                    );
                }
            }
        }

        // Pass 3: Fanned unit badges (leader lines first, then non-selected units, then selected unit on top).
        let mut occupied: Vec<Rect> = Vec::new();
        for b in badges {
            if b.fanned {
                painter.line_segment(
                    [b.anchor, b.pos],
                    Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(230, 236, 248, 125)),
                );
                painter.circle_filled(b.anchor, 2.2, Color32::from_rgba_unmultiplied(245, 248, 255, 190));
            }
            occupied.push(Rect::from_center_size(b.pos, egui::vec2(34.0, 26.0)));
        }

        let box_rect = self.box_select.map(|(a, b)| Rect::from_two_pos(a, b));
        for selected_pass in [false, true] {
            for b in badges {
                let is_sel = self.selection.is_unit_selected(b.unit);
                let in_box = box_rect.is_some_and(|r| human == Some(b.owner) && (r.contains(b.pos) || r.contains(b.anchor)));
                if (is_sel || in_box) != selected_pass {
                    continue;
                }
                let sp = b.pos;
                if b.kind == UnitKind::Scout {
                    let Some(sc) = c.scout(b.id) else { continue };
                    let col = c32(c.polities[sc.owner].color, 1.0);
                    let diamond = vec![
                        sp + egui::vec2(0.0, -11.5) * badge_s,
                        sp + egui::vec2(11.0, 0.0) * badge_s,
                        sp + egui::vec2(0.0, 11.5) * badge_s,
                        sp + egui::vec2(-11.0, 0.0) * badge_s,
                    ];
                    plate(diamond, col, Stroke::new(1.5_f32, Color32::from_rgb(247, 240, 224)));
                    painter.text(sp, Align2::CENTER_CENTER, icon::BINOCULARS, font_icon(11.0 * badge_s), text_on(col));
                    if sc.embarked {
                        painter.line_segment([sp + egui::vec2(-8.0, 13.5), sp + egui::vec2(8.0, 13.5)], Stroke::new(2.0_f32, Color32::from_rgb(90, 150, 220)));
                    }
                    if sc.health < 99.5 {
                        let w = 18.0;
                        let bar = Rect::from_min_size(sp + egui::vec2(-w * 0.5, 15.5), egui::vec2(w, 2.5));
                        painter.rect_filled(bar, 1.0, Color32::from_black_alpha(160));
                        let frac = (sc.health / 100.0).clamp(0.0, 1.0);
                        painter.rect_filled(Rect::from_min_size(bar.min, egui::vec2(w * frac, 2.5)), 1.0, health_color(frac));
                    }
                    if sc.harried {
                        painter.circle_stroke(sp, 14.0 + 2.0 * (t_anim * 9.0).sin(), Stroke::new(1.6_f32, Color32::from_rgb(255, 90, 70)));
                    }
                    if is_sel {
                        ring(sp, 16.0, false);
                    } else if in_box {
                        ring(sp, 16.0, true);
                    }
                } else if b.kind == UnitKind::Army {
                    let Some(a) = c.army(b.id) else { continue };
                    let col = c32(c.polities[a.owner].color, 1.0);
                    let w = 12.0 * badge_s;
                    let shield = vec![
                        sp + egui::vec2(-w, -9.0 * badge_s),
                        sp + egui::vec2(w, -9.0 * badge_s),
                        sp + egui::vec2(w, 2.0 * badge_s),
                        sp + egui::vec2(0.0, 10.0 * badge_s),
                        sp + egui::vec2(-w, 2.0 * badge_s),
                    ];
                    let stroke_col = if let Some(m) = a.muster {
                        if m.stalled {
                            BAD
                        } else if m.paused {
                            TEXT_DIM
                        } else {
                            WARN
                        }
                    } else {
                        supply_rim(&a.supply)
                    };
                    plate(shield, col, Stroke::new(1.6_f32, stroke_col));
                    painter.text(
                        sp + egui::vec2(0.0, -2.0 * badge_s),
                        Align2::CENTER_CENTER,
                        fmt_men(a.men_k),
                        font_bold(10.0 * badge_s),
                        text_on(col),
                    );
                    if let Some(m) = a.muster {
                        let arc_col = if m.stalled { BAD } else if m.paused { TEXT_DIM } else { WARN };
                        // Still in training: the ring fills as men arrive.
                        painter.circle_stroke(sp, 15.5 * badge_s, Stroke::new(3.4_f32, Color32::from_black_alpha(120)));
                        draw_progress_arc(sp, 15.5 * badge_s, a.muster_progress(), arc_col, 2.2);
                    }
                    if a.embarked {
                        let hull = vec![
                            sp + egui::vec2(-14.0, 11.0),
                            sp + egui::vec2(14.0, 11.0),
                            sp + egui::vec2(9.0, 17.0),
                            sp + egui::vec2(-9.0, 17.0),
                        ];
                        painter.add(egui::Shape::convex_polygon(
                            hull,
                            Color32::from_rgb(70, 120, 190),
                            Stroke::new(1.0_f32, Color32::WHITE),
                        ));
                    }
                    if !a.embarked && a.entrenchment >= 0.15 {
                        let alpha = (110.0 + 145.0 * a.entrenchment.clamp(0.0, 1.0)) as u8;
                        let trench_col = Color32::from_rgba_unmultiplied(228, 198, 128, alpha);
                        let lip = vec![
                            sp + egui::vec2(-14.5, 4.5),
                            sp + egui::vec2(-10.0, 11.5),
                            sp + egui::vec2(0.0, 14.0),
                            sp + egui::vec2(10.0, 11.5),
                            sp + egui::vec2(14.5, 4.5),
                        ];
                        painter.add(egui::Shape::line(lip, Stroke::new(1.8_f32, trench_col)));
                        if a.entrenchment >= 0.70 {
                            let outer = vec![
                                sp + egui::vec2(-12.0, 13.0),
                                sp + egui::vec2(0.0, 17.0),
                                sp + egui::vec2(12.0, 13.0),
                            ];
                            painter.add(egui::Shape::line(outer, Stroke::new(1.3_f32, trench_col)));
                        }
                    }
                    if a.is_routing() {
                        let w = painter.layout_no_wrap("Routed".into(), font_bold(10.5 * badge_s), BAD).size().x;
                        halo_text(painter, sp + egui::vec2(-w * 0.5, -30.0), "Routed", font_bold(10.5 * badge_s), BAD, 200);
                    }
                    if a.in_combat {
                        painter.circle_stroke(
                            sp,
                            15.0 + 2.0 * (t_anim * 8.0).sin(),
                            Stroke::new(1.6_f32, Color32::from_rgb(255, 150, 60)),
                        );
                        if a.flanked && !a.is_routing() {
                            let w = painter.layout_no_wrap("Flanked".into(), font_bold(9.5 * badge_s), BAD).size().x;
                            halo_text(painter, sp + egui::vec2(-w * 0.5, -28.0), "Flanked", font_bold(9.5 * badge_s), BAD, 200);
                        } else if a.outranged && !a.is_routing() {
                            let w = painter.layout_no_wrap("Outranged".into(), font_bold(9.2 * badge_s), WARN).size().x;
                            halo_text(painter, sp + egui::vec2(-w * 0.5, -28.0), "Outranged", font_bold(9.2 * badge_s), WARN, 200);
                        }
                    }
                    if a.landing_penalty_days > 0.0 {
                        painter.circle_stroke(
                            sp,
                            14.0,
                            Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(255, 210, 120, 200)),
                        );
                    }
                    if a.fording_days > 0.0 {
                        let pulse_r = 13.5 + 1.5 * (t_anim * 5.0).sin();
                        painter.circle_stroke(
                            sp,
                            pulse_r,
                            Stroke::new(1.6_f32, Color32::from_rgba_unmultiplied(95, 185, 245, 220)),
                        );
                        if !a.is_routing() {
                            let w = painter.layout_no_wrap("Fording".into(), font_bold(9.5 * badge_s), WARN).size().x;
                            halo_text(painter, sp + egui::vec2(-w * 0.5, -27.0), "Fording", font_bold(9.5 * badge_s), WARN, 190);
                        }
                    }
                    if is_sel {
                        ring(sp, 17.0, false);
                    } else if in_box {
                        ring(sp, 17.0, true);
                    }
                    if human == Some(a.owner) {
                        paint_posture_icon(painter, sp + egui::vec2(11.5, -9.0), 6.2, a.posture, true);
                    }
                } else {
                    let Some(f) = c.fleet(b.id) else { continue };
                    let col = c32(c.polities[f.owner].color, 1.0);
                    let hull = vec![
                        sp + egui::vec2(-13.0, -5.0) * badge_s,
                        sp + egui::vec2(13.0, -5.0) * badge_s,
                        sp + egui::vec2(8.0, 6.0) * badge_s,
                        sp + egui::vec2(-8.0, 6.0) * badge_s,
                    ];
                    // Two sails above the hull, so a squadron reads as a ship at a glance.
                    let sail = supply_rim(&f.supply);
                    for (x, w, h) in [(-0.8, -7.5, 7.5), (0.8, 6.5, 10.0)] {
                        let foot = sp + egui::vec2(x, -6.2) * badge_s;
                        plate(
                            vec![foot, foot + egui::vec2(0.0, -h) * badge_s, foot + egui::vec2(w, 0.0) * badge_s],
                            sail,
                            Stroke::new(0.6_f32, Color32::from_black_alpha(120)),
                        );
                    }
                    plate(hull, col, Stroke::new(1.5_f32, sail));
                    painter.text(
                        sp + egui::vec2(0.0, 0.5 * badge_s),
                        Align2::CENTER_CENTER,
                        format!("{:.0}", f.strength),
                        font_bold(9.5 * badge_s),
                        text_on(col),
                    );
                    if f.in_combat {
                        painter.circle_stroke(
                            sp,
                            16.0 + 2.0 * (t_anim * 8.0).sin(),
                            Stroke::new(1.5_f32, Color32::from_rgb(120, 220, 255)),
                        );
                        if f.outranged {
                            let w = painter.layout_no_wrap("Outranged".into(), font_bold(9.2 * badge_s), WARN).size().x;
                            halo_text(painter, sp + egui::vec2(-w * 0.5, -28.0), "Outranged", font_bold(9.2 * badge_s), WARN, 200);
                        }
                    }
                    if is_sel {
                        ring(sp, 18.0, false);
                    } else if in_box {
                        ring(sp, 18.0, true);
                    }
                    if human == Some(f.owner) {
                        paint_posture_icon(painter, sp + egui::vec2(12.5, -8.5), 6.2, f.posture, true);
                    }
                }
            }
        }

        // Pass 3b: Pursuit reticles and rally-merge markers for selected unit(s).
        let mut drawn_quarries: Vec<PursuitTarget> = Vec::new();
        for unit in self.selection.units() {
            if let Some(quarry) = c.pursuit_of(unit) {
                if !drawn_quarries.contains(&quarry) && c.target_visible(quarry) {
                    drawn_quarries.push(quarry);
                    let at = badges.iter().find(|b| b.unit == quarry).map(|b| b.pos).or_else(|| {
                        c.target_info(quarry).and_then(|(_, la, lo, _, _)| self.screen(la, lo, rect))
                    });
                    if let Some(sp) = at {
                        let pulse = 0.5 + 0.5 * (t_anim * 5.0).sin();
                        let r = 19.0 + 3.0 * pulse;
                        let col = Color32::from_rgba_unmultiplied(255, 120, 70, (170.0 + 70.0 * pulse) as u8);
                        painter.circle_stroke(sp, r, Stroke::new(1.8_f32, col));
                        for k in 0..4 {
                            let a = k as f32 * std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_4;
                            let d = egui::vec2(a.cos(), a.sin());
                            painter.line_segment([sp + d * (r - 5.0), sp + d * (r + 5.0)], Stroke::new(2.0_f32, col));
                        }
                    }
                }
            }
            if let PursuitTarget::Army(id) = unit {
                if let Some(tid) = c.army(id).and_then(|a| a.merge_into) {
                    let from = badges.iter().find(|b| b.unit == unit).map(|b| b.pos);
                    let to = badges.iter().find(|b| b.unit == PursuitTarget::Army(tid)).map(|b| b.pos);
                    if let (Some(a), Some(b)) = (from, to) {
                        let col = Color32::from_rgba_unmultiplied(120, 230, 225, 175);
                        painter.line_segment([a, b], Stroke::new(1.5_f32, col));
                        painter.circle_stroke(b, 20.0, Stroke::new(1.5_f32, col));
                    }
                }
            }
        }

        // Pass 3c: Allied War Target beacon + Guided Tutorial compass beacon on the globe.
        if let Some((la, lo, _, label)) = self.guided_beacon_coords() {
            if let Some(sp) = self.screen(la, lo, rect) {
                let pulse = 0.5 + 0.5 * (t_anim * 3.8).sin();
                let r = 16.0 + 5.0 * pulse;
                let col = with_alpha(BRASS_BRIGHT, (165.0 + 85.0 * pulse) as u8);
                // A dark casing keeps the brass legible on pale farmland.
                painter.circle_stroke(sp, r, Stroke::new(5.0_f32, Color32::from_black_alpha(150)));
                painter.circle_stroke(sp, r, Stroke::new(2.0_f32, col));
                painter.circle_stroke(sp, r + 5.0, Stroke::new(1.0_f32, with_alpha(BRASS, (90.0 + 60.0 * pulse) as u8)));
                for k in 0..4 {
                    let a = k as f32 * std::f32::consts::FRAC_PI_2;
                    let d = egui::vec2(a.cos(), a.sin());
                    painter.line_segment([sp + d * (r - 4.0), sp + d * (r + 4.0)], Stroke::new(1.6_f32, col));
                }
                let tag = format!("Guide: {label}");
                let g = painter.layout_no_wrap(tag.clone(), font_bold(10.5 * map_s), col).size();
                halo_text(painter, sp + egui::vec2(-g.x * 0.5, r + 6.0), &tag, font_bold(10.5 * map_s), BRASS_BRIGHT, 210);
            }
        }
        if let Some(wt) = human.and_then(|m| c.war_target_of(m)) {
            if let Some(sp) = self.screen(wt.lat, wt.lon, rect) {
                let pulse = 0.5 + 0.5 * (t_anim * 4.5).sin();
                let r = 18.0 + 4.0 * pulse;
                let col = Color32::from_rgba_unmultiplied(245, 200, 90, (185.0 + 60.0 * pulse) as u8);
                painter.circle_stroke(sp, r, Stroke::new(2.0_f32, col));
                painter.circle_stroke(sp, r + 4.5, Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(245, 95, 85, 180)));
                let label = format!("Target: {}", wt.label);
                let g = painter.layout_no_wrap(label.clone(), font_bold(10.5 * map_s), col).size();
                halo_text(painter, sp + egui::vec2(-g.x * 0.5, -r - 6.0 - g.y), &label, font_bold(10.5 * map_s), col, 200);
            }
        }

        // Pass 4: High-visibility siege / contested overlays on top of units so nothing hides attack status.
        for (sp, atk) in active_sites {
            match atk {
                SiteAttackStatus::UnderSiege {
                    attacker,
                    progress,
                    rate,
                    ..
                } => {
                    let frac = (progress / CAPTURE_DAYS).clamp(0.0, 1.0);
                    let att_col = c32(lighten(c.polities[attacker].color, 0.35), 1.0);
                    let pulse = 0.5 + 0.5 * (t_anim * 6.0).sin();
                    painter.circle_stroke(sp, 13.5, Stroke::new(4.0_f32, Color32::from_rgba_unmultiplied(10, 12, 18, 210)));
                    siege_ring_colored(painter, sp, 13.5, frac.max(0.06), att_col);
                    painter.circle_stroke(
                        sp,
                        16.5 + 2.0 * pulse,
                        Stroke::new(1.3_f32, Color32::from_rgba_unmultiplied(255, 130, 70, 180)),
                    );

                    // Compact siege pill directly above the site.
                    let tag = if rate > 1.5 {
                        format!("Siege {:.0}% ×3", frac * 100.0)
                    } else {
                        format!("Siege {:.0}%", frac * 100.0)
                    };
                    let galley = painter.layout_no_wrap(tag, font_bold(10.0 * map_s), Color32::WHITE);
                    let pill_w = galley.size().x.max(52.0) + 10.0;
                    let pill_h = galley.size().y + 7.0;
                    let pill = Rect::from_center_size(sp + egui::vec2(0.0, -24.0), egui::vec2(pill_w, pill_h));
                    painter.rect_filled(pill, 4.0, Color32::from_rgba_unmultiplied(14, 14, 22, 230));
                    painter.rect_stroke(pill, 4.0, Stroke::new(1.0_f32, att_col));
                    painter.galley(
                        egui::pos2(pill.center().x - galley.size().x * 0.5, pill.top() + 2.0),
                        galley,
                        Color32::WHITE,
                    );
                    let bar = Rect::from_min_max(
                        egui::pos2(pill.left() + 4.0, pill.bottom() - 4.0),
                        egui::pos2(pill.right() - 4.0, pill.bottom() - 1.5),
                    );
                    painter.rect_filled(bar, 1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 45));
                    let fill = Rect::from_min_max(
                        bar.min,
                        egui::pos2(bar.left() + bar.width() * frac, bar.bottom()),
                    );
                    painter.rect_filled(fill, 1.0, att_col);
                    occupied.push(pill.expand(2.0));
                }
                SiteAttackStatus::Contested {
                    attackers,
                    defenders,
                    ..
                } => {
                    let pulse = 0.5 + 0.5 * (t_anim * 7.0).sin();
                    painter.circle_stroke(
                        sp,
                        13.5 + 1.8 * pulse,
                        Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(255, 200, 75, 220)),
                    );
                    let tag = format!("Contested, {attackers} v {defenders}");
                    let galley = painter.layout_no_wrap(tag, font_bold(9.5 * map_s), WARN);
                    let pill = Rect::from_center_size(
                        sp + egui::vec2(0.0, -23.0),
                        galley.size() + egui::vec2(8.0, 4.0),
                    );
                    painter.rect_filled(pill, 4.0, Color32::from_rgba_unmultiplied(16, 14, 20, 220));
                    painter.rect_stroke(pill, 4.0, Stroke::new(1.0_f32, WARN));
                    painter.galley(pill.min + egui::vec2(4.0, 2.0), galley, WARN);
                    occupied.push(pill.expand(2.0));
                }
                SiteAttackStatus::Calm => {}
            }
        }

        // Pass 5: Priority-ordered, collision-avoiding city and port labels.
        struct PendingLabel<'a> {
            priority: u8,
            anchor: Pos2,
            text: &'a str,
            font: FontId,
            color: Color32,
            must_draw: bool,
        }
        let mut labels: Vec<PendingLabel<'_>> = Vec::new();
        for ci in &c.cities {
            let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) else { continue };
            let under_atk = !fogged(ci.owner, ci.lat, ci.lon)
                && !matches!(self.site_attack_status(ci.owner, ci.lat, ci.lon, ci.siege, ci.siege_by), SiteAttackStatus::Calm);
            let sel = self.selection == Selection::City(ci.id);
            if !(zoomed || ci.is_capital || sel || under_atk) {
                continue;
            }
            let priority = if sel || under_atk {
                0
            } else if ci.is_capital {
                1
            } else {
                2
            };
            labels.push(PendingLabel {
                priority,
                anchor: sp,
                text: &ci.name,
                font: if ci.is_capital { font_bold(12.6 * map_s) } else { font(11.2 * map_s) },
                color: if ci.is_port() {
                    Color32::from_rgb(212, 236, 255)
                } else {
                    Color32::from_rgb(246, 240, 226)
                },
                must_draw: priority <= 1,
            });
        }
        labels.sort_by_key(|l| l.priority);
        // Build modes pin a verdict above each of the player's cities; keep names clear of it.
        if human.is_some() && matches!(self.tool, Tool::RaiseArmy | Tool::BuildFleet | Tool::RaiseScout) {
            for ci in c.cities.iter().filter(|ci| human == Some(ci.owner)) {
                if let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) {
                    occupied.push(Rect::from_center_size(sp + egui::vec2(0.0, -21.0), egui::vec2(84.0, 18.0) * map_s));
                }
            }
        }

        for lbl in labels {
            let sz = painter.layout_no_wrap(lbl.text.to_string(), lbl.font.clone(), lbl.color).size();
            let candidates = [
                egui::pos2(lbl.anchor.x + 10.0, lbl.anchor.y - sz.y - 4.0), // NE
                egui::pos2(lbl.anchor.x + 10.0, lbl.anchor.y + 6.0),        // SE
                egui::pos2(lbl.anchor.x - sz.x - 10.0, lbl.anchor.y - sz.y - 4.0), // NW
                egui::pos2(lbl.anchor.x - sz.x - 10.0, lbl.anchor.y + 6.0), // SW
            ];
            let mut chosen: Option<Rect> = None;
            let mut best_fallback: Option<(f32, Rect)> = None;
            for min in candidates {
                let r = Rect::from_min_size(min, sz).expand(1.5);
                let overlap: f32 = occupied
                    .iter()
                    .map(|o| {
                        let ix = r.intersect(*o);
                        if ix.is_positive() { ix.width() * ix.height() } else { 0.0 }
                    })
                    .sum();
                if overlap == 0.0 {
                    chosen = Some(r);
                    break;
                }
                if best_fallback.map_or(true, |(best, _)| overlap < best) {
                    best_fallback = Some((overlap, r));
                }
            }
            let final_rect = chosen.or_else(|| if lbl.must_draw { best_fallback.map(|(_, r)| r) } else { None });
            if let Some(r) = final_rect {
                let pos = r.min + egui::vec2(1.5, 1.5);
                halo_text(painter, pos, lbl.text, lbl.font, lbl.color, 125);
                occupied.push(r);
            }
        }

        // Pass 6: Per-mode on-map affordance pills over player cities (Raise Army size, Fleet shipyard, Scout, Road targets).
        if let Some(me) = human {
            if !c.awaiting_capital && self.tool != Tool::Command && self.tool != Tool::FoundCity {
                let pill_font = font_bold(10.5 * map_s);
                let accent = self.tool.accent();
                let pulse = 0.5 + 0.5 * (t_anim * 4.0).sin();
                let draw_city_pill = |sp: Pos2, text: String, fg: Color32, border: Color32, ring: bool| {
                    if ring {
                        painter.circle_stroke(
                            sp,
                            13.0 + 2.5 * pulse,
                            Stroke::new(1.8_f32, Color32::from_rgba_unmultiplied(border.r(), border.g(), border.b(), 195)),
                        );
                    }
                    let g = painter.layout_no_wrap(text, pill_font.clone(), fg);
                    let sz = g.size() + egui::vec2(10.0, 4.0);
                    let r = Rect::from_center_size(sp + egui::vec2(0.0, -21.0), sz);
                    painter.rect_filled(r, 4.0, Color32::from_rgba_unmultiplied(10, 14, 22, 225));
                    painter.rect_stroke(r, 4.0, Stroke::new(1.2_f32, border));
                    painter.galley(r.min + egui::vec2(5.0, 2.0), g, Color32::WHITE);
                };
                match self.tool {
                    Tool::RaiseArmy => {
                        for ci in c.cities.iter().filter(|ci| ci.owner == me && !ci.is_under_construction()) {
                            let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) else { continue };
                            if let Some(ma) = c.city_active_muster(ci.id) {
                                let m = ma.muster.unwrap();
                                let glyph = if m.paused { icon::PAUSE } else if m.stalled { icon::WARNING } else { icon::HOURGLASS };
                                let col = if m.stalled { BAD } else if m.paused { TEXT_DIM } else { WARN };
                                draw_city_pill(
                                    sp,
                                    iconed(glyph, format!("{} of {}", fmt_men(ma.men_k), fmt_men(m.target_men_k))),
                                    col,
                                    col,
                                    true,
                                );
                            } else if ci.siege > 0.0 {
                                draw_city_pill(sp, "Siege".into(), BAD, BAD, false);
                            } else if let Some((raise_k, _)) = c.city_raiseable_army_k(&self.snapshot, me, ci.id) {
                                if raise_k >= MIN_ARMY_LEVY_K {
                                    let rich = raise_k >= TARGET_ARMY_LEVY_K * 0.85;
                                    let col = if rich { GOOD } else { accent };
                                    draw_city_pill(sp, iconed(icon::SWORD, format!("up to {}", fmt_men(raise_k))), col, col, true);
                                } else {
                                    draw_city_pill(
                                        sp,
                                        format!("only {}", fmt_men(raise_k)),
                                        TEXT_DIM,
                                        EDGE_DIM,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                    Tool::BuildFleet => {
                        for ci in c.cities.iter().filter(|ci| ci.owner == me && !ci.is_under_construction() && ci.is_port()) {
                            let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) else { continue };
                            let h = ci.harbour.as_ref().unwrap();
                            let sailors = c.basin_manpower(&self.snapshot, me, ci.lat, ci.lon, SAILOR_RADIUS_KM).available_k;
                            if h.blockade >= 0.55 {
                                draw_city_pill(sp, iconed(icon::ANCHOR, "Blockaded"), BAD, BAD, false);
                            } else if h.shipyard_cooldown > 0.0 {
                                draw_city_pill(sp, iconed(icon::ANCHOR, format!("Busy {:.0} days", h.shipyard_cooldown.ceil())), WARN, WARN, false);
                            } else if sailors < FLEET_CREW_K {
                                draw_city_pill(sp, iconed(icon::ANCHOR, format!("only {} sailors", fmt_men(sailors))), TEXT_DIM, EDGE_DIM, false);
                            } else {
                                draw_city_pill(sp, iconed(icon::ANCHOR, "Ready"), accent, accent, true);
                            }
                        }
                    }
                    Tool::RaiseScout => {
                        for ci in c.cities.iter().filter(|ci| ci.owner == me && !ci.is_under_construction()) {
                            let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) else { continue };
                            let avail = c.basin_manpower(&self.snapshot, me, ci.lat, ci.lon, LEVY_RADIUS_KM).available_k;
                            if avail >= SCOUT_MEN_K {
                                draw_city_pill(sp, iconed(icon::BINOCULARS, "Ready"), accent, accent, true);
                            } else {
                                draw_city_pill(sp, "no levies".into(), TEXT_DIM, EDGE_DIM, false);
                            }
                        }
                    }
                    Tool::BuildRoad => {
                        if let Some(tier) = c.polity_effects(me).max_road_tier {
                            if let Some(from) = self.hud.road_from {
                                for (to, _, cost, _, is_upg, est_tr) in c.road_candidates_from(&self.world, me, from, tier) {
                                    let SiteRef::City(tid) = to;
                                    let Some(ci) = c.city(tid) else { continue };
                                    let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) else { continue };
                                    let glyph = if is_upg { icon::ARROW_FAT_UP } else { icon::PLUS };
                                    let col = if c.polities[me].treasury >= cost { GOOD } else { TEXT_DIM };
                                    let lbl = if est_tr >= 0.02 {
                                        iconed(glyph, format!("{cost:.0} gold, trade +{est_tr:.2}"))
                                    } else {
                                        iconed(glyph, format!("{cost:.0} gold"))
                                    };
                                    draw_city_pill(sp, lbl, col, col, c.polities[me].treasury >= cost);
                                }
                            } else {
                                for ci in c.cities.iter().filter(|ci| ci.owner == me && !ci.is_under_construction()) {
                                    let Some(sp) = self.screen_with(&proj, ci.lat, ci.lon) else { continue };
                                    painter.circle_stroke(
                                        sp,
                                        12.0 + 2.0 * pulse,
                                        Stroke::new(1.6_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 185)),
                                    );
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn paint_overlays(&self, painter: &egui::Painter, rect: Rect, hover_pos: Option<Pos2>, badges: &[UnitBadge]) {
        // Active marquee selection box.
        if let Some((a, b)) = self.box_select {
            let r = Rect::from_two_pos(a, b);
            painter.rect_filled(r, 2.0, Color32::from_rgba_unmultiplied(120, 210, 255, 36));
            painter.rect_stroke(r, 2.0, Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(150, 230, 255, 220)));
        }
        let ui_s = self.settings.ui_font_scale;
        // Toast and world-building notice stack just above the command dock, on
        // top of every panel, so they never hide a banner or get hidden by one.
        let top = painter.ctx().layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("toast")));
        let dock = self.hud.dock_rect;
        let mut floor = if dock.is_positive() { dock.top() } else { rect.bottom() } - 14.0;
        let mut notice = |glyph: &str, text: String, col: Color32, fade: f32, bar: Option<f32>| {
            let a = |c: Color32| c.gamma_multiply(fade);
            let g = top.layout(text, font_bold(13.0 * ui_s), a(TEXT_HEAD), rect.width() * 0.6);
            let ic = 17.0 * ui_s;
            let size = g.size() + egui::vec2(ic + 34.0, 15.0);
            let r = Rect::from_min_size(egui::pos2(rect.center().x - size.x * 0.5, floor - size.y), size);
            top.rect(r, 9.0, a(CARD_BG), Stroke::new(1.0_f32, a(with_alpha(col, 170))));
            top.text(egui::pos2(r.left() + 13.0 + ic * 0.5, r.center().y), Align2::CENTER_CENTER, glyph, font_icon(ic), a(col));
            top.galley(egui::pos2(r.left() + ic + 21.0, r.center().y - g.size().y * 0.5), g, a(TEXT_HEAD));
            if let Some(f) = bar {
                let b = Rect::from_min_max(egui::pos2(r.left() + 12.0, r.bottom() - 4.5), egui::pos2(r.right() - 12.0, r.bottom() - 2.0));
                paint_meter(&top, b, f, col);
            }
            floor = r.top() - 8.0;
        };
        if let Some((msg, ok, t)) = &self.toast {
            let age = t.elapsed().as_secs_f32();
            if age < 4.0 {
                let fade = (age / 0.15).min((4.0 - age) / 0.5).clamp(0.0, 1.0);
                let (glyph, col) = if *ok { (icon::CHECK_CIRCLE, GOOD) } else { (icon::WARNING_CIRCLE, BAD) };
                notice(glyph, msg.clone(), col, fade, None);
            }
        }
        if self.bloom_left > 0 {
            let total = warmup_substeps(self.era).max(1) as f32;
            let done = 1.0 - self.bloom_left as f32 / total;
            notice(icon::GLOBE_HEMISPHERE_WEST, "Unfurling the world".into(), BRASS, 1.0, Some(done));
        }

        self.paint_threat_rings(painter, rect);

        // Hover tooltip.
        let (Some(pos), Some((lat, lon))) = (hover_pos, self.hover) else { return };
        let w = &self.world;
        let c = &self.campaign;
        let pct = |v: f32| (v / 1.25 * 100.0).clamp(0.0, 100.0);
        let mut tips: Vec<MapTip> = Vec::new();
        let human = self.campaign.live_player();
        let sees = |owner: usize, la: f32, lo: f32| human == Some(owner) || c.is_visible_to_player(la, lo);

        // Show hovered entities (cities, ports, armies, fleets) right at the top of the tooltip!
        let hits = self.hits_at(pos, rect, badges);
        // When commanding own units, show a brass snap ring on a hovered City/Port target.
        if self.tool == Tool::Command && human.is_some() {
            let own_sel: Vec<PursuitTarget> = self
                .selection
                .units()
                .into_iter()
                .filter(|&u| c.target_info(u).is_some_and(|i| human == Some(i.0)))
                .collect();
            let hovering_quarry = hits
                .iter()
                .filter_map(|(_, sel)| sel.unit())
                .any(|t| c.target_info(t).is_some_and(|i| human != Some(i.0)));
            if !own_sel.is_empty() && !hovering_quarry {
                if let Some(site) = self.snap_order_site(pos, rect) {
                    let has_land = own_sel.iter().any(|u| matches!(u, PursuitTarget::Army(_) | PursuitTarget::Scout(_)));
                    if has_land || site.water.is_some() {
                        painter.circle_stroke(site.screen, 13.5, Stroke::new(1.8_f32, BRASS));
                    }
                }
            }
        }
        for (k, (_, sel)) in hits.iter().take(4).enumerate() {
            if k > 0 {
                tips.push(MapTip::Rule);
            }
            let realm = |o: usize| (c.polity_name(o).to_string(), c.polities[o].color);
            match *sel {
                Selection::City(id) => {
                    let Some(ci) = c.city(id) else { continue };
                    let (name, rgb) = realm(ci.owner);
                    let glyph = if ci.is_capital {
                        icon::CROWN
                    } else if ci.is_port() {
                        icon::ANCHOR
                    } else {
                        icon::CASTLE_TURRET
                    };
                    tips.push(MapTip::Title(glyph, ci.name.clone(), name, rgb));
                    let port = if ci.is_port() { ", port" } else { "" };
                    tips.push(MapTip::Row("Size", format!("{:.1}, {}{port}", ci.size, ci.tier_label().to_lowercase()), TEXT_BODY));
                    tips.push(MapTip::Row("Hold", format!("{:.0}%", pct(ci.local_influence)), TEXT_BODY));
                    if let Some(h) = ci.harbour.as_ref().filter(|h| h.blockade > 0.05) {
                        tips.push(MapTip::Row("Blockade", format!("{:.0}%", h.blockade * 100.0), WARN));
                    }
                    if !sees(ci.owner, ci.lat, ci.lon) {
                        tips.push(MapTip::Note("Out of sight".into(), TEXT_DIM));
                        continue;
                    }
                    match self.site_attack_status(ci.owner, ci.lat, ci.lon, ci.siege, ci.siege_by) {
                        SiteAttackStatus::UnderSiege { attacker, progress, rate, .. } => {
                            let mut s = format!("{:.0}% by {}", (progress / CAPTURE_DAYS * 100.0).clamp(0.0, 100.0), c.polity_name(attacker));
                            if rate > 0.0 {
                                s.push_str(&format!(", falls in {:.1} days", ((CAPTURE_DAYS - progress).max(0.0)) / rate));
                            }
                            tips.push(MapTip::Row("Siege", s, BAD));
                        }
                        SiteAttackStatus::Contested { attackers, defenders, lead_attacker } => {
                            let s = format!("{} attacks, {attackers} against {defenders}", c.polity_name(lead_attacker));
                            tips.push(MapTip::Row("Contested", s, WARN));
                        }
                        SiteAttackStatus::Calm => {}
                    }
                }
                Selection::Army(id) => {
                    let Some(a) = c.army(id) else { continue };
                    let (name, rgb) = realm(a.owner);
                    tips.push(MapTip::Title(icon::SWORD, a.name.clone(), name, rgb));
                    tips.push(MapTip::Row("Strength", format!("{} men", fmt_men(a.men_k)), TEXT_BODY));
                    let (status, col) = army_status(a);
                    let mut s = status.to_string();
                    if human == Some(a.owner) {
                        s.push_str(if a.posture == UnitPosture::Hold { ", holding ground" } else { ", will engage" });
                    }
                    tips.push(MapTip::Row("State", s, col));
                    tips.push(MapTip::Row("Supply", a.supply.label().to_lowercase(), supply_color(&a.supply)));
                }
                Selection::Fleet(id) => {
                    let Some(f) = c.fleet(id) else { continue };
                    let (name, rgb) = realm(f.owner);
                    tips.push(MapTip::Title(icon::SAILBOAT, f.name.clone(), name, rgb));
                    tips.push(MapTip::Row("Hull", format!("{:.0}%, {} sailors", f.strength, fmt_men(f.crew_k())), TEXT_BODY));
                    let (status, col) = fleet_status(f);
                    let mut s = status.to_string();
                    if human == Some(f.owner) {
                        s.push_str(if f.posture == UnitPosture::Hold { ", holding station" } else { ", will engage" });
                    }
                    tips.push(MapTip::Row("State", s, col));
                    tips.push(MapTip::Row("Supply", f.supply.label().to_lowercase(), supply_color(&f.supply)));
                }
                Selection::Scout(id) => {
                    let Some(sc) = c.scout(id) else { continue };
                    let (name, rgb) = realm(sc.owner);
                    tips.push(MapTip::Title(icon::BINOCULARS, sc.name.clone(), name, rgb));
                    let (status, col) = scout_status(sc);
                    tips.push(MapTip::Row("State", status.to_string(), col));
                    tips.push(MapTip::Row("Health", format!("{:.0}%", sc.health), health_color(sc.health / 100.0)));
                }
                Selection::Contact(id) => {
                    let Some(g) = c.ghost_contacts().find(|g| g.entity_id == id) else { continue };
                    let (name, rgb) = realm(g.owner);
                    let (glyph, size) = match g.kind {
                        ContactKind::Army => (icon::SWORD, format!("about {} men", fmt_men(g.size_val))),
                        ContactKind::Fleet => (icon::SAILBOAT, format!("hull about {:.0}%", g.size_val)),
                        ContactKind::Scout => (icon::BINOCULARS, "scouts".to_string()),
                    };
                    tips.push(MapTip::Title(glyph, g.name.clone(), name, rgb));
                    tips.push(MapTip::Row("Last seen", format!("{:.0} days ago", g.age_days(c.sim_days).floor()), WARN));
                    tips.push(MapTip::Row("Strength", size, TEXT_BODY));
                }
                Selection::None | Selection::Group(_) => {}
            }
        }
        if hits.len() > 1 {
            tips.push(MapTip::Note(format!("Click again to cycle through {} here", hits.len()), TEXT_DIM));
        }
        if !tips.is_empty() {
            tips.push(MapTip::Rule);
        }

        let wc = w.water_class_at(lat, lon);
        let terrain = match wc {
            WATER_LAND if w.ruggedness_at(lat, lon) > 0.45 || w.elev_at(lat, lon) > 2000.0 => "Mountains",
            WATER_LAND if w.arability_at(lat, lon) < 0.12 => "Barren land",
            WATER_LAND if w.arability_at(lat, lon) > 0.6 => "Fertile land",
            WATER_LAND => "Land",
            WATER_LAKE => "Lake",
            WATER_COASTAL => "Coastal waters",
            WATER_OPEN_OCEAN => "Open ocean",
            WATER_SEA_ICE => "Sea ice",
            WATER_SUEZ | WATER_PANAMA => canal_label(wc, self.campaign.era).unwrap_or("Canal"),
            _ => "?",
        };
        if wc == WATER_LAND {
            let (v, col) = match w.arability_at(lat, lon) {
                a if a < 0.12 => ("barren", BAD),
                a if a < 0.35 => ("poor", WARN),
                a if a < 0.6 => ("fair", TEXT_BODY),
                _ => ("rich", GOOD),
            };
            tips.push(MapTip::Row("Terrain", terrain.to_lowercase(), TEXT_BODY));
            tips.push(MapTip::Row("Soil", format!("{v}, {:.0}% arable", w.arability_at(lat, lon) * 100.0), col));
            tips.push(MapTip::Row("Elevation", format!("{} m", group_digits(w.elev_at(lat, lon) as f64)), TEXT_BODY));
            if let Some((pid, v, r)) = self.snapshot.dominant_land(lat, lon) {
                let mut s = format!("{} {:.0}%", c.polity_name(pid), pct(v));
                if r > 0.05 {
                    s.push_str(&format!(", rival {:.0}%", pct(r)));
                }
                tips.push(MapTip::Row("Influence", s, c32(lighten(c.polities[pid].color, 0.4), 1.0)));
            }
        } else {
            tips.push(MapTip::Row("Waters", terrain.to_lowercase(), TEXT_BODY));
            if let Some((pid, v, _)) = self.snapshot.dominant_sea(lat, lon) {
                let s = format!("{} {:.0}%", c.polity_name(pid), pct(v));
                tips.push(MapTip::Row("Sea control", s, c32(lighten(c.polities[pid].color, 0.4), 1.0)));
            }
        }
        tips.push(MapTip::Row("Position", fmt_latlon(lat, lon, 1), TEXT_DIM));
        if c.fog_active() && !c.is_visible_to_player(lat, lon) {
            tips.push(MapTip::Note("In the fog of war".into(), TEXT_DIM));
        }
        let hint: Option<(String, bool)> = if c.awaiting_capital {
            Some(if w.is_land(lat, lon, self.era) {
                let msg = if c.is_observer() {
                    "Seed the AI powers around here"
                } else {
                    "Found your capital here"
                };
                (msg.into(), true)
            } else {
                ("Pick a spot on land".into(), false)
            })
        } else if let Some(me) = human {
            match self.tool {
                Tool::FoundCity => Some(match c.can_found_city(w, &self.snapshot, me, lat, lon) {
                    Ok(cost) => {
                        let out = c.found_city_outlook(&self.snapshot, me, lat, lon);
                        let pot_tier = natural_frontiers::campaign::city_tier_label(out.target_size);
                        let water = c.coastal_water_for(w, lat, lon);
                        if let Some((wl, wo)) = water {
                            if let Some(wsp) = self.screen(wl, wo, rect) {
                                let cyan = Color32::from_rgb(90, 220, 255);
                                painter.line_segment([pos, wsp], Stroke::new(1.6_f32, cyan));
                                painter.circle_filled(wsp, 4.5, cyan);
                                painter.circle_stroke(pos, 10.0, Stroke::new(1.8_f32, cyan));
                            }
                        } else {
                            painter.circle_stroke(pos, 10.0, Stroke::new(1.8_f32, Tool::FoundCity.accent()));
                        }
                        let kind_lbl = if water.is_some() {
                            "port city"
                        } else {
                            "city"
                        };
                        let note = if let Some((hub, hub_owner)) = out.overshadowed_by {
                            let who = if hub_owner == me {
                                hub
                            } else {
                                format!("{hub} ({})", c.polity_name(hub_owner))
                            };
                            format!("Overshadowed by {who}, it will stop at size {:.1} ({pot_tier})", out.target_size)
                        } else if out.local_share < 0.70 {
                            format!("Shares its farmland, so it will grow to size {:.1} ({pot_tier})", out.target_size)
                        } else {
                            format!("Open farmland: it can grow to size {:.1} ({pot_tier})", out.target_size)
                        };
                        (format!("Found a {kind_lbl} for {cost:.0} gold, ready in {CITY_BUILD_DAYS:.0} days. {note}"), true)
                    }
                    Err(e) => (e.to_string(), false),
                }),
                Tool::RaiseArmy => Some(match c.can_raise_army(w, &self.snapshot, me, lat, lon) {
                    Ok(m) => (
                        format!(
                            "Raise {} men at {} for about {:.0} gold over {:.0} days. {} of {} levies ready nearby ({:.0}%)",
                            fmt_men(m.men_k),
                            m.site,
                            m.cost,
                            m.est_days,
                            fmt_men(m.basin.available_k),
                            fmt_men(m.basin.max_k),
                            m.basin.avg_health * 100.0
                        ),
                        true,
                    ),
                    Err(e) => (e.to_string(), false),
                }),
                Tool::BuildFleet => Some(match c.can_build_fleet(&self.snapshot, me, lat, lon) {
                    Ok(l) => (
                        format!(
                            "Launch a squadron at {}. It takes {FLEET_CREW_K:.0}k of {} sailors nearby",
                            l.port,
                            fmt_men(l.sailors.available_k)
                        ),
                        true,
                    ),
                    Err(e) => (e.to_string(), false),
                }),
                Tool::RaiseScout => Some(match c.can_raise_scout(w, &self.snapshot, me, lat, lon) {
                    Ok(m) => (
                        format!(
                            "Raise scouts at {}. They take {}k of {} levies nearby",
                            m.site,
                            SCOUT_MEN_K,
                            fmt_men(m.basin.available_k)
                        ),
                        true,
                    ),
                    Err(e) => (e.to_string(), false),
                }),
                Tool::BuildRoad => {
                    let tier = c.polity_effects(me).max_road_tier;
                    let Some(tier) = tier else {
                        return;
                    };
                    let eligible = |owner: usize| -> bool {
                        if self.hud.road_from.is_none() {
                            owner == me
                        } else {
                            !c.are_at_war(me, owner)
                        }
                    };
                    let mut nearest: Option<(f32, SiteRef, String)> = None;
                    for ci in c.cities.iter().filter(|ci| !ci.is_under_construction()) {
                        if eligible(ci.owner) {
                            let d = great_circle_km(lat, lon, ci.lat, ci.lon);
                            if d <= 120.0 && nearest.as_ref().map_or(true, |b| d < b.0) {
                                nearest = Some((d, SiteRef::City(ci.id), ci.name.clone()));
                            }
                        }
                    }
                    Some(match (self.hud.road_from, nearest) {
                        (None, Some((_, _, name))) => (format!("Start a {} from {name}", tier.label()), true),
                        (None, None) => ("Click one of your cities to start a road".into(), false),
                        (Some(from), Some((_, to, name))) if from != to => {
                            let d = c
                                .site_info(from)
                                .zip(c.site_info(to))
                                .map_or(0.0, |(a, b)| great_circle_km(a.1, a.2, b.1, b.2));
                            let existing = c.roads.iter().find(|r| r.connects(from, to));
                            let (est_cost, is_upg, est_km, est_days) = if let Some(ex) = existing {
                                let upg = (tier.build_cost(ex.length_km) - ex.tier.build_cost(ex.length_km) * 0.65).max(25.0).round();
                                (upg, true, ex.length_km, tier.upgrade_days(ex.length_km))
                            } else {
                                let ek = d * 1.12;
                                (tier.build_cost(ek), false, ek, tier.build_days(ek))
                            };
                            let est_tr = c.estimate_road_trade_delta(me, from, to, tier, est_km, is_upg);
                            let ok = d <= tier.max_length_km()
                                && c.polities[me].treasury >= est_cost
                                && existing.map_or(true, |ex| ex.is_complete() && ex.tier < tier);
                            (
                                format!("{} to {name}: {d:.0} km, about {est_cost:.0} gold and {est_days:.0} days, trade +{est_tr:.2} a day", tier.label()),
                                ok,
                            )
                        }
                        (Some(_), _) => ("Click a second city: yours, an ally's or a peaceful neighbor's. Esc cancels".into(), true),
                    })
                }
                Tool::Command => None,
            }
        } else {
            None
        };
        // The mode's verdict comes first: it is what the player is aiming at.
        if let Some((h, ok)) = hint {
            tips.insert(0, MapTip::Verdict(h, ok));
            if tips.len() > 1 {
                tips.insert(1, MapTip::Rule);
            }
        }
        if !self.film.as_ref().is_some_and(|f| f.shot.hide.iter().any(|h| h == "tips")) {
            paint_map_tip(painter, pos, rect, ui_s, &tips);
        }
    }
}

/// One line of the globe's hover card.
enum MapTip {
    /// Icon, name, realm and realm color.
    Title(&'static str, String, String, [f32; 3]),
    Row(&'static str, String, Color32),
    Note(String, Color32),
    Verdict(String, bool),
    Rule,
}

/// Lay out and draw the hover card beside the pointer, kept inside `rect`.
fn paint_map_tip(p: &egui::Painter, at: Pos2, rect: Rect, s: f32, tips: &[MapTip]) {
    let wrap = 290.0 * s;
    let (small, body, bold) = (font(10.8 * s), font(12.0 * s), font_bold(12.0 * s));
    let label_w = 74.0 * s;
    let icon_w = 18.0 * s;
    // First pass: galleys and height per line.
    let mut lines = Vec::new();
    let mut w: f32 = 0.0;
    for t in tips {
        let (a, b, h) = match t {
            MapTip::Title(_, name, realm, _) => {
                let a = p.layout_no_wrap(name.clone(), font_bold(13.0 * s), TEXT_HEAD);
                let b = p.layout_no_wrap(realm.clone(), small.clone(), TEXT_DIM);
                w = w.max(icon_w + a.size().x + 8.0 + b.size().x);
                let h = a.size().y;
                (Some(a), Some(b), h)
            }
            MapTip::Row(label, value, col) => {
                let a = p.layout_no_wrap(label.to_string(), small.clone(), TEXT_DIM);
                let b = p.layout(value.clone(), small.clone(), *col, wrap - label_w);
                w = w.max(label_w + b.size().x);
                let h = b.size().y;
                (Some(a), Some(b), h)
            }
            MapTip::Note(text, col) => {
                let a = p.layout(text.clone(), small.clone(), *col, wrap);
                w = w.max(a.size().x);
                let h = a.size().y;
                (Some(a), None, h)
            }
            MapTip::Verdict(text, ok) => {
                let col = if *ok { GOOD } else { BAD };
                let a = p.layout(text.clone(), if *ok { bold.clone() } else { body.clone() }, col, wrap - icon_w);
                w = w.max(icon_w + a.size().x);
                let h = a.size().y;
                (Some(a), None, h)
            }
            MapTip::Rule => (None, None, 7.0),
        };
        lines.push((t, a, b, h));
    }
    let gap = 1.0;
    let pad = egui::vec2(11.0, 8.0);
    let height: f32 = lines.iter().map(|l| l.3 + gap).sum::<f32>() - gap;
    let size = egui::vec2(w, height) + pad * 2.0;
    let mut min = at + egui::vec2(18.0, 16.0);
    if min.x + size.x > rect.right() - 6.0 {
        min.x = at.x - size.x - 14.0;
    }
    if min.y + size.y > rect.bottom() - 6.0 {
        min.y = at.y - size.y - 12.0;
    }
    let card = Rect::from_min_size(min, size);
    p.rect_filled(card.translate(egui::vec2(0.0, 3.0)).expand(1.5), 8.0, Color32::from_black_alpha(80));
    p.rect(card, 7.0, CARD_BG, Stroke::new(1.0_f32, EDGE_DIM));
    let (x, mut y) = (card.left() + pad.x, card.top() + pad.y);
    for (t, a, b, h) in lines {
        match t {
            MapTip::Title(glyph, _, _, rgb) => {
                let (Some(a), Some(b)) = (a, b) else { continue };
                p.text(egui::pos2(x + icon_w * 0.42, y + h * 0.5), Align2::CENTER_CENTER, *glyph, font_icon(13.0 * s), c32(lighten(*rgb, 0.3), 1.0));
                let bx = x + icon_w + a.size().x + 8.0;
                p.galley(egui::pos2(bx, y + h - b.size().y - 1.0), b, TEXT_DIM);
                p.galley(egui::pos2(x + icon_w, y), a, TEXT_HEAD);
            }
            MapTip::Row(..) => {
                let (Some(a), Some(b)) = (a, b) else { continue };
                p.galley(egui::pos2(x, y), a, TEXT_DIM);
                p.galley(egui::pos2(x + label_w, y), b, TEXT_BODY);
            }
            MapTip::Note(..) => {
                if let Some(a) = a {
                    p.galley(egui::pos2(x, y), a, TEXT_DIM);
                }
            }
            MapTip::Verdict(_, ok) => {
                let (glyph, col) = if *ok { (icon::CHECK_CIRCLE, GOOD) } else { (icon::PROHIBIT, BAD) };
                p.text(egui::pos2(x + icon_w * 0.42, y + 8.5 * s), Align2::CENTER_CENTER, glyph, font_icon(13.0 * s), col);
                if let Some(a) = a {
                    p.galley(egui::pos2(x + icon_w, y), a, col);
                }
            }
            MapTip::Rule => {
                p.line_segment([egui::pos2(x, y + 3.5), egui::pos2(card.right() - pad.x, y + 3.5)], Stroke::new(1.0_f32, EDGE_DIM));
            }
        }
        y += h + gap;
    }
}

fn water_class_name(wc: u8) -> &'static str {
    match wc {
        WATER_LAND => "land",
        WATER_LAKE => "lake",
        WATER_COASTAL => "coastal",
        WATER_OPEN_OCEAN => "open_ocean",
        WATER_SEA_ICE => "sea_ice",
        WATER_SUEZ => "suez",
        WATER_PANAMA => "panama",
        _ => "?",
    }
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Ten points alternating outer / inner radius, starting at the top.
fn star(c: Pos2, r_out: f32, r_in: f32) -> Vec<Pos2> {
    (0..10)
        .map(|k| {
            let a = -std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::PI / 5.0;
            let r = if k % 2 == 0 { r_out } else { r_in };
            c + egui::vec2(a.cos() * r, a.sin() * r)
        })
        .collect()
}

fn siege_ring_colored(painter: &egui::Painter, c: Pos2, r: f32, frac: f32, col: Color32) {
    let n = 36;
    let end = (frac.clamp(0.0, 1.0) * n as f32).round() as usize;
    let pts: Vec<Pos2> = (0..=end)
        .map(|k| {
            let a = -std::f32::consts::FRAC_PI_2 + k as f32 / n as f32 * std::f32::consts::TAU;
            c + egui::vec2(a.cos() * r, a.sin() * r)
        })
        .collect();
    if pts.len() >= 2 {
        painter.add(egui::Shape::line(pts, Stroke::new(3.0_f32, col)));
    }
}

fn render_site_attack_panel(ui: &mut egui::Ui, c: &Campaign, atk: SiteAttackStatus) {
    match atk {
        SiteAttackStatus::UnderSiege {
            attacker,
            attackers,
            progress,
            rate,
        } => {
            let frac = (progress / CAPTURE_DAYS).clamp(0.0, 1.0);
            let value = if rate > 0.0 {
                format!("falls in {:.1} days", ((CAPTURE_DAYS - progress).max(0.0)) / rate)
            } else {
                "siege lifting".into()
            };
            labelled_meter(ui, &iconed(icon::SIREN, format!("Besieged by {}", c.polity_name(attacker))), &value, frac, BAD);
            let armies = if attackers == 1 { "1 army".to_string() } else { format!("{attackers} armies") };
            if rate > 1.5 {
                note(ui, &format!("{armies} attacking at triple speed, because they hold the influence here."), BAD);
            } else if rate > 0.0 {
                note(ui, &format!("{armies} attacking, slowed by the defender's influence."), WARN);
            } else {
                note(ui, "The besiegers have withdrawn.", GOOD);
            }
        }
        SiteAttackStatus::Contested {
            attackers,
            defenders,
            lead_attacker,
        } => {
            note(
                ui,
                &format!(
                    "Contested by {}: {attackers} attacking, {defenders} defending. The defenders must fall before a siege can start.",
                    c.polity_name(lead_attacker)
                ),
                WARN,
            );
        }
        SiteAttackStatus::Calm => {}
    }
}

/// What an army is doing, in a word or two.
fn army_status(a: &natural_frontiers::campaign::Army) -> (&'static str, Color32) {
    if let Some(m) = a.muster {
        if m.paused {
            ("Muster paused", TEXT_DIM)
        } else if m.stalled {
            ("Muster stalled", BAD)
        } else {
            ("Mustering", WARN)
        }
    } else if a.is_routing() {
        ("Routed", BAD)
    } else if a.in_combat {
        ("Fighting", BAD)
    } else if a.is_fording() {
        ("Fording", WARN)
    } else if a.merge_into.is_some() {
        ("Merging", MERGE)
    } else if a.pursue.is_some() {
        ("Pursuing", CHASE)
    } else if a.embarked {
        ("At sea", SEA)
    } else if !a.waypoints.is_empty() {
        ("Marching", BRASS_BRIGHT)
    } else {
        match a.supply {
            SupplyStatus::CutOff => ("Cut off", BAD),
            SupplyStatus::Strained(_) => ("Short of supply", WARN),
            _ if a.entrenchment >= 0.25 => ("Dug in", GOOD),
            _ => ("Idle", TEXT_DIM),
        }
    }
}

fn fleet_status(f: &natural_frontiers::campaign::Fleet) -> (&'static str, Color32) {
    if f.in_combat {
        ("Fighting", BAD)
    } else if f.pursue.is_some() {
        ("Pursuing", CHASE)
    } else if !f.waypoints.is_empty() {
        ("Sailing", SEA)
    } else {
        match f.supply {
            SupplyStatus::CutOff => ("Cut off", BAD),
            SupplyStatus::Strained(_) => ("Short of supply", WARN),
            _ => ("On station", GOOD),
        }
    }
}

fn scout_status(s: &natural_frontiers::campaign::Scout) -> (&'static str, Color32) {
    if s.harried {
        ("Harried", BAD)
    } else if s.pursue.is_some() {
        ("Shadowing", MERGE)
    } else if !s.waypoints.is_empty() {
        ("Riding", BRASS_BRIGHT)
    } else {
        ("Watching", TEXT_DIM)
    }
}

fn era_short(era: Era) -> &'static str {
    match era {
        Era::Ancient => "Ancient",
        Era::Napoleonic => "Napoleonic",
        Era::Rail => "Rail Age",
        Era::Modern => "Modern",
    }
}

fn supply_color(s: &SupplyStatus) -> Color32 {
    match s {
        SupplyStatus::Supplied(_) => GOOD,
        SupplyStatus::Strained(_) => WARN,
        SupplyStatus::CutOff => BAD,
    }
}

fn health_color(h: f32) -> Color32 {
    if h > 0.75 {
        GOOD
    } else if h > 0.45 {
        WARN
    } else {
        BAD
    }
}

/// Troop bar against the standard 25k corps (overfull corps up to 45k show in gold).
fn men_bar(ui: &mut egui::Ui, men_k: f32) {
    let frac = (men_k / TARGET_ARMY_LEVY_K).clamp(0.0, 1.0);
    let col = if men_k > TARGET_ARMY_LEVY_K + 0.05 { GOLD } else { bar_color(frac) };
    labelled_meter(ui, "Strength", &format!("{} men", fmt_men(men_k)), frac, col)
        .on_hover_text(format!("A full army is {TARGET_ARMY_LEVY_K:.0}k men; merged armies can hold {MAX_CORPS_MEN_K:.0}k"));
}

fn bar_color(frac: f32) -> Color32 {
    if frac > 0.6 {
        GOOD
    } else if frac > 0.3 {
        WARN
    } else {
        BAD
    }
}

fn strength_bar(ui: &mut egui::Ui, strength: f32) {
    let frac = (strength / 100.0).clamp(0.0, 1.0);
    labelled_meter(ui, "Hull", &format!("{strength:.0}%"), frac, bar_color(frac));
}

fn supply_meter(ui: &mut egui::Ui, s: &SupplyStatus) {
    let (frac, col) = match s {
        SupplyStatus::Supplied(v) => ((v / 1.25).min(1.0), GOOD),
        SupplyStatus::Strained(v) => ((v / 1.25).min(1.0), WARN),
        SupplyStatus::CutOff => (0.0, BAD),
    };
    let value = match s {
        SupplyStatus::CutOff => "cut off, starving".to_string(),
        _ => format!("{}, {:.0}%", s.label().to_lowercase(), frac * 100.0),
    };
    labelled_meter(ui, "Supply", &value, frac, col).on_hover_text(
        "Comes from your land influence around friendly cities, or from friendly sea control on a coastal beachhead within port reach",
    );
}

/// Small wrapped remark inside a card.
fn note(ui: &mut egui::Ui, text: &str, col: Color32) {
    ui.add(egui::Label::new(RichText::new(text).small().color(col)).wrap());
}

/// Whether the unit can take orders now, or how long its courier still rides.
fn order_chip(ui: &mut egui::Ui, c: &Campaign, unit: PursuitTarget) {
    let (cd, editable) = c.unit_order_status(unit);
    if cd <= 0.05 {
        return;
    }
    if editable {
        chip(ui, "Orders can still change", RESEARCH).on_hover_text("Fresh orders can be revised while paused or for a short while after");
    } else {
        chip(ui, &format!("Courier rides {cd:.1} days"), WARN).on_hover_text("New orders must wait until the last ones have arrived");
    }
}

/// `Hold | Engage` switch; returns a newly picked posture.
fn posture_row(ui: &mut egui::Ui, now: Option<UnitPosture>, hold_tip: &str, engage_tip: &str) -> Option<UnitPosture> {
    let mut picked = None;
    ui.horizontal(|ui| {
        for (p, tip) in [(UnitPosture::Hold, hold_tip), (UnitPosture::Engage, engage_tip)] {
            let on = now == Some(p);
            if posture_toggle_button(ui, p, on, tip).clicked() && !on {
                picked = Some(p);
            }
        }
        keycap(ui, "P");
    });
    picked
}

fn building_glyph(b: CityBuilding) -> &'static str {
    match b {
        CityBuilding::Granary => icon::GRAINS,
        CityBuilding::University => icon::GRADUATION_CAP,
        CityBuilding::Fortress => icon::CASTLE_TURRET,
        CityBuilding::Bastion => icon::SHIELD_CHEVRON,
        CityBuilding::Depot => icon::PACKAGE,
        CityBuilding::Market => icon::STOREFRONT,
        CityBuilding::Drydock => icon::ANCHOR,
        CityBuilding::HarbourFort => icon::CROSSHAIR,
        CityBuilding::CustomHouse => icon::BANK,
    }
}

/// `Pursuing <target>` line for a unit inspector.
fn pursuit_line(ui: &mut egui::Ui, c: &Campaign, pursue: Option<PursuitTarget>) {
    let Some(t) = pursue else { return };
    let txt = match c.target_info(t) {
        Some((owner, _, _, name, _)) if c.target_visible(t) => format!("Pursuing {name} ({})", c.polity_name(owner)),
        Some(_) => "Pursuing (quarry out of sight)".to_string(),
        None => "Pursuing (quarry lost)".to_string(),
    };
    ui.label(RichText::new(txt).small().bold().color(Color32::from_rgb(255, 150, 90)));
}

impl App {
    // ---- Start Screen -------------------------------------------------------

    /// Hit-test a nation on the Start Screen globe preview (capitals first, then territory wash, then nearby cities).
    fn pick_start_nation_on_globe(&self, screen_pos: Pos2, latlon: Option<(f32, f32)>, rect: Rect) -> Option<usize> {
        let scen = self.start_menu.active_scenario_info();
        if scen.is_custom || scen.nations.is_empty() || self.start_menu.current_scenario().is_tutorial {
            return None;
        }
        // 1. Capital marker screen-space pick.
        let mut best_cap: Option<(usize, f32)> = None;
        for n in &scen.nations {
            if let Some(sp) = self.screen(n.capital_lat_deg.to_radians(), n.capital_lon_deg.to_radians(), rect) {
                let d = sp.distance(screen_pos);
                if d <= 28.0 && best_cap.map_or(true, |b| d < b.1) {
                    best_cap = Some((n.index, d));
                }
            }
        }
        if let Some((idx, _)) = best_cap {
            return Some(idx);
        }
        let (lat, lon) = latlon?;
        // 2. Dominant land influence in the live GPU fluid preview.
        if let Some((pid, val, _)) = self.snapshot.dominant_land(lat, lon) {
            if val >= 0.08 && pid < scen.nations.len() {
                return Some(pid);
            }
        }
        // 3. Fallback: nearest seeded city within 320 km (useful during the first frames of bloom).
        let mut best_city: Option<(usize, f32)> = None;
        for ci in &self.campaign.cities {
            let d = great_circle_km(lat, lon, ci.lat, ci.lon);
            if d <= 320.0 && ci.owner < scen.nations.len() && best_city.map_or(true, |b| d < b.1) {
                best_city = Some((ci.owner, d));
            }
        }
        best_city.map(|(pid, _)| pid)
    }

    /// Everything the current screen shows, panels to map markers.
    fn ui_frame(&mut self, ctx: &egui::Context, real_dt: f32) {
        self.step_camera_focus(real_dt);
        if self.screen == Screen::Playing {
            let _s = bench::scope("ui: alerts");
            self.ingest_alerts(real_dt);
        }

        self.update_music(real_dt);
        if self.screen == Screen::Lobby {
            self.lobby_panel(ctx);
            self.central_start_preview(ctx);
            self.mp_chat_window(ctx);
            self.settings_window(ctx);
            self.help_window(ctx);
            self.debug_panel(ctx);
            self.autoshot(ctx);
            ctx.request_repaint_after(Duration::from_millis(33));
            return;
        }
        if self.screen == Screen::Start {
            self.start_screen_panel(ctx);
            self.central_start_preview(ctx);
            self.settings_window(ctx);
            self.help_window(ctx);
            self.credits_window(ctx);
            self.debug_panel(ctx);
            self.autoshot(ctx);
            if self.bloom_left == 0 && self.hud.camera_target.is_none() && self.hud.camera_dist_target.is_none() {
                ctx.request_repaint_after(Duration::from_millis(33));
            } else {
                ctx.request_repaint();
            }
            return;
        }

        // Keep the selection valid (units die, merge, cities flip).
        let human = self.campaign.live_player();
        match &self.selection {
            Selection::Army(id) if self.campaign.army(*id).is_none() => self.selection = Selection::None,
            Selection::Fleet(id) if self.campaign.fleet(*id).is_none() => self.selection = Selection::None,
            Selection::Scout(id) if self.campaign.scout(*id).is_none() => self.selection = Selection::None,
            Selection::Contact(id) if !self.campaign.ghost_contacts().any(|g| g.entity_id == *id) => self.selection = Selection::None,
            Selection::Group(units) => {
                let alive: Vec<PursuitTarget> = units
                    .iter()
                    .copied()
                    .filter(|&u| self.campaign.target_info(u).is_some_and(|i| human == Some(i.0)))
                    .collect();
                if alive.len() != units.len() {
                    self.selection = Selection::from_units(alive);
                    self.ribbons_dirty = true;
                }
            }
            _ => {}
        }
        // A selected rival unit that slips into the fog is lost from view.
        if let Some(unit) = self.selection.unit() {
            if self.campaign.target_info(unit).is_some_and(|i| human != Some(i.0)) && !self.campaign.target_visible(unit) {
                self.selection = Selection::None;
                self.ribbons_dirty = true;
            }
        }
        let panels = self.film.as_ref().map_or(true, |f| f.shot.hud);
        let _s = bench::scope("ui: top bar");
        if panels {
            self.top_bar(ctx);
        }
        drop(_s);
        let _s = bench::scope("ui: central (all)");
        self.central(ctx);
        drop(_s);
        let _s = bench::scope("ui: panels");
        if panels && !self.hud.summary.open {
            self.guided_tutorial_panel(ctx);
            self.tactics_drill_panel(ctx);
            self.supremacy_banner(ctx);
            self.outliner_panel(ctx);
            self.inspector_card(ctx);
            self.command_dock(ctx);
            self.event_ticker(ctx);
            self.war_room(ctx);
            self.map_layers_bar(ctx);
            self.ledger_window(ctx);
            self.tech_window(ctx);
            self.treaty_window(ctx);
        }
        if panels {
            self.campaign_banners(ctx);
        }
        self.tutorial_card(ctx);
        self.mp_roster_window(ctx);
        self.mp_chat_window(ctx);
        self.settings_window(ctx);
        self.help_window(ctx);
        self.credits_window(ctx);
        self.leave_confirm_window(ctx);
        self.debug_panel(ctx);
        drop(_s);
        if let Some((after, false)) = self.auto_report {
            if self.bloom_left == 0 && self.start.elapsed().as_secs_f32() >= after {
                self.auto_report = Some((after, true));
                self.request_report(ctx);
            }
        }
        self.telemetry_frame();
        self.autoshot(ctx);
        if self.bench.is_some() || self.film.is_some() {
            ctx.request_repaint();
        } else if (self.paused || self.campaign.awaiting_capital || self.campaign.game_over.is_some()) && self.bloom_left == 0 {
            // Keep lane pulses and sea sheen animating, at a gentler rate.
            ctx.request_repaint_after(Duration::from_millis(33));
        } else {
            ctx.request_repaint();
        }
    }
}

impl App {
    /// Steady seconds for pulses and shimmer; follows the shot while filming.
    pub(crate) fn anim_time(&self) -> f32 {
        self.film.as_ref().map_or_else(|| self.start.elapsed().as_secs_f32(), |f| f.clock() as f32)
    }

    /// Let influence spread from an empty map over a stopped campaign, as a shot asks.
    fn film_bloom(&mut self, gl: &glow::Context) {
        let Some(f) = self.film.as_ref().filter(|f| f.phase == film::Phase::Rolling && !f.shot.bloom.is_empty()) else { return };
        let gpu = &mut *self.gpu.lock().unwrap();
        if f.frame == 0 {
            let (land, sea) = self.campaign.build_gpu_sources();
            gpu.sim.reset(gl);
            gpu.sim.set_infra(gl, &self.campaign.road_grid);
            gpu.sim.set_sources(gl, &land, &sea);
        }
        let days = film::ramp(&f.shot.bloom, f.t()).unwrap_or(0.0) * f.dt();
        if days > 0.0 {
            let n = (days / self.campaign.max_gpu_substep_days().min(0.25)).ceil().max(1.0) as u32;
            gpu.sim.step(gl, &self.campaign.gpu_sim_params(days / n as f32), n);
        }
    }

    /// Set up the coming frame of an `NF_FILM` shot: clock, camera and scripted input.
    fn film_input(&mut self, raw: &mut egui::RawInput) {
        let Some(mut f) = self.film.take() else { return };
        let rolling = f.advance(!self.needs_warmup && self.bloom_left == 0);
        if rolling {
            f.last_seq = self.campaign.log_seq();
            f.last_save = self.campaign.sim_days;
        }
        // Passing notices would date the shot, and some carry timings meant for developers.
        self.toast = None;
        if f.phase == film::Phase::Settle {
            self.settings.pause_on_siege = false;
            self.settings.pause_on_invasion = false;
            self.settings.autosave_on_exit = false;
            let shown = |layer: &str| !f.shot.hide.iter().any(|h| h == layer);
            self.overlays.lanes = shown("lanes");
            self.overlays.roads = shown("roads");
            self.settings.show_realm_names = shown("names");
            self.hud.outliner_open = shown("forces");
            self.hud.ticker_open = shown("events");
            if let Some(size) = f.shot.map_text {
                self.settings.map_font_scale = size;
                self.settings.sanitize();
            }
        }
        if let Some((lat, lon, dist)) = f.camera() {
            self.camera.lat = lat.to_radians().clamp(-1.48, 1.48);
            self.camera.lon = (lon.to_radians() + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            self.camera.distance = dist.clamp(1.0 + natural_frontiers::continuum_globe::MIN_CAMERA_ALT, 3.8);
            self.hud.camera_target = None;
            self.hud.camera_dist_target = None;
        }
        if let Some(s) = f.speed() {
            self.paused = s <= 0.01 || f.phase == film::Phase::Settle;
            if s > 0.01 {
                self.speed = s;
            }
            // Ramps are the editor's, not the player's: no clock ticks.
            self.prev_speed = self.speed;
            self.prev_paused = self.paused;
        } else if f.phase == film::Phase::Settle {
            self.paused = true;
        }
        f.clean_input(raw);
        let realm = |c: &Campaign, name: &str| {
            let id = c.polities.iter().position(|p| p.name.eq_ignore_ascii_case(name));
            id.unwrap_or_else(|| panic!("NF_FILM: no realm called {name}"))
        };
        while let Some(act) = f.due() {
            match act {
                film::Act::Point { lat, lon, over } => match self.screen(lat.to_radians(), lon.to_radians(), f.map_rect) {
                    Some(p) => f.glide_to(p, over),
                    None => eprintln!("NF_FILM: {lat},{lon} is off screen at {:.2}s", f.t()),
                },
                film::Act::PointAt { x, y, over } => f.glide_to(egui::pos2(x, y), over),
                film::Act::PointUnit { lat, lon, fleet, over } => {
                    let me = self.player();
                    let want = self.screen(lat.to_radians(), lon.to_radians(), f.map_rect);
                    let kind = if fleet { UnitKind::Fleet } else { UnitKind::Army };
                    let badges = self.layout_units(f.map_rect);
                    let best = want.and_then(|w| {
                        let mine = badges.iter().filter(|b| b.owner == me && b.kind == kind);
                        mine.min_by(|a, b| a.pos.distance(w).total_cmp(&b.pos.distance(w)))
                    });
                    match best {
                        Some(b) => f.glide_to(b.pos, over),
                        None => eprintln!("NF_FILM: no such unit in view at {:.2}s", f.t()),
                    }
                }
                film::Act::Click => f.press(raw, egui::PointerButton::Primary),
                film::Act::RightClick => f.press(raw, egui::PointerButton::Secondary),
                film::Act::Key { key } => match egui::Key::from_name(&key) {
                    Some(key) => {
                        for pressed in [true, false] {
                            raw.events.push(egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Default::default() });
                        }
                    }
                    None => eprintln!("NF_FILM: no key called {key}"),
                },
                film::Act::HidePointer => f.pointer = None,
                film::Act::Lead { realm: name } => {
                    let (speed, pid) = (self.speed, realm(&self.campaign, &name));
                    self.take_command_of(pid);
                    self.speed = speed;
                    self.toast = None;
                }
                film::Act::War { a, b } => {
                    let (a, b) = (realm(&self.campaign, &a), realm(&self.campaign, &b));
                    if let Err(e) = self.campaign.declare_war(a, b) {
                        eprintln!("NF_FILM war: {e}");
                    }
                }
                film::Act::Save { path } => {
                    if let Err(e) = telemetry::save_game(&path, &self.save_state(), Some(&self.snapshot)) {
                        eprintln!("NF_FILM save: {e}");
                    }
                }
            }
        }
        self.film = Some(f);
    }

    /// After the interface is laid out: log news, draw the pointer, ask for the picture.
    fn film_frame(&mut self, ctx: &egui::Context) {
        let Some(mut f) = self.film.take() else { return };
        for e in self.campaign.log_since(f.last_seq) {
            f.note("news", json!({ "day": e.day, "text": e.text }));
        }
        f.last_seq = self.campaign.log_seq();
        if f.shot.save_every.is_some_and(|d| f.phase == film::Phase::Rolling && self.campaign.sim_days - f.last_save >= d) {
            f.last_save = self.campaign.sim_days;
            let path = f.shot.out.with_file_name(format!("{}_d{:04.0}.json", f.shot.out.file_stem().unwrap_or_default().to_string_lossy(), f.last_save));
            f.note("save", json!({ "path": path.display().to_string() }));
            if let Err(e) = telemetry::save_game(&path, &self.save_state(), Some(&self.snapshot)) {
                eprintln!("NF_FILM save: {e}");
            }
        }
        f.paint_pointer(ctx);
        if f.wants_frame() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
        }
        if f.phase == film::Phase::Wrapping && f.frame as f32 * f.dt() >= f.shot.seconds + 0.1 {
            f.finish();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.film = Some(f);
    }
}

/// On a Mac, Control-click is a right click. The release follows its press, even when
/// Control is let go first; `held` carries that between frames.
fn mac_control_click(raw: &mut egui::RawInput, held: &mut bool) {
    for e in &mut raw.events {
        if let egui::Event::PointerButton { button: button @ egui::PointerButton::Primary, pressed, modifiers, .. } = e {
            if *pressed {
                *held = modifiers.ctrl && !modifiers.mac_cmd;
            }
            if *held {
                *button = egui::PointerButton::Secondary;
            }
        }
    }
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        if cfg!(target_os = "macos") {
            mac_control_click(raw_input, &mut self.mac_control_held);
        }
        self.film_input(raw_input);
    }

    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close && self.has_unsaved_campaign() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.paused = true;
            self.pending_leave = Some(LeaveAction::Quit);
        }
        let now = Instant::now();
        let frame_dt = (now - self.last_frame).as_secs_f32();
        let mut real_dt = frame_dt.min(0.1);
        self.last_frame = now;
        if self.bench_frame(ctx) {
            real_dt = bench::FRAME_DT;
        }
        if let Some(f) = self.film.as_ref() {
            // Hold the clock until the map has settled.
            real_dt = if f.phase == film::Phase::Settle { 1e-6 } else { f.dt() };
        }
        let _frame = bench::scope("update (all)");
        self.frame_time += (frame_dt.min(0.5) - self.frame_time) * 0.05;
        self.sync_theme_if_needed(ctx);
        self.handle_screenshots(ctx);
        self.handle_keys(ctx);
        if let Some(gl) = frame.gl().cloned() {
            let t = Instant::now();
            self.gpu_frame(&gl, real_dt);
            self.gpu_ms += (t.elapsed().as_secs_f32() * 1000.0 - self.gpu_ms) * 0.1;
        }
        if let Some(gl) = frame.gl() {
            self.film_bloom(gl);
        }
        self.ui_frame(ctx, real_dt);
        self.film_frame(ctx);
        if let (Some(gl), Some(view)) = (frame.gl(), self.globe_view.take()) {
            let _s = bench::scope("gl: globe render");
            let gpu = &mut *self.gpu.lock().unwrap();
            gpu.globe.set_samples(if self.settings.globe_msaa && self.msaa_allowed { 4 } else { 0 });
            gpu.globe.render(gl, &mut gpu.sim, &self.campaign.polity_colors(), &view);
            bench::gpu_fence(gl);
        }
    }

    fn on_exit(&mut self, gl: Option<&glow::Context>) {
        if let Some(p) = self.pending_report.take() {
            self.finish_report(p, None);
        }
        self.flush_autosave_worker();
        if !self.skip_exit_autosave && self.settings.autosave_on_exit && self.has_unsaved_campaign() {
            if let Err(e) = self.autosave_now() {
                eprintln!("exit autosave failed: {e}");
            }
        }
        self.log_event("exit", json!({ "day": self.campaign.sim_days }));
        self.write_live_state();
        if let Some(gl) = gl {
            if let Ok(g) = self.gpu.lock() {
                g.sim.destroy(gl);
                g.globe.destroy(gl);
            }
        }
    }
}

/// Passive session telemetry (`runs/`) is off by default in release builds so
/// players' disks never fill up silently. `NF_NO_TELEMETRY=1` always disables
/// it; `NF_TELEMETRY=1` or the Settings toggle enables it; debug builds default
/// it on unless disabled.
fn resolve_telemetry_enabled(settings: &Settings) -> bool {
    let is_on = |k: &str| std::env::var(k).is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0");
    if is_on("NF_NO_TELEMETRY") {
        return false;
    }
    if is_on("NF_TELEMETRY") {
        return true;
    }
    settings.session_telemetry || cfg!(debug_assertions)
}

/// Start SFX unless disabled (`NF_SFX=0` / `NF_MUSIC=0`) or running an automated capture.
fn start_sfx(volume: f32, muted: bool) -> Option<SfxPlayer> {
    let off = |k: &str| std::env::var(k).is_ok_and(|v| !v.is_empty() && v != "0");
    if std::env::var("NF_SFX").is_ok_and(|v| v == "0")
        || std::env::var("NF_MUSIC").is_ok_and(|v| v == "0")
        || off("NF_SCREENSHOT")
        || off("NF_AUTO_REPORT")
    {
        return None;
    }
    SfxPlayer::start(&paths::assets_dir().join("sfx"), volume, muted)
}

/// Loudness and pan for fighting `km` from the view centre and `dlon` degrees east of it.
fn battle_sfx_mix(km: f32, dlon: f32, camera_distance: f32) -> (f32, f32) {
    // Ground visible from the centre of the view to its edge, roughly.
    let reach_km = (6371.0 * (camera_distance - 1.0) * 0.45).max(400.0);
    let near = 1.0 / (1.0 + (km / (1.5 * reach_km)).powi(2));
    let height = 1.0 - 0.45 * ((camera_distance - 1.2) / 1.6).clamp(0.0, 1.0);
    let side = (dlon + 540.0).rem_euclid(360.0) - 180.0;
    let east = if side < 0.0 { -1.0 } else { 1.0 };
    let pan = east * (km / reach_km).min(1.0) * (side.abs() / 20.0).min(1.0) * 0.7;
    ((near * height).max(0.25), pan)
}

fn sfx_for_alert(kind: AlertKind) -> SfxCue {
    match kind {
        AlertKind::EnemyApproaching => SfxCue::Approach,
        AlertKind::SiegeBegun | AlertKind::SiegeCritical => SfxCue::SiegeBell,
        AlertKind::SiegeLifted => SfxCue::SiegeLifted,
        AlertKind::SiteLost | AlertKind::CapitalLost => SfxCue::CityLost,
        AlertKind::SiteCaptured => SfxCue::CityCapture,
        AlertKind::WarDeclared => SfxCue::WarHorn,
        AlertKind::UnitDestroyed | AlertKind::ArmyRouted => SfxCue::Rout,
        AlertKind::UnrestRising => SfxCue::Unrest,
        AlertKind::SupremacyThreat => SfxCue::Supremacy,
        AlertKind::SupremacyNews => SfxCue::Dispatch,
    }
}

fn sfx_for_command(action: &CommandAction) -> Option<SfxCue> {
    match action {
        CommandAction::OrderArmy { .. } => Some(SfxCue::OrderArmy),
        CommandAction::OrderFleet { .. } => Some(SfxCue::OrderFleet),
        CommandAction::OrderScout { .. } => Some(SfxCue::OrderScout),
        CommandAction::OrderPursue { unit, .. } => match unit {
            PursuitTarget::Army(_) => Some(SfxCue::OrderArmy),
            PursuitTarget::Fleet(_) => Some(SfxCue::OrderFleet),
            PursuitTarget::Scout(_) => Some(SfxCue::OrderScout),
        },
        CommandAction::FoundCity { .. }
        | CommandAction::FoundCustomCapital { .. }
        | CommandAction::BuildCityUpgrade { .. } => Some(SfxCue::BuildCity),
        CommandAction::RaiseArmy { .. }
        | CommandAction::DeployMusteringArmy { .. } => Some(SfxCue::Recruit),
        CommandAction::RaiseScout { .. } => Some(SfxCue::OrderScout),
        CommandAction::BuildFleet { .. } => Some(SfxCue::BuildFleet),
        CommandAction::BuildRoad { tier: RoadTier::Road, .. } => Some(SfxCue::BuildRoad),
        CommandAction::BuildRoad { tier: RoadTier::Rail, .. } => Some(SfxCue::BuildRail),
        CommandAction::DeclareWar { .. } => Some(SfxCue::WarHorn),
        CommandAction::BreakAlliance { .. } => Some(SfxCue::TreatyTorn),
        CommandAction::DeclineProposal { .. } => Some(SfxCue::UiTab),
        CommandAction::SendSubsidy { .. } => Some(SfxCue::Coin),
        CommandAction::ProposeAlliance { .. }
        | CommandAction::ProposeCoalition { .. }
        | CommandAction::OfferPeace { .. }
        | CommandAction::OfferTreaty { .. }
        | CommandAction::AcceptProposal { .. } => Some(SfxCue::TreatySeal),
        CommandAction::SetActiveTech { .. }
        | CommandAction::SetResearchFunding { .. }
        | CommandAction::SetUnitPosture { .. }
        | CommandAction::HaltUnit { .. }
        | CommandAction::SplitArmy { .. }
        | CommandAction::MergeArmy { .. }
        | CommandAction::CombineArmies { .. } => Some(SfxCue::UiClick),
        _ => None,
    }
}

/// Start the score unless disabled (`NF_MUSIC=0`) or running an automated capture.
fn start_music(volume: f32, muted: bool) -> Option<MusicPlayer> {
    let off = |k: &str| std::env::var(k).is_ok_and(|v| !v.is_empty() && v != "0");
    if std::env::var("NF_MUSIC").is_ok_and(|v| v == "0") || off("NF_SCREENSHOT") || off("NF_AUTO_REPORT") {
        return None;
    }
    MusicPlayer::start(&paths::assets_dir().join("music"), volume, muted)
}

/// Decode the embedded `assets/icon.png` into an `egui::IconData` for the window/taskbar.
fn load_app_icon() -> Option<egui::IconData> {
    const ICON_PNG: &[u8] = include_bytes!("../assets/icon.png");
    let decoder = png::Decoder::new(std::io::Cursor::new(ICON_PNG));
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return None;
    }
    Some(egui::IconData {
        rgba: buf,
        width: info.width,
        height: info.height,
    })
}

/// `--load <path>` (or `--load=<path>`), else `NF_LOAD=<path>`.
fn unit_kind_of(u: PursuitTarget) -> UnitKind {
    match u {
        PursuitTarget::Army(_) => UnitKind::Army,
        PursuitTarget::Fleet(_) => UnitKind::Fleet,
        PursuitTarget::Scout(_) => UnitKind::Scout,
    }
}

fn summarize_unit_counts(units: &[PursuitTarget]) -> String {
    let mut armies = 0usize;
    let mut fleets = 0usize;
    let mut scouts = 0usize;
    for &u in units {
        match u {
            PursuitTarget::Army(_) => armies += 1,
            PursuitTarget::Fleet(_) => fleets += 1,
            PursuitTarget::Scout(_) => scouts += 1,
        }
    }
    let mut parts: Vec<String> = Vec::new();
    if armies > 0 {
        parts.push(format!("{armies} {}", if armies == 1 { "Army" } else { "Armies" }));
    }
    if fleets > 0 {
        parts.push(format!("{fleets} {}", if fleets == 1 { "Fleet" } else { "Fleets" }));
    }
    if scouts > 0 {
        parts.push(format!("{scouts} {}", if scouts == 1 { "Scout" } else { "Scouts" }));
    }
    if parts.is_empty() {
        "0 Units".to_string()
    } else {
        parts.join(", ")
    }
}

fn fan_grid_cluster(badges: &mut [UnitBadge], cluster: &[usize], centroid: Pos2) {
    let k = cluster.len();
    let cols = k.min(3);
    let rows = (k + cols - 1) / cols;
    let step_x = 34.0;
    let step_y = 27.0;
    for (slot, &idx) in cluster.iter().enumerate() {
        let row = slot / cols;
        let col = slot % cols;
        let row_len = if row + 1 == rows && k % cols != 0 { k % cols } else { cols };
        let x = (col as f32 - (row_len as f32 - 1.0) * 0.5) * step_x;
        let y = (row as f32 - (rows as f32 - 1.0) * 0.5) * step_y;
        badges[idx].pos = centroid + egui::vec2(x, y);
        badges[idx].fanned = true;
    }
}

fn co_moving_stack(a: &UnitBadge, b: &UnitBadge) -> bool {
    if !a.moving || !b.moving {
        return false;
    }
    let same_owner = a.owner == b.owner;
    let running_battle = !same_owner && a.in_combat && b.in_combat;
    if !same_owner && !running_battle {
        return false;
    }
    let max_px = if running_battle { 16.0 } else { 10.0 };
    if a.anchor.distance(b.anchor) >= max_px {
        return false;
    }
    if a.vel_km_per_day < 1.0 && b.vel_km_per_day < 1.0 {
        return true;
    }
    if a.vel_km_per_day < 1.0 || b.vel_km_per_day < 1.0 {
        return false;
    }
    let v_min = a.vel_km_per_day.min(b.vel_km_per_day);
    let v_max = a.vel_km_per_day.max(b.vel_km_per_day);
    let (speed_ratio, cos_min) = if running_battle { (0.90, 0.95) } else { (0.95, 0.965) };
    v_min >= speed_ratio * v_max && (a.vel_bearing - b.vel_bearing).cos() >= cos_min
}

fn layout_unit_badges(badges: &mut [UnitBadge], sites: &[Pos2], me: usize) {
    badges.sort_by_key(|b| (b.owner != me, b.owner, b.kind, b.id));
    let n = badges.len();

    // Pass 1: Stationary units cluster around shared spots / cities / ports and separate cleanly.
    let mut visited = vec![false; n];
    for i in 0..n {
        if visited[i] || badges[i].moving {
            continue;
        }
        let mut cluster = vec![i];
        visited[i] = true;
        let mut head = 0;
        while head < cluster.len() {
            let u = cluster[head];
            head += 1;
            for j in 0..n {
                if !visited[j] && !badges[j].moving && badges[u].anchor.distance(badges[j].anchor) < 28.0 {
                    visited[j] = true;
                    cluster.push(j);
                }
            }
        }
        if cluster.len() == 1 {
            let b = &mut badges[cluster[0]];
            if let Some(site) = sites.iter().copied().find(|s| s.distance(b.anchor) < 15.0) {
                let dir = b.anchor - site;
                let off = if dir.length_sq() > 9.0 {
                    dir.normalized() * 24.0
                } else {
                    egui::vec2(23.0, -10.0)
                };
                b.pos = site + off;
                b.fanned = true;
            }
            continue;
        }

        cluster.sort_unstable();
        let mut sum = Vec2::ZERO;
        for &idx in &cluster {
            sum += badges[idx].anchor.to_vec2();
        }
        let centroid = (sum / cluster.len() as f32).to_pos2();
        let near_site = sites
            .iter()
            .copied()
            .min_by(|a, b| a.distance(centroid).total_cmp(&b.distance(centroid)))
            .filter(|s| s.distance(centroid) < 24.0);

        let k = cluster.len();
        if let Some(site) = near_site {
            // Fan cleanly in a ring around the city/port so the site dot & siege ring stay wide open.
            let radius = (28.0 + (k.saturating_sub(4) as f32) * 4.5).min(46.0);
            for (slot, &idx) in cluster.iter().enumerate() {
                let angle = -std::f32::consts::FRAC_PI_4 + (slot as f32 / k as f32) * std::f32::consts::TAU;
                badges[idx].pos = site + egui::vec2(angle.cos() * radius, angle.sin() * radius);
                badges[idx].fanned = true;
            }
        } else {
            fan_grid_cluster(badges, &cluster, centroid);
        }
    }

    // Final pairwise separation among stationary units so adjacent stationary clusters
    // never overlap, while moving units glide past at true speed without dragging anything.
    let min_x = 34.0_f32;
    let min_y = 26.0_f32;
    for _ in 0..6 {
        let mut moved = false;
        for i in 0..n {
            if badges[i].moving {
                continue;
            }
            for j in (i + 1)..n {
                if badges[j].moving {
                    continue;
                }
                let delta = badges[j].pos - badges[i].pos;
                let ox = min_x - delta.x.abs();
                let oy = min_y - delta.y.abs();
                if ox > 0.0 && oy > 0.0 {
                    let push = if ox < oy {
                        let s = if delta.x >= 0.0 { 1.0 } else { -1.0 };
                        egui::vec2(s * (ox * 0.5 + 0.5), 0.0)
                    } else {
                        let s = if delta.y >= 0.0 { 1.0 } else { -1.0 };
                        egui::vec2(0.0, s * (oy * 0.5 + 0.5))
                    };
                    badges[i].pos -= push;
                    badges[j].pos += push;
                    badges[i].fanned = true;
                    badges[j].fanned = true;
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }

    // Pass 2: Moving units stay at their true anchor, except tight same-owner stacks
    // traveling together at matching speed and heading (whose centroid moves at 1x speed).
    for i in 0..n {
        if visited[i] || !badges[i].moving {
            continue;
        }
        let mut cluster = vec![i];
        visited[i] = true;
        let mut head = 0;
        while head < cluster.len() {
            let u = cluster[head];
            head += 1;
            for j in 0..n {
                if !visited[j] && co_moving_stack(&badges[u], &badges[j]) {
                    visited[j] = true;
                    cluster.push(j);
                }
            }
        }
        if cluster.len() >= 2 {
            cluster.sort_unstable();
            let mut sum = Vec2::ZERO;
            for &idx in &cluster {
                sum += badges[idx].anchor.to_vec2();
            }
            let centroid = (sum / cluster.len() as f32).to_pos2();
            fan_grid_cluster(badges, &cluster, centroid);
        }
    }
}

fn load_arg() -> Option<PathBuf> {
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--load" {
            return args.next().map(PathBuf::from);
        }
        if let Some(p) = a.strip_prefix("--load=") {
            return Some(PathBuf::from(p));
        }
    }
    std::env::var("NF_LOAD").ok().filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn safe_graphics_requested() -> bool {
    std::env::args().any(|a| a == "--safe-graphics") || std::env::var("NF_MSAA").is_ok_and(|v| v.trim() == "0")
}

fn main() -> eframe::Result<()> {
    platform::install_panic_hook();
    paths::migrate_legacy_saves_if_needed();

    let load = load_arg();
    let dir = paths::data_dir();
    let world = ContinuumWorld::load_dir(&dir).unwrap_or_else(|e| {
        let user_msg = format!(
            "Could not load Earth data from {}.\n\nIf you installed Natural Frontiers through Steam, try verifying the game files.",
            dir.display()
        );
        let detail = if cfg!(debug_assertions) {
            format!("{e} (dev: bake with `uv run scripts/bake_world.py && uv run scripts/bake_continuum.py`)")
        } else {
            e
        };
        platform::report_fatal_error("Natural Frontiers — Missing Data", &user_msg, &detail);
        std::process::exit(1);
    });
    let t_visual = Instant::now();
    let visual = match VisualAtlas::load(&dir.join("visual_4k.bin")) {
        Ok(a) => {
            eprintln!(
                "4K visual relief: {}x{} atlas loaded in {:.0} ms",
                a.width,
                a.height,
                t_visual.elapsed().as_secs_f64() * 1000.0
            );
            Some(a)
        }
        Err(e) => {
            eprintln!("Note: 4K visual relief unavailable ({e}); rendering the 0.25 deg map.");
            None
        }
    };

    let capturing = platform::is_automated_run();
    let boot_settings = Settings::load();
    let prev_gl_crash = !capturing && platform::gl_boot_sentinel_begin();
    let env_window = std::env::var("NF_WINDOW").ok().and_then(|v| {
        let (w, h) = v.split_once('x')?;
        Some([w.trim().parse::<f32>().ok()?, h.trim().parse::<f32>().ok()?])
    });
    let size = env_window.unwrap_or([1480.0, 920.0]);
    let start_fullscreen = !capturing && env_window.is_none() && boot_settings.display_mode.is_fullscreen();
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Natural Frontiers")
        .with_inner_size(size)
        .with_min_inner_size([1024.0, 660.0])
        .with_fullscreen(start_fullscreen)
        // Automated captures must not steal focus from whatever is being typed.
        .with_active(!capturing);
    if let Some(icon) = load_app_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        // The globe brings its own multisampled, depth-tested target.
        depth_buffer: 0,
        multisampling: 0,
        renderer: eframe::Renderer::Glow,
        vsync: bench::requested().is_none() && !film::requested(),
        ..Default::default()
    };
    let res = eframe::run_native(
        "Natural Frontiers",
        options,
        Box::new(move |cc| {
            match App::new(cc, world, visual, load, prev_gl_crash) {
                Ok(app) => Ok(Box::new(app)),
                Err(e) => {
                    platform::report_fatal_error(
                        "Natural Frontiers — Graphics Initialization Failed",
                        "Natural Frontiers requires an OpenGL 3.3 Core compatible graphics driver.\nPlease update your graphics drivers or relaunch with --safe-graphics.",
                        &e,
                    );
                    Err(format!("GPU init failed: {e}").into())
                }
            }
        }),
    );
    if let Err(ref e) = res {
        platform::report_fatal_error(
            "Natural Frontiers — Window Initialization Failed",
            "Could not create the game window or OpenGL context.\nRelaunching will automatically try safe graphics mode (or pass --safe-graphics).",
            &e.to_string(),
        );
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mac_control_click_is_a_right_click_until_released() {
        use egui::PointerButton::{Primary, Secondary};
        let ctrl = egui::Modifiers { ctrl: true, ..Default::default() };
        let cmd = egui::Modifiers { mac_cmd: true, command: true, ..Default::default() };
        let mut held = false;
        let mut send = |pressed, modifiers| {
            let event = egui::Event::PointerButton { pos: Pos2::ZERO, button: Primary, pressed, modifiers };
            let mut raw = egui::RawInput { events: vec![event], ..Default::default() };
            mac_control_click(&mut raw, &mut held);
            match raw.events[0] {
                egui::Event::PointerButton { button, .. } => button,
                _ => unreachable!(),
            }
        };
        assert_eq!(send(true, ctrl), Secondary);
        assert_eq!(send(false, Default::default()), Secondary, "Control let go before the button");
        assert_eq!(send(true, Default::default()), Primary);
        assert_eq!(send(false, ctrl), Primary, "Control pressed mid-click");
        assert_eq!(send(true, cmd), Primary);
        assert_eq!(send(false, cmd), Primary);
        assert_eq!(send(true, cmd | ctrl), Primary);
    }

    fn fleet_badge(id: u32, owner: usize, x: f32, y: f32, moving: bool, speed: f32, bearing: f32) -> UnitBadge {
        let p = egui::pos2(x, y);
        UnitBadge {
            unit: PursuitTarget::Fleet(id),
            owner,
            kind: UnitKind::Fleet,
            id,
            anchor: p,
            pos: p,
            fanned: false,
            moving,
            in_combat: false,
            vel_km_per_day: speed,
            vel_bearing: bearing,
        }
    }

    #[test]
    fn moving_ship_passing_stationary_allied_ship_has_no_slowdown_or_drag() {
        for step in -40..=40 {
            let px = 200.0 + step as f32;
            let mut badges = vec![
                fleet_badge(1, 0, px, 200.0, true, 160.0, 0.5),
                fleet_badge(2, 1, 200.0, 200.0, false, 0.0, 0.0),
            ];
            layout_unit_badges(&mut badges, &[], 0);
            let mine = badges.iter().find(|b| b.id == 1).unwrap();
            let ally = badges.iter().find(|b| b.id == 2).unwrap();
            assert_eq!(mine.pos, mine.anchor, "moving player ship dragged at step {step}");
            assert!(!mine.fanned, "moving player ship should not fan at step {step}");
            assert_eq!(ally.pos, ally.anchor, "stationary allied ship dragged at step {step}");
            assert!(!ally.fanned);
        }
    }

    #[test]
    fn moving_ship_passing_moving_allied_ship_has_no_drag() {
        let mut badges = vec![
            fleet_badge(1, 0, 200.0, 200.0, true, 160.0, 1.0),
            fleet_badge(2, 1, 202.0, 200.0, true, 160.0, 1.0),
        ];
        layout_unit_badges(&mut badges, &[], 0);
        for b in &badges {
            assert_eq!(b.pos, b.anchor);
            assert!(!b.fanned);
        }
    }

    #[test]
    fn co_moving_same_owner_stack_fans_without_slowdown() {
        let mut t0 = vec![
            fleet_badge(1, 0, 100.0, 200.0, true, 160.0, 0.0),
            fleet_badge(2, 0, 100.0, 200.0, true, 160.0, 0.0),
        ];
        let mut t1 = vec![
            fleet_badge(1, 0, 125.0, 200.0, true, 160.0, 0.0),
            fleet_badge(2, 0, 125.0, 200.0, true, 160.0, 0.0),
        ];
        layout_unit_badges(&mut t0, &[], 0);
        layout_unit_badges(&mut t1, &[], 0);
        assert!(t0[0].pos.distance(t0[1].pos) >= 33.0, "co-moving stack should fan cleanly");
        assert!((t1[0].pos.x - t0[0].pos.x - 25.0).abs() < 1e-4, "co-moving stack moves at 1x speed");
        assert!((t1[1].pos.x - t0[1].pos.x - 25.0).abs() < 1e-4);
    }

    #[test]
    fn faster_own_ship_overtaking_slower_own_ship_has_no_drag() {
        let mut badges = vec![
            fleet_badge(1, 0, 200.0, 200.0, true, 160.0, 0.0),
            fleet_badge(2, 0, 204.0, 200.0, true, 125.0, 0.0),
        ];
        layout_unit_badges(&mut badges, &[], 0);
        for b in &badges {
            assert_eq!(b.pos, b.anchor);
            assert!(!b.fanned);
        }
    }

    #[test]
    fn stationary_stacked_ships_and_port_still_fan_cleanly() {
        let port = egui::pos2(200.0, 200.0);
        let mut badges = vec![
            fleet_badge(1, 0, 200.0, 200.0, false, 0.0, 0.0),
            fleet_badge(2, 1, 204.0, 200.0, false, 0.0, 0.0),
        ];
        layout_unit_badges(&mut badges, &[port], 0);
        assert!(badges[0].pos.distance(port) >= 24.0);
        assert!(badges[1].pos.distance(port) >= 24.0);
        assert!(badges[0].pos.distance(badges[1].pos) >= 26.0);
    }

    #[test]
    fn battling_stationary_fleets_fan_side_by_side_like_land_armies() {
        let mut badges = vec![
            UnitBadge { in_combat: true, ..fleet_badge(1, 0, 200.0, 200.0, false, 0.0, 0.0) },
            UnitBadge { in_combat: true, ..fleet_badge(2, 1, 206.0, 200.0, false, 0.0, 0.0) },
        ];
        layout_unit_badges(&mut badges, &[], 0);
        assert!(badges[0].fanned && badges[1].fanned, "close battling ships should fan with leader lines");
        assert!(
            badges[0].pos.distance(badges[1].pos) >= 33.0,
            "battling ships must not cover each other (dist={})",
            badges[0].pos.distance(badges[1].pos)
        );
    }

    #[test]
    fn co_moving_running_naval_battle_fans_without_slowdown() {
        let mut t0 = vec![
            UnitBadge { in_combat: true, ..fleet_badge(1, 0, 100.0, 200.0, true, 104.0, 0.0) },
            UnitBadge { in_combat: true, ..fleet_badge(2, 1, 110.0, 200.0, true, 104.0, 0.0) },
        ];
        let mut t1 = vec![
            UnitBadge { in_combat: true, ..fleet_badge(1, 0, 125.0, 200.0, true, 104.0, 0.0) },
            UnitBadge { in_combat: true, ..fleet_badge(2, 1, 135.0, 200.0, true, 104.0, 0.0) },
        ];
        layout_unit_badges(&mut t0, &[], 0);
        layout_unit_badges(&mut t1, &[], 0);
        assert!(t0[0].pos.distance(t0[1].pos) >= 33.0, "running battle ships should fan cleanly");
        assert!((t1[0].pos.x - t0[0].pos.x - 25.0).abs() < 1e-4);
        assert!((t1[1].pos.x - t0[1].pos.x - 25.0).abs() < 1e-4);
    }

    #[test]
    fn battle_sound_is_centred_overhead_and_fades_and_pans_with_distance() {
        let (here, centre) = battle_sfx_mix(0.0, 0.0, 1.3);
        let (far, right) = battle_sfx_mix(2500.0, 25.0, 1.3);
        let (_, left) = battle_sfx_mix(2500.0, 335.0, 1.3);
        assert_eq!(centre, 0.0);
        assert!(here > 0.9 && far < here && far >= 0.25);
        assert!(right > 0.5 && (right + left).abs() < 1e-4, "wraps across the antimeridian");
        assert!(battle_sfx_mix(0.0, 0.0, 2.8).0 < here, "quieter from high up");
    }
}
