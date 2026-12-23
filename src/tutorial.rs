//! Interactive step-by-step tutorial state machine, objective detection,
//! progressive-disclosure guardrails, UI callout targets, and globe beacons.
//!
//! Designed around progressive disclosure inside the calm Central Mediterranean
//! `Tutorial` theater: five acts, 21 atomic steps teaching one concept and one
//! concrete action at a time, advancing only when the player clicks Next.

use crate::campaign::{Campaign, UnitPosture, SCOUT_COST};
use crate::continuum::great_circle_km;
use crate::tech::CityBuilding;

/// Broad chapter grouping for the tutorial's progress header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TutorialAct {
    LivingMap,
    Growth,
    SeaAndIntel,
    Armies,
    StatecraftAndWar,
}

impl TutorialAct {
    pub fn numeral(self) -> &'static str {
        match self {
            Self::LivingMap => "Act I",
            Self::Growth => "Act II",
            Self::SeaAndIntel => "Act III",
            Self::Armies => "Act IV",
            Self::StatecraftAndWar => "Act V",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::LivingMap => "The Map & Time",
            Self::Growth => "Growing Your Realm",
            Self::SeaAndIntel => "Ships & Scouting",
            Self::Armies => "Armies & Tactics",
            Self::StatecraftAndWar => "Diplomacy, War & Victory",
        }
    }
}

/// Ordered tutorial lessons. Every step teaches a single mechanic and waits
/// for one clear player action (with Skip always available).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TutorialStep {
    // Act I — The Map & Time
    SurveyMap,
    UnpauseTime,
    InspectCapital,
    // Act II — Growing Your Realm
    UpgradeCity,
    FoundCity,
    BuildRoad,
    StartResearch,
    // Act III — Ships & Scouting
    SailFleet,
    BuildFleet,
    RaiseScout,
    // Act IV — Armies & Tactics
    RaiseArmy,
    MarchArmy,
    SplitAndMerge,
    ToggleStance,
    // Act V — Diplomacy, War & Victory
    InspectEmpire,
    SendSubsidy,
    ForgeAlliance,
    DeclareWar,
    BlockadePort,
    InvadePalermo,
    HoldAndWin,
}

impl TutorialStep {
    pub const ALL: [TutorialStep; 21] = [
        Self::SurveyMap,
        Self::UnpauseTime,
        Self::InspectCapital,
        Self::UpgradeCity,
        Self::FoundCity,
        Self::BuildRoad,
        Self::StartResearch,
        Self::SailFleet,
        Self::BuildFleet,
        Self::RaiseScout,
        Self::RaiseArmy,
        Self::MarchArmy,
        Self::SplitAndMerge,
        Self::ToggleStance,
        Self::InspectEmpire,
        Self::SendSubsidy,
        Self::ForgeAlliance,
        Self::DeclareWar,
        Self::BlockadePort,
        Self::InvadePalermo,
        Self::HoldAndWin,
    ];

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|&s| s == self).unwrap_or(0)
    }

    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx.min(Self::ALL.len() - 1)]
    }

    pub fn act(self) -> TutorialAct {
        match self {
            Self::SurveyMap | Self::UnpauseTime | Self::InspectCapital => TutorialAct::LivingMap,
            Self::UpgradeCity | Self::FoundCity | Self::BuildRoad | Self::StartResearch => TutorialAct::Growth,
            Self::SailFleet | Self::BuildFleet | Self::RaiseScout => TutorialAct::SeaAndIntel,
            Self::RaiseArmy | Self::MarchArmy | Self::SplitAndMerge | Self::ToggleStance => TutorialAct::Armies,
            Self::InspectEmpire
            | Self::SendSubsidy
            | Self::ForgeAlliance
            | Self::DeclareWar
            | Self::BlockadePort
            | Self::InvadePalermo
            | Self::HoldAndWin => TutorialAct::StatecraftAndWar,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::SurveyMap => "Look Around the Map",
            Self::UnpauseTime => "Start & Pause Time",
            Self::InspectCapital => "Inspect Your Capital",
            Self::UpgradeCity => "Build a City Upgrade",
            Self::FoundCity => "Found a New City",
            Self::BuildRoad => "Build a Road",
            Self::StartResearch => "Start Researching Tech",
            Self::SailFleet => "Move Your Fleet",
            Self::BuildFleet => "Build a Second Fleet",
            Self::RaiseScout => "Scout Through the Fog",
            Self::RaiseArmy => "Raise a New Army",
            Self::MarchArmy => "March Your Army",
            Self::SplitAndMerge => "Split & Merge Armies",
            Self::ToggleStance => "Switch Combat Stance",
            Self::InspectEmpire => "Check Your Empire",
            Self::SendSubsidy => "Win Friends with Gold",
            Self::ForgeAlliance => "Make an Ally",
            Self::DeclareWar => "Declare War on Carthage",
            Self::BlockadePort => "Blockade an Enemy Port",
            Self::InvadePalermo => "Invade & Capture Palermo",
            Self::HoldAndWin => "Hold Gains, Peace & Victory",
        }
    }

    pub fn body(self) -> &'static str {
        match self {
            Self::SurveyMap => {
                "The red shading shows territory Rome controls—control spreads easily across flat plains and down rivers, while mountains like the Alps naturally block it."
            }
            Self::UnpauseTime => {
                "The game runs in real time, and you can pause anytime with Space to read the map or plan orders without being rushed."
            }
            Self::InspectCapital => {
                "Cities claim the land around them, earning daily gold from farmland and supplying levies—local recruits used to raise armies and crew ships."
            }
            Self::UpgradeCity => {
                "Each city has limited upgrade slots (your capital gets an extra one): Granaries boost income and recruits, Universities speed up research, and Fortresses harden defenses."
            }
            Self::FoundCity => {
                "Founding a city expands your territory onto new farmland—you can settle inside the glowing outline (≥16% control), where bright green is richest and coastal sites become ports."
            }
            Self::BuildRoad => {
                "Roads link two cities so armies travel twice as fast, borders hold stronger along the route, and overland trade earns extra gold."
            }
            Self::StartResearch => {
                "Research unlocks major upgrades like railways, stronger ships, wider sight range, and faster orders—powered by your capital, Universities, and optional gold funding."
            }
            Self::SailFleet => {
                "Ports automatically connect into sea trade routes that earn gold unless enemies block them, so moving a fleet extends your blue sea control to keep trade and crossings safe."
            }
            Self::BuildFleet => {
                "Building a fleet drafts 4,000 coastal sailors and ties up that port's shipyard until launch; enemy blockades stall construction."
            }
            Self::RaiseScout => {
                "Enemy units hide outside your sight range, leaving fading ghosts where they were last spotted—fast Scouts cross land and water on their own and see farther from high ground."
            }
            Self::RaiseArmy => {
                "Raising an army recruits from the surrounding region day by day at 2 gold per 1,000 men (pause or cancel anytime). Draining a region's levies temporarily lowers its farm harvest until manpower recovers."
            }
            Self::MarchArmy => {
                "Armies extend your territory control wherever they march. Watch their ring: white means well supplied (reinforcing on ≥25% friendly control), amber is low, and red means cut off and starving."
            }
            Self::SplitAndMerge => {
                "Split an army (S) to cover two fronts or leave a garrison behind, and merge armies (M, up to 45k men) before a major battle. Shift-click or Shift-drag a box to command several units together."
            }
            Self::ToggleStance => {
                "Units have two stances: Engage auto-chases visible wartime enemies (default for fleets), while Hold obeys your orders strictly (default for armies). You can also right-click any visible enemy unit to pursue it."
            }
            Self::InspectEmpire => {
                "The Ledger (L) tracks Great Powers, trade bottlenecks, and Supremacy progress, while the Forces list (O) lets you jump straight to any unit or city."
            }
            Self::SendSubsidy => {
                "Neighbors won't always ally right away, and allies can grow strained over time—sending a gold subsidy in Diplomacy immediately boosts opinion (+15) and steadies a pact."
            }
            Self::ForgeAlliance => {
                "Allies share live vision, supply lines, and sea trade routes, and can fight beside you in war."
            }
            Self::DeclareWar => {
                "You must declare war before attacking a rival's cities or forces—two clicks confirm so you never start a war by accident."
            }
            Self::BlockadePort => {
                "Parking a fleet outside an enemy port chokes its sea trade routes and freezes its shipyard so it cannot build new ships."
            }
            Self::InvadePalermo => {
                "Right-click an enemy city across the sea and your army automatically marches to a friendly port, sails across, and besieges it until your local control overwhelms the defenders."
            }
            Self::HoldAndWin => {
                "Captured cities revolt after 30 days if left unguarded, so keep an army nearby until they settle—and spend spare gold so idle hoards don't leak to graft. End wars via Diplomacy → Terms using War Score, or win by conquering all rivals or holding 45% of world power for 240 days after Day 365."
            }
        }
    }

    pub fn objective(&self, campaign: &Campaign, player: usize) -> &'static str {
        match self {
            Self::SurveyMap => "Drag the map with the left mouse button to pan, or scroll to zoom.",
            Self::UnpauseTime => "Press Space (or click Play above) and let 2 days pass. Press Space anytime to pause.",
            Self::InspectCapital => "Left-click Rome on the map to open its city panel.",
            Self::UpgradeCity => "Click Granary or University in Rome's panel (or open Cities [B]).",
            Self::FoundCity => "Click City [2], then click bright-green land inside the white outline (try the Po Valley).",
            Self::BuildRoad => "Click Road [6], click Rome, then click Naples or Ravenna.",
            Self::StartResearch => "Click Choose research in the top bar (or press [T]) and pick any technology.",
            Self::SailFleet => "Left-click Classis Tyrrhena near Naples, then right-click the open water near Sail Here.",
            Self::BuildFleet => "Click Fleet [4], then click a highlighted coastal port (Naples or Ostia).",
            Self::RaiseScout => "Click Scout [5], then click Naples or Rome to recruit scouts.",
            Self::RaiseArmy => "Click Army [3], then click a highlighted city (such as Ravenna or Naples) to raise a new army.",
            Self::MarchArmy => "Left-click Legio I Italica, then right-click southern Italy to march it into position.",
            Self::SplitAndMerge => "Select Legio I Italica (or any full army) and press S—or click Split in its panel.",
            Self::ToggleStance => "Select any army or fleet and press P (or click Engage / Hold in its panel).",
            Self::InspectEmpire => "Click Ledger [L] in the top bar, or Forces and cities [O] on the right.",
            Self::SendSubsidy => "Open Diplomacy [D] and click Send [gold] next to Greece.",
            Self::ForgeAlliance => "In Diplomacy [D], click Ally next to Greece.",
            Self::DeclareWar => "Open Diplomacy [D] and click Declare war next to Carthage (twice to confirm).",
            Self::BlockadePort => "Select a fleet and right-click the water outside Carthage to blockade its port.",
            Self::InvadePalermo => "Select an army and right-click Palermo in Sicily to invade and capture it.",
            Self::HoldAndWin => {
                if !campaign.enemies_of(player).is_empty() {
                    "Open Diplomacy [D] → Terms to inspect peace options, or click Keep playing whenever you're ready."
                } else {
                    "Tutorial complete! Click Keep playing to continue freely, or return to the Start Screen."
                }
            }
        }
    }

    pub fn tip(self) -> Option<&'static str> {
        match self {
            Self::SurveyMap => Some("Press F1 anytime to see every keyboard and mouse shortcut."),
            Self::UnpauseTime => Some("Use 1×–8× (or + / −) to speed up quiet stretches, and Space to pause the instant something happens."),
            Self::InspectCapital => Some("Hover over Gold and Levies in the top bar to see daily income, upkeep, and available recruits."),
            Self::UpgradeCity => Some("Start just one upgrade for now so you save gold for the next lessons."),
            Self::FoundCity => Some("If a site is too far from your cities, wait for borders to grow or march an army there to extend control."),
            Self::BuildRoad => Some("Press Esc anytime to leave a build tool and return to normal clicking."),
            Self::StartResearch => Some("New technologies also unlock higher-tier buildings like Bastions and Grand Markets."),
            Self::SailFleet => Some("On a Mac, right-click works with two-finger click or Control+click. Use Sea and Lanes (bottom right) to inspect ocean control."),
            Self::BuildFleet => Some("Damaged fleets repair automatically within 300 km of any friendly port."),
            Self::RaiseScout => Some("Select your scouts and right-click toward Sicily or North Africa to spot Carthage's forces."),
            Self::RaiseArmy => Some("Disbanding an army on friendly land (X) sends 80% of its men back home."),
            Self::MarchArmy => Some("Hold Shift while right-clicking to force an army to march strictly overland instead of embarking."),
            Self::SplitAndMerge => Some("Select two armies together and press M to combine them back into a single stronger force."),
            Self::ToggleStance => Some("Armies that lose morale break and rout—or surrender if surrounded with no line of retreat."),
            Self::InspectEmpire => Some("Check Relations [G] anytime to view a web of friendships, alliances, and rivalries."),
            Self::SendSubsidy => Some("Subsidies have a cooldown—hover the Send button to see when you can send another."),
            Self::ForgeAlliance => Some("Once allied, Greece's vision and sea lanes connect straight into yours."),
            Self::DeclareWar => Some("Calling allies: defensive pacts trigger automatically, and offensive allies can be guided with War Targets."),
            Self::BlockadePort => Some("Hover any amber or red sea lane to see where a blockade is choking trade."),
            Self::InvadePalermo => Some("Click Palermo and press Mark for allies in its panel to ask Greece's forces to help attack it."),
            Self::HoldAndWin => Some("Right-click any built city upgrade to demolish it if you need to free up a building slot."),
        }
    }
}

/// Progressive-disclosure guardrails for the active tutorial step.
/// When no tutorial is active, [`TutorialGates::all_open`] unlocks every control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TutorialGates {
    /// Pause/resume and speed controls.
    pub allow_clock: bool,
    /// Constructing city upgrades inside the inspector or Cities ledger.
    pub allow_buildings: bool,
    /// Prevent spamming extra buildings on Step 4 after the player already started one.
    pub limit_one_building: bool,
    /// Cities ledger button (`[B]`).
    pub allow_cities_screen: bool,
    /// Bottom-center command dock visibility.
    pub show_dock: bool,
    /// Per-tile unlock flags `[Command, City, Army, Fleet, Scout, Road]`.
    pub dock_tools: [bool; 6],
    /// Research pill & Research window (`[T]`).
    pub allow_research: bool,
    /// Bottom-right map layers strip & Forces list (`[O]`).
    pub show_layers_and_forces: bool,
    /// Diplomacy (`[D]`), Relations (`[G]`), and Ledger (`[L]`).
    pub allow_diplomacy: bool,
    /// Declaring war (syncs to `Campaign::tutorial_peace_lock`).
    pub allow_war: bool,
}

impl TutorialGates {
    pub const fn all_open() -> Self {
        Self {
            allow_clock: true,
            allow_buildings: true,
            limit_one_building: false,
            allow_cities_screen: true,
            show_dock: true,
            dock_tools: [true; 6],
            allow_research: true,
            show_layers_and_forces: true,
            allow_diplomacy: true,
            allow_war: true,
        }
    }
}

/// Which HUD widget should display a pulsing brass callout frame for the current step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TutorialUiTarget {
    None,
    PlayButton,
    CitiesButton,
    ResearchPill,
    LedgerButton,
    DiplomacyButton,
    /// Index into the command dock (`0=Command, 1=City, 2=Army, 3=Fleet, 4=Scout, 5=Road`).
    DockTool(usize),
}

/// A pulsing compass beacon painted directly on the globe for the current step.
#[derive(Clone, Debug, PartialEq)]
pub struct TutorialGlobeBeacon {
    pub lat_rad: f32,
    pub lon_rad: f32,
    pub label: String,
    /// Optional focus distance when the user clicks "Show me".
    pub focus_dist: f32,
}

/// Live UI and camera signals passed into [`TutorialState::evaluate`] each frame.
#[derive(Clone, Copy, Debug)]
pub struct TutorialFrameSignals {
    pub paused: bool,
    pub camera_lat: f32,
    pub camera_lon: f32,
    pub camera_dist: f32,
    pub selected_own_city: bool,
    pub ledger_open: bool,
    pub outliner_open: bool,
    pub treaty_window_open: bool,
    pub dt_secs: f32,
}

/// Outcome of a single tutorial evaluation tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TutorialTick {
    Idle,
    /// Current step just satisfied its objective; waits for the player to click Next.
    StepCompleted(TutorialStep),
}

/// Persistent session state for the active interactive tutorial.
#[derive(Clone, Debug)]
pub struct TutorialState {
    pub active: bool,
    pub step_idx: usize,
    pub completed_mask: u32,
    pub collapsed: bool,
    /// True once the player explicitly finishes or dismisses the final step.
    pub graduated: bool,

    // Baseline snapshots taken when the tutorial begins (for clean delta checks).
    init_cam_lat: f32,
    init_cam_lon: f32,
    init_cam_dist: f32,
    init_cities: usize,
    init_roads: usize,
    init_techs: usize,
    init_fleets: usize,
    init_scouts: usize,
    init_armies: usize,
    init_captures: u32,
    init_fleet_pos: Option<(f32, f32)>,
    init_army_pos: Option<(f32, f32)>,
    saw_treaty_window: bool,
    did_split_or_merge: bool,
    did_toggle_posture: bool,
}

impl Default for TutorialState {
    fn default() -> Self {
        Self {
            active: false,
            step_idx: 0,
            completed_mask: 0,
            collapsed: false,
            graduated: false,
            init_cam_lat: 0.0,
            init_cam_lon: 0.0,
            init_cam_dist: 1.85,
            init_cities: 0,
            init_roads: 0,
            init_techs: 0,
            init_fleets: 0,
            init_scouts: 0,
            init_armies: 0,
            init_captures: 0,
            init_fleet_pos: None,
            init_army_pos: None,
            saw_treaty_window: false,
            did_split_or_merge: false,
            did_toggle_posture: false,
        }
    }
}

impl TutorialState {
    /// Start a fresh tutorial from Step 1, capturing baseline counts from `campaign`.
    pub fn start(campaign: &Campaign, cam_lat: f32, cam_lon: f32, cam_dist: f32) -> Self {
        let me = campaign.player_id();
        let init_cities = campaign.cities.iter().filter(|c| c.owner == me).count();
        let init_roads = campaign.roads.len();
        let init_techs = campaign.polities.get(me).map_or(0, |p| p.tech.unlocked.len());
        let init_fleets = campaign.fleets.iter().filter(|f| f.owner == me).count();
        let init_scouts = campaign.scouts.iter().filter(|s| s.owner == me).count();
        let init_armies = campaign.armies.iter().filter(|a| a.owner == me).count();
        let init_captures = campaign
            .polities
            .get(me)
            .map_or(0, |p| p.stats.cities_captured + p.stats.ports_captured);
        let init_fleet_pos = campaign.fleets.iter().find(|f| f.owner == me).map(|f| (f.lat, f.lon));
        let init_army_pos = campaign.armies.iter().find(|a| a.owner == me).map(|a| (a.lat, a.lon));

        Self {
            active: true,
            step_idx: 0,
            completed_mask: 0,
            collapsed: false,
            graduated: false,
            init_cam_lat: cam_lat,
            init_cam_lon: cam_lon,
            init_cam_dist: cam_dist,
            init_cities,
            init_roads,
            init_techs,
            init_fleets,
            init_scouts,
            init_armies,
            init_captures,
            init_fleet_pos,
            init_army_pos,
            saw_treaty_window: false,
            did_split_or_merge: false,
            did_toggle_posture: false,
        }
    }

    pub fn current_step(&self) -> TutorialStep {
        TutorialStep::from_index(self.step_idx)
    }

    pub fn total_steps(&self) -> usize {
        TutorialStep::ALL.len()
    }

    pub fn is_step_completed(&self, step: TutorialStep) -> bool {
        (self.completed_mask & (1u32 << step.index())) != 0
    }

    fn mark_completed(&mut self, step: TutorialStep) {
        self.completed_mask |= 1u32 << step.index();
    }

    pub fn is_final_step(&self) -> bool {
        self.step_idx + 1 >= TutorialStep::ALL.len()
    }

    /// Record that the player split or merged armies (used by Step 13).
    pub fn record_split_or_merge(&mut self) {
        if self.active {
            self.did_split_or_merge = true;
        }
    }

    /// Record that the player toggled a unit's Engage/Hold stance (used by Step 14).
    pub fn record_posture_toggle(&mut self) {
        if self.active {
            self.did_toggle_posture = true;
        }
    }

    /// Advance to the next step (or graduate on the final step).
    pub fn next_step(&mut self) {
        if !self.active {
            return;
        }
        if self.is_final_step() {
            self.finish();
        } else {
            self.step_idx += 1;
        }
    }

    /// Skip the current step (or graduate on the final step).
    pub fn skip_step(&mut self) {
        self.next_step();
    }

    /// Return to the previous step for review.
    pub fn prev_step(&mut self) {
        if !self.active || self.step_idx == 0 {
            return;
        }
        self.step_idx -= 1;
    }

    /// Jump directly to a given step index (clamped; used by headless captures / tests).
    pub fn jump_to(&mut self, idx: usize) {
        self.step_idx = idx.min(TutorialStep::ALL.len() - 1);
    }

    /// Conclude the tutorial and hand full free play to the user.
    pub fn finish(&mut self) {
        self.mark_completed(TutorialStep::HoldAndWin);
        self.active = false;
        self.graduated = true;
    }

    /// Dismiss the tutorial panel without graduating.
    pub fn dismiss(&mut self) {
        self.active = false;
    }

    /// Active progressive-disclosure guardrails for the current step.
    pub fn gates(&self) -> TutorialGates {
        if !self.active {
            return TutorialGates::all_open();
        }
        let idx = self.step_idx;
        let at_least = |s: TutorialStep| idx >= s.index();
        TutorialGates {
            allow_clock: at_least(TutorialStep::UnpauseTime),
            allow_buildings: at_least(TutorialStep::UpgradeCity),
            limit_one_building: self.current_step() == TutorialStep::UpgradeCity
                && self.is_step_completed(TutorialStep::UpgradeCity),
            allow_cities_screen: at_least(TutorialStep::UpgradeCity),
            show_dock: at_least(TutorialStep::FoundCity),
            dock_tools: [
                at_least(TutorialStep::FoundCity),
                at_least(TutorialStep::FoundCity),
                at_least(TutorialStep::RaiseArmy),
                at_least(TutorialStep::BuildFleet),
                at_least(TutorialStep::RaiseScout),
                at_least(TutorialStep::BuildRoad),
            ],
            allow_research: at_least(TutorialStep::StartResearch),
            show_layers_and_forces: at_least(TutorialStep::SailFleet),
            allow_diplomacy: at_least(TutorialStep::InspectEmpire),
            allow_war: at_least(TutorialStep::DeclareWar),
        }
    }

    /// Minimum treasury needed to comfortably complete the current spending step
    /// without ever getting stuck waiting for gold.
    pub fn required_gold_for_step(&self, campaign: &Campaign) -> Option<f32> {
        if !self.active || self.is_step_completed(self.current_step()) {
            return None;
        }
        let me = campaign.player_id();
        match self.current_step() {
            TutorialStep::UpgradeCity => {
                let g = campaign.upgrade_price(me, CityBuilding::Granary);
                let u = campaign.upgrade_price(me, CityBuilding::University);
                Some(g.max(u) + 25.0)
            }
            TutorialStep::FoundCity => Some(campaign.city_price(me) + 25.0),
            TutorialStep::BuildRoad => Some(75.0),
            TutorialStep::BuildFleet => Some(campaign.fleet_price(me) + 25.0),
            TutorialStep::RaiseScout => Some(SCOUT_COST + 25.0),
            TutorialStep::RaiseArmy => Some(85.0),
            TutorialStep::SendSubsidy => {
                let amt = if campaign.polities.len() >= 3 {
                    campaign.proactive_subsidy_gold(me, 2) as f32
                } else {
                    40.0
                };
                Some(amt + 25.0)
            }
            TutorialStep::DeclareWar | TutorialStep::InvadePalermo => Some(100.0),
            _ => None,
        }
    }

    /// Ensure the player has enough gold for the current uncompleted spending step.
    /// Returns the gold granted (`> 0.0`) when a Royal Treasury Grant was issued.
    pub fn ensure_step_gold(&self, campaign: &mut Campaign) -> f32 {
        let Some(min_gold) = self.required_gold_for_step(campaign) else {
            return 0.0;
        };
        let me = campaign.player_id();
        campaign.ensure_tutorial_treasury(me, min_gold)
    }

    /// Which HUD control should pulse for the current step.
    pub fn ui_target(&self, campaign: &Campaign) -> TutorialUiTarget {
        if !self.active || self.collapsed || self.is_step_completed(self.current_step()) {
            return TutorialUiTarget::None;
        }
        let me = campaign.player_id();
        match self.current_step() {
            TutorialStep::UnpauseTime => TutorialUiTarget::PlayButton,
            TutorialStep::UpgradeCity => TutorialUiTarget::CitiesButton,
            TutorialStep::FoundCity => TutorialUiTarget::DockTool(1),
            TutorialStep::BuildRoad => TutorialUiTarget::DockTool(5),
            TutorialStep::StartResearch => TutorialUiTarget::ResearchPill,
            TutorialStep::BuildFleet => TutorialUiTarget::DockTool(3),
            TutorialStep::RaiseScout => TutorialUiTarget::DockTool(4),
            TutorialStep::RaiseArmy => TutorialUiTarget::DockTool(2),
            TutorialStep::InspectEmpire => TutorialUiTarget::LedgerButton,
            TutorialStep::SendSubsidy | TutorialStep::ForgeAlliance | TutorialStep::DeclareWar => {
                TutorialUiTarget::DiplomacyButton
            }
            TutorialStep::HoldAndWin => {
                if !campaign.enemies_of(me).is_empty() && !self.saw_treaty_window {
                    TutorialUiTarget::DiplomacyButton
                } else {
                    TutorialUiTarget::None
                }
            }
            _ => TutorialUiTarget::None,
        }
    }

    /// Globe beacons for the current step (dynamically tracking live units/cities).
    pub fn globe_beacons(&self, campaign: &Campaign) -> Vec<TutorialGlobeBeacon> {
        if !self.active || self.collapsed || self.is_step_completed(self.current_step()) {
            return Vec::new();
        }
        let me = campaign.player_id();
        let own_city = |name: &str| {
            campaign
                .cities
                .iter()
                .find(|c| c.owner == me && c.name == name)
                .or_else(|| campaign.cities.iter().find(|c| c.owner == me && c.is_capital))
        };
        let any_city = |name: &str| campaign.cities.iter().find(|c| c.name == name);

        let mut out = Vec::new();
        match self.current_step() {
            TutorialStep::SurveyMap
            | TutorialStep::UnpauseTime
            | TutorialStep::StartResearch
            | TutorialStep::InspectEmpire
            | TutorialStep::DeclareWar => {}
            TutorialStep::InspectCapital | TutorialStep::UpgradeCity => {
                if let Some(c) = own_city("Rome") {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: c.name.clone(),
                        focus_dist: 1.55,
                    });
                }
            }
            TutorialStep::FoundCity => {
                out.push(TutorialGlobeBeacon {
                    lat_rad: 44.75f32.to_radians(),
                    lon_rad: 11.45f32.to_radians(),
                    label: "Po Valley".into(),
                    focus_dist: 1.55,
                });
            }
            TutorialStep::BuildRoad => {
                if let Some(c) = own_city("Rome") {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: c.name.clone(),
                        focus_dist: 1.60,
                    });
                }
                if let Some(c) = campaign.cities.iter().find(|c| c.owner == me && c.name == "Naples") {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: c.name.clone(),
                        focus_dist: 1.60,
                    });
                }
            }
            TutorialStep::SailFleet => {
                if let Some(f) = campaign.fleets.iter().find(|f| f.owner == me) {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: f.lat,
                        lon_rad: f.lon,
                        label: f.name.clone(),
                        focus_dist: 1.60,
                    });
                }
                out.push(TutorialGlobeBeacon {
                    lat_rad: 39.10f32.to_radians(),
                    lon_rad: 12.10f32.to_radians(),
                    label: "Sail Here".into(),
                    focus_dist: 1.65,
                });
            }
            TutorialStep::BuildFleet => {
                if let Some(p) = campaign
                    .cities
                    .iter()
                    .find(|c| c.owner == me && c.is_port() && c.name == "Naples")
                    .or_else(|| campaign.cities.iter().find(|c| c.owner == me && c.is_port()))
                {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: p.lat,
                        lon_rad: p.lon,
                        label: format!("{} (Port)", p.name),
                        focus_dist: 1.55,
                    });
                }
            }
            TutorialStep::RaiseScout => {
                if let Some(c) = campaign
                    .cities
                    .iter()
                    .find(|c| c.owner == me && c.name == "Naples")
                    .or_else(|| own_city("Rome"))
                {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: format!("Recruit Scout ({})", c.name),
                        focus_dist: 1.55,
                    });
                }
            }
            TutorialStep::RaiseArmy => {
                if let Some(c) = campaign
                    .cities
                    .iter()
                    .find(|c| c.owner == me && c.name == "Ravenna")
                    .or_else(|| own_city("Rome"))
                {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: format!("Raise Army ({})", c.name),
                        focus_dist: 1.60,
                    });
                }
            }
            TutorialStep::MarchArmy => {
                if let Some(a) = campaign.armies.iter().find(|a| a.owner == me) {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: a.lat,
                        lon_rad: a.lon,
                        label: a.name.clone(),
                        focus_dist: 1.60,
                    });
                }
                out.push(TutorialGlobeBeacon {
                    lat_rad: 39.25f32.to_radians(),
                    lon_rad: 16.15f32.to_radians(),
                    label: "Stage Here".into(),
                    focus_dist: 1.65,
                });
            }
            TutorialStep::SplitAndMerge | TutorialStep::ToggleStance => {
                if let Some(a) = campaign
                    .armies
                    .iter()
                    .filter(|a| a.owner == me)
                    .max_by(|a, b| a.men_k.total_cmp(&b.men_k))
                {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: a.lat,
                        lon_rad: a.lon,
                        label: a.name.clone(),
                        focus_dist: 1.60,
                    });
                }
            }
            TutorialStep::SendSubsidy | TutorialStep::ForgeAlliance => {
                if let Some(c) = any_city("Athens") {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: "Greece (Athens)".into(),
                        focus_dist: 1.80,
                    });
                }
            }
            TutorialStep::BlockadePort => {
                // Open water just outside Carthage's harbour mouth.
                out.push(TutorialGlobeBeacon {
                    lat_rad: 37.15f32.to_radians(),
                    lon_rad: 10.65f32.to_radians(),
                    label: "Blockade Carthage".into(),
                    focus_dist: 1.65,
                });
            }
            TutorialStep::InvadePalermo => {
                if let Some(c) = any_city("Palermo").filter(|c| c.owner != me) {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: "Palermo (Target)".into(),
                        focus_dist: 1.60,
                    });
                } else if let Some(c) = any_city("Carthage").filter(|c| c.owner != me) {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: "Carthage".into(),
                        focus_dist: 1.65,
                    });
                }
            }
            TutorialStep::HoldAndWin => {
                if let Some(c) = any_city("Palermo") {
                    out.push(TutorialGlobeBeacon {
                        lat_rad: c.lat,
                        lon_rad: c.lon,
                        label: c.name.clone(),
                        focus_dist: 1.70,
                    });
                }
            }
        }
        out
    }

    /// Primary camera focus target when the player clicks "Show me".
    pub fn focus_target(&self, campaign: &Campaign) -> Option<(f32, f32, f32)> {
        let beacons = self.globe_beacons(campaign);
        if let Some(b) = beacons.first() {
            return Some((b.lat_rad, b.lon_rad, b.focus_dist));
        }
        let me = campaign.player_id();
        campaign
            .cities
            .iter()
            .find(|c| c.owner == me && c.is_capital)
            .map(|c| (c.lat, c.lon, 1.72))
    }

    /// Check whether the current step's objective is satisfied right now.
    pub fn objective_satisfied(&self, campaign: &Campaign, sig: &TutorialFrameSignals) -> bool {
        let me = campaign.player_id();
        match self.current_step() {
            TutorialStep::SurveyMap => {
                let d_lat = (sig.camera_lat - self.init_cam_lat).abs();
                let d_lon = (sig.camera_lon - self.init_cam_lon).abs();
                let d_dist = (sig.camera_dist - self.init_cam_dist).abs();
                d_lat > 0.035 || d_lon > 0.035 || d_dist > 0.08
            }
            TutorialStep::UnpauseTime => (!sig.paused && campaign.sim_days >= 2.0) || campaign.sim_days >= 3.0,
            TutorialStep::InspectCapital => sig.selected_own_city,
            TutorialStep::UpgradeCity => campaign
                .cities
                .iter()
                .any(|c| c.owner == me && (!c.buildings.is_empty() || c.building_in_progress.is_some())),
            TutorialStep::FoundCity => {
                let own_cities = campaign.cities.iter().filter(|c| c.owner == me).count();
                own_cities > self.init_cities
            }
            TutorialStep::BuildRoad => campaign.roads.len() > self.init_roads,
            TutorialStep::StartResearch => campaign.polities.get(me).is_some_and(|p| {
                p.tech.active.is_some() || p.tech.unlocked.len() > self.init_techs
            }),
            TutorialStep::SailFleet => campaign.fleets.iter().any(|f| {
                if f.owner != me {
                    return false;
                }
                if !f.waypoints.is_empty() {
                    return true;
                }
                self.init_fleet_pos
                    .is_some_and(|(la, lo)| great_circle_km(la, lo, f.lat, f.lon) >= 40.0)
            }),
            TutorialStep::BuildFleet => {
                let fleets_now = campaign.fleets.iter().filter(|f| f.owner == me).count();
                let building_ship = campaign
                    .cities
                    .iter()
                    .any(|c| c.owner == me && c.harbour.as_ref().is_some_and(|h| h.shipyard_cooldown > 0.0));
                fleets_now > self.init_fleets || building_ship
            }
            TutorialStep::RaiseScout => {
                campaign.scouts.iter().filter(|s| s.owner == me).count() > self.init_scouts
            }
            TutorialStep::RaiseArmy => {
                campaign.armies.iter().filter(|a| a.owner == me).count() > self.init_armies
            }
            TutorialStep::MarchArmy => campaign.armies.iter().any(|a| {
                if a.owner != me {
                    return false;
                }
                if !a.waypoints.is_empty() {
                    return true;
                }
                self.init_army_pos
                    .is_some_and(|(la, lo)| great_circle_km(la, lo, a.lat, a.lon) >= 40.0)
            }),
            TutorialStep::SplitAndMerge => self.did_split_or_merge,
            TutorialStep::ToggleStance => {
                self.did_toggle_posture
                    || campaign.armies.iter().any(|a| a.owner == me && a.posture == UnitPosture::Engage)
                    || campaign.fleets.iter().any(|f| f.owner == me && f.posture == UnitPosture::Hold)
            }
            TutorialStep::InspectEmpire => sig.ledger_open || sig.outliner_open,
            TutorialStep::SendSubsidy => campaign
                .relations
                .get(me)
                .is_some_and(|row| row.iter().any(|r| r.subsidy_cd_until > 0.0)),
            TutorialStep::ForgeAlliance => !campaign.allies_of(me).is_empty(),
            TutorialStep::DeclareWar => !campaign.enemies_of(me).is_empty(),
            TutorialStep::BlockadePort => {
                let carthage = campaign.cities.iter().find(|c| c.name == "Carthage" && c.owner != me);
                let Some(port) = carthage else { return true };
                if port.harbour.as_ref().is_some_and(|h| h.blockade > 0.05) {
                    return true;
                }
                let (tlat, tlon) = port
                    .harbour
                    .as_ref()
                    .map_or((port.lat, port.lon), |h| (h.water_lat, h.water_lon));
                campaign.fleets.iter().any(|f| {
                    if f.owner != me {
                        return false;
                    }
                    let near_now = great_circle_km(f.lat, f.lon, tlat, tlon) <= 260.0;
                    let headed_there = f
                        .waypoints
                        .last()
                        .is_some_and(|&(la, lo)| great_circle_km(la, lo, tlat, tlon) <= 260.0);
                    near_now || headed_there
                })
            }
            TutorialStep::InvadePalermo => {
                let captures_now = campaign
                    .polities
                    .get(me)
                    .map_or(0, |p| p.stats.cities_captured + p.stats.ports_captured);
                let owns_palermo = campaign.cities.iter().any(|c| c.owner == me && c.name == "Palermo");
                owns_palermo || captures_now > self.init_captures
            }
            TutorialStep::HoldAndWin => sig.treaty_window_open || self.saw_treaty_window,
        }
    }

    /// Evaluate the current step by one frame. Satisfied objectives are marked
    /// complete without auto-advancing so the player chooses when to proceed.
    pub fn evaluate(&mut self, campaign: &Campaign, sig: &TutorialFrameSignals) -> TutorialTick {
        if !self.active {
            return TutorialTick::Idle;
        }
        if sig.treaty_window_open {
            self.saw_treaty_window = true;
        }
        let step = self.current_step();
        if !self.is_step_completed(step) && self.objective_satisfied(campaign, sig) {
            self.mark_completed(step);
            return TutorialTick::StepCompleted(step);
        }
        TutorialTick::Idle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::campaign::{Campaign, TUTORIAL_THEATER};
    use crate::continuum::{ContinuumWorld, Era};
    use crate::tech::{CityBuilding, TechId};
    use std::path::Path;

    fn load_world() -> ContinuumWorld {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        ContinuumWorld::load_dir(&dir).expect("data/continuum.bin and data/overlays.bin required for tests")
    }

    fn base_signals(lat: f32, lon: f32, dist: f32) -> TutorialFrameSignals {
        TutorialFrameSignals {
            paused: true,
            camera_lat: lat,
            camera_lon: lon,
            camera_dist: dist,
            selected_own_city: false,
            ledger_open: false,
            outliner_open: false,
            treaty_window_open: false,
            dt_secs: 0.05,
        }
    }

    #[test]
    fn tutorial_theater_seeds_three_mediterranean_powers_and_cordial_greece() {
        let w = load_world();
        let c = Campaign::new_for_player(&w, Era::Napoleonic, TUTORIAL_THEATER, 0);
        assert!(c.is_tutorial());
        assert_eq!(c.polities.len(), 3);
        assert_eq!(c.polities[0].name, "Rome");
        assert_eq!(c.polities[1].name, "Carthage");
        assert_eq!(c.polities[2].name, "Greece");
        assert!(c.polities[0].treasury >= 350.0, "Rome should start with a comfortable tutorial treasury");
        assert!(c.polities[0].tech.active.is_none(), "Rome should wait for the player to pick a tech in tutorial");
        let (ok, why) = c.will_accept_alliance(0, 2);
        assert!(ok, "Greece should accept Rome's alliance in tutorial, got: {why}");
        let po_lat = 44.75f32.to_radians();
        let po_lon = 11.45f32.to_radians();
        assert!(w.is_land(po_lat, po_lon, Era::Napoleonic), "Po Valley beacon must be on land");
        assert!(w.arability_at(po_lat, po_lon) >= 0.45, "Po Valley beacon should be fertile");
    }

    #[test]
    fn tutorial_progresses_through_all_five_acts_with_manual_next() {
        let w = load_world();
        let mut c = Campaign::new_for_player(&w, Era::Napoleonic, TUTORIAL_THEATER, 0);
        let (lat, lon, dist) = (41.9f32.to_radians(), 12.5f32.to_radians(), 1.85);
        let mut tut = TutorialState::start(&c, lat, lon, dist);
        let mut sig = base_signals(lat, lon, dist);

        // Step 1: SurveyMap completes without auto-advancing until player clicks Next.
        assert_eq!(tut.current_step(), TutorialStep::SurveyMap);
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::Idle);
        sig.camera_lon += 0.10;
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::SurveyMap));
        assert_eq!(tut.current_step(), TutorialStep::SurveyMap, "should wait for player to proceed");
        tut.next_step();
        assert_eq!(tut.current_step(), TutorialStep::UnpauseTime);

        // Step 2: UnpauseTime
        assert_eq!(tut.ui_target(&c), TutorialUiTarget::PlayButton);
        sig.paused = false;
        c.sim_days = 2.5;
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::UnpauseTime));
        assert_eq!(tut.ui_target(&c), TutorialUiTarget::None);
        tut.next_step();

        // Step 3: InspectCapital
        assert_eq!(tut.current_step(), TutorialStep::InspectCapital);
        sig.selected_own_city = true;
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::InspectCapital));
        tut.next_step();

        // Step 4: UpgradeCity
        let rome_id = c.cities.iter().find(|ci| ci.owner == 0 && ci.name == "Rome").unwrap().id;
        c.build_city_upgrade(0, rome_id, CityBuilding::Granary).expect("build Granary in Rome");
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::UpgradeCity));

        // Step 7: StartResearch
        tut.jump_to(TutorialStep::StartResearch.index());
        assert_eq!(tut.ui_target(&c), TutorialUiTarget::ResearchPill);
        let next_tech = TechId::ALL
            .into_iter()
            .find(|&t| c.polities[0].tech.can_research(t))
            .expect("Napoleonic era has researchable Tier 2 techs");
        c.set_active_tech(0, next_tech).expect("pick tech");
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::StartResearch));

        // Step 13 & 14: SplitAndMerge & ToggleStance
        tut.jump_to(TutorialStep::SplitAndMerge.index());
        let army_id = c.armies.iter().find(|a| a.owner == 0).expect("Rome starting army").id;
        let _new_id = c.split_army(army_id, 0.5).expect("split Legio I Italica");
        tut.record_split_or_merge();
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::SplitAndMerge));

        tut.next_step();
        assert_eq!(tut.current_step(), TutorialStep::ToggleStance);
        c.armies.iter_mut().find(|a| a.id == army_id).unwrap().posture = UnitPosture::Engage;
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::ToggleStance));

        // Step 15: InspectEmpire
        tut.next_step();
        assert_eq!(tut.current_step(), TutorialStep::InspectEmpire);
        assert_eq!(tut.ui_target(&c), TutorialUiTarget::LedgerButton);
        sig.ledger_open = true;
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::InspectEmpire));

        // Step 16: SendSubsidy
        tut.next_step();
        assert_eq!(tut.current_step(), TutorialStep::SendSubsidy);
        c.send_subsidy(0, 2).expect("send subsidy to Greece");
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::SendSubsidy));

        // Step 17: ForgeAlliance
        tut.next_step();
        assert_eq!(tut.current_step(), TutorialStep::ForgeAlliance);
        c.propose_alliance(0, 2).expect("ally with Greece");
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::ForgeAlliance));

        // Step 18: DeclareWar
        tut.next_step();
        assert_eq!(tut.current_step(), TutorialStep::DeclareWar);
        assert!(tut.gates().allow_war);
        c.tutorial_peace_lock = false;
        c.declare_war(0, 1).expect("declare war on Carthage");
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::DeclareWar));

        // Step 19: BlockadePort
        tut.next_step();
        assert_eq!(tut.current_step(), TutorialStep::BlockadePort);
        let fleet_id = c.fleets.iter().find(|f| f.owner == 0).expect("Rome starting fleet").id;
        c.order_fleet(&w, fleet_id, 37.15f32.to_radians(), 10.65f32.to_radians())
            .expect("fleet should reach Carthage blockade point");
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::BlockadePort));

        // Step 21: HoldAndWin
        tut.jump_to(TutorialStep::HoldAndWin.index());
        sig.treaty_window_open = true;
        assert_eq!(tut.evaluate(&c, &sig), TutorialTick::StepCompleted(TutorialStep::HoldAndWin));
        assert!(tut.active);
        tut.finish();
        assert!(!tut.active);
        assert!(tut.graduated);
    }

    #[test]
    fn tutorial_guardrails_block_early_war_unlock_progressively_and_grant_gold() {
        let w = load_world();
        let mut c = Campaign::new_for_player(&w, Era::Napoleonic, TUTORIAL_THEATER, 0);
        let (lat, lon, dist) = (41.9f32.to_radians(), 12.5f32.to_radians(), 1.85);
        let mut tut = TutorialState::start(&c, lat, lon, dist);

        assert!(c.tutorial_peace_lock);
        assert!(c.can_declare_war(0, 1).is_err());
        assert!(c.can_declare_war(1, 0).is_err());
        c.sim_days = 150.0;
        assert!(c.can_declare_war(1, 0).is_err());

        let g1 = tut.gates();
        assert!(!g1.allow_clock);
        assert!(!g1.allow_buildings);
        assert!(!g1.show_dock);
        assert!(!g1.allow_research);
        assert!(!g1.allow_diplomacy);
        assert!(!g1.allow_war);

        // Step 5 (FoundCity): dock appears with Command & City unlocked, Army & Fleet still locked
        tut.jump_to(TutorialStep::FoundCity.index());
        let g5 = tut.gates();
        assert!(g5.show_dock);
        assert!(g5.dock_tools[1]);
        assert!(!g5.dock_tools[2]);
        assert!(!g5.dock_tools[3]);

        // Step 11 (RaiseArmy): Army [3] unlocks
        tut.jump_to(TutorialStep::RaiseArmy.index());
        assert!(tut.gates().dock_tools[2]);

        // Low-gold safety net works for BuildFleet and SendSubsidy
        tut.jump_to(TutorialStep::BuildFleet.index());
        c.polities[0].treasury = 5.0;
        let granted = tut.ensure_step_gold(&mut c);
        assert!(granted > 50.0, "expected automatic treasury grant, got {granted}");
        assert!(c.polities[0].treasury >= c.fleet_price(0));

        tut.jump_to(TutorialStep::SendSubsidy.index());
        c.polities[0].treasury = 0.0;
        let granted_sub = tut.ensure_step_gold(&mut c);
        assert!(granted_sub > 20.0);
        assert!(c.can_send_subsidy(0, 2).is_ok());

        // Verify Classis Tyrrhena can sail straight to the Tyrrhenian Sea beacon waypoint
        let fleet_id = c.fleets.iter().find(|f| f.owner == 0).expect("Rome starting fleet").id;
        c.order_fleet(&w, fleet_id, 39.10f32.to_radians(), 12.10f32.to_radians())
            .expect("Classis Tyrrhena should find a sea route to the Tyrrhenian Sea waypoint");
        assert!(!c.fleet(fleet_id).unwrap().waypoints.is_empty());
    }
}
