//! Onboarding guides & tactical training:
//!
//! 1. [`TutorialState`]: lightweight non-blocking 5-step Field Guide shown on a
//!    player's first regular campaign (and replayable from Settings).
//! 2. [`GuidedTutorial`]: full 10-stage interactive curriculum for the dedicated
//!    `"Tutorial"` scenario (3-power Western Europe map), covering every action
//!    and simulation mechanic in Natural Frontiers with live objective tracking,
//!    camera beacons, UI spotlight cues, and save/load persistence.
//! 3. [`TacticsDrillState`]: standalone pre-staged warfighting drills (flanking,
//!    river crossings, fortress sieges, amphibious landings, defensive lines)
//!    selectable under the Start Screen's Tutorial tile.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// 1. Lightweight 5-step Field Guide (regular campaigns)
// ---------------------------------------------------------------------------

/// High-level player actions that acknowledge the current field-guide step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TutorialEvent {
    Unpaused,
    OrderedUnit,
    SelectedSiteOrFleet,
    OpenedDiplomacyOrTech,
}

/// Static copy for one step of the field guide.
#[derive(Clone, Copy, Debug)]
pub struct TutorialStep {
    pub title: &'static str,
    pub body: &'static str,
    pub hint: &'static str,
    pub goal: Option<TutorialEvent>,
}

pub const TUTORIAL_STEPS: [TutorialStep; 5] = [
    TutorialStep {
        title: "Influence is a fluid",
        body: "Cities and armies radiate authority across plains and rivers while mountains and deserts dam it back. There are no hard borders—the luminous wash is your realm.",
        hint: "Drag to turn the globe, scroll to zoom, or press Space to unpause.",
        goal: Some(TutorialEvent::Unpaused),
    },
    TutorialStep {
        title: "Armies & fluid supply",
        body: "Left-click an army and right-click the globe to march; overseas orders embark automatically through friendly ports. Armies reinforce in >=25% friendly influence and starve if cut off.",
        hint: "Select one of your armies and right-click a destination to issue an order.",
        goal: Some(TutorialEvent::OrderedUnit),
    },
    TutorialStep {
        title: "Ports, lanes & straits",
        body: "Coastal cities link into maritime trade trunks that fund your treasury. Patrol narrow straits with fleets to guard your own lanes—or blockade a rival's overseas supply.",
        hint: "Click any coastal city or fleet to inspect its shipping lanes and sea control.",
        goal: Some(TutorialEvent::SelectedSiteOrFleet),
    },
    TutorialStep {
        title: "Sieges, capture & unrest",
        body: "March an army onto an enemy city to besiege and take it. Captured cities begin restless and pay little until garrisoned; neglect them and they revolt.",
        hint: "Use the command dock [1–6] below to found cities, raise armies, launch scouts, or lay roads.",
        goal: None,
    },
    TutorialStep {
        title: "Diplomacy, research & victory",
        body: "Campaigns open at peace. Forge alliances or declare war in Diplomacy [D], advance through eras in Research [T], and hold Supremacy—or conquer every rival—to win.",
        hint: "Open Diplomacy [D] or Research [T], or click Finish to command freely.",
        goal: Some(TutorialEvent::OpenedDiplomacyOrTech),
    },
];

/// Live state for the optional field guide overlay on non-tutorial campaigns.
#[derive(Clone, Debug, Default)]
pub struct TutorialState {
    pub active: bool,
    pub step: usize,
    pub goal_met: bool,
}

impl TutorialState {
    /// Start at step 0 if the player hasn't finished or skipped the guide yet.
    pub fn for_new_campaign(already_completed: bool) -> Self {
        Self {
            active: !already_completed,
            step: 0,
            goal_met: false,
        }
    }

    pub fn restart(&mut self) {
        self.active = true;
        self.step = 0;
        self.goal_met = false;
    }

    pub fn current(&self) -> Option<&'static TutorialStep> {
        self.active.then(|| &TUTORIAL_STEPS[self.step.min(TUTORIAL_STEPS.len() - 1)])
    }

    pub fn total_steps(&self) -> usize {
        TUTORIAL_STEPS.len()
    }

    pub fn is_last(&self) -> bool {
        self.step + 1 >= TUTORIAL_STEPS.len()
    }

    /// Record a player action; marks the current step's goal complete when it matches.
    pub fn record(&mut self, ev: TutorialEvent) {
        if let Some(cur) = self.current() {
            if cur.goal == Some(ev) {
                self.goal_met = true;
            }
        }
    }

    /// Advance to the next step. Returns `true` when the guide finishes.
    pub fn next(&mut self) -> bool {
        if !self.active {
            return false;
        }
        if self.step + 1 >= TUTORIAL_STEPS.len() {
            self.active = false;
            self.goal_met = false;
            return true;
        }
        self.step += 1;
        self.goal_met = false;
        false
    }

    pub fn prev(&mut self) {
        if self.active && self.step > 0 {
            self.step -= 1;
            self.goal_met = false;
        }
    }

    pub fn dismiss(&mut self) {
        self.active = false;
        self.goal_met = false;
    }
}

// ---------------------------------------------------------------------------
// 2. Full 10-stage Interactive Tutorial Scenario ("Tutorial")
// ---------------------------------------------------------------------------

/// Concrete player actions and world milestones tracked across the 10-stage
/// interactive tutorial. Each variant maps to a stable bit index (`0..64`) so
/// early accomplishments carry forward seamlessly into later stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GuidedEvent {
    MovedCamera = 0,
    Unpaused = 1,
    ToggledMapLayer = 2,
    SelectedOwnArmy = 3,
    OrderedArmy = 4,
    HaltedUnit = 5,
    RaisedArmy = 6,
    SplitArmy = 7,
    ChangedPosture = 8,
    MergedArmies = 9,
    FoundedCity = 10,
    BuiltCityUpgrade = 11,
    BuiltRoad = 12,
    InspectedPort = 13,
    OrderedFleet = 14,
    BuiltFleet = 15,
    OpenedResearch = 16,
    PickedTech = 17,
    SetResearchFunding = 18,
    OpenedLedger = 19,
    RaisedScout = 20,
    OrderedScout = 21,
    SpottedRivalUnit = 22,
    OpenedDiplomacy = 23,
    ForgedAlliance = 24,
    SetWarTarget = 25,
    DeclaredWar = 26,
    EngagedOrBlockaded = 27,
    CapturedCity = 28,
    OfferedPeaceOrWon = 29,
    ReturnedToCommand = 30,
    SentSubsidy = 31,
    QueuedWaypoint = 32,
}

impl GuidedEvent {
    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << (self as u8)
    }

    /// True when this objective requires clicking to select/order units or cities
    /// on the globe (so being stuck in a build mode `2`–`6` would block it).
    pub const fn needs_command_mode(self) -> bool {
        matches!(
            self,
            Self::SelectedOwnArmy
                | Self::OrderedArmy
                | Self::QueuedWaypoint
                | Self::HaltedUnit
                | Self::ReturnedToCommand
                | Self::SplitArmy
                | Self::ChangedPosture
                | Self::MergedArmies
                | Self::InspectedPort
                | Self::OrderedFleet
                | Self::OrderedScout
                | Self::SetWarTarget
        )
    }
}

/// Which HUD control should gently pulse with a spotlight cue during a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spotlight {
    None,
    Clock,
    MapLayers,
    Inspector,
    /// Bottom command dock slot (`1..=6`: Command, City, Army, Fleet, Scout, Road).
    Dock(u8),
    TopDiplomacy,
    TopCities,
    TopResearch,
    TopLedger,
    /// Inside the Research window: available tech cards.
    TechPick,
    /// Inside the Research window: top-right `Patronage, gold a day` selector.
    TechPatronage,
}

/// Which of the player's units an order beacon asks them to select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuidedUnit {
    Army,
    Fleet,
    Scout,
}

/// Where to draw the golden Tutorial compass beacon on the globe and where
/// "Show on map" should pan the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BeaconTarget {
    Coords {
        lat_deg: f32,
        lon_deg: f32,
        dist: f32,
        label: &'static str,
    },
    OwnArmy,
    OwnPort,
    /// One of the player's own cities, by name.
    OwnCity(&'static str),
    /// Two of the player's cities to link: the first, then the other once the road is begun.
    RoadBetween(&'static str, &'static str),
    /// A unit to select, then where to send it once it is selected.
    Order {
        unit: GuidedUnit,
        lat_deg: f32,
        lon_deg: f32,
        label: &'static str,
    },
    RivalFrontier,
    FriendlyCapital,
    RivalCapital,
}

/// One live-checked objective inside a tutorial stage.
#[derive(Clone, Copy, Debug)]
pub struct ObjectiveSpec {
    pub event: GuidedEvent,
    pub label: &'static str,
    pub spotlight: Spotlight,
    /// Beacon while this objective is next; `None` keeps the stage's own beacon.
    pub beacon: Option<BeaconTarget>,
}

/// Static curriculum definition for one stage of the interactive Tutorial scenario.
#[derive(Clone, Copy, Debug)]
pub struct StageSpec {
    pub title: &'static str,
    pub short_title: &'static str,
    pub briefing: &'static str,
    pub tip: &'static str,
    pub objectives: &'static [ObjectiveSpec],
    pub beacon: Option<BeaconTarget>,
    /// Keeps AI peace guard active during peaceful learning stages.
    pub peace_guarded: bool,
}

pub const GUIDED_STAGES: [StageSpec; 10] = [
    // Stage 1
    StageSpec {
        title: "The Living Map & Time",
        short_title: "Map & Time",
        briefing: "In Natural Frontiers, influence is a fluid. Your cities radiate glowing territory across fertile plains and rivers, while mountains like the Pyrenees dam it back. Pausing is your superpower—take all the time you need.",
        tip: "Drag to turn the globe, scroll to zoom, Space to pause/resume, and + / − to change speed. Hover Treasury or Manpower at the top for live breakdowns.",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::MovedCamera,
                label: "Drag or scroll the globe to survey France, Britain, and Spain",
                spotlight: Spotlight::None,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::Unpaused,
                label: "Press Space (or click Play) to unpause and let time flow",
                spotlight: Spotlight::Clock,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::ToggledMapLayer,
                label: "Toggle a map layer at bottom-right (Sea, Lanes, Names) or Forces [O]",
                spotlight: Spotlight::MapLayers,
                beacon: None,
            },
        ],
        beacon: Some(BeaconTarget::Coords {
            lat_deg: 45.0,
            lon_deg: 1.5,
            dist: 1.72,
            label: "France & the Pyrenees",
        }),
        peace_guarded: true,
    },
    // Stage 2
    StageSpec {
        title: "Armies, Waypoints & Supply",
        short_title: "Armies & Supply",
        briefing: "Left-click an army and right-click the globe to march. Hold Shift + right-click to chain multiple waypoints into a curved flanking or detour route (and watch the day ETA badge at the end to time pincers); hold Option/Alt + right-click to force an overland march. A unit's rim shows supply: white is Supplied, amber is Strained, red is Cut off.",
        tip: "Chaining waypoints while paused (or right after issuing an order) shares one command grace window. Crossing an unbridged river slows armies to 30% and leaves them Exposed—friendly cities and roads provide safe bridges. Halting [H] lets a supplied army entrench for cover.",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::SelectedOwnArmy,
                label: "Left-click Armée du Nord (or pick it in Forces and cities)",
                spotlight: Spotlight::Inspector,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::OrderedArmy,
                label: "Right-click southern France to start marching toward the frontier",
                spotlight: Spotlight::Inspector,
                beacon: Some(BeaconTarget::Order {
                    unit: GuidedUnit::Army,
                    lat_deg: 44.0,
                    lon_deg: 1.35,
                    label: "First stop",
                }),
            },
            ObjectiveSpec {
                event: GuidedEvent::QueuedWaypoint,
                label: "Hold Shift + right-click a second spot to chain a multi-waypoint leg",
                spotlight: Spotlight::Inspector,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::HaltedUnit,
                label: "Press H (or click Halt in the inspector) to stop and hold ground",
                spotlight: Spotlight::Inspector,
                beacon: None,
            },
        ],
        beacon: Some(BeaconTarget::OwnArmy),
        peace_guarded: true,
    },
    // Stage 3
    StageSpec {
        title: "Raising & Maneuvering Forces",
        short_title: "Maneuvers",
        briefing: "Build tools (keys 2–6) make clicks place things instead of selecting units—always press 1, Esc, or click Done to return to Command mode. Armies draft men from the arable basin around a friendly city; Split [S] to divide forces, Merge [M] to mass them, and toggle Posture [P] between Engage and Hold.",
        tip: "Mustering armies can be paused, deployed early, or cancelled in their inspector. Shift-click, Shift-drag a box, or double-click to multi-select; press X on friendly land to disband and return 80% of men home.",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::RaisedArmy,
                label: "Press 3 (Army) and click near Paris or Lyon to start a muster",
                spotlight: Spotlight::Dock(3),
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::ReturnedToCommand,
                label: "Switch back to Command mode to select units again (press 1, Esc, or click Done)",
                spotlight: Spotlight::Dock(1),
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::SplitArmy,
                label: "Select an army and press S (or click Split) to form a detachment",
                spotlight: Spotlight::Inspector,
                beacon: Some(BeaconTarget::OwnArmy),
            },
            ObjectiveSpec {
                event: GuidedEvent::ChangedPosture,
                label: "Press P (or click Posture) to switch between Engage and Hold",
                spotlight: Spotlight::Inspector,
                beacon: Some(BeaconTarget::OwnArmy),
            },
            ObjectiveSpec {
                event: GuidedEvent::MergedArmies,
                label: "Select two armies (Shift-click or box-drag) and press M to merge",
                spotlight: Spotlight::Inspector,
                beacon: Some(BeaconTarget::OwnArmy),
            },
        ],
        beacon: Some(BeaconTarget::Coords {
            lat_deg: 48.86,
            lon_deg: 2.35,
            dist: 1.55,
            label: "Paris Basin",
        }),
        peace_guarded: true,
    },
    // Stage 4
    StageSpec {
        title: "Cities, Buildings & Roads",
        short_title: "Cities & Roads",
        briefing: "Press 2 (City) to reveal the fertility heatmap and found a settlement inside your glowing frontier—coastal sites become Ports! Return to Command [1 / Esc] to click any city and build upgrades, or press 6 (Road) to link two cities.",
        tip: "Granaries boost levies, Markets earn tax, Universities generate research, Depots speed reinforcement, and Fortresses double siege hold. Highways bridge rivers, speed marches, and carry overland trade. Manage all cities in Cities [B].",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::FoundedCity,
                label: "Press 2 (City) and found a settlement on fertile green land",
                spotlight: Spotlight::Dock(2),
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::BuiltCityUpgrade,
                label: "Return to Command [1/Esc], click Paris (or open Cities [B]), and build any upgrade",
                spotlight: Spotlight::TopCities,
                beacon: Some(BeaconTarget::OwnCity("Paris")),
            },
            ObjectiveSpec {
                event: GuidedEvent::BuiltRoad,
                label: "Press 6 (Road), click Paris, then click Lyon (press Esc when done)",
                spotlight: Spotlight::Dock(6),
                beacon: Some(BeaconTarget::RoadBetween("Paris", "Lyon")),
            },
        ],
        beacon: Some(BeaconTarget::Coords {
            lat_deg: 47.20,
            lon_deg: -1.55,
            dist: 1.55,
            label: "Nantes (Fertile Coast)",
        }),
        peace_guarded: true,
    },
    // Stage 5
    StageSpec {
        title: "Ports, Fleets & Sea Lanes",
        short_title: "Sea Power",
        briefing: "Coastal ports link automatically into maritime shipping lanes that fund your treasury and boost coastal authority. Notice your Brest–Marseille lane squeezing past Spain at Gibraltar—hostile fleets there can choke your trade!",
        tip: "Remember to press 1 or Esc (Command) whenever you want to click a port or select a fleet. Ordering an army across water embarks it via a friendly port, but convoys are vulnerable to fleets and open-beach landings leave troops exposed.",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::InspectedPort,
                label: "In Command mode [1/Esc], click Marseille or Brest to inspect its shipping lanes",
                spotlight: Spotlight::Inspector,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::OrderedFleet,
                label: "Select Marseille Squadron and right-click the Western Med to patrol",
                spotlight: Spotlight::Inspector,
                beacon: Some(BeaconTarget::Order {
                    unit: GuidedUnit::Fleet,
                    lat_deg: 41.6,
                    lon_deg: 6.0,
                    label: "Patrol here",
                }),
            },
            ObjectiveSpec {
                event: GuidedEvent::BuiltFleet,
                label: "Press 4 (Fleet) and click Marseille or Brest to launch a new squadron",
                spotlight: Spotlight::Dock(4),
                beacon: None,
            },
        ],
        beacon: Some(BeaconTarget::OwnPort),
        peace_guarded: true,
    },
    // Stage 6
    StageSpec {
        title: "Research & State Finances",
        short_title: "Tech & Economy",
        briefing: "Open Research [T] to explore 36 technologies across 6 branches—unlocking Tier 2 advances your realm into the Rail Era (Railways, Steamships, Telegraph). Use Patronage in the top-right of Research to turn spare gold into faster breakthroughs.",
        tip: "Open the Ledger [L] to compare Powers, Trade, and Chronicle. Large realms pay Governing Costs, and an idle gold hoard leaks to Graft—keep investing in cities, roads, forces, and research.",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::OpenedResearch,
                label: "Press T (or click Research) to open the technology tree",
                spotlight: Spotlight::TopResearch,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::PickedTech,
                label: "Click any brass-edged tech card to switch research (e.g. Steam & Ironclads)",
                spotlight: Spotlight::TechPick,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::SetResearchFunding,
                label: "Click 1.5 or higher next to 'Patronage, gold a day' (top-right of Research)",
                spotlight: Spotlight::TechPatronage,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::OpenedLedger,
                label: "Close Research and press L (or click Ledger) to check Powers and Trade",
                spotlight: Spotlight::TopLedger,
                beacon: None,
            },
        ],
        beacon: None,
        peace_guarded: true,
    },
    // Stage 7
    StageSpec {
        title: "Fog of War & Scouting",
        short_title: "Scouts & Fog",
        briefing: "Terrain stays clear like an atlas, while rival units hide in Military Fog until spotted—leaving 45-day last-seen ghosts if they vanish. High ground boosts vision and mountain ridges block it. AI realms obey the exact same fog.",
        tip: "Press 5 (Scout) to raise fast, long-sighted riders who can even launch dispatch boats from any coast, then press 1 or Esc (Command) to select and order them. Right-clicking a visible enemy unit orders Pursuit.",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::RaisedScout,
                label: "Press 5 (Scout) and click near Lyon or Bordeaux to raise riders",
                spotlight: Spotlight::Dock(5),
                beacon: Some(BeaconTarget::OwnCity("Bordeaux")),
            },
            ObjectiveSpec {
                event: GuidedEvent::OrderedScout,
                label: "Switch to Command [1/Esc], select your Scout, and right-click toward Spain",
                spotlight: Spotlight::Inspector,
                beacon: Some(BeaconTarget::Order {
                    unit: GuidedUnit::Scout,
                    lat_deg: 42.1,
                    lon_deg: -0.6,
                    label: "Ride here",
                }),
            },
            ObjectiveSpec {
                event: GuidedEvent::SpottedRivalUnit,
                label: "Ride close enough to spot a Spanish army or fleet through the fog",
                spotlight: Spotlight::None,
                beacon: None,
            },
        ],
        beacon: Some(BeaconTarget::RivalFrontier),
        peace_guarded: true,
    },
    // Stage 8
    StageSpec {
        title: "Diplomacy & Alliances",
        short_title: "Diplomacy",
        briefing: "Campaigns open at peace. Open Diplomacy [D] (and Relations [G]) to read opinion drivers. Send a Gold Subsidy to warm relations, then forge an Alliance with Britain for shared vision, supply, trade lanes, and mutual defense.",
        tip: "In regular campaigns, strained allies may ask for subsidies and runaway leaders spark Coalitions. Once you declare war in the next stage, Britain will fight alongside you and follow your Allied War Target!",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::OpenedDiplomacy,
                label: "Press D (or click Diplomacy) to review Britain and Spain",
                spotlight: Spotlight::TopDiplomacy,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::SentSubsidy,
                label: "Send a Gold Subsidy to Britain in Diplomacy [D] to build goodwill",
                spotlight: Spotlight::TopDiplomacy,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::ForgedAlliance,
                label: "Propose an Alliance with Britain (they welcome your pact!)",
                spotlight: Spotlight::TopDiplomacy,
                beacon: None,
            },
        ],
        beacon: Some(BeaconTarget::FriendlyCapital),
        peace_guarded: true,
    },
    // Stage 9
    StageSpec {
        title: "War, Sieges & Occupation",
        short_title: "War & Sieges",
        briefing: "Time for steel! Declare War on Spain (requires a second click to confirm)—allied Britain joins you and you can now mark a Spanish city as a War Target for Britain. Outnumbered, flanked, cut-off, or fording armies lose Morale and Rout for 8 days.",
        tip: "Park a fleet off Barcelona to blockade Spanish trade. Besiege a city from the same river bank and hold ~4 days to capture it. Newly taken cities start Restless—keep an army nearby to garrison them or they revolt after 30 days!",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::DeclaredWar,
                label: "Declare War on Spain in Diplomacy [D] (allied Britain joins you!)",
                spotlight: Spotlight::TopDiplomacy,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::SetWarTarget,
                label: "In Command [1/Esc], click Barcelona or Zaragoza and click 'Mark for allies'",
                spotlight: Spotlight::Inspector,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::EngagedOrBlockaded,
                label: "Engage Spanish forces on land or sea, or blockade Barcelona with a fleet",
                spotlight: Spotlight::None,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::CapturedCity,
                label: "Besiege and capture a Spanish city (like Zaragoza or Barcelona)",
                spotlight: Spotlight::None,
                beacon: None,
            },
        ],
        beacon: Some(BeaconTarget::RivalFrontier),
        peace_guarded: false,
    },
    // Stage 10
    StageSpec {
        title: "Peace Terms, Victory & Multiplayer",
        short_title: "Victory & MP",
        briefing: "Captured cities and battles build War Score. Open Diplomacy [D] → Terms to draft a Peace Treaty demanding cities or gold—or conquer Spain outright! Campaigns are won by Conquest or by holding Supremacy (45%+ power for 240 days after Day 365).",
        tip: "Ready for Multiplayer? Online tables use the exact same controls, plus Quorum Pause, Table Chat / Private DMs, and Map Pings. Press F1 anytime for the complete controls sheet!",
        objectives: &[ObjectiveSpec {
            event: GuidedEvent::OfferedPeaceOrWon,
            label: "Open Diplomacy [D] → Terms and offer a Peace Treaty (or conquer Spain)",
            spotlight: Spotlight::TopDiplomacy,
                beacon: None,
        }],
        beacon: Some(BeaconTarget::RivalCapital),
        peace_guarded: false,
    },
];

/// Serializable progress for the 10-stage interactive Tutorial scenario.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuidedTutorial {
    pub active: bool,
    pub stage: usize,
    #[serde(default)]
    pub stage_done_mask: u16,
    #[serde(default)]
    pub completed_stages: u16,
    #[serde(default)]
    pub collapsed: bool,
    #[serde(default)]
    pub graduated: bool,
    /// Bitmask of [`GuidedEvent`]s completed at any point in this tutorial run.
    #[serde(default)]
    pub achieved_events: u64,
}

impl GuidedTutorial {
    /// Start a fresh 10-stage guided tutorial at Stage 1.
    pub fn start_new() -> Self {
        Self {
            active: true,
            stage: 0,
            stage_done_mask: 0,
            completed_stages: 0,
            collapsed: false,
            graduated: false,
            achieved_events: 0,
        }
    }

    pub fn inactive() -> Self {
        Self::default()
    }

    pub fn total_stages(&self) -> usize {
        GUIDED_STAGES.len()
    }

    pub fn current(&self) -> Option<&'static StageSpec> {
        self.active
            .then(|| &GUIDED_STAGES[self.stage.min(GUIDED_STAGES.len() - 1)])
    }

    pub fn is_last(&self) -> bool {
        self.stage + 1 >= GUIDED_STAGES.len()
    }

    /// Whether the Tutorial peace guard should currently be active.
    pub fn should_peace_guard(&self) -> bool {
        self.current().is_some_and(|st| st.peace_guarded)
    }

    /// Whether objective `idx` of the current stage is complete.
    pub fn objective_done(&self, idx: usize) -> bool {
        (self.stage_done_mask & (1u16 << idx)) != 0
    }

    /// Count of `(done, total)` objectives in the current stage.
    pub fn stage_counts(&self) -> (usize, usize) {
        let Some(st) = self.current() else { return (0, 0) };
        let total = st.objectives.len();
        let done = (0..total).filter(|&i| self.objective_done(i)).count();
        (done, total)
    }

    /// True once every objective in the current stage is checked off.
    pub fn stage_complete(&self) -> bool {
        let (done, total) = self.stage_counts();
        total > 0 && done >= total
    }

    /// The HUD spotlight for the first unfinished objective in the current stage.
    pub fn active_spotlight(&self) -> Spotlight {
        let Some(st) = self.current() else { return Spotlight::None };
        for (i, obj) in st.objectives.iter().enumerate() {
            if !self.objective_done(i) {
                return obj.spotlight;
            }
        }
        Spotlight::None
    }

    /// The first unfinished objective in the current stage, if any.
    pub fn next_objective(&self) -> Option<&'static ObjectiveSpec> {
        let st = self.current()?;
        st.objectives
            .iter()
            .enumerate()
            .find(|(i, _)| !self.objective_done(*i))
            .map(|(_, obj)| obj)
    }

    /// The beacon for the next unfinished objective; none once the stage is complete.
    pub fn active_beacon(&self) -> Option<BeaconTarget> {
        let st = self.current()?;
        self.next_objective()?.beacon.or(st.beacon)
    }

    /// Record a player action or live campaign milestone. Returns `true` if this
    /// call newly checked off an objective in the current stage (for SFX cue).
    pub fn record(&mut self, ev: GuidedEvent) -> bool {
        if !self.active {
            return false;
        }
        self.achieved_events |= ev.bit();
        self.sync_current_stage_mask()
    }

    /// Check off any objective on the current stage whose event is already in
    /// `achieved_events`. Returns `true` if at least one objective flipped on.
    fn sync_current_stage_mask(&mut self) -> bool {
        let Some(st) = self.current() else { return false };
        let prev = self.stage_done_mask;
        for (i, obj) in st.objectives.iter().enumerate() {
            if (self.achieved_events & obj.event.bit()) != 0 {
                self.stage_done_mask |= 1u16 << i;
            }
        }
        let changed = self.stage_done_mask != prev;
        if self.stage_complete() {
            self.completed_stages |= 1u16 << self.stage;
        }
        changed
    }

    /// Jump directly to stage `idx` (0-based), preserving previously achieved events.
    pub fn go_to(&mut self, idx: usize) {
        if !self.active || idx >= GUIDED_STAGES.len() {
            return;
        }
        self.stage = idx;
        self.stage_done_mask = 0;
        self.collapsed = false;
        self.sync_current_stage_mask();
    }

    /// Advance to the next stage. Returns `true` when graduating after Stage 10.
    pub fn next(&mut self) -> bool {
        if !self.active {
            return false;
        }
        self.completed_stages |= 1u16 << self.stage;
        if self.stage + 1 >= GUIDED_STAGES.len() {
            self.active = false;
            self.graduated = true;
            return true;
        }
        self.stage += 1;
        self.stage_done_mask = 0;
        self.sync_current_stage_mask();
        false
    }

    pub fn prev(&mut self) {
        if self.active && self.stage > 0 {
            self.go_to(self.stage - 1);
        }
    }

    pub fn dismiss(&mut self) {
        self.active = false;
    }

    pub fn restart(&mut self) {
        *self = Self::start_new();
    }
}

// ---------------------------------------------------------------------------
// 3. Standalone Warfighting Tactics Drills (Tutorial Sub-Picker)
// ---------------------------------------------------------------------------

/// High-level course grouping inside the Start Screen's Tutorial tile.
/// Designed so additional training tracks can be added cleanly over time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TutorialTopic {
    Fundamentals,
    WarfightingTactics,
}

/// Selectable entry inside the Tutorial tile's sub-picker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TutorialLesson {
    #[default]
    Fundamentals,
    Tactics(TacticsDrill),
}

impl TutorialLesson {
    pub const fn topic(self) -> TutorialTopic {
        match self {
            Self::Fundamentals => TutorialTopic::Fundamentals,
            Self::Tactics(_) => TutorialTopic::WarfightingTactics,
        }
    }

    pub const fn theater_id(self) -> &'static str {
        match self {
            Self::Fundamentals => crate::campaign::TUTORIAL_THEATER,
            Self::Tactics(d) => d.theater_id(),
        }
    }
}

/// Standalone pre-staged warfighting drills focusing on core combat mechanics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TacticsDrill {
    #[default]
    FlankAndPocket = 0,
    RiverCrossing = 1,
    FortressSiege = 2,
    AmphibiousAssault = 3,
    DefensiveLine = 4,
}

impl TacticsDrill {
    pub const ALL: [Self; 5] = [
        Self::FlankAndPocket,
        Self::RiverCrossing,
        Self::FortressSiege,
        Self::AmphibiousAssault,
        Self::DefensiveLine,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn bit(self) -> u32 {
        1u32 << (self as u8)
    }

    pub const fn theater_id(self) -> &'static str {
        TACTICS_DRILLS[self as usize].theater_id
    }

    pub fn from_theater(theater: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.theater_id() == theater)
    }

    pub fn from_slug_or_num(s: &str) -> Option<Self> {
        let low = s.trim().to_ascii_lowercase();
        if let Ok(n) = low.parse::<usize>() {
            return (1..=Self::ALL.len()).contains(&n).then(|| Self::ALL[n - 1]);
        }
        match low.as_str() {
            "flank" | "flanking" | "pocket" => Some(Self::FlankAndPocket),
            "river" | "rivers" | "crossing" => Some(Self::RiverCrossing),
            "siege" | "sieges" | "fortress" => Some(Self::FortressSiege),
            "amphib" | "amphibious" | "landing" | "beach" => Some(Self::AmphibiousAssault),
            "defense" | "defensive" | "ambush" | "line" => Some(Self::DefensiveLine),
            _ => Self::from_theater(s.trim()),
        }
    }

    pub const fn spec(self) -> &'static TacticsDrillSpec {
        &TACTICS_DRILLS[self as usize]
    }

    pub const fn next(self) -> Option<Self> {
        let i = self as usize + 1;
        if i < Self::ALL.len() {
            Some(Self::ALL[i])
        } else {
            None
        }
    }

    pub const fn prev(self) -> Option<Self> {
        let i = self as usize;
        if i > 0 {
            Some(Self::ALL[i - 1])
        } else {
            None
        }
    }
}

/// Live-verified tactical milestones tracked during a [`TacticsDrill`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TacticsEvent {
    FlankedEnemy = 0,
    BrokeEnemy = 1,
    CapturedObjective = 2,
    CrossedRiverSafely = 3,
    DefeatedReliefForce = 4,
    BesiegedFortress = 5,
    GarrisonedCapture = 6,
    WonSeaControl = 7,
    EstablishedBeachhead = 8,
    CapturedPort = 9,
    SpottedEnemyAdvance = 10,
    DugInDefensiveLine = 11,
    RepelledInvasion = 12,
    QueuedWaypoint = 13,
}

impl TacticsEvent {
    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << (self as u8)
    }
}

/// Where to place the golden compass beacon for a tactics drill objective.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DrillBeacon {
    Coords {
        lat_deg: f32,
        lon_deg: f32,
        dist: f32,
        label: &'static str,
    },
    EnemyArmy,
    EnemyFleet,
    EnemyCity(&'static str),
    OwnCity(&'static str),
    OwnScout,
    OwnArmy,
}

/// One live-checked objective inside a [`TacticsDrill`].
#[derive(Clone, Copy, Debug)]
pub struct DrillObjectiveSpec {
    pub event: TacticsEvent,
    pub label: &'static str,
    pub beacon: Option<DrillBeacon>,
}

/// Static specification for one standalone Warfighting Tactics drill.
#[derive(Clone, Copy, Debug)]
pub struct TacticsDrillSpec {
    pub drill: TacticsDrill,
    pub theater_id: &'static str,
    pub title: &'static str,
    pub short_title: &'static str,
    pub tag: &'static str,
    pub summary: &'static str,
    pub briefing: &'static str,
    pub tip: &'static str,
    pub objectives: &'static [DrillObjectiveSpec],
    pub default_beacon: Option<DrillBeacon>,
}

pub const TACTICS_DRILLS: [TacticsDrillSpec; 5] = [
    // 1. Flank & Pocket
    TacticsDrillSpec {
        drill: TacticsDrill::FlankAndPocket,
        theater_id: "Drill: Flank & Pocket",
        title: "Flank & Pocket",
        short_title: "Flank & Pocket",
        tag: "Flanking",
        summary: "Pin a dug-in enemy corps on open plains, chain waypoints to swing wide, and shatter their morale.",
        briefing: "An entrenched enemy corps blocks the road to Lodz. First march I Corps into their crimson firing ring to pin them in combat—then right-click outside their ring with II Corps and hold Shift + right-click into the golden Flank zone (≥100° apart) for +25% damage and +35% morale shock.",
        tip: "Compare the ~Xd ETA badges at the end of both routes so I Corps pins Vistula Corps just before II Corps hooks behind! Pin before flanking—breaking a supplied army routs it for 8 days; breaking a cut-off army forces immediate surrender.",
        objectives: &[
            DrillObjectiveSpec {
                event: TacticsEvent::QueuedWaypoint,
                label: "Use Shift + right-click to plot a curved multi-waypoint flanking hook",
                beacon: Some(DrillBeacon::EnemyArmy),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::FlankedEnemy,
                label: "Engage the enemy corps from two widely separated angles (≥100°) to flank them",
                beacon: Some(DrillBeacon::EnemyArmy),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::BrokeEnemy,
                label: "Break the enemy corps into a rout or force their surrender",
                beacon: Some(DrillBeacon::EnemyArmy),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::CapturedObjective,
                label: "Capture Lodz to complete the drill",
                beacon: Some(DrillBeacon::EnemyCity("Lodz")),
            },
        ],
        default_beacon: Some(DrillBeacon::EnemyArmy),
    },
    // 2. River Crossing
    TacticsDrillSpec {
        drill: TacticsDrill::RiverCrossing,
        theater_id: "Drill: River Crossing",
        title: "River Crossing",
        short_title: "River Crossing",
        tag: "Rivers",
        summary: "Outmaneuver a dug-in river defense without getting caught fording under fire.",
        briefing: "An entrenched Austrian corps guards the far bank of the Rhine. Forcing an unbridged crossing under fire cuts speed to 30%, wipes trenches, and inflicts 1.5× damage taken and 0.65× fire—plus you cannot besiege a city from the opposite bank.",
        tip: "Friendly cities (within 35 km) and roads bridge rivers with zero fording penalty. Cross the Rhine via your permanent city bridge at Mannheim (notice the green bridge dot on your route), then sweep south onto Rhine Guard's flank and take Stuttgart.",
        objectives: &[
            DrillObjectiveSpec {
                event: TacticsEvent::CrossedRiverSafely,
                label: "Cross the Mannheim bridge onto the east bank of the Rhine without fording under fire",
                beacon: Some(DrillBeacon::OwnCity("Mannheim")),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::BrokeEnemy,
                label: "Rout or destroy the Austrian corps defending the Rhine",
                beacon: Some(DrillBeacon::EnemyArmy),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::CapturedObjective,
                label: "Besiege and capture Stuttgart from the east bank",
                beacon: Some(DrillBeacon::EnemyCity("Stuttgart")),
            },
        ],
        default_beacon: Some(DrillBeacon::OwnCity("Mannheim")),
    },
    // 3. Fortress Siege
    TacticsDrillSpec {
        drill: TacticsDrill::FortressSiege,
        theater_id: "Drill: Fortress Siege",
        title: "Fortress Siege & Relief",
        short_title: "Fortress Siege",
        tag: "Sieges",
        summary: "Clear a field relief army, besiege a fortified stronghold from the right river bank, and quell unrest.",
        briefing: "Fortified Milan (2× siege time + garrison attrition) is shielded by the Army of Lombardy right outside its walls—the siege cannot progress while they contest the city. Notice Reserve Corps starts south of the Po, where it cannot besiege Milan.",
        tip: "Bring Reserve Corps across onto the north bank to help break Army of Lombardy first. Once cleared, push friendly fluid over Milan for 3× siege speed, and keep a corps within 115 km after capture so restless Milan does not revolt.",
        objectives: &[
            DrillObjectiveSpec {
                event: TacticsEvent::DefeatedReliefForce,
                label: "Defeat or drive off Army of Lombardy contesting Milan",
                beacon: Some(DrillBeacon::EnemyArmy),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::BesiegedFortress,
                label: "Begin an uncontested siege of fortified Milan from the north bank of the Po",
                beacon: Some(DrillBeacon::EnemyCity("Milan")),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::GarrisonedCapture,
                label: "Capture Milan and hold a friendly corps nearby to garrison occupation unrest",
                beacon: Some(DrillBeacon::EnemyCity("Milan")),
            },
        ],
        default_beacon: Some(DrillBeacon::EnemyCity("Milan")),
    },
    // 4. Amphibious Assault
    TacticsDrillSpec {
        drill: TacticsDrill::AmphibiousAssault,
        theater_id: "Drill: Amphibious Assault",
        title: "Amphibious Assault",
        short_title: "Amphibious Assault",
        tag: "Landings",
        summary: "Clear the sea lane, land on an unopposed beach under fleet cover, and seize a port for reinforcements.",
        briefing: "Britain's Channel Patrol and Plymouth Flotilla guard the strait against troop convoys, while Home Guard is dug in around Portsmouth. Storming directly onto a defended beach leaves troops Exposed (1.45× damage taken, 0.65× fire, heavy morale shock).",
        tip: "Mass both squadrons to clear the Channel first, then right-click an unopposed stretch of British coast (like Devon) to land safely. Keep a fleet offshore (within 380 km) for over-the-beach sea supply, and seize Plymouth or Portsmouth to unlock reinforcements.",
        objectives: &[
            DrillObjectiveSpec {
                event: TacticsEvent::WonSeaControl,
                label: "Drive off or sink Britain's Channel Patrol with your fleets",
                beacon: Some(DrillBeacon::EnemyFleet),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::EstablishedBeachhead,
                label: "Land an army in Britain sustained by offshore fleet cover (Supplied by sea)",
                beacon: Some(DrillBeacon::Coords {
                    lat_deg: 50.65,
                    lon_deg: -3.40,
                    dist: 1.45,
                    label: "Unopposed beach (Devon)",
                }),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::CapturedPort,
                label: "Capture Plymouth or Portsmouth to secure a permanent supply port",
                beacon: Some(DrillBeacon::EnemyCity("Plymouth")),
            },
        ],
        default_beacon: Some(DrillBeacon::EnemyFleet),
    },
    // 5. Defensive Line
    TacticsDrillSpec {
        drill: TacticsDrill::DefensiveLine,
        theater_id: "Drill: Defensive Line",
        title: "Defensive Line & Ambush",
        short_title: "Defensive Line",
        tag: "Defense",
        summary: "Use scouts, high ground, Hold posture, and trenches to break an outnumbered enemy offensive.",
        briefing: "Two stronger French invasion columns (52k total) are marching south through the western Pyrenees pass toward Zaragoza. With Rifled Arms unlocked, the high-ground mountain pass gives expanded downhill fire, mountain-clipped LoS, and deep trenches (+0.85 def)—far stronger than abandoning the pass for Zaragoza! Send your Scout north, keep Pyrenees Line dug in on Hold [P], and dig Ebro Reserve into the eastern shoulder of the pass beside it.",
        tip: "Do not abandon the mountain pass for Zaragoza—moving Pyrenees Line wipes its trenches and surrenders the high ground! Hold both corps entrenched on the Pyrenees ridge in Hold posture [P] so the invaders climb uphill straight into your combined fire.",
        objectives: &[
            DrillObjectiveSpec {
                event: TacticsEvent::SpottedEnemyAdvance,
                label: "Send your Scout forward to spot the advancing French column through the fog",
                beacon: Some(DrillBeacon::OwnScout),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::DugInDefensiveLine,
                label: "Hold ground in Hold posture [P] until a corps digs in (≥75% trenches)",
                beacon: Some(DrillBeacon::OwnArmy),
            },
            DrillObjectiveSpec {
                event: TacticsEvent::RepelledInvasion,
                label: "Break or destroy the invading French spearhead while holding Zaragoza",
                beacon: Some(DrillBeacon::EnemyArmy),
            },
        ],
        default_beacon: Some(DrillBeacon::OwnScout),
    },
];

/// Serializable live progress for an active [`TacticsDrill`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TacticsDrillState {
    pub active: bool,
    pub drill: TacticsDrill,
    #[serde(default)]
    pub done_mask: u16,
    #[serde(default)]
    pub collapsed: bool,
    #[serde(default)]
    pub completed: bool,
    #[serde(default)]
    pub achieved_events: u64,
}

impl TacticsDrillState {
    pub fn start(drill: TacticsDrill) -> Self {
        Self {
            active: true,
            drill,
            done_mask: 0,
            collapsed: false,
            completed: false,
            achieved_events: 0,
        }
    }

    pub fn inactive() -> Self {
        Self::default()
    }

    pub fn spec(&self) -> Option<&'static TacticsDrillSpec> {
        self.active.then(|| self.drill.spec())
    }

    pub fn objective_done(&self, idx: usize) -> bool {
        (self.done_mask & (1u16 << idx)) != 0
    }

    pub fn counts(&self) -> (usize, usize) {
        let Some(sp) = self.spec() else { return (0, 0) };
        let total = sp.objectives.len();
        let done = (0..total).filter(|&i| self.objective_done(i)).count();
        (done, total)
    }

    pub fn all_done(&self) -> bool {
        let (done, total) = self.counts();
        total > 0 && done >= total
    }

    pub fn active_beacon(&self) -> Option<DrillBeacon> {
        let sp = self.spec()?;
        sp.objectives
            .iter()
            .enumerate()
            .find(|(i, _)| !self.objective_done(*i))
            .map(|(_, obj)| obj.beacon.or(sp.default_beacon))
            .flatten()
    }

    /// Record a live tactical milestone. Returns `true` when an objective newly flips on.
    pub fn record(&mut self, ev: TacticsEvent) -> bool {
        if !self.active {
            return false;
        }
        self.achieved_events |= ev.bit();
        let Some(sp) = self.spec() else { return false };
        let prev = self.done_mask;
        for (i, obj) in sp.objectives.iter().enumerate() {
            if (self.achieved_events & obj.event.bit()) != 0 {
                self.done_mask |= 1u16 << i;
            }
        }
        let changed = self.done_mask != prev;
        if self.all_done() {
            self.completed = true;
        }
        changed
    }

    pub fn restart(&mut self) {
        *self = Self::start(self.drill);
    }

    pub fn dismiss(&mut self) {
        self.active = false;
    }

    /// Evaluate all live [`TacticsEvent`]s from `campaign` & `world` for player `me`
    /// and record them on `self`. Returns the events that newly flipped an objective on.
    pub fn sync_from_campaign(
        &mut self,
        c: &crate::campaign::Campaign,
        world: &crate::continuum::ContinuumWorld,
        me: usize,
    ) -> Vec<TacticsEvent> {
        use crate::campaign::{Army, PursuitTarget, UnitPosture};
        use crate::continuum::great_circle_km;
        if !self.active {
            return Vec::new();
        }
        let enemy = usize::from(me == 0);
        let enemy_dead = c.polities.get(enemy).is_some_and(|p| !p.alive);
        let enemy_armies: Vec<&Army> = c.armies.iter().filter(|a| a.owner == enemy).collect();
        let enemy_broke = enemy_dead
            || enemy_armies.is_empty()
            || enemy_armies.iter().any(|a| a.is_routing())
            || c.polities.get(enemy).is_some_and(|p| p.stats.armies_lost > 0);
        let owns_city = |name: &str| c.cities.iter().any(|ci| ci.owner == me && ci.name == name);
        let mut events: Vec<TacticsEvent> = Vec::new();

        match self.drill {
            TacticsDrill::FlankAndPocket => {
                if c.armies.iter().any(|a| a.owner == me && a.queued_stops.len() >= 2) {
                    events.push(TacticsEvent::QueuedWaypoint);
                }
                if enemy_armies.iter().any(|a| a.in_combat && a.flanked) {
                    events.push(TacticsEvent::FlankedEnemy);
                }
                if enemy_broke {
                    events.push(TacticsEvent::BrokeEnemy);
                }
                if owns_city("Lodz") || enemy_dead {
                    events.push(TacticsEvent::CapturedObjective);
                }
            }
            TacticsDrill::RiverCrossing => {
                if let Some(stutt) = c.cities.iter().find(|ci| ci.name == "Stuttgart") {
                    let crossed = c.armies.iter().any(|a| {
                        a.owner == me
                            && !a.embarked
                            && !a.is_fording()
                            && !a.is_routing()
                            && great_circle_km(a.lat, a.lon, stutt.lat, stutt.lon) < 260.0
                            && !world.has_river_crossing_at_least((a.lat, a.lon), (stutt.lat, stutt.lon), 1)
                    });
                    if crossed || owns_city("Stuttgart") {
                        events.push(TacticsEvent::CrossedRiverSafely);
                    }
                }
                if enemy_broke {
                    events.push(TacticsEvent::BrokeEnemy);
                }
                if owns_city("Stuttgart") || enemy_dead {
                    events.push(TacticsEvent::CapturedObjective);
                }
            }
            TacticsDrill::FortressSiege => {
                if enemy_broke {
                    events.push(TacticsEvent::DefeatedReliefForce);
                }
                if let Some(milan) = c.cities.iter().find(|ci| ci.name == "Milan") {
                    if (milan.siege_by == Some(me) && milan.siege > 0.0) || milan.owner == me {
                        events.push(TacticsEvent::BesiegedFortress);
                    }
                    if milan.owner == me {
                        let garrisoned = milan.unrest < 0.05
                            || c.armies.iter().any(|a| {
                                a.owner == me
                                    && !a.embarked
                                    && !a.is_routing()
                                    && great_circle_km(a.lat, a.lon, milan.lat, milan.lon) <= 115.0
                            });
                        if garrisoned {
                            events.push(TacticsEvent::GarrisonedCapture);
                        }
                    }
                }
            }
            TacticsDrill::AmphibiousAssault => {
                let took_port = owns_city("Plymouth") || owns_city("Portsmouth") || enemy_dead;
                let enemy_fleets: Vec<_> = c.fleets.iter().filter(|f| f.owner == enemy).collect();
                if enemy_fleets.is_empty()
                    || enemy_fleets.iter().all(|f| f.strength < 40.0)
                    || c.polities.get(enemy).is_some_and(|p| p.stats.fleets_lost > 0)
                    || took_port
                {
                    events.push(TacticsEvent::WonSeaControl);
                }
                if c.armies.iter().any(|a| a.owner == me && !a.embarked && a.sea_supplied) || took_port {
                    events.push(TacticsEvent::EstablishedBeachhead);
                }
                if took_port {
                    events.push(TacticsEvent::CapturedPort);
                }
            }
            TacticsDrill::DefensiveLine => {
                if enemy_armies
                    .iter()
                    .any(|a| c.target_visible(PursuitTarget::Army(a.id)))
                {
                    events.push(TacticsEvent::SpottedEnemyAdvance);
                }
                let all_invaders_broken = enemy_dead
                    || enemy_armies.is_empty()
                    || enemy_armies.iter().all(|a| a.is_routing())
                    || (enemy_broke && enemy_armies.iter().map(|a| a.men_k).sum::<f32>() < 22.0);
                if c.armies
                    .iter()
                    .any(|a| a.owner == me && !a.embarked && a.posture == UnitPosture::Hold && a.entrenchment >= 0.75)
                    || all_invaders_broken
                {
                    events.push(TacticsEvent::DugInDefensiveLine);
                }
                if owns_city("Zaragoza") && all_invaders_broken {
                    events.push(TacticsEvent::RepelledInvasion);
                }
            }
        }

        let mut flipped = Vec::new();
        for ev in events {
            if self.record(ev) {
                flipped.push(ev);
            }
        }
        flipped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tutorial_advances_tracks_goals_and_finishes() {
        let mut t = TutorialState::for_new_campaign(false);
        assert!(t.active);
        assert_eq!(t.step, 0);
        assert!(!t.goal_met);

        // Wrong event does not mark step 0 done.
        t.record(TutorialEvent::OrderedUnit);
        assert!(!t.goal_met);
        // Matching event marks step 0 done without skipping ahead mid-read.
        t.record(TutorialEvent::Unpaused);
        assert!(t.goal_met);
        assert_eq!(t.step, 0);

        for i in 1..t.total_steps() {
            assert!(!t.next());
            assert_eq!(t.step, i);
            assert!(!t.goal_met);
        }
        assert!(t.is_last());
        assert!(t.next());
        assert!(!t.active);
    }

    #[test]
    fn completed_setting_suppresses_tutorial_until_restarted() {
        let mut t = TutorialState::for_new_campaign(true);
        assert!(!t.active);
        assert!(t.current().is_none());
        t.restart();
        assert!(t.active);
        assert_eq!(t.step, 0);
        t.dismiss();
        assert!(!t.active);
    }

    #[test]
    fn guided_tutorial_tracks_all_10_stages_and_carries_early_events() {
        let mut g = GuidedTutorial::start_new();
        assert!(g.active);
        assert_eq!(g.total_stages(), 10);
        assert_eq!(g.stage, 0);
        assert!(g.should_peace_guard());
        assert_eq!(g.active_spotlight(), Spotlight::None);

        // Completing a later-stage action early (e.g. founding a city) is remembered
        // without falsely checking off Stage 1's objectives.
        assert!(!g.record(GuidedEvent::FoundedCity));
        assert_eq!(g.stage_counts(), (0, 3));

        // Complete Stage 1 objectives one by one.
        assert!(g.record(GuidedEvent::MovedCamera));
        assert_eq!(g.active_spotlight(), Spotlight::Clock);
        assert!(g.record(GuidedEvent::Unpaused));
        assert_eq!(g.active_spotlight(), Spotlight::MapLayers);
        assert!(g.record(GuidedEvent::ToggledMapLayer));
        assert!(g.stage_complete());
        assert_eq!(g.active_spotlight(), Spotlight::None);

        // Jump to Stage 4 (index 3): early FoundedCity is already checked off!
        g.go_to(3);
        assert!(g.objective_done(0));
        assert!(!g.objective_done(1));
        assert_eq!(g.active_spotlight(), Spotlight::TopCities);

        // Jump to Stage 6 (index 5): check TechPick and TechPatronage spotlights.
        g.go_to(5);
        assert_eq!(g.active_spotlight(), Spotlight::TopResearch);
        assert!(g.record(GuidedEvent::OpenedResearch));
        assert_eq!(g.active_spotlight(), Spotlight::TechPick);
        assert!(g.record(GuidedEvent::PickedTech));
        assert_eq!(g.active_spotlight(), Spotlight::TechPatronage);

        // Stage 8 (index 7) covers Diplomacy, Subsidy, and Alliance (all while at peace).
        g.go_to(7);
        assert!(g.should_peace_guard());
        assert!(g.record(GuidedEvent::OpenedDiplomacy));
        assert!(g.record(GuidedEvent::SentSubsidy));
        assert!(g.record(GuidedEvent::ForgedAlliance));
        assert!(g.stage_complete());

        // Stage 9 (index 8) drops the peace guard and covers War -> War Target -> Engage -> Capture.
        g.go_to(8);
        assert!(!g.should_peace_guard());
        assert!(g.record(GuidedEvent::DeclaredWar));
        assert!(g.record(GuidedEvent::SetWarTarget));
        assert!(g.record(GuidedEvent::EngagedOrBlockaded));
        assert!(g.record(GuidedEvent::CapturedCity));
        assert!(g.stage_complete());

        // Advance to Stage 10 and graduate.
        assert!(!g.next());
        assert!(g.is_last());
        assert!(g.record(GuidedEvent::OfferedPeaceOrWon));
        assert!(g.stage_complete());
        assert!(g.next());
        assert!(!g.active);
        assert!(g.graduated);
    }

    #[test]
    fn beacon_follows_the_next_objective() {
        let mut g = GuidedTutorial::start_new();
        g.go_to(3);
        // Founding a city uses the stage's own beacon, then each objective points at its own target.
        assert_eq!(g.active_beacon(), GUIDED_STAGES[3].beacon);
        g.record(GuidedEvent::FoundedCity);
        assert_eq!(g.active_beacon(), Some(BeaconTarget::OwnCity("Paris")));
        g.record(GuidedEvent::BuiltCityUpgrade);
        assert_eq!(g.active_beacon(), Some(BeaconTarget::RoadBetween("Paris", "Lyon")));
        g.record(GuidedEvent::BuiltRoad);
        assert_eq!(g.active_beacon(), None);
        g.dismiss();
        assert_eq!(g.active_beacon(), None);
    }

    #[test]
    fn guided_tutorial_serde_roundtrip() {
        let mut g = GuidedTutorial::start_new();
        g.record(GuidedEvent::MovedCamera);
        g.go_to(4);
        g.record(GuidedEvent::InspectedPort);
        let json = serde_json::to_string(&g).unwrap();
        let back: GuidedTutorial = serde_json::from_str(&json).unwrap();
        assert_eq!(g, back);
    }

    #[test]
    fn tactics_drill_catalog_state_and_serde() {
        assert_eq!(TacticsDrill::ALL.len(), 5);
        for (i, d) in TacticsDrill::ALL.iter().enumerate() {
            assert_eq!(d.index(), i);
            assert_eq!(TacticsDrill::from_theater(d.theater_id()), Some(*d));
            assert!(!d.spec().objectives.is_empty());
        }
        assert_eq!(TacticsDrill::from_slug_or_num("1"), Some(TacticsDrill::FlankAndPocket));
        assert_eq!(TacticsDrill::from_slug_or_num("amphib"), Some(TacticsDrill::AmphibiousAssault));
        assert_eq!(TacticsDrill::from_slug_or_num("defense"), Some(TacticsDrill::DefensiveLine));
        assert_eq!(TacticsDrill::FlankAndPocket.prev(), None);
        assert_eq!(TacticsDrill::FlankAndPocket.next(), Some(TacticsDrill::RiverCrossing));
        assert_eq!(TacticsDrill::DefensiveLine.next(), None);

        let mut st = TacticsDrillState::start(TacticsDrill::AmphibiousAssault);
        assert!(st.active);
        assert_eq!(st.counts(), (0, 3));
        assert_eq!(st.active_beacon(), Some(DrillBeacon::EnemyFleet));
        assert!(st.record(TacticsEvent::WonSeaControl));
        assert!(!st.record(TacticsEvent::WonSeaControl));
        assert!(matches!(st.active_beacon(), Some(DrillBeacon::Coords { .. })));
        assert!(st.record(TacticsEvent::EstablishedBeachhead));
        assert_eq!(st.active_beacon(), Some(DrillBeacon::EnemyCity("Plymouth")));
        assert!(!st.all_done());
        assert!(st.record(TacticsEvent::CapturedPort));
        assert!(st.all_done());
        assert!(st.completed);
        assert_eq!(st.active_beacon(), None);

        let json = serde_json::to_string(&st).unwrap();
        let back: TacticsDrillState = serde_json::from_str(&json).unwrap();
        assert_eq!(st, back);
    }
}
