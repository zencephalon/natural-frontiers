//! Onboarding guides:
//!
//! 1. [`TutorialState`]: lightweight non-blocking 5-step Field Guide shown on a
//!    player's first regular campaign (and replayable from Settings).
//! 2. [`GuidedTutorial`]: full 10-stage interactive curriculum for the dedicated
//!    `"Tutorial"` scenario (3-power Western Europe map), covering every action
//!    and simulation mechanic in Natural Frontiers with live objective tracking,
//!    camera beacons, UI spotlight cues, and save/load persistence.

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
        title: "Armies, Supply & Rivers",
        short_title: "Armies & Supply",
        briefing: "Left-click an army and right-click the globe to march (hold Shift + right-click to march overland only). A unit's rim shows its supply: white is Supplied and reinforces (≥25% friendly fluid), amber is Strained and weakens, red is Cut off and starves.",
        tip: "Crossing an unbridged river slows armies to 30% and leaves them Exposed—friendly cities and roads provide safe bridges. Halting [H] lets a supplied army entrench over 15 days for strong cover.",
        objectives: &[
            ObjectiveSpec {
                event: GuidedEvent::SelectedOwnArmy,
                label: "Left-click Armée du Nord (or pick it in Forces and cities)",
                spotlight: Spotlight::Inspector,
                beacon: None,
            },
            ObjectiveSpec {
                event: GuidedEvent::OrderedArmy,
                label: "Right-click southern France to march your army toward the frontier",
                spotlight: Spotlight::Inspector,
                beacon: Some(BeaconTarget::Order {
                    unit: GuidedUnit::Army,
                    lat_deg: 44.0,
                    lon_deg: 1.35,
                    label: "March here",
                }),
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
}
