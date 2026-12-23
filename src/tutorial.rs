//! Guided first-campaign field guide (non-blocking 5-step onboarding).
//!
//! Introduces Natural Frontiers' core fluid-influence loop—fluid borders,
//! supply & movement, maritime shipping lanes, sieges & occupation unrest, and
//! diplomacy/research/victory—without locking the player inside modal dialogs.

/// High-level player actions that acknowledge the current guide step.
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

/// Live state for the optional field guide overlay.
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
}
