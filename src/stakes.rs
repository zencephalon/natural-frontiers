//! What a campaign is played for: the supremacy countdown, negotiated peace,
//! unrest in occupied cities, morale and routs, and the state finances that keep
//! large realms from drowning in gold.
//!
//! A child module of [`crate::campaign`], so it works on [`Campaign`] internals.

use super::*;

// ---- Supremacy -------------------------------------------------------------

/// World power share that opens a supremacy claim.
pub const SUPREMACY_SHARE: f32 = 0.45;
/// The same bar on crowded maps (more than 12 starting realms).
pub const SUPREMACY_SHARE_CROWDED: f32 = 0.30;
/// The same bar once only two realms are left.
pub const SUPREMACY_SHARE_DUEL: f32 = 0.60;
/// Lead over the runner-up needed to open a claim.
pub const SUPREMACY_RATIO: f32 = 1.25;
/// A running claim erodes once its share falls this far below the bar.
pub const SUPREMACY_SLACK: f32 = 0.03;
/// Days a claim must be held to win.
pub const SUPREMACY_DAYS: f32 = 240.0;
/// No claims before this day.
pub const SUPREMACY_MIN_DAY: f64 = 365.0;

// ---- Trade Hegemony --------------------------------------------------------

/// Share of global trade revenue that opens a Trade Hegemony claim.
pub const TRADE_HEGEMONY_SHARE: f32 = 0.42;
/// The same bar on crowded maps (more than 12 starting realms).
pub const TRADE_HEGEMONY_SHARE_CROWDED: f32 = 0.30;
/// The same bar once only two realms are left.
pub const TRADE_HEGEMONY_SHARE_DUEL: f32 = 0.60;
/// Lead over the trade runner-up needed to open a Trade Hegemony claim.
pub const TRADE_HEGEMONY_RATIO: f32 = 1.25;
/// A running Trade Hegemony claim erodes once share falls this far below the bar.
pub const TRADE_HEGEMONY_SLACK: f32 = 0.03;
/// Days a Trade Hegemony claim must be held to win.
pub const TRADE_HEGEMONY_DAYS: f32 = 240.0;
/// Minimum total world trade revenue (g/d) before a Trade Hegemony claim can open.
pub const TRADE_HEGEMONY_MIN_WORLD_GOLD: f32 = 15.0;

/// One realm's running bid to win the campaign outright.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SupremacyClaim {
    pub polity: usize,
    pub started_day: f64,
    /// Days held so far; shrinks twice as fast while the claimant is below the bar.
    pub progress_days: f32,
}

impl SupremacyClaim {
    pub fn days_left(&self) -> f32 {
        (SUPREMACY_DAYS - self.progress_days).max(0.0)
    }
}

// ---- Occupation ------------------------------------------------------------

/// Days for full unrest to fade with no garrison (a full garrison is 2.5x faster).
pub const UNREST_SETTLE_DAYS: f32 = 240.0;
/// At or above this unrest a city cannot build or recruit, and may revolt.
pub const UNREST_REVOLT_LEVEL: f32 = 0.5;
/// Days an under-garrisoned restless city takes to rise.
pub const REVOLT_DAYS: f32 = 30.0;
/// Most of its army an AI realm ties down on garrison duty; conquering faster
/// than that leaves cities to revolt.
const AI_GARRISON_SHARE: f32 = 0.25;
/// Militia raised by a successful revolt (k men).
const REVOLT_MILITIA_K: f32 = 8.0;

// ---- Morale ----------------------------------------------------------------

/// Morale lost per unit fraction of an army's men lost.
const MORALE_LOSS_PER_FRAC: f32 = 2.0;
/// An army whose morale falls below this breaks and runs.
pub const ROUT_MORALE: f32 = 0.25;
/// Days a broken army ignores orders.
pub const ROUT_DAYS: f32 = 8.0;
/// Morale an army rallies to when its rout ends.
const RALLY_MORALE: f32 = 0.45;
const MORALE_RECOVERY_PER_DAY: f32 = 0.04;
/// Extra damage taken by an army attacked from widely separated directions.
pub const FLANK_BONUS: f32 = 0.25;
/// Attack directions at least this far apart count as a flanking.
const FLANK_ANGLE_COS: f32 = -0.17;
/// Extra damage taken while running.
const ROUT_DAMAGE_TAKEN: f32 = 1.4;
/// Firepower left in a routing army.
const ROUT_FIREPOWER: f32 = 0.3;
/// Extra damage taken while caught fording an unbridged river.
pub const FORDING_DAMAGE_TAKEN: f32 = 1.50;
/// Firepower multiplier while struggling across an unbridged river.
pub const FORDING_FIREPOWER: f32 = 0.65;
/// Extra morale shock taken under fire while fording or storming an open beach.
const CROSSING_MORALE_SHOCK: f32 = 1.35;
/// Extra damage taken while storming ashore on an open beach (not a friendly port).
pub const LANDING_DAMAGE_TAKEN: f32 = 1.45;
/// Firepower multiplier while storming ashore on an open beach.
pub const LANDING_FIREPOWER: f32 = 0.65;

// ---- War score & peace terms -------------------------------------------------

/// Most cities either side may hand over in one treaty.
pub const TREATY_MAX_CITIES: usize = 4;
/// Extra truce days when a treaty moves cities.
pub const CESSION_TRUCE_BONUS_DAYS: f64 = 60.0;
const WAR_POINTS_PER_KILL_K: f32 = 0.12;
const WAR_POINTS_ROUT: f32 = 5.0;

/// Terms of a peace treaty, from the proposer's side. Empty terms are a white peace.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeaceTerms {
    /// City ids the other realm hands to the proposer.
    #[serde(default)]
    pub take_cities: Vec<u32>,
    /// City ids the proposer hands over.
    #[serde(default)]
    pub give_cities: Vec<u32>,
    #[serde(default)]
    pub take_gold: u32,
    #[serde(default)]
    pub give_gold: u32,
}

impl PeaceTerms {
    pub fn is_white(&self) -> bool {
        self.take_cities.is_empty() && self.give_cities.is_empty() && self.take_gold == 0 && self.give_gold == 0
    }
}

// ---- State finances ----------------------------------------------------------

/// Flat crown revenue every living realm collects (gold/day).
pub const CROWN_REVENUE: f32 = 0.35;
/// Gross income a court runs without extra administration (gold/day).
pub const ADMIN_FREE_GROSS: f32 = 12.0;
/// How much of each further doubling of income a court still gets to keep.
const ADMIN_RETURNS: f32 = 0.75;
/// Daily share of a hoard above [`hoard_cap`] lost to graft and waste.
pub const GRAFT_RATE: f32 = 0.01;

/// Income left after administration: linear up to the free allowance, logarithmic
/// beyond it. Better administration (`admin_mult < 1`) widens the allowance.
fn after_admin(gross: f32, admin_mult: f32) -> f32 {
    let free = ADMIN_FREE_GROSS / admin_mult.max(0.1);
    if gross <= free {
        gross
    } else {
        free * (1.0 + ADMIN_RETURNS * (gross / free).ln())
    }
}

/// Daily cost of governing a realm with this gross income.
pub fn administration_cost(gross: f32, admin_mult: f32) -> f32 {
    gross - after_admin(gross, admin_mult)
}

/// Treasury a realm can keep without graft.
pub fn hoard_cap(gross: f32) -> f32 {
    300.0 + 20.0 * after_admin(gross.max(0.0), 1.0)
}

impl Army {
    /// A fresh corps standing on land.
    pub(super) fn new(id: u32, owner: usize, name: String, lat: f32, lon: f32, men_k: f32) -> Self {
        Self {
            id,
            owner,
            name,
            lat,
            lon,
            men_k,
            target_men_k: men_k,
            legacy_strength: None,
            embarked: false,
            waypoints: Vec::new(),
            queued_stops: Vec::new(),
            supply: SupplyStatus::Supplied(1.0),
            sea_supplied: false,
            in_combat: false,
            flanked: false,
            outranged: false,
            landing_penalty_days: 0.0,
            fording_days: 0.0,
            fording_rank: 0,
            combat_river_rank: 0,
            combat_elev_diff_m: 0.0,
            reinforce_k_per_day: 0.0,
            pursue: None,
            pursue_overland: false,
            pursue_repath_cd: 0.0,
            merge_into: None,
            merge_repath_cd: 0.0,
            order_cooldown: 0.0,
            order_editable_day: default_editable_day(),
            posture: UnitPosture::Hold,
            entrenchment: 0.0,
            vel_km_per_day: 0.0,
            vel_bearing: 0.0,
            auto_pursue_origin: None,
            muster: None,
            morale: 1.0,
            routing_days: 0.0,
        }
    }

    /// Broken and running: takes no orders, holds no ground.
    pub fn is_routing(&self) -> bool {
        self.routing_days > 0.0
    }

    /// Currently caught crossing an unbridged river.
    pub fn is_fording(&self) -> bool {
        self.fording_days > 0.0
    }

    /// Exposed on an open beachhead (excludes rapid friendly-port disembarkation).
    pub fn is_beach_exposed(&self) -> bool {
        self.landing_penalty_days > crate::pathfind::PORT_LANDING_DAYS + 0.05
    }

    /// Outbound firepower multiplier while exposed in a river ford or beach assault.
    pub(super) fn crossing_fire_mult(&self) -> f32 {
        if self.is_fording() {
            FORDING_FIREPOWER
        } else if self.is_beach_exposed() {
            LANDING_FIREPOWER
        } else {
            1.0
        }
    }

    /// Firepower multiplier from morale and rout.
    pub(super) fn morale_mult(&self) -> f32 {
        let m = 0.6 + 0.4 * self.morale.clamp(0.0, 1.0);
        if self.is_routing() {
            m * ROUT_FIREPOWER
        } else {
            m
        }
    }
}

impl City {
    /// Building slots by settlement size, capital status and technology.
    pub fn building_slots(&self, extra_slots: usize) -> usize {
        let base = match self.tier_label() {
            "Metropolis" => 4,
            "City" => 3,
            "Town" => 2,
            _ => 1,
        };
        base + usize::from(self.is_capital) + extra_slots
    }

    /// Slots taken by finished, active and queued upgrades.
    pub fn used_slots(&self) -> usize {
        self.buildings
            .iter()
            .chain(self.building_in_progress.as_ref().map(|p| &p.item))
            .chain(&self.building_queue)
            .filter(|b| b.takes_slot())
            .count()
    }

    pub fn has_free_slot(&self, extra_slots: usize) -> bool {
        self.used_slots() < self.building_slots(extra_slots)
    }

    /// Too restless to build, recruit or launch ships.
    pub fn is_restless(&self) -> bool {
        self.unrest >= UNREST_REVOLT_LEVEL
    }

    /// Soldiers (k) needed nearby to hold this city down.
    pub fn garrison_needed_k(&self) -> f32 {
        (4.0 + 5.0 * self.size) * self.unrest
    }

    /// Remember what was paid for an upgrade so a refund never exceeds it.
    pub(super) fn note_paid(&mut self, b: CityBuilding, gold: f32) {
        self.upgrade_paid.retain(|x| x.0 != b);
        self.upgrade_paid.push((b, gold));
    }

    /// Gold paid for `b`, forgetting it (base price if unknown, as in older saves).
    pub(super) fn take_paid(&mut self, b: CityBuilding) -> f32 {
        let paid = self.paid_for(b);
        self.upgrade_paid.retain(|x| x.0 != b);
        paid
    }

    /// Gold paid for the active or queued upgrade `b`.
    pub fn paid_for(&self, b: CityBuilding) -> f32 {
        self.upgrade_paid.iter().find(|x| x.0 == b).map_or(b.cost(), |x| x.1)
    }

    /// Hand the city to `new_owner`. Its people resent anyone but their own realm.
    fn change_owner(&mut self, new_owner: usize, unrest: f32) {
        let native = self.native_owner.unwrap_or(self.owner);
        self.owner = new_owner;
        self.is_capital = false;
        self.siege = 0.0;
        self.siege_by = None;
        self.building_in_progress = None;
        self.building_queue.clear();
        self.upgrade_paid.clear();
        self.revolt_days = 0.0;
        if let Some(h) = &mut self.harbour {
            h.incoming_lane_feed = 0.0;
        }
        if native == new_owner {
            self.native_owner = None;
            self.unrest = 0.0;
        } else {
            self.native_owner = Some(native);
            self.unrest = unrest.clamp(0.0, 1.0);
        }
    }

    /// Take the city by storm.
    pub(super) fn occupy(&mut self, new_owner: usize) {
        let unrest = if self.is_capital { 1.0 } else { (0.45 + 0.25 * self.size).clamp(0.5, 1.0) };
        self.change_owner(new_owner, unrest);
    }
}

impl Campaign {
    // ---- Prices ------------------------------------------------------------

    /// Price level for a realm's construction: later eras and sprawling realms pay more.
    pub fn price_mult(&self, pid: usize) -> f32 {
        let era = match self.polity_era(pid) {
            Era::Ancient | Era::Napoleonic => 1.0,
            Era::Rail => 1.25,
            Era::Modern => 1.6,
        };
        let cities = self.cities.iter().filter(|c| c.owner == pid).count();
        era * (1.0 + 0.03 * cities.saturating_sub(8) as f32)
    }

    pub fn upgrade_price(&self, pid: usize, b: CityBuilding) -> f32 {
        (b.cost() * self.price_mult(pid)).round()
    }

    pub fn city_price(&self, pid: usize) -> f32 {
        (CITY_COST * self.price_mult(pid)).round()
    }

    pub fn fleet_price(&self, pid: usize) -> f32 {
        (FLEET_COST * self.price_mult(pid)).round()
    }

    /// Tear down a finished upgrade to free its slot (no refund).
    pub fn demolish_building(&mut self, pid: usize, city_id: u32, b: CityBuilding) -> Result<String, String> {
        let c = self.cities.iter_mut().find(|c| c.id == city_id).ok_or("No such city")?;
        if c.owner != pid {
            return Err("You do not control this city".into());
        }
        if c.siege > 0.0 {
            return Err("Cannot demolish while under siege".into());
        }
        if !c.has_building(b) {
            return Err(format!("No {} here", b.label()));
        }
        if let Some(dep) = CityBuilding::ALL
            .into_iter()
            .find(|d| d.requires_building() == Some(b) && c.has_or_queued(*d))
        {
            return Err(format!("Remove the {} first", dep.label()));
        }
        c.buildings.retain(|&x| x != b);
        let msg = format!("Demolished the {} in {}", b.label(), c.name);
        self.push_log(Some(pid), format!("{msg}."));
        Ok(msg)
    }

    // ---- Supremacy ---------------------------------------------------------

    /// World power share needed for a claim right now.
    pub fn supremacy_bar(&self) -> f32 {
        if self.polities.iter().filter(|p| p.alive).count() <= 2 {
            SUPREMACY_SHARE_DUEL
        } else if self.polities.len() > 12 {
            SUPREMACY_SHARE_CROWDED
        } else {
            SUPREMACY_SHARE
        }
    }

    /// World trade share needed for a Trade Hegemony claim right now.
    pub fn trade_hegemony_bar(&self) -> f32 {
        if self.polities.iter().filter(|p| p.alive).count() <= 2 {
            TRADE_HEGEMONY_SHARE_DUEL
        } else if self.polities.len() > 12 {
            TRADE_HEGEMONY_SHARE_CROWDED
        } else {
            TRADE_HEGEMONY_SHARE
        }
    }

    /// Living realms actively researching Nuclear Weapons, as `(pid, progress_frac)`.
    pub fn nuclear_programs(&self) -> Vec<(usize, f32)> {
        let cost = TechId::NuclearWeapons.cost_rp().max(1.0);
        self.polities
            .iter()
            .enumerate()
            .filter(|(_, p)| p.alive && p.tech.active == Some(TechId::NuclearWeapons))
            .map(|(i, p)| (i, (p.tech.progress_rp / cost).clamp(0.0, 1.0)))
            .collect()
    }

    pub(super) fn is_supremacy_claimant(&self, pid: usize) -> bool {
        self.supremacy.is_some_and(|c| c.polity == pid)
            || self.trade_hegemony.is_some_and(|c| c.polity == pid)
            || self.polities.get(pid).is_some_and(|p| {
                p.alive
                    && p.tech.active == Some(TechId::NuclearWeapons)
                    && p.tech.progress_rp >= TechId::NuclearWeapons.cost_rp() * 0.25
            })
    }

    /// Advance the supremacy race by `days` whole days.
    pub(super) fn step_supremacy(&mut self, days: f32) {
        if self.game_over.is_some() || self.sim_days < SUPREMACY_MIN_DAY {
            return;
        }
        if self.polities.iter().filter(|p| p.alive).count() < 2 {
            self.supremacy = None;
            return;
        }
        let shares = self.polity_power_shares();
        let bar = self.supremacy_bar();
        let Some(mut claim) = self.supremacy else {
            let mut top: Vec<(usize, f32)> = shares.iter().copied().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() >= 2 && top[0].1 >= bar && top[0].1 >= SUPREMACY_RATIO * top[1].1 {
                self.open_supremacy_claim(top[0].0);
            }
            return;
        };
        let who = claim.polity;
        let name = self.polity_name(who).to_string();
        let alive = self.polities.get(who).is_some_and(|p| p.alive);
        let before = claim.days_left();
        if alive && shares.get(who).copied().unwrap_or(0.0) >= bar - SUPREMACY_SLACK {
            claim.progress_days += days;
        } else {
            claim.progress_days -= 2.0 * days;
        }
        if !alive || claim.progress_days <= 0.0 {
            self.supremacy = None;
            self.push_log(Some(who), format!("{name}'s bid for supremacy collapses!"));
            self.supremacy_alert(who, format!("{name}'s bid for supremacy has collapsed."), false);
            return;
        }
        self.supremacy = Some(claim);
        let after = claim.days_left();
        for mark in [90.0, 30.0] {
            if before > mark && after <= mark {
                self.push_log(Some(who), format!("{name} is {mark:.0} days from supremacy!"));
                self.supremacy_alert(who, format!("{name} is {mark:.0} days from supremacy!"), true);
            }
        }
        if after <= 0.0 {
            self.win_by_supremacy(who);
        }
    }

    fn supremacy_alert(&mut self, who: usize, text: String, urgent: bool) {
        let Some(me) = self.live_player() else { return };
        let kind = if urgent && me != who { AlertKind::SupremacyThreat } else { AlertKind::SupremacyNews };
        let at = self.cities.iter().find(|c| c.owner == who && c.is_capital).map(|c| (c.lat, c.lon));
        self.push_alert(kind, text, Some(who), at, None);
    }

    fn open_supremacy_claim(&mut self, who: usize) {
        self.supremacy = Some(SupremacyClaim { polity: who, started_day: self.sim_days, progress_days: 0.0 });
        let name = self.polity_name(who).to_string();
        // The stakes void every truce that shields the claimant.
        self.ensure_relations(DipState::Peace);
        for j in 0..self.polities.len() {
            if j != who {
                self.relations[who][j].truce_until = 0.0;
                self.relations[j][who].truce_until = 0.0;
            }
        }
        self.ai_dip_cd = 0.0;
        self.history.push_milestone(
            self.sim_days as f32,
            who,
            MilestoneKind::Supremacy,
            format!("{name} claimed supremacy"),
        );
        self.push_log(
            Some(who),
            format!("{name} claims supremacy! Unless its power is broken, it wins in {SUPREMACY_DAYS:.0} days."),
        );
        let text = if self.live_player() == Some(who) {
            format!("You claim supremacy! Hold your power for {SUPREMACY_DAYS:.0} days to win. Every truce with you is void.")
        } else {
            format!("{name} claims supremacy and wins in {SUPREMACY_DAYS:.0} days unless stopped!")
        };
        self.supremacy_alert(who, text, true);
    }

    fn win_by_supremacy(&mut self, who: usize) {
        let name = self.polity_name(who).to_string();
        self.winner = Some(who);
        let won = if self.is_multiplayer() {
            self.is_human_controlled(who)
        } else {
            self.observer || self.live_player() == Some(who)
        };
        self.outcome = Some(if won { CampaignOutcome::Victory } else { CampaignOutcome::Defeat });
        self.game_over = Some(format!("{name} has achieved supremacy over the known world!"));
        self.history.push_milestone(
            self.sim_days as f32,
            who,
            MilestoneKind::Supremacy,
            format!("{name} achieved supremacy"),
        );
        self.push_log(Some(who), format!("{name} achieves supremacy!"));
        self.record_history_sample();
    }

    /// Advance the Trade Hegemony race by `days` whole days.
    pub(super) fn step_trade_hegemony(&mut self, days: f32) {
        if self.game_over.is_some() || self.sim_days < SUPREMACY_MIN_DAY {
            return;
        }
        if self.polities.iter().filter(|p| p.alive).count() < 2 {
            self.trade_hegemony = None;
            return;
        }
        let (shares, world_trade) = self.polity_trade_shares();
        let bar = self.trade_hegemony_bar();
        let Some(mut claim) = self.trade_hegemony else {
            if world_trade < TRADE_HEGEMONY_MIN_WORLD_GOLD {
                return;
            }
            let mut top: Vec<(usize, f32)> = shares.iter().copied().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() >= 2 && top[0].1 >= bar && top[0].1 >= TRADE_HEGEMONY_RATIO * top[1].1 {
                self.open_trade_hegemony_claim(top[0].0);
            }
            return;
        };
        let who = claim.polity;
        let name = self.polity_name(who).to_string();
        let alive = self.polities.get(who).is_some_and(|p| p.alive);
        let before = claim.days_left();
        let my_share = shares.get(who).copied().unwrap_or(0.0);
        let second = shares
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != who)
            .map(|(_, &s)| s)
            .fold(0.0f32, f32::max);
        if alive
            && world_trade >= TRADE_HEGEMONY_MIN_WORLD_GOLD * 0.75
            && my_share >= bar - TRADE_HEGEMONY_SLACK
            && my_share >= second * (TRADE_HEGEMONY_RATIO - 0.10)
        {
            claim.progress_days += days;
        } else {
            claim.progress_days -= 2.0 * days;
        }
        if !alive || claim.progress_days <= 0.0 {
            self.trade_hegemony = None;
            self.push_log(Some(who), format!("{name}'s bid for trade hegemony collapses!"));
            self.supremacy_alert(who, format!("{name}'s bid for trade hegemony has collapsed."), false);
            return;
        }
        self.trade_hegemony = Some(claim);
        let after = claim.days_left();
        for mark in [90.0, 30.0] {
            if before > mark && after <= mark {
                self.push_log(Some(who), format!("{name} is {mark:.0} days from trade hegemony!"));
                self.supremacy_alert(who, format!("{name} is {mark:.0} days from trade hegemony!"), true);
            }
        }
        if after <= 0.0 {
            self.win_by_trade_hegemony(who);
        }
    }

    fn open_trade_hegemony_claim(&mut self, who: usize) {
        self.trade_hegemony = Some(SupremacyClaim { polity: who, started_day: self.sim_days, progress_days: 0.0 });
        let name = self.polity_name(who).to_string();
        self.ensure_relations(DipState::Peace);
        for j in 0..self.polities.len() {
            if j != who {
                self.relations[who][j].truce_until = 0.0;
                self.relations[j][who].truce_until = 0.0;
            }
        }
        self.ai_dip_cd = 0.0;
        self.history.push_milestone(
            self.sim_days as f32,
            who,
            MilestoneKind::Supremacy,
            format!("{name} claimed trade hegemony"),
        );
        self.push_log(
            Some(who),
            format!("{name} claims trade hegemony! Unless its trade network is broken, it wins in {TRADE_HEGEMONY_DAYS:.0} days."),
        );
        let text = if self.live_player() == Some(who) {
            format!("You claim trade hegemony! Hold your share of global trade for {TRADE_HEGEMONY_DAYS:.0} days to win. Every truce with you is void.")
        } else {
            format!("{name} claims trade hegemony and wins in {TRADE_HEGEMONY_DAYS:.0} days unless stopped!")
        };
        self.supremacy_alert(who, text, true);
    }

    fn win_by_trade_hegemony(&mut self, who: usize) {
        let name = self.polity_name(who).to_string();
        self.winner = Some(who);
        let won = if self.is_multiplayer() {
            self.is_human_controlled(who)
        } else {
            self.observer || self.live_player() == Some(who)
        };
        self.outcome = Some(if won { CampaignOutcome::Victory } else { CampaignOutcome::Defeat });
        self.game_over = Some(format!("{name} has achieved trade hegemony over world commerce!"));
        self.history.push_milestone(
            self.sim_days as f32,
            who,
            MilestoneKind::Supremacy,
            format!("{name} achieved trade hegemony"),
        );
        self.push_log(Some(who), format!("{name} achieves trade hegemony!"));
        self.record_history_sample();
    }

    /// Conclude the campaign when `who` completes the Nuclear Weapons capstone technology.
    pub(super) fn win_by_nuclear_weapons(&mut self, who: usize) {
        if self.game_over.is_some() {
            return;
        }
        let name = self.polity_name(who).to_string();
        self.winner = Some(who);
        let won = if self.is_multiplayer() {
            self.is_human_controlled(who)
        } else {
            self.observer || self.live_player() == Some(who)
        };
        self.outcome = Some(if won { CampaignOutcome::Victory } else { CampaignOutcome::Defeat });
        self.game_over = Some(format!("{name} has developed Nuclear Weapons and compels global capitulation!"));
        self.history.push_milestone(
            self.sim_days as f32,
            who,
            MilestoneKind::Supremacy,
            format!("{name} developed Nuclear Weapons"),
        );
        self.push_log(Some(who), format!("{name} completes Nuclear Weapons and wins the campaign!"));
        self.supremacy_alert(who, format!("{name} has completed Nuclear Weapons!"), true);
        self.record_history_sample();
    }

    // ---- Occupation --------------------------------------------------------

    /// Friendly, unbroken soldiers (k) close enough to police city `c`.
    pub fn garrison_men_k(&self, c: &City) -> f32 {
        self.armies
            .iter()
            .filter(|a| !a.embarked && !a.is_routing() && self.is_friendly(c.owner, a.owner))
            .filter(|a| great_circle_km(a.lat, a.lon, c.lat, c.lon) <= CAPTURE_KM)
            .map(|a| a.men_k)
            .sum()
    }

    pub(super) fn step_unrest(&mut self, dt: f32) {
        let restless: Vec<usize> = (0..self.cities.len()).filter(|&i| self.cities[i].unrest > 0.0).collect();
        let mut risings: Vec<u32> = Vec::new();
        for i in restless {
            let c = &self.cities[i];
            if c.siege > 0.0 {
                continue;
            }
            let hold = (self.garrison_men_k(c) / c.garrison_needed_k().max(0.1)).min(1.0);
            let home_war = c.native_owner.is_some_and(|n| self.are_at_war(c.owner, n));
            let settle = self.polity_effects(c.owner).settle_mult * (1.0 + 1.5 * hold) * if home_war { 0.6 } else { 1.0 };
            let (owner, name, at, id) = (c.owner, c.name.clone(), (c.lat, c.lon), c.id);
            let c = &mut self.cities[i];
            c.unrest = (c.unrest - settle * dt / UNREST_SETTLE_DAYS).max(0.0);
            if c.unrest <= 0.0 {
                c.native_owner = None;
                c.revolt_days = 0.0;
                continue;
            }
            let before = c.revolt_days;
            if c.is_restless() && hold < 0.5 {
                c.revolt_days += dt;
            } else {
                c.revolt_days = (c.revolt_days - 2.0 * dt).max(0.0);
            }
            let after = c.revolt_days;
            if after >= REVOLT_DAYS {
                risings.push(id);
            } else if before < REVOLT_DAYS / 3.0 && after >= REVOLT_DAYS / 3.0 && self.live_player() == Some(owner) {
                let need = self.cities[i].garrison_needed_k() * 0.5;
                self.push_alert(
                    AlertKind::UnrestRising,
                    format!("{name} will revolt in {:.0} days! Station {} or more nearby.", REVOLT_DAYS - after, fmt_men(need)),
                    None,
                    Some(at),
                    Some(AlertSite::City(id)),
                );
            }
        }
        for id in risings {
            self.city_rises(id);
        }
    }

    /// An occupied city acts on its unrest. It goes home if its old realm is
    /// fighting the occupier or has been destroyed; a peace treaty limits it to riots.
    fn city_rises(&mut self, id: u32) {
        let Some(i) = self.cities.iter().position(|c| c.id == id) else { return };
        let (owner, name, at) = (self.cities[i].owner, self.cities[i].name.clone(), (self.cities[i].lat, self.cities[i].lon));
        let on = self.polity_name(owner).to_string();
        let native = self.cities[i].native_owner.filter(|&n| n < self.polities.len() && n != owner);
        let goes_home = native.filter(|&n| {
            if self.polities[n].alive {
                self.are_at_war(n, owner)
            } else {
                !self.polities[n].is_human()
            }
        });
        let Some(home) = goes_home else {
            let c = &mut self.cities[i];
            c.size = (c.size * 0.90).max(CITY_SIZE_MIN);
            c.revolt_days = 0.0;
            self.push_log(Some(owner), format!("Riots shake {on}'s occupied city of {name}."));
            if self.live_player() == Some(owner) {
                self.push_alert(AlertKind::UnrestRising, format!("Riots in {name}! The city shrinks."), None, Some(at), Some(AlertSite::City(id)));
            }
            return;
        };
        let hn = self.polity_name(home).to_string();
        let reborn = !self.polities[home].alive;
        self.cities[i].change_owner(home, 0.0);
        self.lanes_dirty |= self.cities[i].is_port();
        if reborn {
            self.ensure_relations(DipState::Peace);
            for j in 0..self.polities.len() {
                if j != home {
                    self.set_relation_state(home, j, if j == owner { DipState::War } else { DipState::Peace }, 0.0);
                }
            }
            let day = self.sim_days as f32;
            let p = &mut self.polities[home];
            p.alive = true;
            p.treasury = p.treasury.max(60.0);
            p.stats.eliminated_day = None;
            self.cities[i].is_capital = true;
            self.history.push_milestone(day, home, MilestoneKind::Revolt, format!("{hn} rose again in {name}"));
            self.push_log(Some(home), format!("{name} throws out {on}: {hn} rises again!"));
        } else {
            self.history.push_milestone(
                self.sim_days as f32,
                home,
                MilestoneKind::Revolt,
                format!("{name} revolted against {on}"),
            );
            self.push_log(Some(home), format!("{name} revolts against {on} and rejoins {hn}!"));
        }
        self.polities[owner].stats.cities_lost += 1;
        let aid = self.next_id();
        self.armies.push(Army::new(aid, home, format!("{name} Militia"), at.0, at.1, REVOLT_MILITIA_K));
        let me = self.live_player();
        if me == Some(owner) {
            self.push_alert(AlertKind::SiteLost, format!("{name} has revolted and joined {hn}!"), Some(home), Some(at), Some(AlertSite::City(id)));
        } else if me == Some(home) {
            self.push_alert(AlertKind::SiteCaptured, format!("{name} throws out {on} and rejoins you!"), Some(owner), Some(at), Some(AlertSite::City(id)));
        }
    }

    /// Whether `a` stands guard over one of its realm's restless cities.
    pub(super) fn is_garrison(&self, a: &Army) -> bool {
        self.cities.iter().any(|c| {
            c.owner == a.owner
                && c.unrest >= UNREST_REVOLT_LEVEL - 0.05
                && great_circle_km(a.lat, a.lon, c.lat, c.lon) <= CAPTURE_KM
        })
    }

    /// Armies an AI realm keeps in place to hold restless cities, detaching or
    /// sending a garrison where one is missing.
    pub(super) fn ai_garrison_cities(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize) -> Vec<u32> {
        let mut restless: Vec<(f32, f32, f32)> = self
            .cities
            .iter()
            .filter(|c| c.owner == pid && c.unrest >= UNREST_REVOLT_LEVEL - 0.05)
            .map(|c| (c.lat, c.lon, 0.6 * c.garrison_needed_k()))
            .collect();
        // The biggest cities first, for as long as men can be spared.
        restless.sort_by(|a, b| b.2.total_cmp(&a.2));
        let army: f32 = self.armies.iter().filter(|a| a.owner == pid).map(|a| a.men_k).sum();
        let mut spare_k = AI_GARRISON_SHARE * army;
        let mut pinned: Vec<u32> = Vec::new();
        for (la, lo, need) in restless {
            if need > spare_k {
                continue;
            }
            spare_k -= need;
            let mut near: Vec<(u32, f32, f32)> = self
                .armies
                .iter()
                .filter(|a| a.owner == pid && !a.embarked && !a.is_routing() && !a.is_mustering() && !pinned.contains(&a.id))
                .map(|a| (a.id, a.men_k, great_circle_km(a.lat, a.lon, la, lo)))
                .filter(|x| x.2 <= 700.0)
                .collect();
            near.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.1.total_cmp(&b.1)));
            let mut held = 0.0;
            for &(id, men, _) in near.iter().filter(|x| x.2 <= CAPTURE_KM) {
                if held >= need {
                    break;
                }
                // Leave a detachment behind rather than parking a whole corps.
                let detach = (need - held).max(MIN_SPLIT_HALF_K);
                let spare = men - detach;
                if spare >= 10.0 {
                    if let Ok(garrison) = self.split_army(id, detach / men) {
                        pinned.push(garrison);
                        held += detach;
                        continue;
                    }
                }
                if let Some(a) = self.armies.iter_mut().find(|a| a.id == id) {
                    a.waypoints.clear();
                    a.pursue = None;
                    a.merge_into = None;
                }
                pinned.push(id);
                held += men;
            }
            if held < need {
                let relief = near.iter().find(|&&(id, _, d)| {
                    d > CAPTURE_KM && self.army(id).is_some_and(|a| a.waypoints.is_empty() && !a.in_combat)
                });
                if let Some(&(id, ..)) = relief {
                    if self.ai_order_army(world, snap, id, la, lo).is_ok() {
                        pinned.push(id);
                    }
                }
            }
        }
        pinned
    }

    // ---- Morale ------------------------------------------------------------

    /// Armies attacked from widely separated directions, given directed firing
    /// edges `(attacker_idx, target_idx)`.
    pub(super) fn flanked_armies_directed(&self, shots: &[(usize, usize)]) -> Vec<bool> {
        let mut dirs: HashMap<usize, Vec<(f32, f32)>> = HashMap::new();
        for &(from, at) in shots {
            let (a, b) = (&self.armies[at], &self.armies[from]);
            if b.is_routing() {
                continue;
            }
            let mut dlon = b.lon - a.lon;
            if dlon > std::f32::consts::PI {
                dlon -= std::f32::consts::TAU;
            } else if dlon < -std::f32::consts::PI {
                dlon += std::f32::consts::TAU;
            }
            let (x, y) = (dlon * a.lat.cos(), b.lat - a.lat);
            let len = x.hypot(y);
            // Armies on the same spot have no direction to attack from.
            if len > 1e-3 {
                dirs.entry(at).or_default().push((x / len, y / len));
            }
        }
        let mut out = vec![false; self.armies.len()];
        for (i, d) in dirs {
            out[i] = d
                .iter()
                .enumerate()
                .any(|(k, a)| d[k + 1..].iter().any(|b| a.0 * b.0 + a.1 * b.1 <= FLANK_ANGLE_COS));
        }
        out
    }

    /// Undirected convenience wrapper (used in tests where both sides engage symmetrically).
    #[cfg(test)]
    pub(super) fn flanked_armies(&self, pairs: &[(usize, usize)]) -> Vec<bool> {
        let mut shots = Vec::with_capacity(pairs.len() * 2);
        for &(i, j) in pairs {
            shots.push((i, j));
            shots.push((j, i));
        }
        self.flanked_armies_directed(&shots)
    }

    /// Damage multiplier on an army from being flanked, running, fording, or storming a beach.
    pub(super) fn vulnerability(army: &Army, flanked: bool, flank_mult: f32) -> f32 {
        let flank = if flanked { 1.0 + FLANK_BONUS * flank_mult } else { 1.0 };
        let rout = if army.is_routing() { ROUT_DAMAGE_TAKEN } else { 1.0 };
        let crossing = if army.is_fording() {
            FORDING_DAMAGE_TAKEN
        } else if army.is_beach_exposed() {
            LANDING_DAMAGE_TAKEN
        } else {
            1.0
        };
        flank * rout * crossing
    }

    /// Turn this tick's losses into morale loss, routs and surrenders. `dmg` is men
    /// lost (k) per army and `dmg_by` splits it by attacking realm.
    pub(super) fn resolve_morale(
        &mut self,
        world: &ContinuumWorld,
        dmg: &[f32],
        dmg_by: &[(usize, usize, f32)],
        flanked: &[bool],
    ) {
        let mut broken: Vec<(u32, usize)> = Vec::new();
        for i in 0..self.armies.len() {
            if dmg[i] <= 0.0 || self.armies[i].embarked {
                continue;
            }
            let owner = self.armies[i].owner;
            let steady = self.polity_effects(owner).morale_loss_mult;
            let a = &mut self.armies[i];
            let frac = dmg[i] / (a.men_k + dmg[i]).max(0.1);
            let crossing_shock = if a.is_fording() || a.is_beach_exposed() { CROSSING_MORALE_SHOCK } else { 1.0 };
            let shock = if flanked[i] { 1.35 } else { 1.0 }
                * if matches!(a.supply, SupplyStatus::CutOff) { 1.5 } else { 1.0 }
                * crossing_shock;
            a.morale = (a.morale - MORALE_LOSS_PER_FRAC * frac * shock * steady).max(0.0);
            if a.morale < ROUT_MORALE && !a.is_routing() && !a.is_mustering() && a.men_k > ARMY_DISSOLVE_K {
                let mut victor = owner;
                let mut best_dmg = -1.0f32;
                for &(unit_idx, att, d) in dmg_by {
                    if unit_idx == i && d > best_dmg {
                        best_dmg = d;
                        victor = att;
                    }
                }
                broken.push((a.id, victor));
            }
        }
        for (id, victor) in broken {
            self.break_army(world, id, victor);
        }
    }

    /// An army's nerve fails: it surrenders if cut off, otherwise it runs for the
    /// nearest friendly city that no enemy is standing at.
    fn break_army(&mut self, world: &ContinuumWorld, id: u32, victor: usize) {
        let Some(a) = self.army(id) else { return };
        let (owner, name, at, men) = (a.owner, a.name.clone(), (a.lat, a.lon), a.men_k);
        let cut_off = matches!(a.supply, SupplyStatus::CutOff);
        let (on, vn) = (self.polity_name(owner).to_string(), self.polity_name(victor).to_string());
        self.add_war_points(victor, owner, WAR_POINTS_ROUT);
        for x in &mut self.armies {
            if x.owner == victor && x.in_combat && great_circle_km(x.lat, x.lon, at.0, at.1) <= ARMY_ENGAGE_KM {
                x.morale = (x.morale + 0.12).min(1.0);
            }
        }
        let me = self.live_player();
        if cut_off {
            self.armies.retain(|x| x.id != id);
            self.polities[owner].casualties_k += men;
            self.polities[owner].stats.armies_lost += 1;
            self.polities[victor].stats.kills_k += men;
            self.add_war_points(victor, owner, WAR_POINTS_PER_KILL_K * men);
            self.push_log(Some(victor), format!("Surrounded, {on}'s {name} surrenders to {vn} ({} taken)!", fmt_men(men)));
            if me == Some(owner) {
                self.push_alert(AlertKind::UnitDestroyed, format!("{name} was surrounded and has surrendered!"), Some(victor), Some(at), None);
            }
            return;
        }
        let (ax, ay) = world.latlon_to_px(at.0, at.1);
        let at_comp = world.land_component(ax, ay, self.era);
        let refuge = self
            .cities
            .iter()
            .filter(|c| !c.is_under_construction() && self.is_friendly(owner, c.owner))
            .filter(|c| {
                if at_comp == 0 {
                    return true;
                }
                let (cx, cy) = world.latlon_to_px(c.lat, c.lon);
                world.land_component(cx, cy, self.era) == at_comp
            })
            .filter(|c| {
                !self.armies.iter().any(|x| {
                    !x.embarked && self.are_at_war(owner, x.owner) && great_circle_km(x.lat, x.lon, c.lat, c.lon) < ARMY_ENGAGE_KM
                })
            })
            .map(|c| (c.lat, c.lon, great_circle_km(at.0, at.1, c.lat, c.lon)))
            .min_by(|a, b| a.2.total_cmp(&b.2));
        let mut routed = false;
        if let Some((la, lo, _)) = refuge {
            routed = self.order_army_inner(world, id, la, lo, true, false).is_ok();
        }
        // Overseas beachheads with no friendly city on the same landmass still disengage
        // away from nearby hostiles along the coast instead of freezing under fire.
        if !routed {
            let enemies: Vec<(f32, f32)> = self
                .armies
                .iter()
                .filter(|x| !x.embarked && self.are_at_war(owner, x.owner) && great_circle_km(at.0, at.1, x.lat, x.lon) < 400.0)
                .map(|x| (x.lat, x.lon))
                .collect();
            let mut best: Option<(f32, f32, f32)> = None;
            for dist_km in [220.0f32, 130.0] {
                for k in 0..8 {
                    let b = k as f32 * std::f32::consts::TAU / 8.0;
                    let (cla, clo) = destination(at.0, at.1, b, dist_km);
                    if !world.is_land(cla, clo, self.era) {
                        continue;
                    }
                    let (cx, cy) = world.latlon_to_px(cla, clo);
                    if at_comp != 0 && world.land_component(cx, cy, self.era) != at_comp {
                        continue;
                    }
                    let min_enemy = enemies
                        .iter()
                        .map(|&(el, eo)| great_circle_km(cla, clo, el, eo))
                        .fold(f32::INFINITY, f32::min);
                    if min_enemy < ARMY_ENGAGE_KM {
                        continue;
                    }
                    let coastal_bonus = world
                        .nearest_water_near(cla, clo, self.era, 4)
                        .filter(|&(wl, wo)| great_circle_km(cla, clo, wl, wo) < BEACHHEAD_COAST_KM)
                        .map_or(0.0, |_| 40.0);
                    let score = min_enemy.min(600.0) + coastal_bonus;
                    if best.map_or(true, |b| score > b.2) {
                        best = Some((cla, clo, score));
                    }
                }
                if best.is_some() {
                    break;
                }
            }
            if let Some((la, lo, _)) = best {
                routed = self.order_army_inner(world, id, la, lo, true, false).is_ok();
            }
        }
        if let Some(x) = self.armies.iter_mut().find(|x| x.id == id) {
            if !routed {
                x.waypoints.clear();
            }
            x.routing_days = ROUT_DAYS;
            x.entrenchment = 0.0;
            x.pursue = None;
            x.merge_into = None;
        }
        self.push_log(Some(victor), format!("{vn} routs {on}'s {name}!"));
        if me == Some(owner) {
            self.push_alert(AlertKind::ArmyRouted, format!("{name} has broken and is running!"), Some(victor), Some(at), Some(AlertSite::Army(id)));
        }
    }

    /// Rest armies out of combat and let routs run their course.
    pub(super) fn step_morale(&mut self, dt: f32) {
        let mults: Vec<f32> = (0..self.polities.len()).map(|p| self.polity_effects(p).morale_recovery_mult).collect();
        for a in &mut self.armies {
            if a.routing_days > 0.0 {
                a.routing_days = (a.routing_days - dt).max(0.0);
                if a.routing_days <= 0.0 {
                    a.morale = a.morale.max(RALLY_MORALE);
                }
            }
            if !a.in_combat && a.morale < 1.0 {
                let supply = match a.supply {
                    SupplyStatus::Supplied(_) => 1.0,
                    SupplyStatus::Strained(_) => 0.5,
                    SupplyStatus::CutOff => 0.0,
                };
                let m = mults.get(a.owner).copied().unwrap_or(1.0);
                a.morale = (a.morale + MORALE_RECOVERY_PER_DAY * supply * m * dt).min(1.0);
            }
        }
    }

    // ---- War score & peace terms -------------------------------------------

    pub(super) fn add_war_points(&mut self, who: usize, against: usize, points: f32) {
        if who != against && self.are_at_war(who, against) {
            if let Some(r) = self.relations.get_mut(who).and_then(|r| r.get_mut(against)) {
                r.war_points += points;
            }
        }
    }

    pub(super) fn add_kill_points(&mut self, who: usize, against: usize, men_k: f32) {
        self.add_war_points(who, against, WAR_POINTS_PER_KILL_K * men_k);
    }

    /// How far `a` is winning its war against `b` (`-100..=100`).
    pub fn war_score(&self, a: usize, b: usize) -> f32 {
        let pts = |x: usize, y: usize| self.relations.get(x).and_then(|r| r.get(y)).map_or(0.0, |r| r.war_points);
        (pts(a, b) - pts(b, a)).clamp(-100.0, 100.0)
    }

    /// How badly `tired` wants out of its war with `other`.
    fn war_exhaustion(&self, tired: usize, other: usize) -> f32 {
        let men = |p: usize| -> f32 { self.armies.iter().filter(|a| a.owner == p).map(|a| a.men_k).sum() };
        let p = &self.polities[tired];
        let mut e = (self.war_age(tired, other) / 8.0).min(60.0);
        if self.enemies_of(tired).len() >= 2 {
            e += 12.0;
        }
        if self.ai_hegemon().is_some_and(|h| h != tired && h != other) {
            e += 15.0;
        }
        if p.manpower_health() < 0.55 {
            e += 12.0;
        }
        if p.treasury < 15.0 {
            e += 8.0;
        }
        let (mine, theirs) = (men(tired), men(other));
        if mine < 0.5 * theirs {
            e += 15.0;
        } else if theirs < 0.5 * mine {
            e -= 15.0;
        }
        e
    }

    pub fn war_age(&self, a: usize, b: usize) -> f32 {
        self.relations
            .get(a)
            .and_then(|r| r.get(b))
            .map_or(0.0, |r| (self.sim_days - r.changed_day).max(0.0) as f32)
    }

    /// Worth of a city at the peace table.
    pub fn city_treaty_value(&self, id: u32) -> f32 {
        self.city(id).map_or(0.0, |c| 8.0 + 10.0 * c.size + 1.5 * c.buildings.len() as f32)
    }

    /// Worth of `gold` at the peace table: 60 days of the payer's income is about 25.
    pub fn gold_treaty_value(&self, payer: usize, gold: u32) -> f32 {
        25.0 * gold as f32 / self.gold_per_25_points(payer)
    }

    fn gold_per_25_points(&self, payer: usize) -> f32 {
        60.0 * after_admin(self.polities.get(payer).map_or(0.0, |p| p.gross_income), 1.0) + 100.0
    }

    /// `(what the proposer asks minus what it offers, the most the target would concede)`.
    pub fn treaty_balance(&self, proposer: usize, target: usize, t: &PeaceTerms) -> (f32, f32) {
        let cities = |ids: &[u32]| -> f32 { ids.iter().map(|&id| self.city_treaty_value(id)).sum() };
        let asked = cities(&t.take_cities) + self.gold_treaty_value(target, t.take_gold);
        let offered = cities(&t.give_cities) + self.gold_treaty_value(proposer, t.give_gold);
        (asked - offered, self.war_score(proposer, target) + self.war_exhaustion(target, proposer))
    }

    /// Whether the terms can be carried out at all.
    pub fn check_peace_terms(&self, proposer: usize, target: usize, t: &PeaceTerms) -> Result<(), String> {
        if !self.are_at_war(proposer, target) {
            return Err("Not at war".into());
        }
        for (ids, owner) in [(&t.take_cities, target), (&t.give_cities, proposer)] {
            if ids.len() > TREATY_MAX_CITIES {
                return Err(format!("At most {TREATY_MAX_CITIES} cities may change hands each way"));
            }
            for (k, &id) in ids.iter().enumerate() {
                let c = self.city(id).ok_or("A city in this treaty no longer exists")?;
                if c.owner != owner {
                    return Err(format!("{} no longer belongs to {}", c.name, self.polity_name(owner)));
                }
                if c.is_capital {
                    return Err(format!("{} is a capital and cannot be ceded", c.name));
                }
                if c.is_under_construction() {
                    return Err(format!("{} is still being founded", c.name));
                }
                if ids[..k].contains(&id) {
                    return Err(format!("{} is listed twice", c.name));
                }
            }
        }
        for (gold, payer) in [(t.take_gold, target), (t.give_gold, proposer)] {
            if gold > 0 && self.polities[payer].treasury < gold as f32 {
                return Err(format!("{} cannot pay {gold}g", self.polity_name(payer)));
            }
        }
        Ok(())
    }

    /// Whether AI realm `target` would sign, and why.
    pub fn will_accept_terms(&self, proposer: usize, target: usize, t: &PeaceTerms) -> (bool, String) {
        if let Err(why) = self.check_peace_terms(proposer, target, t) {
            return (false, why);
        }
        let age = self.war_age(proposer, target);
        if age < 20.0 {
            return (false, format!("Too soon for peace ({:.0}d left)", (20.0 - age).ceil()));
        }
        let (ask, room) = self.treaty_balance(proposer, target, t);
        let name = self.polity_name(target);
        if ask <= room {
            (true, format!("{name} will sign"))
        } else if room < 0.0 && ask >= 0.0 {
            (false, format!("{name} believes it holds the upper hand; offer {:.0} points more", ask - room))
        } else {
            (false, format!("{name} refuses: your terms are {:.0} points too harsh", ask - room))
        }
    }

    pub fn will_accept_peace(&self, proposer: usize, target: usize) -> (bool, String) {
        self.will_accept_terms(proposer, target, &PeaceTerms::default())
    }

    /// Terms `proposer` could reasonably put forward: gains if it is winning,
    /// concessions if it is losing, otherwise a white peace.
    pub fn suggest_peace_terms(&self, proposer: usize, target: usize) -> PeaceTerms {
        let mut t = PeaceTerms::default();
        let score = self.war_score(proposer, target);
        let (_, room) = self.treaty_balance(proposer, target, &t);
        let near = |c: &City, other: usize| {
            self.cities
                .iter()
                .filter(|x| x.owner == other)
                .map(|x| great_circle_km(c.lat, c.lon, x.lat, x.lon))
                .fold(f32::INFINITY, f32::min)
        };
        let cedable = |owner: usize, other: usize| -> Vec<u32> {
            let mut v: Vec<(u32, f32)> = self
                .cities
                .iter()
                .filter(|c| c.owner == owner && !c.is_capital && !c.is_under_construction())
                .map(|c| (c.id, near(c, other)))
                .collect();
            v.sort_by(|a, b| a.1.total_cmp(&b.1));
            v.into_iter().map(|x| x.0).collect()
        };
        if score > 10.0 && room > 0.0 {
            let mut left = (room - 2.0).min(score + 10.0);
            for id in cedable(target, proposer) {
                let v = self.city_treaty_value(id);
                if v <= left && t.take_cities.len() < TREATY_MAX_CITIES {
                    t.take_cities.push(id);
                    left -= v;
                }
            }
            let most = self.polities[target].treasury.max(0.0) * 0.5;
            t.take_gold = (left.max(0.0) / 25.0 * self.gold_per_25_points(target)).min(most) as u32 / 5 * 5;
        } else if room < 0.0 {
            let mut owed = -room + 1.0;
            let most = (self.polities[proposer].treasury.max(0.0) * 0.6) as u32 / 5 * 5;
            let want = (owed / 25.0 * self.gold_per_25_points(proposer)).ceil() as u32;
            t.give_gold = (want.div_ceil(5) * 5).min(most);
            owed -= self.gold_treaty_value(proposer, t.give_gold);
            for id in cedable(proposer, target) {
                if owed <= 0.0 || t.give_cities.len() >= TREATY_MAX_CITIES {
                    break;
                }
                owed -= self.city_treaty_value(id);
                t.give_cities.push(id);
            }
        }
        t
    }

    /// Plain-language summary of a treaty.
    pub fn peace_terms_text(&self, proposer: usize, target: usize, t: &PeaceTerms) -> String {
        if t.is_white() {
            return "White peace: both sides keep what they hold".into();
        }
        let side = |who: usize, ids: &[u32], gold: u32| -> Option<String> {
            let mut parts: Vec<String> = ids.iter().filter_map(|&id| self.city(id).map(|c| c.name.clone())).collect();
            if gold > 0 {
                parts.push(format!("{gold}g"));
            }
            (!parts.is_empty()).then(|| format!("{} gives {}", self.polity_name(who), parts.join(", ")))
        };
        [side(target, &t.take_cities, t.take_gold), side(proposer, &t.give_cities, t.give_gold)]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Put `terms` to `target`: AI realms answer at once, humans get a dispatch.
    pub fn propose_peace(&mut self, proposer: usize, target: usize, terms: PeaceTerms) -> Result<String, String> {
        if proposer == target {
            return Err("Cannot offer peace to yourself".into());
        }
        self.check_peace_terms(proposer, target, &terms)?;
        if self.is_human_controlled(target) {
            // A new offer replaces the sender's previous one.
            self.proposals
                .retain(|p| !(p.from == proposer && p.to == target && matches!(p.kind, ProposalKind::Peace)));
            let id = self.next_id();
            let reason = self.peace_terms_text(proposer, target, &terms);
            let tn = self.polity_name(target).to_string();
            self.proposals.push(DipProposal {
                id,
                from: proposer,
                to: target,
                kind: ProposalKind::Peace,
                created_day: self.sim_days,
                expires_day: self.sim_days + PROPOSAL_EXPIRY_DAYS,
                reason,
                terms,
            });
            return Ok(format!("Peace offer sent to {tn}"));
        }
        let (ok, why) = self.will_accept_terms(proposer, target, &terms);
        if !ok {
            return Err(why);
        }
        self.sign_peace(proposer, target, &terms)
    }

    /// Carry out a treaty both sides agreed to.
    pub(super) fn sign_peace(&mut self, proposer: usize, target: usize, terms: &PeaceTerms) -> Result<String, String> {
        self.check_peace_terms(proposer, target, terms)?;
        let text = self.peace_terms_text(proposer, target, terms);
        let net = terms.take_gold as f32 - terms.give_gold as f32;
        self.polities[proposer].treasury += net;
        self.polities[target].treasury -= net;
        let mut moved_port = false;
        for (ids, to) in [(&terms.take_cities, proposer), (&terms.give_cities, target)] {
            for id in ids {
                if let Some(c) = self.cities.iter_mut().find(|c| c.id == *id) {
                    // Signed away rather than stormed: resentment runs lower.
                    c.change_owner(to, 0.45);
                    moved_port |= c.is_port();
                }
            }
        }
        self.lanes_dirty |= moved_port;
        let ceded = !terms.take_cities.is_empty() || !terms.give_cities.is_empty();
        let truce = TRUCE_DAYS + if ceded { CESSION_TRUCE_BONUS_DAYS } else { 0.0 };
        self.set_relation_state(proposer, target, DipState::Peace, self.sim_days + truce);
        self.polities[proposer].stats.peace_treaties += 1;
        self.polities[target].stats.peace_treaties += 1;
        let (pn, tn) = (self.polity_name(proposer).to_string(), self.polity_name(target).to_string());
        self.push_log(Some(proposer), format!("{pn} and {tn} sign peace. {text} ({truce:.0}d truce)."));
        Ok(format!("Peace signed with {tn} ({truce:.0}d truce)"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::campaign::tests::world;

    const DT: f32 = 0.5;

    fn campaign() -> Campaign {
        let mut c = Campaign::new(world(), Era::Napoleonic, "Europe & Med");
        c.armies.clear();
        c.fleets.clear();
        c
    }

    fn snap_for(pid: usize, val: f32) -> FieldSnapshot {
        let mut s = FieldSnapshot::new();
        for px in &mut s.land {
            px.set(pid, val);
        }
        s
    }

    fn ids(c: &Campaign, owner: usize, capital: bool) -> Vec<u32> {
        c.cities.iter().filter(|x| x.owner == owner && x.is_capital == capital).map(|x| x.id).collect()
    }

    fn at(c: &Campaign, id: u32) -> (f32, f32) {
        c.city(id).map(|x| (x.lat, x.lon)).unwrap()
    }

    fn war(c: &mut Campaign, a: usize, b: usize, age: f64) {
        c.set_relation_state(a, b, DipState::War, 0.0);
        c.sim_days += age;
    }

    #[test]
    fn administration_and_graft_flatten_runaway_income() {
        assert_eq!(administration_cost(8.0, 1.0), 0.0, "small realms pay nothing");
        let keep = |g: f32| g - administration_cost(g, 1.0);
        assert!(keep(24.0) > keep(12.0) && keep(200.0) > keep(100.0), "more income must always help");
        assert!(keep(200.0) < 45.0, "a 200g/d empire keeps {:.0}", keep(200.0));

        // A huge income must settle at a bounded treasury instead of growing forever.
        let mut c = campaign();
        c.polities[0].harvest_income = 200.0;
        for _ in 0..20_000 {
            c.update_budgets(1.0);
        }
        let t = c.polities[0].treasury;
        assert!((1_000.0..6_000.0).contains(&t), "treasury should level off, got {t:.0}");
        assert!(c.polities[0].net_income.abs() < 0.1);
    }

    #[test]
    fn building_slots_follow_city_size_and_can_be_freed() {
        let w = world();
        let mut c = campaign();
        c.polities[0].treasury = 5_000.0;
        let id = ids(&c, 0, false)[0];
        c.cities.iter_mut().find(|x| x.id == id).unwrap().size = 1.2;
        let extra = c.polity_effects(0).extra_slots;
        assert_eq!(c.city(id).unwrap().building_slots(extra), 2 + extra);

        for b in [CityBuilding::Fortress, CityBuilding::Depot, CityBuilding::Granary] {
            if c.city(id).unwrap().has_free_slot(extra) {
                c.build_city_upgrade(0, id, b).unwrap();
            }
        }
        assert!(!c.city(id).unwrap().has_free_slot(extra));
        assert!(c.can_build_city_upgrade(0, id, CityBuilding::Market).unwrap_err().contains("slot"));
        // A Bastion upgrades the Fortress in place.
        assert!(c.can_build_city_upgrade(0, id, CityBuilding::Bastion).is_ok());

        c.step_construction(CityBuilding::Fortress.build_days(), w);
        assert!(c.demolish_building(1, id, CityBuilding::Fortress).is_err(), "only the owner may demolish");
        c.demolish_building(0, id, CityBuilding::Fortress).unwrap();
        assert!(c.city(id).unwrap().has_free_slot(extra));
        assert!(c.can_build_city_upgrade(0, id, CityBuilding::Fortress).is_ok());
    }

    #[test]
    fn refunds_return_the_price_paid_even_after_prices_rise() {
        let mut c = campaign();
        c.polities[0].treasury = 1_000.0;
        let id = ids(&c, 0, true)[0];
        c.build_city_upgrade(0, id, CityBuilding::Fortress).unwrap();
        c.build_city_upgrade(0, id, CityBuilding::Depot).unwrap();
        let paid = c.city(id).unwrap().paid_for(CityBuilding::Depot);
        c.polities[0].tech = TechState::for_start_era(Era::Modern);
        assert!(c.upgrade_price(0, CityBuilding::Depot) > paid);
        let before = c.polities[0].treasury;
        c.cancel_queued_city_upgrade(0, id, 0).unwrap();
        assert_eq!(c.polities[0].treasury - before, paid);
    }

    #[test]
    fn stormed_cities_resent_strangers_but_welcome_their_own_realm() {
        let mut c = campaign();
        let id = ids(&c, 2, true)[0];
        let city = c.cities.iter_mut().find(|x| x.id == id).unwrap();
        let (calm_power, calm_scale) = (city.power() / 1.3, city.civic_scale());
        city.occupy(0);
        assert_eq!((city.unrest, city.native_owner), (1.0, Some(2)));
        assert!(city.power() < 0.6 * calm_power && city.civic_scale() < 0.3 * calm_scale);
        city.occupy(1);
        assert_eq!(city.native_owner, Some(2), "a second conqueror does not change who they are");
        city.occupy(2);
        assert_eq!((city.unrest, city.native_owner), (0.0, None));

        c.cities.iter_mut().find(|x| x.id == id).unwrap().occupy(0);
        c.polities[0].treasury = 1_000.0;
        assert!(c.can_build_city_upgrade(0, id, CityBuilding::Granary).unwrap_err().contains("restless"));
    }

    #[test]
    fn a_garrison_settles_a_city_and_its_absence_brings_revolt() {
        let mut c = campaign();
        war(&mut c, 0, 2, 0.0);
        let id = ids(&c, 2, false)[0];
        c.cities.iter_mut().find(|x| x.id == id).unwrap().occupy(0);
        let (la, lo) = at(&c, id);
        let mut held = c.clone();
        held.armies.push(Army::new(9_001, 0, "Garrison".into(), la, lo, 20.0));

        for _ in 0..(40.0 / DT) as usize {
            c.step_unrest(DT);
            held.step_unrest(DT);
        }
        assert_eq!(c.city(id).unwrap().owner, 2, "an empty city should revolt within {REVOLT_DAYS:.0}+ days");
        assert!(c.armies.iter().any(|a| a.owner == 2 && a.name.contains("Militia")));
        assert_eq!(held.city(id).unwrap().owner, 0);
        for _ in 0..(250.0 / DT) as usize {
            held.step_unrest(DT);
        }
        let city = held.city(id).unwrap();
        assert_eq!((city.unrest, city.native_owner), (0.0, None), "a garrisoned city settles for good");
    }

    #[test]
    fn revolts_revive_fallen_ai_realms_but_peace_limits_them_to_riots() {
        // The realm is gone: its people bring it back.
        let mut c = campaign();
        let id = ids(&c, 2, true)[0];
        for x in c.cities.iter_mut().filter(|x| x.owner == 2) {
            x.occupy(0);
        }
        c.polities[2].alive = false;
        for x in &mut c.cities {
            if x.id != id {
                x.unrest = 0.0;
            }
        }
        for _ in 0..(40.0 / DT) as usize {
            c.step_unrest(DT);
        }
        assert!(c.polities[2].alive && c.city(id).unwrap().is_capital && c.are_at_war(0, 2));

        // The realm signed a peace: no revolt breaks the treaty.
        let mut c = campaign();
        let id = ids(&c, 2, false)[0];
        c.cities.iter_mut().find(|x| x.id == id).unwrap().occupy(0);
        c.set_relation_state(0, 2, DipState::Peace, 0.0);
        let size = c.city(id).unwrap().size;
        for _ in 0..(40.0 / DT) as usize {
            c.step_unrest(DT);
        }
        assert_eq!(c.city(id).unwrap().owner, 0);
        assert!(c.city(id).unwrap().size <= (size * 0.91).max(CITY_SIZE_MIN), "riots should cost population");
    }

    #[test]
    fn outmatched_armies_break_run_and_rally() {
        let w = world();
        let mut c = campaign();
        war(&mut c, 0, 2, 0.0);
        let (la, lo) = at(&c, ids(&c, 0, true)[0]);
        let snap = snap_for(0, 1.0);
        c.armies.push(Army::new(1, 0, "Victor".into(), la, lo, 45.0));
        c.armies.push(Army::new(2, 2, "Loser".into(), la + 0.003, lo, 20.0));
        let mut days = 0.0;
        while !c.army(2).is_some_and(|a| a.is_routing()) && days < 40.0 {
            c.resolve_combat(w, &snap, DT, false);
            days += DT;
        }
        let loser = c.army(2).expect("a supplied army runs instead of dying").clone();
        assert!(loser.is_routing(), "no rout after {days} days");
        assert!(loser.men_k > 8.0, "it should break well before being wiped out ({:.1}k left)", loser.men_k);
        assert!(!loser.waypoints.is_empty(), "it runs for a friendly city");
        assert!(c.order_army(w, 2, la, lo).unwrap_err().contains("routing"));
        assert!(!c.halt_unit(PursuitTarget::Army(2)));
        assert!(c.war_score(0, 2) > 0.0);

        c.armies.retain(|a| a.id == 2);
        c.armies[0].in_combat = false;
        for _ in 0..(ROUT_DAYS / DT) as usize + 1 {
            c.step_morale(DT);
        }
        assert!(!c.armies[0].is_routing() && c.armies[0].morale >= RALLY_MORALE);
    }

    #[test]
    fn surrounded_armies_surrender() {
        let w = world();
        let mut c = campaign();
        war(&mut c, 0, 2, 0.0);
        let (la, lo) = at(&c, ids(&c, 0, true)[0]);
        c.armies.push(Army::new(1, 0, "Victor".into(), la, lo, 45.0));
        c.armies.push(Army::new(2, 2, "Trapped".into(), la + 0.003, lo, 20.0));
        c.armies[1].morale = 0.26;
        c.armies[1].supply = SupplyStatus::CutOff;
        c.resolve_combat(w, &snap_for(0, 1.0), 1.0, false);
        assert!(c.army(2).is_none());
        assert_eq!(c.polities[2].stats.armies_lost, 1);
        assert!(c.polities[0].stats.kills_k > 18.0);
    }

    #[test]
    fn flanking_needs_attackers_on_both_sides() {
        let mut c = campaign();
        for (i, (dlat, owner)) in [(0.0, 0), (0.01, 2), (-0.01, 2), (0.011, 2)].into_iter().enumerate() {
            c.armies.push(Army::new(i as u32, owner, "A".into(), 0.8 + dlat, 0.1, 20.0));
        }
        assert!(c.flanked_armies(&[(0, 1), (0, 2)])[0]);
        assert_eq!(c.flanked_armies(&[(0, 1), (0, 3)]), vec![false; 4], "same side is no flank");
        let a = &c.armies[0];
        assert!(Campaign::vulnerability(a, true, 1.0) > Campaign::vulnerability(a, false, 1.0));
    }

    #[test]
    fn treaties_move_cities_and_gold_and_reject_impossible_terms() {
        let mut c = campaign();
        war(&mut c, 0, 2, 100.0);
        let (cap, prov) = (ids(&c, 2, true)[0], ids(&c, 2, false)[0]);
        c.polities[2].treasury = 200.0;
        c.polities[0].treasury = 50.0;
        let take = |city: u32, gold: u32| PeaceTerms { take_cities: vec![city], take_gold: gold, ..Default::default() };
        assert!(c.check_peace_terms(0, 2, &take(cap, 0)).unwrap_err().contains("capital"));
        assert!(c.check_peace_terms(0, 2, &take(prov, 500)).unwrap_err().contains("cannot pay"));
        let twice = PeaceTerms { take_cities: vec![prov, prov], ..Default::default() };
        assert!(c.check_peace_terms(0, 2, &twice).is_err());

        assert!(!c.will_accept_terms(0, 2, &take(prov, 100)).0, "nobody gives cities to a stalemate");
        c.add_war_points(0, 2, 80.0);
        assert!(c.will_accept_terms(0, 2, &take(prov, 100)).0);
        c.propose_peace(0, 2, take(prov, 100)).unwrap();
        assert_eq!(c.dip_state(0, 2), DipState::Peace);
        assert_eq!((c.polities[0].treasury, c.polities[2].treasury), (150.0, 100.0));
        let city = c.city(prov).unwrap();
        assert_eq!((city.owner, city.native_owner), (0, Some(2)));
        assert!(city.unrest > 0.0 && !city.is_restless(), "ceded cities grumble but do not rise");
        assert_eq!(c.war_score(0, 2), 0.0, "the score resets with the war");
    }

    #[test]
    fn winners_refuse_white_peace_until_the_war_drags_on() {
        let mut c = campaign();
        war(&mut c, 0, 2, 60.0);
        assert!(c.will_accept_peace(0, 2).0, "an even war can end in a white peace");
        c.add_war_points(2, 0, 50.0);
        assert!(!c.will_accept_peace(0, 2).0, "a winning realm wants something for it");
        c.polities[0].treasury = 400.0;
        let terms = c.suggest_peace_terms(0, 2);
        assert!(!terms.is_white() && terms.take_cities.is_empty());
        assert!(c.will_accept_terms(0, 2, &terms).0, "suggested concessions should satisfy it");
        c.sim_days += 600.0;
        assert!(c.will_accept_peace(0, 2).0, "exhaustion ends every war eventually");
    }

    #[test]
    fn human_realms_get_a_dispatch_and_it_is_checked_again_when_signed() {
        let mut c = campaign();
        war(&mut c, 0, 2, 100.0);
        let prov = ids(&c, 0, false)[0];
        let terms = PeaceTerms { take_cities: vec![prov], ..Default::default() };
        c.propose_peace(2, 0, terms.clone()).unwrap();
        c.propose_peace(2, 0, terms).unwrap();
        assert_eq!(c.proposals.len(), 1, "a new offer replaces the old one");
        let id = c.proposals[0].id;
        assert!(c.are_at_war(0, 2));
        let mut lost = c.clone();
        lost.cities.iter_mut().find(|x| x.id == prov).unwrap().owner = 3;
        assert!(lost.accept_proposal(id).is_err(), "the city is no longer mine to give");
        assert!(lost.are_at_war(0, 2) && lost.proposals.is_empty());
        c.accept_proposal(id).unwrap();
        assert_eq!(c.city(prov).unwrap().owner, 2);
    }

    /// Give polity `who` enough of the map to pass the supremacy bar.
    fn dominate(c: &mut Campaign, who: usize) {
        for x in c.cities.iter_mut() {
            if !x.is_capital {
                x.owner = who;
                x.size = 2.5;
            }
        }
    }

    #[test]
    fn supremacy_is_won_by_holding_power_and_lost_by_losing_it() {
        let mut c = campaign();
        c.set_relation_state(0, 2, DipState::Peace, 10_000.0);
        dominate(&mut c, 0);
        c.step_supremacy(1.0);
        assert!(c.supremacy.is_none(), "too early for claims");
        c.sim_days = SUPREMACY_MIN_DAY + 1.0;
        c.step_supremacy(1.0);
        assert_eq!(c.supremacy.map(|s| s.polity), Some(0));
        assert!(c.can_declare_war(2, 0).is_ok(), "a claim voids the claimant's truces");
        assert_eq!(c.ai_hegemon(), Some(0), "everyone treats the claimant as the hegemon");

        let mut fallen = c.clone();
        for _ in 0..60 {
            c.step_supremacy(1.0);
            fallen.step_supremacy(1.0);
        }
        dominate(&mut fallen, 2);
        for _ in 0..31 {
            fallen.step_supremacy(1.0);
        }
        assert!(fallen.supremacy.map_or(true, |s| s.polity == 2) && fallen.game_over.is_none());

        for _ in 0..SUPREMACY_DAYS as usize {
            c.step_supremacy(1.0);
        }
        assert_eq!((c.winner, c.outcome), (Some(0), Some(CampaignOutcome::Victory)));

        // The same win by a rival is the player's defeat.
        let mut c = campaign();
        dominate(&mut c, 2);
        c.sim_days = SUPREMACY_MIN_DAY + 1.0;
        for _ in 0..SUPREMACY_DAYS as usize + 2 {
            c.step_supremacy(1.0);
        }
        assert_eq!((c.winner, c.outcome), (Some(2), Some(CampaignOutcome::Defeat)));
    }

    #[test]
    fn saves_keep_new_state_and_old_saves_load_without_it() {
        let w = world();
        let mut c = campaign();
        c.supremacy = Some(SupremacyClaim { polity: 1, started_day: 400.0, progress_days: 12.0 });
        let (la, lo) = at(&c, ids(&c, 0, true)[0]);
        c.armies.push(Army::new(7, 0, "Shaken".into(), la, lo, 20.0));
        c.armies[0].morale = 0.5;
        c.armies[0].routing_days = 3.0;
        let id = ids(&c, 2, false)[0];
        c.cities.iter_mut().find(|x| x.id == id).unwrap().occupy(0);
        let mut v = serde_json::to_value(&c).unwrap();
        let mut back: Campaign = serde_json::from_value(v.clone()).unwrap();
        back.restore_after_load(w);
        assert_eq!(back.supremacy, c.supremacy);
        assert_eq!((back.armies[0].morale, back.armies[0].routing_days), (0.5, 3.0));
        assert_eq!(back.city(id).unwrap().native_owner, Some(2));

        // Strip everything this update added and unlock an old mid-tree tech.
        let top = v.as_object_mut().unwrap();
        top.remove("supremacy");
        top.remove("winner");
        for a in v["armies"].as_array_mut().unwrap() {
            a.as_object_mut().unwrap().remove("morale");
            a.as_object_mut().unwrap().remove("routing_days");
        }
        for x in v["cities"].as_array_mut().unwrap() {
            for k in ["unrest", "native_owner", "revolt_days", "upgrade_paid"] {
                x.as_object_mut().unwrap().remove(k);
            }
        }
        v["polities"][0]["tech"]["unlocked"] = serde_json::json!(["Artillery", "Rifling"]);
        let mut old: Campaign = serde_json::from_value(v).unwrap();
        old.restore_after_load(w);
        assert_eq!((old.armies[0].morale, old.supremacy), (1.0, None));
        assert!(old.polities[0].tech.has(TechId::ProfessionalDrill), "steps between old techs are granted");
    }

    #[test]
    fn trade_hegemony_claims_erodes_and_wins() {
        let mut c = campaign();
        c.set_relation_state(0, 2, DipState::Peace, 10_000.0);
        // Set world trade >= 15g/d with France holding 50% (> 42% bar and > 1.25x #2).
        for p in &mut c.polities {
            p.trade_income = 2.0;
        }
        c.polities[0].trade_income = 14.0;
        c.step_trade_hegemony(1.0);
        assert!(c.trade_hegemony.is_none(), "too early before day 365");

        c.sim_days = SUPREMACY_MIN_DAY + 1.0;
        c.step_trade_hegemony(1.0);
        assert_eq!(c.trade_hegemony.map(|t| t.polity), Some(0));
        assert!(c.can_declare_war(2, 0).is_ok(), "trade hegemony voids truces");
        assert_eq!(c.ai_hegemon(), Some(0), "trade hegemon is treated as hegemon");

        // Breaking an existing alliance with an active victory claimant imposes NO truce,
        // so an ally can immediately declare war to stop the countdown.
        let mut ally_test = c.clone();
        ally_test.set_relation_state(1, 0, DipState::Alliance, 0.0);
        ally_test.break_alliance(1, 0).unwrap();
        assert!(
            ally_test.can_declare_war(1, 0).is_ok(),
            "breaking alliance with a Trade Hegemony claimant must not impose a 45d truce"
        );

        let mut broken = c.clone();
        for _ in 0..30 {
            c.step_trade_hegemony(1.0);
            broken.step_trade_hegemony(1.0);
        }
        // Blockade cuts France's trade share below the bar -> erodes 2x faster and collapses.
        broken.polities[0].trade_income = 2.0;
        for _ in 0..16 {
            broken.step_trade_hegemony(1.0);
        }
        assert!(broken.trade_hegemony.is_none() && broken.game_over.is_none());

        for _ in 0..TRADE_HEGEMONY_DAYS as usize {
            c.step_trade_hegemony(1.0);
        }
        assert_eq!((c.winner, c.outcome), (Some(0), Some(CampaignOutcome::Victory)));
        assert!(c.game_over.as_deref().unwrap_or("").contains("trade hegemony"));
    }

    #[test]
    fn nuclear_weapons_program_alerts_and_wins_on_completion() {
        let w = world();
        let mut c = Campaign::new(w, Era::Modern, "Europe & Med");
        // Modern start does not pre-unlock Nuclear Weapons.
        assert!(!c.polities[0].tech.has(TechId::NuclearWeapons));
        assert!(c.polities[0].tech.can_research(TechId::NuclearWeapons));

        // Selecting Nuclear Weapons logs a global alert and appears in nuclear_programs().
        c.set_active_tech(0, TechId::NuclearWeapons).unwrap();
        assert_eq!(c.nuclear_programs().len(), 1);
        assert!(c.log.iter().any(|e| e.text.contains("Nuclear Weapons")));

        // Past 25% progress, AI diplomacy treats the nuclear power as an existential hegemon.
        c.polities[0].tech.progress_rp = TechId::NuclearWeapons.cost_rp() * 0.30;
        assert_eq!(c.ai_hegemon(), Some(0));

        // Completing Nuclear Weapons immediately wins the campaign.
        c.polities[0].tech.progress_rp = TechId::NuclearWeapons.cost_rp() - 0.5;
        c.step_research(2.0);
        assert!(c.polities[0].tech.has(TechId::NuclearWeapons));
        assert_eq!((c.winner, c.outcome), (Some(0), Some(CampaignOutcome::Victory)));
        assert!(c.game_over.as_deref().unwrap_or("").contains("Nuclear Weapons"));
    }
}
