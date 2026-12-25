//! Fog-filtered [`PolityView`], compact [`StateDelta`] diffs, per-viewer
//! fog-masked [`FogFieldTracker`] + [`FieldSnapshotDelta`], and smooth
//! client-side [`UnitInterpolator`].

use crate::campaign::{
    Army, BattlePulse, Campaign, City, DipProposal, DipRelation, Fleet, IntelContact, LogEntry, PlacementState,
    PlayerId, Polity, PursuitTarget, Scout, ShippingLane, SupremacyClaim, TradeTrunk, WarTarget,
};
use crate::continuum::{latlon_to_unit, unit_to_latlon, ContinuumWorld, Era};
use crate::gpu_sim::{FieldCell, FieldSnapshot, EMPTY_POLITY, FIELD_MAX, SNAP_H, SNAP_W};
use crate::summary::CampaignOutcome;
use crate::tech::Road;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Vision threshold matching `campaign::VISIBLE_LEVEL`.
const VIEW_VISIBLE_LEVEL: f32 = 0.35;
const SNAP_CELLS: usize = SNAP_W * SNAP_H;

/// Sparse depleted-manpower entry `(cell_idx, quantized_health_u8)`.
pub type SparseManpower = Vec<(u16, u8)>;

/// Complete, fog-honest gameplay view for one participant (`viewer_polity = None`
/// for an observer/spectator). Excludes archival `history` (fetched on demand)
/// and omits every rival unit, siege, blockade, battle pulse, and hidden order
/// outside the viewer's live vision.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolityView {
    pub viewer_polity: Option<usize>,
    pub era: Era,
    pub theater: String,
    pub sim_days: f64,
    pub fog_enabled: bool,
    pub awaiting_capital: bool,
    pub placement: PlacementState,
    pub observer: bool,
    pub game_over: Option<String>,
    pub outcome: Option<CampaignOutcome>,
    pub supremacy: Option<SupremacyClaim>,
    #[serde(default)]
    pub trade_hegemony: Option<SupremacyClaim>,
    pub winner: Option<usize>,
    pub start_era: Option<Era>,
    pub polities: Vec<Polity>,
    pub cities: Vec<City>,
    pub armies: Vec<Army>,
    pub fleets: Vec<Fleet>,
    pub scouts: Vec<Scout>,
    pub lanes: Vec<ShippingLane>,
    pub trunks: Vec<TradeTrunk>,
    pub roads: Vec<Road>,
    pub pulses: Vec<BattlePulse>,
    pub relations: Vec<Vec<DipRelation>>,
    pub proposals: Vec<DipProposal>,
    pub war_targets: Vec<WarTarget>,
    pub intel: Vec<IntelContact>,
    pub log: Vec<LogEntry>,
    pub log_seq: u64,
    pub manpower_depleted: SparseManpower,
}

impl PolityView {
    /// Build a strictly fog-filtered view of `campaign` for `viewer_polity`
    /// (`None` = spectator with full visibility).
    pub fn from_campaign(
        campaign: &Campaign,
        snap: &FieldSnapshot,
        viewer_polity: Option<usize>,
        viewer_player: Option<PlayerId>,
    ) -> Self {
        let fog = campaign.fog_enabled && viewer_polity.is_some();
        let is_friendly = |owner: usize| -> bool {
            match viewer_polity {
                None => true,
                Some(me) => campaign.is_friendly(me, owner),
            }
        };
        let sees = |lat: f32, lon: f32| -> bool {
            match viewer_polity {
                None => true,
                Some(me) => !fog || campaign.polity_sees_point(snap, me, lat, lon),
            }
        };

        // Blind placement pins: hide other players' coordinates while placement is active.
        let mut placement = campaign.placement.clone();
        if placement.active {
            for pin in &mut placement.pins {
                if Some(pin.player_id) != viewer_player {
                    pin.lat = f32::NAN;
                    pin.lon = f32::NAN;
                }
            }
        }

        // Cities stay visible as cartographic rumor, but unspotted rival sieges,
        // blockades, and build queues are scrubbed.
        let cities: Vec<City> = campaign
            .cities
            .iter()
            .map(|c| {
                let mut copy = c.clone();
                if !is_friendly(copy.owner) {
                    copy.building_in_progress = None;
                    copy.building_queue.clear();
                    copy.upgrade_paid.clear();
                    if !sees(copy.lat, copy.lon) {
                        copy.siege = 0.0;
                        copy.siege_by = None;
                        if let Some(h) = &mut copy.harbour {
                            h.blockade = 0.0;
                            h.shipyard_cooldown = 0.0;
                        }
                    }
                }
                copy
            })
            .collect();

        // Armies: only friendly or currently spotted; scrub hidden waypoints/orders on rivals.
        let armies: Vec<Army> = campaign
            .armies
            .iter()
            .filter(|a| is_friendly(a.owner) || sees(a.lat, a.lon))
            .map(|a| {
                let mut copy = a.clone();
                if !is_friendly(copy.owner) {
                    copy.waypoints.clear();
                    copy.pursue = None;
                    copy.pursue_overland = false;
                    copy.pursue_repath_cd = 0.0;
                    copy.merge_into = None;
                    copy.auto_pursue_origin = None;
                    copy.muster = None;
                }
                copy
            })
            .collect();

        // Fleets: only friendly or currently spotted; scrub hidden routes/pursuits on rivals.
        let fleets: Vec<Fleet> = campaign
            .fleets
            .iter()
            .filter(|f| is_friendly(f.owner) || sees(f.lat, f.lon))
            .map(|f| {
                let mut copy = f.clone();
                if !is_friendly(copy.owner) {
                    copy.waypoints.clear();
                    copy.pursue = None;
                    copy.pursue_repath_cd = 0.0;
                    copy.auto_pursue_origin = None;
                }
                copy
            })
            .collect();

        // Scouts: only friendly or currently spotted; scrub hidden routes/pursuits on rivals.
        let scouts: Vec<Scout> = campaign
            .scouts
            .iter()
            .filter(|s| is_friendly(s.owner) || sees(s.lat, s.lon))
            .map(|s| {
                let mut copy = s.clone();
                if !is_friendly(copy.owner) {
                    copy.waypoints.clear();
                    copy.pursue = None;
                    copy.pursue_overland = false;
                    copy.pursue_repath_cd = 0.0;
                }
                copy
            })
            .collect();

        // Shipping lanes: scrub unspotted hostile choke coordinates.
        let lanes: Vec<ShippingLane> = campaign
            .lanes
            .iter()
            .map(|l| {
                let mut copy = l.clone();
                let owned_or_partner = is_friendly(copy.owner)
                    || copy.partner_owner.is_some_and(is_friendly);
                if !owned_or_partner {
                    if let Some((la, lo)) = copy.min_security_pos {
                        if !sees(la, lo) {
                            copy.min_security_pos = None;
                        }
                    }
                }
                copy
            })
            .collect();

        let pulses: Vec<BattlePulse> = campaign
            .pulses
            .iter()
            .filter(|p| sees(p.lat, p.lon))
            .cloned()
            .collect();

        let proposals: Vec<DipProposal> = match viewer_polity {
            None => campaign.proposals.clone(),
            Some(me) => campaign
                .proposals
                .iter()
                .filter(|p| p.from == me || p.to == me)
                .cloned()
                .collect(),
        };

        let war_targets: Vec<WarTarget> = campaign
            .war_targets
            .iter()
            .filter(|w| is_friendly(w.owner))
            .cloned()
            .collect();

        let intel: Vec<IntelContact> = match viewer_polity {
            None => Vec::new(),
            Some(me) => campaign.intel_for(me).to_vec(),
        };

        let manpower_depleted: SparseManpower = campaign
            .manpower_health
            .iter()
            .enumerate()
            .filter_map(|(i, &h)| {
                let q = (h.clamp(0.0, 1.0) * 255.0).round() as u8;
                (q < 255).then_some((i as u16, q))
            })
            .collect();

        Self {
            viewer_polity,
            era: campaign.era,
            theater: campaign.theater.clone(),
            sim_days: campaign.sim_days,
            fog_enabled: campaign.fog_enabled,
            awaiting_capital: campaign.awaiting_capital,
            placement,
            observer: viewer_polity.is_none(),
            game_over: campaign.game_over.clone(),
            // A supremacy win is one realm's victory and everyone else's defeat.
            outcome: match (campaign.winner, viewer_polity) {
                (Some(w), Some(me)) if w == me => Some(CampaignOutcome::Victory),
                (Some(_), Some(_)) => Some(CampaignOutcome::Defeat),
                _ => campaign.outcome,
            },
            supremacy: campaign.supremacy,
            trade_hegemony: campaign.trade_hegemony,
            winner: campaign.winner,
            start_era: campaign.start_era,
            polities: campaign.polities.clone(),
            cities,
            armies,
            fleets,
            scouts,
            lanes,
            trunks: campaign.trunks.clone(),
            roads: campaign.roads.clone(),
            pulses,
            relations: campaign.relations.clone(),
            proposals,
            war_targets,
            intel,
            log: campaign.log.clone(),
            log_seq: campaign.log_seq,
            manpower_depleted,
        }
    }

    /// Materialize this fog-filtered view directly into a client's local
    /// [`Campaign`] so the existing globe renderer, HUD, outliner, ledger, and
    /// music director work unmodified.
    pub fn apply_to_campaign(&self, campaign: &mut Campaign, world: &ContinuumWorld) {
        let roads_changed = campaign.roads.len() != self.roads.len()
            || campaign
                .roads
                .iter()
                .zip(&self.roads)
                .any(|(a, b)| a.id != b.id || a.tier != b.tier || (a.built_frac - b.built_frac).abs() > 1e-3);

        campaign.era = self.era;
        campaign.theater.clone_from(&self.theater);
        campaign.sim_days = self.sim_days;
        campaign.fog_enabled = self.fog_enabled;
        campaign.awaiting_capital = self.awaiting_capital;
        campaign.placement = self.placement.clone();
        campaign.observer = self.observer;
        campaign.game_over.clone_from(&self.game_over);
        campaign.outcome = self.outcome;
        campaign.supremacy = self.supremacy;
        campaign.trade_hegemony = self.trade_hegemony;
        campaign.winner = self.winner;
        campaign.start_era = self.start_era;
        campaign.polities = self.polities.clone();
        // Set `is_player` locally strictly to this client's viewer polity so existing
        // single-perspective HUD helpers (`player_id`, `live_player`, `refresh_vision`)
        // focus exclusively on the local player.
        for (i, p) in campaign.polities.iter_mut().enumerate() {
            p.is_player = self.viewer_polity == Some(i);
        }
        campaign.cities = self.cities.clone();
        campaign.armies = self.armies.clone();
        campaign.fleets = self.fleets.clone();
        campaign.scouts = self.scouts.clone();
        campaign.lanes = self.lanes.clone();
        campaign.trunks = self.trunks.clone();
        campaign.roads = self.roads.clone();
        campaign.pulses = self.pulses.clone();
        campaign.relations = self.relations.clone();
        campaign.proposals = self.proposals.clone();
        campaign.war_targets = self.war_targets.clone();
        campaign.intel = self.intel.clone();
        if let Some(me) = self.viewer_polity {
            if campaign.intel_by_polity.len() <= me {
                campaign.intel_by_polity.resize_with(me + 1, Vec::new);
            }
            campaign.intel_by_polity[me] = self.intel.clone();
        }
        campaign.log = self.log.clone();
        campaign.log_seq = self.log_seq;

        if campaign.manpower_health.len() != SNAP_CELLS {
            campaign.manpower_health = vec![1.0; SNAP_CELLS];
        } else {
            campaign.manpower_health.fill(1.0);
        }
        for &(idx, q) in &self.manpower_depleted {
            if let Some(slot) = campaign.manpower_health.get_mut(idx as usize) {
                *slot = q as f32 / 255.0;
            }
        }

        if roads_changed {
            for r in &mut campaign.roads {
                r.last_raster_frac = r.built_frac;
            }
            campaign.rebuild_road_grid(world);
            campaign.roads_dirty = true;
            campaign.road_dirty_rects = None;
        }
        campaign.lanes_dirty = false;
        campaign.refresh_vision();
    }
}

// ---------------------------------------------------------------------------
// Compact Tick Deltas (`StateDelta`)
// ---------------------------------------------------------------------------

/// Incremental state update from one [`PolityView`] tick to the next.
/// Unchanged collections serialize as `None` (1 byte in `postcard`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StateDelta {
    pub sim_days: f64,
    pub era: Era,
    pub fog_enabled: bool,
    pub awaiting_capital: bool,
    pub game_over: Option<String>,
    pub outcome: Option<CampaignOutcome>,
    pub supremacy: Option<SupremacyClaim>,
    #[serde(default)]
    pub trade_hegemony: Option<SupremacyClaim>,
    pub winner: Option<usize>,
    pub polities: Option<Vec<Polity>>,
    pub cities_upserted: Vec<City>,
    pub cities_removed: Vec<u32>,
    pub armies_upserted: Vec<Army>,
    pub armies_removed: Vec<u32>,
    pub fleets_upserted: Vec<Fleet>,
    pub fleets_removed: Vec<u32>,
    pub scouts_upserted: Vec<Scout>,
    pub scouts_removed: Vec<u32>,
    pub lanes: Option<Vec<ShippingLane>>,
    pub trunks: Option<Vec<TradeTrunk>>,
    pub roads: Option<Vec<Road>>,
    pub pulses: Vec<BattlePulse>,
    pub relations: Option<Vec<Vec<DipRelation>>>,
    pub proposals: Option<Vec<DipProposal>>,
    pub war_targets: Option<Vec<WarTarget>>,
    pub intel: Option<Vec<IntelContact>>,
    pub new_log: Vec<LogEntry>,
    pub log_seq: u64,
    pub manpower_depleted: Option<SparseManpower>,
}

fn raw_eq<T: Serialize>(a: &T, b: &T) -> bool {
    match (rmp_serde::to_vec_named(a), rmp_serde::to_vec_named(b)) {
        (Ok(ba), Ok(bb)) => ba == bb,
        _ => false,
    }
}

fn diff_by_id<T: Clone + Serialize, F: Fn(&T) -> u32>(prev: &[T], next: &[T], id_of: F) -> (Vec<T>, Vec<u32>) {
    let prev_map: HashMap<u32, &T> = prev.iter().map(|x| (id_of(x), x)).collect();
    let next_ids: HashMap<u32, ()> = next.iter().map(|x| (id_of(x), ())).collect();

    let mut upserted = Vec::new();
    for item in next {
        let id = id_of(item);
        match prev_map.get(&id) {
            Some(old) if raw_eq(*old, item) => {}
            _ => upserted.push(item.clone()),
        }
    }
    let removed: Vec<u32> = prev
        .iter()
        .map(&id_of)
        .filter(|id| !next_ids.contains_key(id))
        .collect();
    (upserted, removed)
}

fn apply_by_id<T, F: Fn(&T) -> u32>(target: &mut Vec<T>, upserted: Vec<T>, removed: &[u32], id_of: F) {
    if !removed.is_empty() {
        target.retain(|x| !removed.contains(&id_of(x)));
    }
    for item in upserted {
        let id = id_of(&item);
        if let Some(slot) = target.iter_mut().find(|x| id_of(x) == id) {
            *slot = item;
        } else {
            target.push(item);
        }
    }
}

impl StateDelta {
    /// Compute the minimal delta from `prev` to `next`.
    pub fn diff(prev: &PolityView, next: &PolityView) -> Self {
        let (cities_upserted, cities_removed) = diff_by_id(&prev.cities, &next.cities, |c| c.id);
        let (armies_upserted, armies_removed) = diff_by_id(&prev.armies, &next.armies, |a| a.id);
        let (fleets_upserted, fleets_removed) = diff_by_id(&prev.fleets, &next.fleets, |f| f.id);
        let (scouts_upserted, scouts_removed) = diff_by_id(&prev.scouts, &next.scouts, |s| s.id);

        let new_log: Vec<LogEntry> = next
            .log
            .iter()
            .filter(|e| e.seq > prev.log_seq)
            .cloned()
            .collect();

        Self {
            sim_days: next.sim_days,
            era: next.era,
            fog_enabled: next.fog_enabled,
            awaiting_capital: next.awaiting_capital,
            game_over: next.game_over.clone(),
            outcome: next.outcome,
            supremacy: next.supremacy,
            trade_hegemony: next.trade_hegemony,
            winner: next.winner,
            polities: (!raw_eq(&prev.polities, &next.polities)).then(|| next.polities.clone()),
            cities_upserted,
            cities_removed,
            armies_upserted,
            armies_removed,
            fleets_upserted,
            fleets_removed,
            scouts_upserted,
            scouts_removed,
            lanes: (!raw_eq(&prev.lanes, &next.lanes)).then(|| next.lanes.clone()),
            trunks: (!raw_eq(&prev.trunks, &next.trunks)).then(|| next.trunks.clone()),
            roads: (!raw_eq(&prev.roads, &next.roads)).then(|| next.roads.clone()),
            pulses: next.pulses.clone(),
            relations: (!raw_eq(&prev.relations, &next.relations)).then(|| next.relations.clone()),
            proposals: (!raw_eq(&prev.proposals, &next.proposals)).then(|| next.proposals.clone()),
            war_targets: (!raw_eq(&prev.war_targets, &next.war_targets)).then(|| next.war_targets.clone()),
            intel: (!raw_eq(&prev.intel, &next.intel)).then(|| next.intel.clone()),
            new_log,
            log_seq: next.log_seq,
            manpower_depleted: (prev.manpower_depleted != next.manpower_depleted)
                .then(|| next.manpower_depleted.clone()),
        }
    }

    /// Apply this delta onto `view` in place.
    pub fn apply(self, view: &mut PolityView) {
        view.sim_days = self.sim_days;
        view.era = self.era;
        view.fog_enabled = self.fog_enabled;
        view.awaiting_capital = self.awaiting_capital;
        view.game_over = self.game_over;
        view.outcome = self.outcome;
        view.supremacy = self.supremacy;
        view.trade_hegemony = self.trade_hegemony;
        view.winner = self.winner;
        if let Some(p) = self.polities {
            view.polities = p;
        }
        apply_by_id(&mut view.cities, self.cities_upserted, &self.cities_removed, |c| c.id);
        apply_by_id(&mut view.armies, self.armies_upserted, &self.armies_removed, |a| a.id);
        apply_by_id(&mut view.fleets, self.fleets_upserted, &self.fleets_removed, |f| f.id);
        apply_by_id(&mut view.scouts, self.scouts_upserted, &self.scouts_removed, |s| s.id);
        if let Some(l) = self.lanes {
            view.lanes = l;
        }
        if let Some(t) = self.trunks {
            view.trunks = t;
        }
        if let Some(r) = self.roads {
            view.roads = r;
        }
        view.pulses = self.pulses;
        if let Some(rel) = self.relations {
            view.relations = rel;
        }
        if let Some(prop) = self.proposals {
            view.proposals = prop;
        }
        if let Some(wt) = self.war_targets {
            view.war_targets = wt;
        }
        if let Some(intel) = self.intel {
            view.intel = intel;
        }
        if !self.new_log.is_empty() {
            view.log.extend(self.new_log);
            if view.log.len() > 80 {
                let drop = view.log.len() - 80;
                view.log.drain(0..drop);
            }
        }
        view.log_seq = self.log_seq;
        if let Some(mp) = self.manpower_depleted {
            view.manpower_depleted = mp;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-viewer Fog-Masked Field Snapshot & Sparse Cell Delta
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellPatch {
    pub idx: u16,
    pub ids: [u8; 4],
    pub vals_u8: [u8; 4],
}

/// Sparse changed-cell diff between two quantized `240x120` [`FieldSnapshot`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldSnapshotDelta {
    pub sim_days: f64,
    pub land: Vec<CellPatch>,
    pub sea: Vec<CellPatch>,
}

fn quantize_cell(c: &FieldCell) -> ([u8; 4], [u8; 4]) {
    let q = |v: f32| (v / FIELD_MAX * 255.0).round().clamp(0.0, 255.0) as u8;
    let mut ids = [EMPTY_POLITY; 4];
    let mut vals = [0u8; 4];
    for k in 0..4 {
        let qv = q(c.vals[k]);
        if qv > 0 && c.ids[k] != EMPTY_POLITY {
            ids[k] = c.ids[k];
            vals[k] = qv;
        }
    }
    (ids, vals)
}

fn dequantize_cell(ids: [u8; 4], vals_u8: [u8; 4]) -> FieldCell {
    let scale = FIELD_MAX / 255.0;
    let mut cell = FieldCell::EMPTY;
    for k in 0..4 {
        if ids[k] != EMPTY_POLITY && vals_u8[k] > 0 {
            cell.set(ids[k] as usize, vals_u8[k] as f32 * scale);
        }
    }
    cell
}

impl FieldSnapshotDelta {
    /// Diff two `240x120` snapshots, emitting only cells whose quantized
    /// `(ids, vals_u8)` changed (with a tolerance of `>= 2` u8 steps on values
    /// when IDs match so sub-1% noise doesn't bloat bandwidth).
    pub fn diff(prev: &FieldSnapshot, next: &FieldSnapshot) -> Self {
        let diff_plane = |a: &[FieldCell], b: &[FieldCell]| -> Vec<CellPatch> {
            let mut patches = Vec::new();
            let n = a.len().min(b.len());
            for i in 0..n {
                let (ai, av) = quantize_cell(&a[i]);
                let (bi, bv) = quantize_cell(&b[i]);
                let changed = ai != bi
                    || (0..4).any(|k| (av[k] as i16 - bv[k] as i16).abs() >= 2);
                if changed {
                    patches.push(CellPatch {
                        idx: i as u16,
                        ids: bi,
                        vals_u8: bv,
                    });
                }
            }
            patches
        };
        Self {
            sim_days: next.sim_days,
            land: diff_plane(&prev.land, &next.land),
            sea: diff_plane(&prev.sea, &next.sea),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.land.is_empty() && self.sea.is_empty()
    }

    /// Apply changed cell patches onto `target`.
    pub fn apply(&self, target: &mut FieldSnapshot) {
        target.sim_days = self.sim_days;
        for p in &self.land {
            if let Some(slot) = target.land.get_mut(p.idx as usize) {
                *slot = dequantize_cell(p.ids, p.vals_u8);
            }
        }
        for p in &self.sea {
            if let Some(slot) = target.sea.get_mut(p.idx as usize) {
                *slot = dequantize_cell(p.ids, p.vals_u8);
            }
        }
    }
}

/// Host-side per-viewer fog memory for the `240x120` influence field.
///
/// On initial join, cells start seeded with the opening static rumor map (or
/// whatever the viewer currently sees). Thereafter, only cells inside the
/// viewer's live vision update from the authoritative host snapshot; cells in
/// fog remain frozen at their last-seen state so unseen enemy armies never emit
/// detectable fluid wakes through the mist.
#[derive(Clone, Debug)]
pub struct FogFieldTracker {
    viewer_polity: Option<usize>,
    last_sent: FieldSnapshot,
    initialized: bool,
}

impl FogFieldTracker {
    pub fn new(viewer_polity: Option<usize>) -> Self {
        Self {
            viewer_polity,
            last_sent: FieldSnapshot::new(),
            initialized: false,
        }
    }

    /// Initialize (or re-seed) the viewer's cartographic rumor snapshot on join.
    pub fn initialize_from(&mut self, snap: &FieldSnapshot) -> FieldSnapshot {
        self.last_sent = snap.clone();
        self.initialized = true;
        self.last_sent.clone()
    }

    /// Update visible cells from `authoritative` and return the sparse delta
    /// since the previous transmission.
    pub fn step(&mut self, campaign: &Campaign, authoritative: &FieldSnapshot) -> FieldSnapshotDelta {
        if !self.initialized {
            self.last_sent = authoritative.clone();
            self.initialized = true;
            return FieldSnapshotDelta {
                sim_days: authoritative.sim_days,
                land: Vec::new(),
                sea: Vec::new(),
            };
        }
        let mut next = self.last_sent.clone();
        next.sim_days = authoritative.sim_days;

        match self.viewer_polity {
            None => {
                next.land.clone_from(&authoritative.land);
                next.sea.clone_from(&authoritative.sea);
            }
            Some(me) if !campaign.fog_enabled => {
                next.land.clone_from(&authoritative.land);
                next.sea.clone_from(&authoritative.sea);
                let _ = me;
            }
            Some(me) => {
                let vision = campaign.vision_grid_for(authoritative, me);
                let n = next.land.len().min(authoritative.land.len()).min(vision.len());
                for i in 0..n {
                    if vision[i] >= VIEW_VISIBLE_LEVEL {
                        next.land[i] = authoritative.land[i];
                        next.sea[i] = authoritative.sea[i];
                    }
                }
            }
        }

        let delta = FieldSnapshotDelta::diff(&self.last_sent, &next);
        if !delta.is_empty() {
            delta.apply(&mut self.last_sent);
        } else {
            self.last_sent.sim_days = authoritative.sim_days;
        }
        delta
    }

    pub fn last_sent(&self) -> &FieldSnapshot {
        &self.last_sent
    }
}

// ---------------------------------------------------------------------------
// Client-Side Unit Position Interpolation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct InterpTrack {
    from_lat: f32,
    from_lon: f32,
    to_lat: f32,
    to_lon: f32,
    elapsed: f32,
    duration: f32,
}

/// Smoothly interpolates army, fleet, and scout `(lat, lon)` on the 3D globe
/// between 5–10 Hz authoritative network updates so units glide at 120 FPS.
#[derive(Clone, Debug, Default)]
pub struct UnitInterpolator {
    tracks: HashMap<PursuitTarget, InterpTrack>,
}

impl UnitInterpolator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.tracks.clear();
    }

    /// Record fresh authoritative target positions from a network tick.
    pub fn push_targets(&mut self, campaign: &Campaign, interval_secs: f32) {
        let dur = interval_secs.clamp(0.04, 0.5);
        let mut seen: Vec<(PursuitTarget, f32, f32)> = Vec::with_capacity(
            campaign.armies.len() + campaign.fleets.len() + campaign.scouts.len(),
        );
        for a in &campaign.armies {
            seen.push((PursuitTarget::Army(a.id), a.lat, a.lon));
        }
        for f in &campaign.fleets {
            seen.push((PursuitTarget::Fleet(f.id), f.lat, f.lon));
        }
        for s in &campaign.scouts {
            seen.push((PursuitTarget::Scout(s.id), s.lat, s.lon));
        }

        let mut next_tracks = HashMap::with_capacity(seen.len());
        for (key, to_lat, to_lon) in seen {
            let (from_lat, from_lon) = self
                .sample_inner(key)
                .unwrap_or((to_lat, to_lon));
            next_tracks.insert(
                key,
                InterpTrack {
                    from_lat,
                    from_lon,
                    to_lat,
                    to_lon,
                    elapsed: 0.0,
                    duration: dur,
                },
            );
        }
        self.tracks = next_tracks;
    }

    /// Advance interpolation clocks by `real_dt` and write smoothed coordinates
    /// onto `campaign` units for rendering.
    pub fn advance_and_apply(&mut self, campaign: &mut Campaign, real_dt: f32) {
        if !real_dt.is_finite() || real_dt < 0.0 {
            return;
        }
        for t in self.tracks.values_mut() {
            t.elapsed = (t.elapsed + real_dt).min(t.duration);
        }
        for a in &mut campaign.armies {
            if let Some((la, lo)) = self.sample_inner(PursuitTarget::Army(a.id)) {
                a.lat = la;
                a.lon = lo;
            }
        }
        for f in &mut campaign.fleets {
            if let Some((la, lo)) = self.sample_inner(PursuitTarget::Fleet(f.id)) {
                f.lat = la;
                f.lon = lo;
            }
        }
        for s in &mut campaign.scouts {
            if let Some((la, lo)) = self.sample_inner(PursuitTarget::Scout(s.id)) {
                s.lat = la;
                s.lon = lo;
            }
        }
    }

    fn sample_inner(&self, key: PursuitTarget) -> Option<(f32, f32)> {
        let tr = self.tracks.get(&key)?;
        let alpha = (tr.elapsed / tr.duration.max(1e-4)).clamp(0.0, 1.0);
        if alpha >= 1.0 || (tr.from_lat == tr.to_lat && tr.from_lon == tr.to_lon) {
            return Some((tr.to_lat, tr.to_lon));
        }
        let u0 = latlon_to_unit(tr.from_lat, tr.from_lon);
        let u1 = latlon_to_unit(tr.to_lat, tr.to_lon);
        // Snap if unit teleported across the globe (e.g. respawn or huge jump).
        if u0.dot(u1) < 0.95 {
            return Some((tr.to_lat, tr.to_lon));
        }
        let u = u0.lerp(u1, alpha).normalize_or_zero();
        Some(unit_to_latlon(u))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::campaign::{DipProposal, ProposalKind, PLACEMENT_MIN_SEP_KM};
    use crate::net::protocol::{decode_frame, encode_frame};
    use std::path::Path;

    fn load_world() -> ContinuumWorld {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        ContinuumWorld::load(&root.join("continuum.bin"), &root.join("overlays.bin"))
            .expect("data/continuum.bin and data/overlays.bin required for tests")
    }

    #[test]
    fn polity_view_never_leaks_hidden_units_waypoints_sieges_or_blind_pins() {
        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        c.fog_enabled = true;
        c.on_snapshot(&snap);
        c.refresh_vision();

        // Pick a far rival army completely hidden from polity 0.
        let hidden_army = c
            .armies
            .iter()
            .find(|a| a.owner != 0 && !c.polity_sees_point(&snap, 0, a.lat, a.lon))
            .expect("expected at least one hidden enemy army")
            .clone();

        // Mark an unspotted rival city as besieged and building an upgrade.
        let hidden_city_id = c
            .cities
            .iter()
            .find(|ci| ci.owner != 0 && !c.polity_sees_point(&snap, 0, ci.lat, ci.lon))
            .map(|ci| ci.id)
            .expect("expected hidden rival city");
        if let Some(ci) = c.cities.iter_mut().find(|ci| ci.id == hidden_city_id) {
            ci.siege = 2.5;
            ci.siege_by = Some(2);
        }

        // Add a secret proposal between polities 1 and 2 (polity 0 must not see it).
        c.proposals.push(DipProposal {
            id: 777,
            from: 1,
            to: 2,
            kind: ProposalKind::Alliance,
            created_day: 0.0,
            expires_day: 45.0,
            reason: "SECRET_PACT_MARKER".into(),
            terms: Default::default(),
        });

        let view = PolityView::from_campaign(&c, &snap, Some(0), Some(PlayerId(0)));
        assert!(
            !view.armies.iter().any(|a| a.id == hidden_army.id),
            "hidden enemy army must be excluded from PolityView"
        );
        let viewed_city = view.cities.iter().find(|ci| ci.id == hidden_city_id).unwrap();
        assert_eq!(viewed_city.siege, 0.0);
        assert_eq!(viewed_city.siege_by, None);
        assert!(
            !view.proposals.iter().any(|p| p.id == 777),
            "third-party diplomatic proposal must not leak"
        );

        // Verify raw serialized wire bytes contain neither the secret proposal text nor hidden army name.
        let bytes = encode_frame(&view).expect("encode PolityView");
        let raw_decoded = rmp_serde::to_vec_named(&view).unwrap();
        let raw_str = String::from_utf8_lossy(&raw_decoded);
        assert!(!raw_str.contains("SECRET_PACT_MARKER"));
        assert!(!raw_str.contains(&hidden_army.name));

        // Round-trip decode and apply to a blank Campaign.
        let decoded: PolityView = decode_frame(&bytes).expect("decode PolityView");
        let mut client_c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        decoded.apply_to_campaign(&mut client_c, &world);
        assert!(!client_c.armies.iter().any(|a| a.id == hidden_army.id));

        // Blind placement pins for other players must have coordinates scrubbed.
        let mut pc = Campaign::new(&world, Era::Napoleonic, "Custom Start");
        pc.begin_multiplayer_placement(
            &[(PlayerId(1), "Alice".into()), (PlayerId(2), "Bob".into())],
            PLACEMENT_MIN_SEP_KM,
        );
        pc.submit_placement_pin(&world, PlayerId(1), 48.86_f32.to_radians(), 2.35_f32.to_radians()).unwrap();
        pc.submit_placement_pin(&world, PlayerId(2), 41.90_f32.to_radians(), 12.50_f32.to_radians()).unwrap();
        let pv = PolityView::from_campaign(&pc, &snap, None, Some(PlayerId(1)));
        let bob_pin = pv.placement.pins.iter().find(|p| p.player_id == PlayerId(2)).unwrap();
        assert!(bob_pin.lat.is_nan() && bob_pin.lon.is_nan());
        let alice_pin = pv.placement.pins.iter().find(|p| p.player_id == PlayerId(1)).unwrap();
        assert!(alice_pin.lat.is_finite() && alice_pin.lon.is_finite());
    }

    #[test]
    fn state_delta_and_fog_field_delta_roundtrip_and_mask_unseen_cells() {
        let world = load_world();
        let snap0 = FieldSnapshot::new();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        c.fog_enabled = true;
        c.on_snapshot(&snap0);
        c.refresh_vision();

        let view0 = PolityView::from_campaign(&c, &snap0, Some(0), Some(PlayerId(0)));
        let mut tracker = FogFieldTracker::new(Some(0));
        let mut client_snap = tracker.initialize_from(&snap0);

        // Mutate campaign & field: advance one day, add field change in an UNSEEN cell and a SEEN cell.
        let vis = c.vision_grid_for(&snap0, 0);
        let unseen_cell = vis.iter().position(|&v| v < 0.05).expect("expected unseen cell");
        let seen_cell = vis.iter().position(|&v| v > 0.8).expect("expected seen cell");

        let mut snap1 = snap0.clone();
        snap1.sim_days = 1.0;
        snap1.land[unseen_cell].set(3, 1.2);
        snap1.land[seen_cell].set(0, 1.1);

        let fdelta = tracker.step(&c, &snap1);
        fdelta.apply(&mut client_snap);
        // Seen cell updated; unseen cell remained frozen at 0 (no hidden army wake leak).
        assert!(client_snap.land[seen_cell].get(0) > 1.0);
        assert_eq!(client_snap.land[unseen_cell].get(3), 0.0);

        // Tick campaign and verify StateDelta reconstructs view1 cleanly.
        c.tick(0.5, &world, &snap1);
        let view1 = PolityView::from_campaign(&c, &snap1, Some(0), Some(PlayerId(0)));
        let delta = StateDelta::diff(&view0, &view1);
        let wire = encode_frame(&delta).expect("encode StateDelta");
        let decoded: StateDelta = decode_frame(&wire).expect("decode StateDelta");
        let mut reconstructed = view0.clone();
        decoded.apply(&mut reconstructed);
        assert_eq!(reconstructed.sim_days, view1.sim_days);
        assert_eq!(reconstructed.armies.len(), view1.armies.len());
        assert_eq!(reconstructed.cities.len(), view1.cities.len());
        assert_eq!(reconstructed.log_seq, view1.log_seq);
    }

    #[test]
    fn supremacy_claims_and_wins_reach_every_player() {
        let world = load_world();
        let snap = FieldSnapshot::new();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        c.on_snapshot(&snap);
        c.refresh_vision();
        let before = PolityView::from_campaign(&c, &snap, Some(0), Some(PlayerId(0)));

        c.supremacy = Some(SupremacyClaim { polity: 1, started_day: 400.0, progress_days: 12.0 });
        c.winner = Some(1);
        let loser = PolityView::from_campaign(&c, &snap, Some(0), Some(PlayerId(0)));
        let victor = PolityView::from_campaign(&c, &snap, Some(1), Some(PlayerId(1)));
        assert_eq!(loser.outcome, Some(CampaignOutcome::Defeat));
        assert_eq!(victor.outcome, Some(CampaignOutcome::Victory));

        let wire = encode_frame(&StateDelta::diff(&before, &loser)).expect("encode StateDelta");
        let delta: StateDelta = decode_frame(&wire).expect("decode StateDelta");
        let mut client = before.clone();
        delta.apply(&mut client);
        assert_eq!(client.winner, Some(1));
        assert_eq!(client.supremacy.map(|s| (s.polity, s.progress_days)), Some((1, 12.0)));
        assert_eq!(client.outcome, Some(CampaignOutcome::Defeat));
    }

    #[test]
    fn unit_interpolator_glides_smoothly_between_ticks() {
        let world = load_world();
        let mut c = Campaign::new(&world, Era::Napoleonic, "Europe & Med");
        let aid = c.armies[0].id;
        let lat0 = c.armies[0].lat;
        let lon0 = c.armies[0].lon;

        let mut interp = UnitInterpolator::new();
        interp.push_targets(&c, 0.2);

        // Advance unit slightly east on next server tick.
        c.armies[0].lon = lon0 + 0.02;
        interp.push_targets(&c, 0.2);

        // Halfway through interval, interpolated lon sits roughly halfway.
        interp.advance_and_apply(&mut c, 0.1);
        let mid_lon = c.army(aid).unwrap().lon;
        assert!(mid_lon > lon0 + 0.005 && mid_lon < lon0 + 0.015, "mid_lon={mid_lon}");
        assert!((c.army(aid).unwrap().lat - lat0).abs() < 0.005);

        // At end of interval, lands on authoritative target.
        interp.advance_and_apply(&mut c, 0.1);
        assert!((c.army(aid).unwrap().lon - (lon0 + 0.02)).abs() < 1e-4);
    }
}
