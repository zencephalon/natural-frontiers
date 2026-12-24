//! Pausable real-time continuum campaign: Cities, Ports, Shipping Lanes,
//! Armies and Fleets on continuous `(lat_rad, lon_rad)` coordinates, driving
//! (and driven by) the GPU influence fluid.
//!
//! Data flow per frame:
//! 1. [`Campaign::build_gpu_sources`] turns entities into [`FieldSource`]s that
//!    the GPU PDE relaxes toward.
//! 2. Every GPU readback (~4 Hz) [`Campaign::on_snapshot`] samples the
//!    [`FieldSnapshot`] for shipping-lane security, port feeds and the economy.
//! 3. [`Campaign::tick`] advances movement, supply, combat, capture, treasury
//!    and the regional AI by `sim_days`.

use crate::alerts::{Alert, AlertKind, AlertSite, AlertWatch};
use crate::continuum::{great_circle_km, latlon_to_unit, unit_to_latlon, ContinuumWorld, Era, MAX_POLITIES};
use crate::gpu_sim::{FieldCell, FieldSnapshot, FieldSource, GpuSimParams, SIM_H, SIM_W, SNAP_H, SNAP_W};
use crate::pathfind::{
    find_army_route, find_army_route_pair_bridged, find_army_route_with_roads,
    find_army_route_with_roads_and_bridges, find_land_path, find_sea_path, find_sea_path_bounded,
    land_arc_clear, sea_arc_clear,
};
use crate::summary::{
    build_history_sample, format_duration, CampaignHistory, CampaignOutcome, MilestoneKind, PolityStats, INITIAL_HISTORY_INTERVAL_DAYS,
};
use crate::tech::{
    CityBuilding, Construction, PolityTechEffects, ResearchFunding, Road, RoadSpeedProfile, RoadTier, SiteRef, TechId,
    TechState,
};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

#[path = "stakes.rs"]
pub mod stakes;
pub use stakes::{PeaceTerms, SupremacyClaim};

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------

pub const CITY_COST: f32 = 55.0;
pub const CITY_BUILD_DAYS: f32 = 20.0;
/// Coastal search radius (in 0.25° sim pixels) within which a City automatically gains a Harbour/Port.
pub const CITY_PORT_COAST_PX: i32 = 2;
/// Siege days required to raze an unfinished city construction site.
pub const CONSTRUCTION_RAZE_DAYS: f32 = 1.5;
/// Hostile army proximity (km) that stalls an active road/rail construction head.
pub const ROAD_HEAD_THREAT_KM: f32 = 120.0;
pub const ARMY_COST: f32 = 50.0;
/// Gold spent continuously per 1k soldiers mustered (`ARMY_COST / TARGET_ARMY_LEVY_K`).
pub const ARMY_GOLD_PER_K: f32 = ARMY_COST / TARGET_ARMY_LEVY_K;
/// Minimum treasury required to begin mobilizing an army continuously.
pub const ARMY_MUSTER_START_GOLD: f32 = 10.0;
/// Base continuous mobilization rate (k soldiers per sim-day; ~20 d for a full 25k corps).
pub const ARMY_MUSTER_K_PER_DAY: f32 = 1.25;
pub const FLEET_COST: f32 = 75.0;
pub const START_TREASURY: f32 = 120.0;

// ---- Manpower & levies (thousands of men) ----------------------------------

/// Levy-eligible thousands of men per unit of `area * land_frac * arability`
/// in a snapshot cell (a 1.5° cell of rich farmland at 48°N holds ~5k).
pub const LEVY_DENSITY: f32 = 8.0;
/// Extra levy capacity (k men) of a City's cell per unit of `size - 0.75`.
pub const URBAN_LEVY_K: f32 = 6.0;
/// Seafaring population (k) a Port adds to its cell, plus this much again per
/// unit of incoming lane trade: harbours anchor the sailor pool.
pub const HARBOUR_LEVY_K: f32 = 3.0;
/// Armies recruit (and reinforce) from cells within this radius.
pub const LEVY_RADIUS_KM: f32 = 350.0;
/// Fleets crew from the launching Port's coastal basin.
pub const SAILOR_RADIUS_KM: f32 = 280.0;
/// A standard levy corps.
pub const TARGET_ARMY_LEVY_K: f32 = 25.0;
/// Smallest muster the realm bothers to raise.
pub const MIN_ARMY_LEVY_K: f32 = 8.0;
/// Command span of one corps (merging stops here).
pub const MAX_CORPS_MEN_K: f32 = 45.0;
/// Minimum army size (k men) required to split into two detachments.
pub const MIN_SPLIT_ARMY_K: f32 = 8.0;
/// Minimum size (k men) of either half after splitting an army.
pub const MIN_SPLIT_HALF_K: f32 = 4.0;
/// Armies below this dissolve.
pub const ARMY_DISSOLVE_K: f32 = 1.0;
/// Sailors of a full-strength (100) squadron.
pub const FLEET_CREW_K: f32 = 4.0;
/// Hull strength of a freshly launched squadron.
pub const FLEET_LAUNCH_STRENGTH: f32 = 80.0;
/// Fraction of surviving men that return home on disband / decommission.
pub const DISBAND_RETURN_FRAC: f32 = 0.8;
/// Merge two friendly armies within this distance.
pub const MERGE_RADIUS_KM: f32 = 110.0;
/// Fleets refit (and return sailors) within this distance of a friendly Port.
pub const FLEET_REFIT_KM: f32 = 300.0;
/// Days for a fully drained cell to regrow to full manpower.
pub const MANPOWER_RECOVERY_DAYS: f32 = 800.0;
/// Daily gold upkeep per thousand soldiers.
pub const ARMY_UPKEEP_PER_K: f32 = 0.025;
/// Daily gold upkeep of a full-strength squadron.
pub const FLEET_UPKEEP: f32 = 0.95;
/// Gold per thousand replacement soldiers.
pub const REINFORCE_GOLD_PER_K: f32 = 1.0;
/// Replacement soldiers per day a supplied, resting army can absorb.
pub const REINFORCE_K_PER_DAY: f32 = 0.4;
/// A port this blockaded cannot fit out a squadron.
pub const LAUNCH_MAX_BLOCKADE: f32 = 0.55;
/// Above this blockade the slipways stop working altogether.
pub const SHIPYARD_HALT_BLOCKADE: f32 = 0.6;

/// Sim-days a Port's shipyard needs between squadrons.
pub fn shipyard_days(era: Era) -> f32 {
    match era {
        Era::Ancient => 40.0,
        Era::Napoleonic => 45.0,
        Era::Rail => 35.0,
        Era::Modern => 30.0,
    }
}

/// Minimal physical click-overlap floors; economic basin competition (not
/// arbitrary distance walls) rewards spreading cities and ports apart.
pub const CITY_MIN_SPACING_KM: f32 = 30.0;
pub const PORT_MIN_SPACING_KM: f32 = 35.0;
/// City settlement size bounds (`0.50` Village .. `3.00` Metropolis).
pub const CITY_SIZE_MIN: f32 = 0.50;
pub const CITY_SIZE_MAX: f32 = 3.00;
/// Initial size of a newly founded provincial settlement (Village).
pub const CITY_FOUND_SIZE: f32 = 0.60;
/// Initial size of seeded theater capitals.
pub const CITY_CAPITAL_SEED_SIZE: f32 = 1.70;
/// Radius (km) of the rural basin that cities compete over for growth and urban wealth.
pub const CITY_BASIN_KM: f32 = 380.0;
/// Distance falloff (km) in a city's basin gravity `size^alpha / (1 + (d / R)^2)`.
pub const CITY_BASIN_FALLOFF_KM: f32 = 170.0;
/// Superlinear urban gravity exponent: metropolises dominate shared basins over nearby villages.
pub const CITY_GRAVITY_EXP: f32 = 1.60;
/// Daily exponential relaxation toward `target_size` when growing vs shrinking.
pub const CITY_GROWTH_RATE: f32 = 0.0055;
pub const CITY_DECLINE_RATE: f32 = 0.0020;
/// Radius (km) within which a trading port feeds maritime commerce into nearby friendly cities.
pub const PORT_CITY_TRADE_KM: f32 = 180.0;
/// Fixed daily civic upkeep per settlement (in addition to `0.02 * size` and buildings).
pub const CITY_BASE_UPKEEP: f32 = 0.03;
/// Founding a City / Port picks the best unused real place (`data/places.bin`)
/// within this radius before falling back to a generated name.
pub const PLACE_NAME_RADIUS_KM: f32 = 160.0;
/// A port this close to a City is that City's harbour (`"Paris Harbour"`).
pub const PORT_CITY_NAME_KM: f32 = 30.0;
pub const FOUND_CITY_MIN_INFLUENCE: f32 = 0.16;
pub const BUILD_PORT_MIN_INFLUENCE: f32 = 0.14;
/// Raise armies / fleets within this distance of a friendly City or Port.
pub const MUSTER_RADIUS_KM: f32 = 120.0;

pub const SUPPLIED_LEVEL: f32 = 0.25;
pub const STRAINED_LEVEL: f32 = 0.08;
/// Max distance (km) inland from navigable water an army can draw over-the-beach naval supply.
pub const BEACHHEAD_COAST_KM: f32 = 180.0;
/// Max distance (km) from a beachhead's offshore water a fleet directly affects its supply.
pub const BEACHHEAD_FLEET_COVER_KM: f32 = 380.0;
/// Cap for over-the-beach naval supply (keeps a covered beachhead supplied in combat
/// while remaining below full port/territory supply).
pub const BEACHHEAD_SUPPLY_CAP: f32 = 0.42;

pub const ARMY_ENGAGE_KM: f32 = 130.0;
pub const FLEET_ENGAGE_KM: f32 = 175.0;
pub const CONVOY_INTERCEPT_KM: f32 = 160.0;
pub const CAPTURE_KM: f32 = 85.0;
pub const CAPTURE_DAYS: f32 = 4.0;

pub const LANE_MIN_KM: f32 = 180.0;

// ---- Military fog of war, scouts & pursuit (Phase 3a) ----

/// Gold to raise a scout detachment.
pub const SCOUT_COST: f32 = 20.0;
/// Riders (k men) a scout detachment draws from the local basin.
pub const SCOUT_MEN_K: f32 = 1.0;
/// Daily gold upkeep of a scout detachment.
pub const SCOUT_UPKEEP: f32 = 0.08;
/// Live sight radius of a scout detachment on flat ground (km); boosted on high ground.
pub const SCOUT_VISION_KM: f32 = 320.0;
/// Overland speed relative to an army on the same ground.
pub const SCOUT_SPEED_MULT: f32 = 1.85;
/// Sea speed relative to an embarked army convoy (fast dispatch boats).
pub const SCOUT_SEA_SPEED_MULT: f32 = 1.35;
/// Men that go home when a scout detachment disbands on friendly land.
pub const SCOUT_DISBAND_RETURN_K: f32 = 0.8;
/// Health lost per day while an enemy unit is on the scouts' heels.
pub const SCOUT_INTERCEPT_DMG_PER_DAY: f32 = 35.0;
/// Health regained per day inside friendly influence.
pub const SCOUT_RECOVER_PER_DAY: f32 = 8.0;
/// Enemy armies (on land) catch scouts within this distance.
pub const SCOUT_CATCH_ARMY_KM: f32 = 95.0;
/// Enemy fleets catch embarked scouts within this distance.
pub const SCOUT_CATCH_FLEET_KM: f32 = 130.0;
/// Enemy scouts skirmish within this distance.
pub const SCOUT_CATCH_SCOUT_KM: f32 = 75.0;
/// Live sight radii (km) of the player's assets on flat ground.
pub const CITY_VISION_KM: f32 = 280.0;
pub const PORT_VISION_KM: f32 = 300.0;
pub const ARMY_VISION_KM: f32 = 240.0;
pub const FLEET_VISION_KM: f32 = 380.0;
pub const LANE_VISION_KM: f32 = 140.0;
/// Shipping lanes above this throughput carry merchant eyes.
pub const LANE_VISION_MIN_THROUGHPUT: f32 = 0.15;
/// `vision_at >= VISIBLE_LEVEL` counts as live sight.
pub const VISIBLE_LEVEL: f32 = 0.35;
/// A last-seen spot needs this much live vision to be "scouted empty".
pub const SWEEP_LEVEL: f32 = 0.45;
/// Last-seen ghost contacts fade out after this many days.
pub const INTEL_FADE_DAYS: f64 = 45.0;
/// A scouted last-known spot counts as empty when the unit is this far away.
pub const INTEL_CLEAR_KM: f32 = 100.0;
/// Maximum days between A* pursuit re-plots (scaled shorter for faster units)...
pub const PURSUIT_REPATH_DAYS: f32 = 2.0;
/// Minimum days between A* pursuit re-plots for high-speed units.
pub const PURSUIT_MIN_REPATH_DAYS: f32 = 0.25;
/// Target quarry travel (km) between A* pursuit re-plots when adapting cadence to speed.
pub const PURSUIT_TARGET_DRIFT_KM: f32 = 50.0;
/// ...and only once the quarry has moved this far from their route's end.
pub const PURSUIT_REPATH_KM: f32 = 75.0;
/// Maximum lead-intercept lookahead (days) so a sharp enemy turn cannot throw pursuers far off course.
pub const PURSUIT_MAX_LEAD_DAYS: f32 = 2.0;
/// Maximum lead-intercept projection distance (km).
pub const PURSUIT_MAX_LEAD_KM: f32 = 450.0;
/// Close-range clear-water steering envelope for pursuing fleets (km; expands with fleet speed).
pub const FLEET_DIRECT_STEER_KM: f32 = 520.0;
/// Close-range clear-land steering envelope for pursuing armies (km).
pub const ARMY_DIRECT_STEER_KM: f32 = 240.0;
/// Naval movement multiplier while actively engaged in combat.
pub const FLEET_COMBAT_SPEED_MULT: f32 = 0.65;
/// Land army movement multiplier while actively engaged in combat.
pub const ARMY_COMBAT_SPEED_MULT: f32 = 0.60;
/// Land army movement multiplier while struggling across an unbridged river.
pub const FORDING_SPEED_MULT: f32 = 0.30;
/// Radius (km) around a completed friendly city that provides a permanent bridge over rivers.
pub const CITY_BRIDGE_KM: f32 = 35.0;
/// Angular latitude pre-filter (rad) for [`CITY_BRIDGE_KM`].
const CITY_BRIDGE_RAD: f32 = CITY_BRIDGE_KM / crate::continuum::EARTH_RADIUS_KM;
/// Maximum chase leash (km) for auto-latched `Engage` fleet pursuits before returning to hold.
pub const FLEET_AUTO_LEASH_KM: f32 = 650.0;
/// Maximum chase leash (km) for auto-latched `Engage` army pursuits.
pub const ARMY_AUTO_LEASH_KM: f32 = 280.0;
/// Days for a stationary supplied land army to reach full field entrenchment (`1.0`).
pub const ENTRENCH_DAYS: f32 = 15.0;
/// Daily entrenchment decay when cut off from supply.
pub const ENTRENCH_CUTOFF_DECAY_PER_DAY: f32 = 0.06;
/// Daily entrenchment wear while actively under combat fire.
pub const ENTRENCH_COMBAT_DECAY_PER_DAY: f32 = 0.015;

// ---- Sea lanes & maritime trade (Phase 2a) ----

/// Partners each port tries to route a direct sea leg to (nearest first).
const LANE_CANDIDATES: usize = 6;
/// Per-port leg budget when adding local legs beyond the spanning forest.
const LANE_MAX_LEGS: usize = 3;
/// Ports this close (km, land anchors) share a hinterland ("sister ports").
pub const LANE_SISTER_KM: f32 = 220.0;
/// Sister ports may link by a short coastal feeder below [`LANE_MIN_KM`].
const SISTER_FEEDER_MIN_KM: f32 = 40.0;
/// Legs longer than this count as long-haul for sister deduplication.
const LANE_LONG_HAUL_KM: f32 = 600.0;
/// Shortcut cross-links added per realm when the graph detour is this much
/// longer than the direct leg.
const LANE_SHORTCUT_RATIO: f32 = 1.6;
const LANE_MAX_SHORTCUTS: usize = 2;
/// Radius (km) of the friendly land basin a Port exports from.
pub const PORT_HINTERLAND_KM: f32 = 420.0;
/// Hinterland proximity weight `1 / (1 + (d / HINTERLAND_FALLOFF_KM)^2)`.
const HINTERLAND_FALLOFF_KM: f32 = 180.0;
/// Export wealth per unit of labor-weighted arable cell area (same integrand
/// as the harvest).
const EXPORT_LAND_RATE: f32 = 1.0;
/// Urban export wealth factor per unit of city land-basin wealth × agglomeration.
const EXPORT_CITY_RATE: f32 = 0.45;
/// Both trunk endpoints need at least this export wealth.
pub const TRUNK_MIN_WEALTH: f32 = 0.12;
/// Endpoints closer than this (km) share a basin: no domestic trunk.
pub const TRUNK_MIN_SPAN_KM: f32 = 320.0;
/// Max sea legs per trunk.
pub const TRUNK_MAX_HOPS: usize = 4;
/// Max total trunk length in single-leg reaches.
const TRUNK_MAX_REACH: f32 = 3.2;
/// Trunks kept per port (by potential).
const TRUNKS_PER_PORT: usize = 3;
/// Gold/day a well-connected port earns per unit of export wealth.
pub const TRADE_SHARE: f32 = 0.55;
/// A port's trade budget saturates once its trunks' summed potential reaches
/// this multiple of its own export wealth.
const TRADE_SATURATION: f32 = 1.2;
/// Entrepôt bonus per relay waystation (max [`ENTREPOT_MAX_VIAS`]).
pub const ENTREPOT_BONUS: f32 = 0.15;
const ENTREPOT_MAX_VIAS: usize = 2;
/// `incoming_lane_feed = (own_trade + transit_cargo) / FEED_PER_GOLD` (+ lifeline).
const FEED_PER_GOLD: f32 = 0.8;
/// Feed of a port with at least one open lane, even before trade flows.
const FEED_LIFELINE: f32 = 0.15;
/// Minimum overland site economic base required to anchor a road/rail trunk.
pub const OVERLAND_MIN_WEALTH: f32 = 0.15;
/// Minimum straight-line span (km) for an overland trade trunk.
pub const OVERLAND_MIN_SPAN_KM: f32 = 110.0;
/// Sites within this span (km) share one overland basin budget (prevents village spam).
const OVERLAND_SISTER_KM: f32 = 160.0;
/// Max road/rail hops per overland trade trunk.
pub const OVERLAND_MAX_HOPS: usize = 4;
/// Top overland trunks kept per site.
const OVERLAND_TRUNKS_PER_SITE: usize = 3;
/// Gold/day an overland-connected site earns per unit of economic base at full saturation.
pub const OVERLAND_TRADE_SHARE: f32 = 0.16;
/// Partner reach*wealth multiple at which a site's overland trade budget saturates.
const OVERLAND_SATURATION: f32 = 1.4;
/// Characteristic reach (km) for Stone Highway vs Railway overland freight.
const OVERLAND_ROAD_REACH_KM: f32 = 900.0;
const OVERLAND_RAIL_REACH_KM: f32 = 2600.0;
/// Extra entrepôt margin per intermediate road/rail transit hub (max 2).
const OVERLAND_TRANSIT_BONUS: f32 = 0.12;
const OVERLAND_MAX_TRANSIT_VIAS: usize = 2;
/// Treasury per day per unit of (area-weighted arable land x labor x control
/// share). Raised from 0.16 with Phase 1 to offset the labor penalty of
/// mobilized basins and the heavier per-man army / naval upkeep.
pub const HARVEST_RATE: f32 = 0.20;
/// GPU warmup for a fresh campaign: Jacobi-like substeps at a coarse `dt`.
/// The first [`WARMUP_SUBSTEPS`] run synchronously so territories and sea
/// control already glow when the window opens; the rest of
/// [`warmup_substeps`] blooms over the first second or two of frames.
pub const WARMUP_SUBSTEPS: u32 = 160;
pub const WARMUP_DT: f32 = 1.0;

/// Total warmup sweeps for `era`. A sweep relaxes roughly one pixel of
/// diffusion, so the count scales with the era's diffusion length squared
/// (`land_diff / land_decay`); Napoleonic needs ~600 to reach ~85% of its
/// 200-day bloom. Clamped to `300..=1200`.
pub fn warmup_substeps(era: Era) -> u32 {
    let ratio = |e: Era| {
        let p = e.params();
        p.land_diff_rate / p.land_decay
    };
    let scale = ratio(era) / ratio(Era::Napoleonic);
    ((600.0 * scale).round() as u32).clamp(300, 1200)
}
/// Daily surplus the AI keeps after paying for a new standard corps.
const AI_FISCAL_MARGIN: f32 = 0.30;
/// Net income (gold/day) the AI needs before raising a non-existential army.
pub const AI_ARMY_MIN_NET: f32 = TARGET_ARMY_LEVY_K * ARMY_UPKEEP_PER_K + AI_FISCAL_MARGIN;
/// Net income the AI needs before launching a squadron.
pub const AI_FLEET_MIN_NET: f32 = FLEET_UPKEEP + AI_FISCAL_MARGIN;
/// Net income enough to launch an escort for a threatened / unguarded trade network.
pub const AI_ESCORT_MIN_NET: f32 = 0.45;
/// AI realms only defend (no offensives) during the opening days.
pub const AI_CALM_DAYS: f32 = 30.0;

pub const TUTORIAL_THEATER: &str = "Tutorial";

pub const THEATERS: [&str; 8] = [
    "Europe & Med",
    "Eurasia",
    "Americas",
    "Ancient Med",
    "World Powers",
    "Global 64",
    "Custom Start",
    TUTORIAL_THEATER,
];

/// Summary of one playable nation inside a preset scenario (for the start screen).
#[derive(Clone, Debug)]
pub struct NationPreview {
    pub index: usize,
    pub name: &'static str,
    pub color: [f32; 3],
    pub capital: &'static str,
    pub capital_lat_deg: f32,
    pub capital_lon_deg: f32,
    pub cities: usize,
    pub ports: usize,
    pub armies: usize,
    pub fleets: usize,
}

/// Metadata for a selectable scenario / theater.
#[derive(Clone, Debug)]
pub struct ScenarioInfo {
    pub id: &'static str,
    pub subtitle: &'static str,
    pub description: &'static str,
    /// Overview camera `(lat_deg, lon_deg, distance)`.
    pub camera: (f32, f32, f32),
    pub is_custom: bool,
    pub is_tutorial: bool,
    pub nations: Vec<NationPreview>,
}

/// All curated scenarios plus Custom Start, in menu order.
pub fn scenarios() -> Vec<ScenarioInfo> {
    THEATERS.iter().map(|&t| scenario_info(t)).collect()
}

/// Metadata and playable nation roster for `theater` (falls back to `"Europe & Med"`).
pub fn scenario_info(theater: &str) -> ScenarioInfo {
    let (id, subtitle, description, camera, is_custom, seeds): (
        &'static str,
        &'static str,
        &'static str,
        (f32, f32, f32),
        bool,
        &[PolitySeed],
    ) = match theater {
        "Eurasia" => (
            "Eurasia",
            "Steppe, Silk Road & Orient",
            "Seven great empires span the Eurasian landmass from the Baltic and Anatolia to Hindustan, Edo, and the Gulf of Siam.",
            (36.0, 82.0, 2.35),
            false,
            EURASIA,
        ),
        "Americas" => (
            "Americas",
            "Atlantic & Pacific Republics",
            "Seven New World powers contest river basins, Andean passes, and twin-ocean shipping lanes across North and South America.",
            (8.0, -76.0, 2.45),
            false,
            AMERICAS,
        ),
        "Ancient Med" => (
            "Ancient Med",
            "Classical Mare Nostrum",
            "Rome, Carthage, Egypt, Macedon, the Seleucids, Gaul, and Iberia vie for mastery of the ancient Mediterranean world.",
            (38.0, 14.0, 2.00),
            false,
            ANCIENT_MED,
        ),
        "World Powers" => (
            "World Powers",
            "Global Contest of Empires",
            "Eight empires span five continents in a global struggle over oceanic trade arteries, colonies, and continental heartlands.",
            (28.0, 18.0, 2.55),
            false,
            WORLD_POWERS,
        ),
        "Global 64" => (
            "Global 64",
            "64-Realm Global Free-for-All",
            "Found your capital anywhere on Earth. Sixty-three AI realms rise simultaneously across every inhabited continent.",
            (24.0, 15.0, 2.55),
            true,
            &[],
        ),
        "Custom Start" => (
            "Custom Start",
            "Free Capital Placement",
            "Found your capital on any coastline, valley, or plain on Earth. Four to five regional AI rivals rise around your frontier.",
            (24.0, 15.0, 2.55),
            true,
            &[],
        ),
        TUTORIAL_THEATER => (
            TUTORIAL_THEATER,
            "Guided 10-Stage Campaign",
            "Learn every mechanic in stages on a compact 3-power Western Europe map: lead France beside friendly Britain and rival Spain.",
            (45.0, -0.5, 1.72),
            false,
            TUTORIAL,
        ),
        _ => (
            "Europe & Med",
            "European Balance of Power",
            "Seven powers clash over the Rhine, Alps, Danube, Channel, and Mediterranean sea lanes.",
            (45.0, 13.0, 2.02),
            false,
            EUROPE,
        ),
    };
    let nations = seeds
        .iter()
        .enumerate()
        .take(MAX_POLITIES)
        .map(|(index, s)| {
            let (capital, capital_lat_deg, capital_lon_deg) = s.cities.first().copied().unwrap_or((s.name, 0.0, 0.0));
            NationPreview {
                index,
                name: s.name,
                color: s.color,
                capital,
                capital_lat_deg,
                capital_lon_deg,
                cities: s.cities.len(),
                ports: s.ports.len(),
                armies: s.armies.len(),
                fleets: s.fleets.len(),
            }
        })
        .collect();
    ScenarioInfo {
        id,
        subtitle,
        description,
        camera,
        is_custom,
        is_tutorial: id == TUTORIAL_THEATER,
        nations,
    }
}

/// Day length of a battle pulse animation.
const PULSE_DAYS: f32 = 2.5;
const LOG_CAP: usize = 80;

// ---------------------------------------------------------------------------
// GPU source shapes (the knobs that, together with `EraParams`, set how far
// and how fast influence blooms).
// ---------------------------------------------------------------------------

/// Land source of a City: compact core; the PDE (not the gaussian) shapes the
/// territory along plains, rivers and passes. Coastal cities also draw extra
/// influence from incoming maritime trade lanes.
pub fn city_source(c: &City) -> FieldSource {
    let power = c.power();
    let feed = c.harbour.as_ref().map_or(0.0, |h| h.incoming_lane_feed.clamp(0.0, 2.0));
    FieldSource {
        lat_rad: c.lat,
        lon_rad: c.lon,
        radius_rad: (0.36 + 0.15 * power + 0.06 * feed).to_radians(),
        strength: 0.6 + 0.35 * power + 0.28 * feed,
        polity: c.owner as u8,
    }
}

/// Coastal naval authority projected from a coastal city's harbour mouth.
pub fn city_sea_source(c: &City) -> Option<FieldSource> {
    let h = c.harbour.as_ref()?;
    Some(FieldSource {
        lat_rad: h.water_lat,
        lon_rad: h.water_lon,
        radius_rad: 0.55_f32.to_radians(),
        strength: 0.8 * (1.0 - 0.6 * h.blockade.clamp(0.0, 1.0)),
        polity: c.owner as u8,
    })
}

/// Relative push of an army in the fluid: 1.0 for a standard 25k corps,
/// growing with the square root of its men (a 35k army pushes harder than a
/// 10k detachment, but not 3.5x harder).
pub fn army_power(a: &Army) -> f32 {
    (a.men_k / TARGET_ARMY_LEVY_K).clamp(0.1, 1.8).sqrt()
}

/// Mobile land power projection of a marching army.
pub fn army_source(a: &Army) -> FieldSource {
    let s = army_power(a);
    FieldSource {
        lat_rad: a.lat,
        lon_rad: a.lon,
        radius_rad: (0.42 + 0.22 * s.min(1.3)).to_radians(),
        strength: 1.7 * s,
        polity: a.owner as u8,
    }
}

/// Wide mobile sea control of a fleet.
pub fn fleet_source(f: &Fleet) -> FieldSource {
    let s = (f.strength / 100.0).clamp(0.0, 1.0);
    FieldSource {
        lat_rad: f.lat,
        lon_rad: f.lon,
        radius_rad: (0.75 + 0.45 * s).to_radians(),
        strength: 1.9 * s,
        polity: f.owner as u8,
    }
}

// ---------------------------------------------------------------------------
// Entities
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SupplyStatus {
    Supplied(f32),
    Strained(f32),
    CutOff,
}

impl SupplyStatus {
    pub fn from_level(level: f32) -> Self {
        if level >= SUPPLIED_LEVEL {
            SupplyStatus::Supplied(level)
        } else if level >= STRAINED_LEVEL {
            SupplyStatus::Strained(level)
        } else {
            SupplyStatus::CutOff
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            SupplyStatus::Supplied(_) => "Supplied",
            SupplyStatus::Strained(_) => "Strained",
            SupplyStatus::CutOff => "Cut off",
        }
    }

    /// Combat effectiveness multiplier.
    pub fn combat_mult(&self) -> f32 {
        match self {
            SupplyStatus::Supplied(_) => 1.0,
            SupplyStatus::Strained(_) => 0.72,
            SupplyStatus::CutOff => 0.45,
        }
    }

    pub fn speed_mult(&self) -> f32 {
        match self {
            SupplyStatus::Supplied(_) => 1.0,
            SupplyStatus::Strained(_) => 0.85,
            SupplyStatus::CutOff => 0.65,
        }
    }

    /// `[r, g, b]` in 0..1 for UI badges.
    pub fn color(&self) -> [f32; 3] {
        match self {
            SupplyStatus::Supplied(_) => [0.40, 0.88, 0.52],
            SupplyStatus::Strained(_) => [0.98, 0.76, 0.26],
            SupplyStatus::CutOff => [0.96, 0.28, 0.24],
        }
    }
}

/// Sim-day grace window after issuing a command during which the order may be
/// freely revised (always free while paused since `sim_days` stands still).
pub const ORDER_GRACE_DAYS: f64 = 0.35;
/// Base daily research points earned by every living realm's capital.
pub const BASE_RESEARCH_RP_PER_DAY: f32 = 1.0;
/// Diminishing-returns factor per additional University (sorted highest output first).
pub const UNIVERSITY_DIMINISHING_FACTOR: f32 = 0.65;
/// Direct daily urban tax generated by each Grand Market city upgrade.
pub const MARKET_TAX_PER_DAY: f32 = 0.45;
/// Radius (km) within which a Granary or Supply Depot boosts levy recovery.
pub const GRANARY_RECOVERY_KM: f32 = 260.0;
/// Radius (km) within which a Supply Depot boosts army reinforcement speed.
pub const DEPOT_REINFORCE_KM: f32 = 280.0;
/// Range (km) of a Coastal Battery firing on hostile blockading squadrons.
pub const HARBOUR_BATTERY_KM: f32 = 160.0;

/// Maritime harbour attached automatically to any City founded close to navigable coastline.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Harbour {
    pub water_lat: f32,
    pub water_lon: f32,
    /// Harbour land-influence pump (0..2): trade handled here (`own_trade + transit_cargo`)
    /// plus a small lifeline while any connected lane is open.
    #[serde(default)]
    pub incoming_lane_feed: f32,
    /// 0 = open harbour mouth, 1 = fully blockaded by hostile sea control.
    #[serde(default)]
    pub blockade: f32,
    /// Sim-days until the shipyard can launch another squadron (stalls while heavily blockaded).
    #[serde(default)]
    pub shipyard_cooldown: f32,
    /// Hinterland export capacity drawn from the owner's surrounding land basin.
    #[serde(default)]
    pub export_wealth: f32,
    /// Gold/day of multi-hop trunk trade relayed *through* this harbour.
    #[serde(default)]
    pub transit_cargo: f32,
    /// Gold/day of trunk trade originating or terminating here.
    #[serde(default)]
    pub own_trade: f32,
}

impl Harbour {
    pub fn new(water_lat: f32, water_lon: f32) -> Self {
        Self {
            water_lat,
            water_lon,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct City {
    pub id: u32,
    pub owner: usize,
    pub name: String,
    pub lat: f32,
    pub lon: f32,
    pub is_capital: bool,
    pub arability: f32,
    /// `CITY_SIZE_MIN` (0.50 Village) .. `CITY_SIZE_MAX` (3.00 Metropolis).
    pub size: f32,
    /// Owner's land influence at the city (from the latest snapshot).
    pub local_influence: f32,
    /// Accumulated siege days by `siege_by`.
    pub siege: f32,
    pub siege_by: Option<usize>,
    /// Constructed city & harbour upgrades.
    #[serde(default)]
    pub buildings: Vec<CityBuilding>,
    /// Remaining sim-days until a newly founded city finishes construction (`0` = operational).
    #[serde(default)]
    pub build_remaining: f32,
    /// Total sim-days for initial city founding (`0` once operational).
    #[serde(default)]
    pub build_total: f32,
    /// Active city upgrade currently under construction (at most one active at a time).
    #[serde(default)]
    pub building_in_progress: Option<Construction<CityBuilding>>,
    /// Queued city upgrades that start automatically in order after `building_in_progress`.
    #[serde(default)]
    pub building_queue: Vec<CityBuilding>,
    /// Present when this city lies near navigable coastline (makes the city a port).
    #[serde(default)]
    pub harbour: Option<Harbour>,
    /// Regional basin wealth captured by this city (rural surplus + nearby port trade),
    /// updated each snapshot via cross-border gravity competition.
    #[serde(default)]
    pub basin_wealth: f32,
    /// Carrying-capacity equilibrium size supported by `basin_wealth` and local hold.
    #[serde(default)]
    pub target_size: f32,
    /// Daily overland trade earned by trunks originating or terminating here (derived each snapshot).
    #[serde(skip)]
    pub road_trade: f32,
    /// Daily overland cargo passing through this city as a road/rail junction (derived each snapshot).
    #[serde(skip)]
    pub road_transit: f32,
    /// Occupation unrest (`0..=1`): cuts output, and at [`stakes::UNREST_REVOLT_LEVEL`]
    /// blocks building and recruiting and risks a revolt.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub unrest: f32,
    /// The realm this city's people still call home while occupied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_owner: Option<usize>,
    /// Days of open sedition so far; reaching [`stakes::REVOLT_DAYS`] sparks a revolt.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub revolt_days: f32,
    /// Gold paid for active and queued upgrades (what a cancellation refunds).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub upgrade_paid: Vec<(CityBuilding, f32)>,
}

/// Human-readable settlement tier for a given `size`.
pub fn city_tier_label(size: f32) -> &'static str {
    if size >= 2.15 {
        "Metropolis"
    } else if size >= 1.45 {
        "City"
    } else if size >= 0.90 {
        "Town"
    } else {
        "Village"
    }
}

/// Equilibrium size supported by captured `basin_wealth`, hold, and civic status.
pub fn city_target_size(basin_wealth: f32, local_influence: f32, is_capital: bool, granary: bool, market: bool) -> f32 {
    let hold = (local_influence / 0.45).clamp(0.25, 1.0);
    let cap_bonus = if is_capital { 0.20 } else { 0.0 };
    let b_bonus = if granary { 0.08 } else { 0.0 } + if market { 0.12 } else { 0.0 };
    let raw = CITY_SIZE_MIN + (0.82 * basin_wealth.max(0.0).powf(0.72) + cap_bonus + b_bonus) * hold;
    raw.clamp(CITY_SIZE_MIN, CITY_SIZE_MAX)
}

/// Live economic projection for founding a new settlement at `(lat, lon)`.
#[derive(Clone, Debug)]
pub struct CityOutlook {
    /// Captured basin wealth a fresh village here would draw right away.
    pub basin_wealth: f32,
    /// Projected steady-state size if founded here today.
    pub target_size: f32,
    /// Share (`0..1`) of the local basin this site would capture against existing cities.
    pub local_share: f32,
    /// Dominant nearby city `(name, owner)` overshadowing this basin, if any.
    pub overshadowed_by: Option<(String, usize)>,
}

impl City {
    pub fn is_under_construction(&self) -> bool {
        self.build_remaining > 0.0
    }

    pub fn build_progress(&self) -> f32 {
        if !self.is_under_construction() || self.build_total <= 0.0 {
            1.0
        } else {
            (1.0 - self.build_remaining / self.build_total).clamp(0.0, 1.0)
        }
    }

    pub fn has_building(&self, b: CityBuilding) -> bool {
        self.buildings.contains(&b)
    }

    pub fn is_building(&self, b: CityBuilding) -> bool {
        self.building_in_progress.as_ref().is_some_and(|p| p.item == b)
    }

    pub fn is_queued(&self, b: CityBuilding) -> bool {
        self.building_queue.contains(&b)
    }

    pub fn has_or_building(&self, b: CityBuilding) -> bool {
        self.has_building(b) || self.is_building(b)
    }

    pub fn has_or_queued(&self, b: CityBuilding) -> bool {
        self.has_building(b) || self.is_building(b) || self.is_queued(b)
    }

    pub fn is_port(&self) -> bool {
        self.harbour.is_some()
    }

    pub fn harbour(&self) -> Option<&Harbour> {
        self.harbour.as_ref()
    }

    pub fn harbour_mut(&mut self) -> Option<&mut Harbour> {
        self.harbour.as_mut()
    }

    pub fn water_pos(&self) -> Option<(f32, f32)> {
        self.harbour.as_ref().map(|h| (h.water_lat, h.water_lon))
    }

    /// Relay hub: more cargo passes through than starts or ends here.
    pub fn is_entrepot(&self) -> bool {
        self.harbour
            .as_ref()
            .is_some_and(|h| h.transit_cargo > h.own_trade && h.transit_cargo > 0.1)
    }

    /// Shipyard frozen by a heavy blockade.
    pub fn shipyard_halted(&self) -> bool {
        self.harbour.as_ref().is_some_and(|h| h.blockade > SHIPYARD_HALT_BLOCKADE)
    }

    pub fn tier_label(&self) -> &'static str {
        city_tier_label(self.size)
    }

    /// Prior estimate of `basin_wealth` before the first GPU snapshot arrives
    /// (also used when loading saves created before basin catchment existed).
    pub fn estimate_initial_basin(&self) -> f32 {
        if self.is_capital {
            1.4 + 2.0 * self.arability
        } else if self.size >= 1.0 {
            0.8 + 1.4 * self.arability
        } else {
            0.35 + 0.5 * self.arability
        }
    }

    /// Economic multiplier for civic buildings (`Market`, `University`, `Granary`).
    /// Scales smoothly with both city size and captured basin wealth so crowded
    /// villages sharing one valley cannot multiply civic yields.
    pub fn civic_scale(&self) -> f32 {
        let size_term = (self.size / 1.7).clamp(0.20, 1.75);
        let basin = if self.basin_wealth > 0.0 { self.basin_wealth } else { self.estimate_initial_basin() };
        let basin_term = (basin / 2.0).clamp(0.15, 1.50).sqrt();
        (size_term * basin_term).clamp(0.15, 1.65) * (1.0 - 0.8 * self.unrest)
    }

    /// Daily urban tax earned by a Grand Market here (`0` if unbuilt).
    pub fn market_tax(&self) -> f32 {
        if self.has_building(CityBuilding::Market) {
            MARKET_TAX_PER_DAY * self.civic_scale()
        } else {
            0.0
        }
    }

    /// Daily research points earned by a University here (`0` if unbuilt).
    pub fn university_rp(&self, base_uni_rp: f32) -> f32 {
        if self.has_building(CityBuilding::University) {
            base_uni_rp * self.civic_scale()
        } else {
            0.0
        }
    }

    /// Extra urban levy capacity (k men) provided by a Granary here (`0` if unbuilt).
    pub fn granary_levy_k(&self) -> f32 {
        if self.has_building(CityBuilding::Granary) {
            4.0 * self.civic_scale()
        } else {
            0.0
        }
    }

    /// Siege-days needed to capture this city (walls & coastal battery multiply [`CAPTURE_DAYS`];
    /// an unfinished founding site razes quickly).
    pub fn capture_days(&self) -> f32 {
        if self.is_under_construction() {
            return CONSTRUCTION_RAZE_DAYS;
        }
        let fort_mult = match self.fort_level() {
            2 => 3.2,
            1 => 2.0,
            _ => 1.0,
        };
        let battery_add = if self.has_building(CityBuilding::HarbourFort) { 0.8 } else { 0.0 };
        CAPTURE_DAYS * (fort_mult + battery_add)
    }

    /// 0 = unfortified, 1 = Fortress, 2 = Bastion Citadel.
    pub fn fort_level(&self) -> u8 {
        if self.has_building(CityBuilding::Bastion) {
            2
        } else if self.has_building(CityBuilding::Fortress) {
            1
        } else {
            0
        }
    }

    pub fn building_upkeep(&self) -> f32 {
        self.buildings.iter().map(|b| b.upkeep()).sum()
    }

    pub fn power(&self) -> f32 {
        let mut mult = if self.is_capital { 1.3 } else { 1.0 };
        if self.has_building(CityBuilding::University) {
            mult += 0.08;
        }
        if self.has_building(CityBuilding::Depot) {
            mult += 0.20;
        }
        match self.fort_level() {
            2 => mult += 0.25,
            1 => mult += 0.15,
            _ => {}
        }
        self.size * (0.55 + 0.75 * self.arability) * mult * (1.0 - 0.5 * self.unrest)
    }
}

/// Legacy standalone Port record, deserialized only when migrating pre-merge saves.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct LegacyPort {
    id: u32,
    owner: usize,
    name: String,
    land_lat: f32,
    land_lon: f32,
    water_lat: f32,
    water_lon: f32,
    #[serde(default)]
    incoming_lane_feed: f32,
    #[serde(default)]
    blockade: f32,
    #[serde(default)]
    siege: f32,
    #[serde(default)]
    siege_by: Option<usize>,
    #[serde(default)]
    shipyard_cooldown: f32,
    #[serde(default)]
    export_wealth: f32,
    #[serde(default)]
    transit_cargo: f32,
    #[serde(default)]
    own_trade: f32,
    #[serde(default)]
    buildings: Vec<CityBuilding>,
    #[serde(default)]
    build_remaining: f32,
    #[serde(default)]
    build_total: f32,
    #[serde(default)]
    building_in_progress: Option<Construction<CityBuilding>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShippingLane {
    pub owner: usize,
    pub from_port_id: u32,
    pub to_port_id: u32,
    pub waypoints: Vec<(f32, f32)>,
    pub sea_km: f32,
    /// 0..1
    pub throughput: f32,
    /// Worst hostile choke point along the lane, if any.
    pub min_security_pos: Option<(f32, f32)>,
    /// ~60 km resampling of `waypoints` used for security checks (derived:
    /// not saved, rebuilt by [`Campaign::restore_after_load`]).
    #[serde(skip)]
    pub samples: Vec<(f32, f32)>,
    /// Gold/day of trunk trade sailing across this physical sea leg.
    #[serde(default)]
    pub cargo_value: f32,
    /// Trade trunks routed over this leg.
    #[serde(default)]
    pub trunk_count: u16,
    /// If `Some(partner)`, this is an allied international sea leg shared between
    /// `owner` and `partner` (each earns half its trunk revenue and defends it).
    #[serde(default)]
    pub partner_owner: Option<usize>,
}

/// A port-to-port trade route over one realm's sea-leg graph (1..=4 legs,
/// relayed through waystation ports). Rebuilt on every snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TradeTrunk {
    pub owner: usize,
    pub from_port_id: u32,
    pub to_port_id: u32,
    /// Intermediate relay ports in sailing order (e.g. `[greenland]`).
    pub via_port_ids: Vec<u32>,
    /// Total sea distance along the chain.
    pub total_km: f32,
    /// Weakest leg's throughput (end-to-end choking).
    pub throughput: f32,
    /// Gold/day this trunk earns its owner.
    pub value: f32,
}

/// An overland road/rail trade trunk between two sites (domestic, allied, or peaceful
/// cross-border; 1..=4 road/rail legs). Rebuilt on every snapshot.
#[derive(Clone, Debug)]
pub struct OverlandTrunk {
    pub from_owner: usize,
    pub to_owner: usize,
    pub from: SiteRef,
    pub to: SiteRef,
    pub via: Vec<SiteRef>,
    pub total_km: f32,
    pub throughput: f32,
    /// Gross daily gold value of the trunk (split 50/50 when cross-realm).
    pub value: f32,
    /// True when every leg is a Railway operated by rail-capable endpoints.
    pub all_rail: bool,
}

/// Standing rules of engagement for an [`Army`] or [`Fleet`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnitPosture {
    /// Automatically track and engage visible wartime hostiles within engagement distance.
    #[default]
    Engage,
    /// Strictly obey movement or station orders; never auto-pursue passing hostiles.
    Hold,
}

impl UnitPosture {
    pub fn is_engage(self) -> bool {
        matches!(self, Self::Engage)
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Engage => Self::Hold,
            Self::Hold => Self::Engage,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Engage => "Engage",
            Self::Hold => "Hold",
        }
    }
}

fn default_army_posture() -> UnitPosture {
    UnitPosture::Hold
}

fn is_default_army_posture(p: &UnitPosture) -> bool {
    *p == UnitPosture::Hold
}

fn default_fleet_posture() -> UnitPosture {
    UnitPosture::Engage
}

fn is_default_fleet_posture(p: &UnitPosture) -> bool {
    *p == UnitPosture::Engage
}

fn is_zero_f32(v: &f32) -> bool {
    *v <= 0.0
}

/// Active continuous mobilization of a newly raised army at its home city.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArmyMusterOrder {
    /// City id where this corps is mustering.
    pub city_id: u32,
    /// Target levy size (k men) the muster draws toward.
    pub target_men_k: f32,
    /// Gold paid continuously per 1k soldiers raised.
    pub gold_per_k: f32,
    /// Cumulative gold spent on this muster so far (for 50% cancel refund).
    #[serde(default)]
    pub gold_spent: f32,
    /// Player pause toggle (stops drawing men & gold until resumed).
    #[serde(default)]
    pub paused: bool,
    /// Transient stall flag (siege on home city, empty treasury, or dry basin).
    #[serde(skip)]
    pub stalled: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Army {
    pub id: u32,
    pub owner: usize,
    pub name: String,
    pub lat: f32,
    pub lon: f32,
    /// Thousands of soldiers (`0..=MAX_CORPS_MEN_K`). Phase 0 saves carry an
    /// abstract `strength` instead; see [`Campaign::restore_after_load`].
    #[serde(default = "unset_men_k")]
    pub men_k: f32,
    /// Commanded establishment (k men) that peacetime reinforcement refills up to.
    /// Splitting divides establishment proportionally so detachments cannot print
    /// free corps; merging sums it up to [`MAX_CORPS_MEN_K`].
    #[serde(default = "default_target_men_k")]
    pub target_men_k: f32,
    /// Phase 0 `strength` (0..100), read from old saves only.
    #[serde(default, rename = "strength", skip_serializing)]
    legacy_strength: Option<f32>,
    pub embarked: bool,
    /// `(lat, lon, is_sea)`
    pub waypoints: Vec<(f32, f32, bool)>,
    pub supply: SupplyStatus,
    /// `true` when this land army is currently sustained over a beach by friendly sea
    /// control rather than territory-backed land supply (cannot reinforce until a port is held).
    #[serde(default, skip_serializing_if = "is_false")]
    pub sea_supplied: bool,
    pub in_combat: bool,
    pub landing_penalty_days: f32,
    /// Remaining sim-days struggling across an unbridged river (`0` = clear ground).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub fording_days: f32,
    /// River rank (`2..=5`) of the active unbridged crossing (`0` when not fording).
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub fording_rank: u8,
    /// Highest river rank separating this army from an enemy it is currently fighting (`0` = none).
    #[serde(skip)]
    pub combat_river_rank: u8,
    /// Replacement soldiers (k / day) absorbed during the last tick.
    #[serde(skip)]
    pub reinforce_k_per_day: f32,
    /// Rival unit this army is chasing (re-plotted as it moves).
    #[serde(default)]
    pub pursue: Option<PursuitTarget>,
    /// Keep pursuit repaths strictly overland (Shift+right-click pursuit).
    #[serde(default, skip_serializing_if = "is_false")]
    pub pursue_overland: bool,
    #[serde(skip)]
    pub pursue_repath_cd: f32,
    /// Friendly army id this army is marching to rendezvous and auto-merge into.
    #[serde(default)]
    pub merge_into: Option<u32>,
    #[serde(skip)]
    pub merge_repath_cd: f32,
    /// Sim-days remaining before a new command may be issued (improved by Signaling tech).
    #[serde(default)]
    pub order_cooldown: f32,
    /// `sim_days` when the current command was first issued (allows free revisions while paused / within grace).
    #[serde(default = "default_editable_day")]
    pub order_editable_day: f64,
    /// Standing tactical posture (`Hold` by default so corps preserve terrain/trench defense;
    /// `Engage` auto-tracks hostiles in range).
    #[serde(default = "default_army_posture", skip_serializing_if = "is_default_army_posture")]
    pub posture: UnitPosture,
    /// Normalized field entrenchment (`0.0..=1.0`), multiplied by polity Warfare tech cap.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub entrenchment: f32,
    /// Observed movement speed (km/day) from the last tick (for fog-honest intercept math).
    #[serde(skip)]
    pub vel_km_per_day: f32,
    /// Observed movement bearing (rad clockwise from north) from the last tick.
    #[serde(skip)]
    pub vel_bearing: f32,
    /// Leash anchor when `pursue` was auto-latched by `UnitPosture::Engage` (`None` = explicit order).
    #[serde(skip)]
    pub auto_pursue_origin: Option<(f32, f32)>,
    /// Active continuous mobilization state while being raised at a city (`None` once fielded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muster: Option<ArmyMusterOrder>,
    /// Fighting spirit (`0..=1`): scales firepower, falls with losses, and breaks the
    /// army below [`stakes::ROUT_MORALE`].
    #[serde(default = "default_morale")]
    pub morale: f32,
    /// Days left running from a lost battle (`0` = in hand).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub routing_days: f32,
}

fn default_morale() -> f32 {
    1.0
}

fn default_editable_day() -> f64 {
    -100.0
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

/// A river crossing encountered along a plotted army route (for UI markers and summaries).
#[derive(Clone, Copy, Debug)]
pub struct RouteRiverCrossing {
    pub rank: u8,
    pub lat: f32,
    pub lon: f32,
    pub bridged: bool,
}

fn unset_men_k() -> f32 {
    -1.0
}

fn default_target_men_k() -> f32 {
    TARGET_ARMY_LEVY_K
}

/// Result of [`Campaign::combine_armies`].
#[derive(Clone, Debug)]
pub struct CombineOutcome {
    /// Surviving/rallying army ids (lead first) so the UI can keep them selected.
    pub survivors: Vec<u32>,
    /// Number of armies folded immediately into another corps.
    pub merged_count: usize,
    /// Number of distant armies ordered to march and auto-merge on arrival.
    pub rallying_count: usize,
    /// Name of the lead corps.
    pub lead_name: String,
    /// Total men across the immediate surviving lead corps.
    pub lead_men_k: f32,
}

fn default_true() -> bool {
    true
}

/// A rival unit a pursuer locks onto.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PursuitTarget {
    Army(u32),
    Fleet(u32),
    Scout(u32),
}

/// Kind of unit behind an [`IntelContact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactKind {
    Army,
    Fleet,
    Scout,
}

/// The player's latest sighting of a rival unit. While the unit is in live
/// vision the contact tracks it; once it slips into the fog the contact stays
/// behind as a fading last-seen ghost.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntelContact {
    pub entity_id: u32,
    pub kind: ContactKind,
    pub owner: usize,
    pub name: String,
    pub lat: f32,
    pub lon: f32,
    /// `men_k` for an Army, hull strength for a Fleet, 1.0 for Scouts.
    pub size_val: f32,
    pub last_seen_day: f64,
    pub live_visible: bool,
}

impl IntelContact {
    /// Days since the unit was last in live sight.
    pub fn age_days(&self, now: f64) -> f32 {
        (now - self.last_seen_day).max(0.0) as f32
    }

    /// 1.0 for a fresh ghost fading to 0.0 at [`INTEL_FADE_DAYS`].
    pub fn freshness(&self, now: f64) -> f32 {
        (1.0 - self.age_days(now) / INTEL_FADE_DAYS as f32).clamp(0.0, 1.0)
    }
}

/// Fast, fragile reconnaissance riders (and dispatch boats): wide sight, no
/// influence, no captures.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scout {
    pub id: u32,
    pub owner: usize,
    pub name: String,
    pub lat: f32,
    pub lon: f32,
    pub embarked: bool,
    /// `(lat, lon, is_sea)`
    pub waypoints: Vec<(f32, f32, bool)>,
    /// 0..100; intercepted scouts dissolve at 0.
    pub health: f32,
    #[serde(default)]
    pub pursue: Option<PursuitTarget>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub pursue_overland: bool,
    #[serde(skip)]
    pub pursue_repath_cd: f32,
    /// An enemy unit was on the scouts' heels during the last tick.
    #[serde(skip)]
    pub harried: bool,
    /// Sim-days remaining before a new command may be issued.
    #[serde(default)]
    pub order_cooldown: f32,
    #[serde(default = "default_editable_day")]
    pub order_editable_day: f64,
    /// Observed movement speed (km/day) from the last tick.
    #[serde(skip)]
    pub vel_km_per_day: f32,
    /// Observed movement bearing (rad clockwise from north) from the last tick.
    #[serde(skip)]
    pub vel_bearing: f32,
}

/// A validated scout muster (see [`Campaign::can_raise_scout`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ScoutMuster {
    pub site: String,
    pub at: (f32, f32),
    pub basin: BasinManpower,
    pub cost: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fleet {
    pub id: u32,
    pub owner: usize,
    pub name: String,
    pub lat: f32,
    pub lon: f32,
    /// Hull integrity 0..100.
    pub strength: f32,
    pub waypoints: Vec<(f32, f32)>,
    pub supply: SupplyStatus,
    pub in_combat: bool,
    /// Rival fleet or convoy this squadron is chasing.
    #[serde(default)]
    pub pursue: Option<PursuitTarget>,
    #[serde(skip)]
    pub pursue_repath_cd: f32,
    /// Sim-days remaining before a new command may be issued (improved by Signaling tech).
    #[serde(default)]
    pub order_cooldown: f32,
    #[serde(default = "default_editable_day")]
    pub order_editable_day: f64,
    /// Standing tactical posture (`Engage` by default to patrol/intercept; `Hold` stays on order/station).
    #[serde(default = "default_fleet_posture", skip_serializing_if = "is_default_fleet_posture")]
    pub posture: UnitPosture,
    /// Observed movement speed (km/day) from the last tick (for fog-honest intercept math).
    #[serde(skip)]
    pub vel_km_per_day: f32,
    /// Observed movement bearing (rad clockwise from north) from the last tick.
    #[serde(skip)]
    pub vel_bearing: f32,
    /// Leash anchor when `pursue` was auto-latched by `UnitPosture::Engage` (`None` = explicit order).
    #[serde(skip)]
    pub auto_pursue_origin: Option<(f32, f32)>,
}

impl Fleet {
    /// Sailors aboard (k), proportional to hull integrity.
    pub fn crew_k(&self) -> f32 {
        FLEET_CREW_K * (self.strength / 100.0).max(0.0)
    }

    /// Hull-damage speed factor (`0.75` at 0% strength up to `1.00` at full strength).
    pub fn hull_speed_mult(&self) -> f32 {
        0.75 + 0.25 * (self.strength / 100.0).clamp(0.0, 1.0)
    }

    /// Daily gold upkeep.
    pub fn upkeep(&self) -> f32 {
        FLEET_UPKEEP * (0.4 + 0.6 * (self.strength / 100.0).clamp(0.0, 1.0))
    }
}

impl Army {
    pub fn is_mustering(&self) -> bool {
        self.muster.is_some()
    }

    pub fn muster_progress(&self) -> f32 {
        match self.muster {
            Some(m) if m.target_men_k > 0.0 => (self.men_k / m.target_men_k).clamp(0.0, 1.0),
            _ => 1.0,
        }
    }

    /// Daily gold upkeep (pay plus forage in strained / hostile land; replacement
    /// drafts are billed separately via `reinforce_k_per_day`).
    pub fn upkeep(&self) -> f32 {
        let campaigning = match self.supply {
            SupplyStatus::Supplied(_) => 0.0,
            SupplyStatus::Strained(_) => 0.15,
            SupplyStatus::CutOff => 0.3,
        };
        ARMY_UPKEEP_PER_K * self.men_k * (1.0 + campaigning)
    }
}

/// Manpower of a recruitment basin (thousands of men).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BasinManpower {
    /// Men available right now (`sum cap * share * health`).
    pub available_k: f32,
    /// Men when fully recovered (`sum cap * share`).
    pub max_k: f32,
    /// `available_k / max_k` (1 when the basin is empty of capacity).
    pub avg_health: f32,
}

/// A validated army muster (see [`Campaign::can_raise_army`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ArmyMuster {
    pub city_id: u32,
    pub site: String,
    pub at: (f32, f32),
    pub basin: BasinManpower,
    /// Target men the muster will continuously draw.
    pub men_k: f32,
    /// Estimated total gold over the full muster (`men_k * ARMY_GOLD_PER_K`).
    pub cost: f32,
    /// Estimated sim-days to complete at current city facilities.
    pub est_days: f32,
}

/// A validated squadron launch (see [`Campaign::can_build_fleet`]).
#[derive(Clone, Debug, PartialEq)]
pub struct FleetLaunch {
    pub port_id: u32,
    pub port: String,
    pub water: (f32, f32),
    pub sailors: BasinManpower,
    pub cost: f32,
}

/// Stable identifier for a human participant in a single-player or multiplayer match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PlayerId(pub u32);

/// Default human ID for local single-player and legacy saves.
pub const LOCAL_PLAYER_ID: PlayerId = PlayerId(0);

/// Who commands a [`Polity`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Controller {
    #[default]
    Ai,
    Human(PlayerId),
}

/// Default minimum separation (km) between human capitals in simultaneous placement.
pub const PLACEMENT_MIN_SEP_KM: f32 = 450.0;

/// One human player's hidden capital placement pin prior to campaign reveal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacementPin {
    pub player_id: PlayerId,
    pub player_name: String,
    pub lat: f32,
    pub lon: f32,
    pub ready: bool,
}

/// Multi-player simultaneous blind capital placement state (Custom Start / Global 64).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlacementState {
    pub active: bool,
    pub min_separation_km: f32,
    pub pins: Vec<PlacementPin>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Polity {
    pub id: usize,
    pub is_player: bool,
    #[serde(default)]
    pub controller: Controller,
    pub name: String,
    pub color: [f32; 3],
    pub treasury: f32,
    pub harvest_income: f32,
    pub trade_income: f32,
    /// Overland road/rail share of `trade_income` (derived each snapshot).
    #[serde(skip)]
    pub overland_trade_income: f32,
    pub upkeep: f32,
    pub net_income: f32,
    /// Harvest, trade, taxes and crown revenue before any costs (gold/day).
    #[serde(default)]
    pub gross_income: f32,
    /// Daily cost of governing a realm this rich.
    #[serde(default)]
    pub admin_cost: f32,
    /// Daily graft on an oversized treasury.
    #[serde(default)]
    pub graft: f32,
    /// Controlled land area, thousand km^2 (influence-share weighted).
    pub land_mass: f32,
    /// Controlled sea area, thousand km^2.
    pub sea_mass: f32,
    /// Levy-eligible men available across the realm (k, health-weighted).
    #[serde(default)]
    pub manpower_avail_k: f32,
    /// Levy-eligible men when every basin has recovered (k).
    #[serde(default)]
    pub manpower_max_k: f32,
    /// Soldiers in the realm's armies (k).
    #[serde(default)]
    pub soldiers_in_arms_k: f32,
    /// Sailors crewing the realm's fleets (k).
    #[serde(default)]
    pub sailors_at_sea_k: f32,
    /// Cumulative war dead: battle, attrition and lost crews (k).
    #[serde(default)]
    pub casualties_k: f32,
    pub alive: bool,
    ai_cooldown: f32,
    raised: u32,
    launched: u32,
    #[serde(default)]
    disbanded: u32,
    #[serde(default)]
    merged: u32,
    #[serde(default)]
    scouts_raised: u32,
    /// Per-polity technology tree, research progress, and patronage funding.
    #[serde(default)]
    pub tech: TechState,
    /// Lifetime campaign statistics for the end-of-campaign summary screen.
    #[serde(default)]
    pub stats: PolityStats,
}

impl Polity {
    /// Whether this polity is currently commanded by any human player.
    pub fn is_human(&self) -> bool {
        self.is_player || matches!(self.controller, Controller::Human(_))
    }

    /// Scout detachments ever raised.
    pub fn scouts_raised(&self) -> u32 {
        self.scouts_raised
    }

    /// Armies and fleets ever disbanded / decommissioned.
    pub fn units_disbanded(&self) -> u32 {
        self.disbanded
    }

    /// Army merges performed.
    pub fn armies_merged(&self) -> u32 {
        self.merged
    }

    /// `manpower_avail_k / manpower_max_k` (1 with no levy land).
    pub fn manpower_health(&self) -> f32 {
        if self.manpower_max_k > 1e-3 {
            (self.manpower_avail_k / self.manpower_max_k).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Armies ever raised (including the starting forces).
    pub fn armies_raised(&self) -> u32 {
        self.raised
    }

    /// Fleets ever launched (including the starting squadrons).
    pub fn fleets_launched(&self) -> u32 {
        self.launched
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BattlePulse {
    pub lat: f32,
    pub lon: f32,
    /// Sim days since the pulse was emitted.
    pub age: f32,
    pub is_naval: bool,
}

impl BattlePulse {
    /// 0 (fresh) .. 1 (expired).
    pub fn progress(&self) -> f32 {
        (self.age / PULSE_DAYS).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LogEntry {
    pub day: f32,
    pub polity: Option<usize>,
    pub text: String,
    /// Monotonic sequence number (1-based) across the whole campaign, so
    /// consumers (telemetry) can tail new entries even though `log` is capped.
    #[serde(default)]
    pub seq: u64,
}

/// Per snapshot cell static statistics for the economy integral.
#[derive(Clone, Copy, Debug, Default)]
struct SnapCell {
    /// cos(lat): relative cell area.
    area: f32,
    land_frac: f32,
    sea_frac: f32,
    arability: f32,
    /// Rural levy capacity (k men): `area * land_frac * arability * LEVY_DENSITY`.
    levy_k: f32,
    /// Unit vector of the cell centre (hinterland distance checks).
    center: Vec3,
}

/// Equator snapshot cell area in thousand km^2 (1.5 deg x 1.5 deg).
const SNAP_CELL_KKM2: f32 = 27.8;
const SNAP_CELLS: usize = SNAP_W * SNAP_H;
/// Cells above this health are not written to saves.
const HEALTH_SAVE_EPS: f32 = 0.995;

/// Snapshot cell index containing `(lat, lon)`.
pub fn snap_cell_of(lat: f32, lon: f32) -> usize {
    let (u, v) = crate::continuum::latlon_to_uv(lat, lon);
    let x = ((u * SNAP_W as f32) as usize).min(SNAP_W - 1);
    let y = ((v * SNAP_H as f32) as usize).min(SNAP_H - 1);
    y * SNAP_W + x
}

/// Centre `(lat, lon)` of snapshot cell `i`.
fn snap_cell_center(i: usize) -> (f32, f32) {
    let (x, y) = (i % SNAP_W, i / SNAP_W);
    crate::continuum::uv_to_latlon((x as f32 + 0.5) / SNAP_W as f32, (y as f32 + 0.5) / SNAP_H as f32)
}

/// Compact save form of `manpower_health`: only depleted cells, as
/// `(cell index, round(health * 255))`.
mod manpower_serde {
    use super::{HEALTH_SAVE_EPS, SNAP_CELLS};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(h: &[f32], s: S) -> Result<S::Ok, S::Error> {
        let sparse: Vec<(u16, u8)> = h
            .iter()
            .enumerate()
            .filter(|(_, &v)| v < HEALTH_SAVE_EPS)
            .map(|(i, &v)| (i as u16, (v.clamp(0.0, 1.0) * 255.0).round() as u8))
            .collect();
        sparse.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f32>, D::Error> {
        let sparse: Vec<(u16, u8)> = Vec::deserialize(d)?;
        let mut h = vec![1.0f32; SNAP_CELLS];
        for (i, v) in sparse {
            if let Some(cell) = h.get_mut(i as usize) {
                *cell = v as f32 / 255.0;
            }
        }
        Ok(h)
    }
}

// ---- Diplomacy, alliances & coalitions (Phase 4a) -------------------------

/// Default truce length (sim-days) after signing a peace treaty.
pub const TRUCE_DAYS: f64 = 75.0;
/// Cooldown truce (sim-days) after breaking an alliance before war may be declared.
pub const BREAK_ALLIANCE_TRUCE_DAYS: f64 = 45.0;
/// Incoming diplomatic proposals expire after this many sim-days if unanswered.
pub const PROPOSAL_EXPIRY_DAYS: f64 = 45.0;
/// Loyalty cooldown (sim-days) granted when paying an ally's subsidy demand.
pub const SUBSIDY_LOYALTY_DAYS: f64 = 90.0;
/// Cooldown (sim-days) between proactive subsidy gifts to the same realm.
pub const PROACTIVE_SUBSIDY_COOLDOWN_DAYS: f64 = 30.0;
/// Loyalty reassurance (sim-days) granted by a proactive subsidy to an ally.
pub const PROACTIVE_SUBSIDY_LOYALTY_DAYS: f64 = 45.0;
/// Rate at which diplomatic goodwill (positive or negative) decays toward 0 per sim-day.
pub const GOODWILL_DECAY_PER_DAY: f32 = 0.15;
/// Maximum absolute diplomatic goodwill modifier.
pub const GOODWILL_MAX: f32 = 50.0;
/// Cap on the opinion penalty from foreign peacetime armies on a realm's soil.
pub const TRESPASS_MAX: f32 = 40.0;
/// A peacetime foreign army this close (km) to a City / Port is on the realm's doorstep.
pub const TRESPASS_SITE_KM: f32 = 150.0;
/// Grievance per sim-day from one standard corps parked on a realm's doorstep.
pub const TRESPASS_GAIN_PER_DAY: f32 = 1.0;
/// Grievance multiplier for an army inside a realm's territory but away from its sites.
pub const TRESPASS_TERRITORY_MULT: f32 = 0.4;
/// Grievance multiplier for an army merely marching through (has waypoints).
pub const TRESPASS_TRANSIT_MULT: f32 = 0.35;
/// Grievance fade per sim-day once no foreign troops remain.
pub const TRESPASS_DECAY_PER_DAY: f32 = 0.25;
/// Grievance level at which a realm formally protests foreign troops.
pub const TRESPASS_PROTEST_LEVEL: f32 = 10.0;
/// Weight of a peaceful foreign army near our sites relative to a wartime enemy (AI defense).
pub const TRESPASS_WATCH_WEIGHT: f32 = 0.4;
/// Grievance at which an AI starts garrisoning against a peacetime realm's armies.
pub const TRESPASS_WATCH_GRIEVANCE: f32 = 3.0;
/// AI watches peaceful foreign armies within this distance (km) of its sites.
pub const TRESPASS_WATCH_KM: f32 = 250.0;
/// Goodwill boost granted by satisfying a strained ally's subsidy demand.
pub const SUBSIDY_DEMAND_GOODWILL: f32 = 25.0;
/// Goodwill boost granted by sending a proactive subsidy gift.
pub const PROACTIVE_SUBSIDY_GOODWILL: f32 = 15.0;
/// Goodwill penalty applied when an alliance dissolves.
pub const BROKEN_PACT_GOODWILL_PEN: f32 = -25.0;
/// Opinion threshold below which an ally feels strained and may demand concessions.
pub const ALLIANCE_STRAIN_OPINION: f32 = -15.0;
/// Minimum alliance age (sim-days) before an ally issues subsidy demands.
pub const ALLIANCE_MIN_STRAIN_AGE_DAYS: f64 = 45.0;
/// World power share above which a runaway realm triggers anti-hegemon coalitions.
pub const HEGEMON_POWER_SHARE: f32 = 0.34;
/// Minimum ratio over the runner-up's world power share to count as a hegemon.
pub const HEGEMON_POWER_RATIO: f32 = 1.45;
/// Minimum absolute lead over the runner-up's world power share to count as a hegemon.
pub const HEGEMON_POWER_MARGIN: f32 = 0.10;
/// World power share above which a hegemon becomes too mighty for an ally to trust.
pub const ENDGAME_HEGEMON_POWER_SHARE: f32 = 0.45;
/// World power share threshold when only three living powers remain.
pub const ENDGAME_THREE_POWER_SHARE: f32 = 0.40;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DipState {
    Peace,
    War,
    Alliance,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DipRelation {
    pub state: DipState,
    /// Sim-day when active truce expires (blocks war declarations until then).
    #[serde(default)]
    pub truce_until: f64,
    /// Geography-driven border friction (`0..100`) from overlapping fluid influence.
    #[serde(default)]
    pub friction: f32,
    /// Transparent attitude score (`-100..+100`) computed from geography & wars.
    #[serde(default)]
    pub opinion: f32,
    /// Sim-day when `state` last changed.
    #[serde(default)]
    pub changed_day: f64,
    /// Decaying diplomatic goodwill (`-50..+50`) from subsidies (+) or broken pacts (-).
    #[serde(default)]
    pub goodwill: f32,
    /// Sim-day until which a paid/proactive subsidy shields an alliance from strain demands.
    #[serde(default)]
    pub loyalty_until: f64,
    /// Sim-day until which proactive subsidies between this pair are on cooldown.
    #[serde(default)]
    pub subsidy_cd_until: f64,
    /// Directional grievance (`0..TRESPASS_MAX`) held by the row realm against the
    /// column realm for parking peacetime armies on its soil or beside its sites.
    #[serde(default)]
    pub trespass: f32,
    /// Points the row realm has won against the column realm in their current war.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub war_points: f32,
}

impl DipRelation {
    fn new(state: DipState) -> Self {
        Self {
            state,
            truce_until: 0.0,
            friction: 0.0,
            opinion: match state {
                DipState::Alliance => 35.0,
                DipState::Peace => 10.0,
                DipState::War => -40.0,
            },
            changed_day: 0.0,
            goodwill: 0.0,
            loyalty_until: 0.0,
            subsidy_cd_until: 0.0,
            trespass: 0.0,
            war_points: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProposalKind {
    Alliance,
    Peace,
    /// Form an alliance and jointly declare war on this runaway hegemon.
    Coalition(usize),
    /// Strained ally demands a gold subsidy (whole gold) to preserve the alliance.
    SubsidyDemand(u32),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DipProposal {
    pub id: u32,
    pub from: usize,
    pub to: usize,
    pub kind: ProposalKind,
    pub created_day: f64,
    pub expires_day: f64,
    pub reason: String,
    /// What changes hands if this [`ProposalKind::Peace`] is signed (empty = white peace).
    #[serde(default)]
    pub terms: PeaceTerms,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WarTarget {
    pub owner: usize,
    pub lat: f32,
    pub lon: f32,
    pub label: String,
    pub set_day: f64,
}

/// Transparent breakdown of why realm `b` feels a given opinion toward `a`.
#[derive(Clone, Debug)]
pub struct OpinionBreakdown {
    pub base: f32,
    pub friction_pen: f32,
    pub shared_enemies: f32,
    pub hegemon_mod: f32,
    pub state_mod: f32,
    pub goodwill_mod: f32,
    /// Grievance from peacetime armies parked on either realm's soil (`<= 0`).
    pub trespass_mod: f32,
    pub total: f32,
}

// ---------------------------------------------------------------------------
// Campaign
// ---------------------------------------------------------------------------

/// Campaign difficulty setting. Keeps fog-of-war honesty symmetric while scaling
/// AI economic efficiency, decision cadence, and border-war boldness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Difficulty {
    Relaxed,
    #[default]
    Standard,
    Hard,
}

impl Difficulty {
    pub const ALL: [Difficulty; 3] = [Difficulty::Relaxed, Difficulty::Standard, Difficulty::Hard];

    pub fn label(self) -> &'static str {
        match self {
            Difficulty::Relaxed => "Relaxed",
            Difficulty::Standard => "Standard",
            Difficulty::Hard => "Hard",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Difficulty::Relaxed => "AI realms earn 20% less income, react more slowly, and start fewer wars.",
            Difficulty::Standard => "Symmetric rules. AI realms play on the same economy and fog of war as you.",
            Difficulty::Hard => "AI realms earn 20% more income, react faster, and press border rivalries harder.",
        }
    }

    #[inline]
    pub fn ai_income_mult(self) -> f32 {
        match self {
            Difficulty::Relaxed => 0.80,
            Difficulty::Standard => 1.00,
            Difficulty::Hard => 1.20,
        }
    }

    #[inline]
    pub fn ai_cooldown_mult(self) -> f32 {
        match self {
            Difficulty::Relaxed => 1.40,
            Difficulty::Standard => 1.00,
            Difficulty::Hard => 0.72,
        }
    }

    #[inline]
    pub fn ai_war_score_bonus(self) -> f32 {
        match self {
            Difficulty::Relaxed => -8.0,
            Difficulty::Standard => 0.0,
            Difficulty::Hard => 8.0,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Campaign {
    pub era: Era,
    pub theater: String,
    #[serde(default)]
    pub difficulty: Difficulty,
    pub polities: Vec<Polity>,
    pub cities: Vec<City>,
    /// Legacy standalone ports from pre-merge saves (migrated into coastal `cities` on load).
    #[serde(default, skip_serializing, rename = "ports")]
    legacy_ports: Vec<LegacyPort>,
    pub lanes: Vec<ShippingLane>,
    /// Active trade trunks over the lane graph (derived each snapshot).
    #[serde(default)]
    pub trunks: Vec<TradeTrunk>,
    /// Active overland trade trunks over the road/rail graph (derived each snapshot).
    #[serde(skip)]
    pub overland_trunks: Vec<OverlandTrunk>,
    pub armies: Vec<Army>,
    pub fleets: Vec<Fleet>,
    pub pulses: Vec<BattlePulse>,
    pub log: Vec<LogEntry>,
    pub sim_days: f64,
    /// Ports or era changed: lanes must be rebuilt.
    pub lanes_dirty: bool,
    /// Custom Start before the player picked a capital.
    pub awaiting_capital: bool,
    /// Multi-player simultaneous blind capital placement (Custom Start / Global 64).
    #[serde(default)]
    pub placement: PlacementState,
    /// Observer / Watch Bots mode: every realm is commanded by the AI.
    #[serde(default)]
    pub observer: bool,
    pub game_over: Option<String>,
    /// Structured conclusion state (`Victory`, `Defeat`, `Resigned`).
    #[serde(default)]
    pub outcome: Option<CampaignOutcome>,
    /// Starting epoch of the campaign (for the end-of-campaign summary header).
    #[serde(default)]
    pub start_era: Option<Era>,
    /// Periodic time-series snapshots & major milestones for the AoE2-style summary screen.
    #[serde(default)]
    pub history: CampaignHistory,
    /// Total log entries ever pushed (the `seq` of the newest entry).
    #[serde(default)]
    pub(crate) log_seq: u64,
    /// Rolling feed of player-facing danger alerts (see [`crate::alerts`]).
    #[serde(skip)]
    pub alerts: Vec<Alert>,
    /// Edge-detection state behind [`Campaign::alerts`].
    #[serde(skip)]
    pub(crate) alert_watch: AlertWatch,
    next_id: u32,
    rng: u64,
    /// Derived from the world raster: rebuilt by [`Campaign::restore_after_load`].
    #[serde(skip)]
    snap_cells: Vec<SnapCell>,
    /// Compact 0.25 deg elevation grid (m, clamped >= 0) for ridge line-of-sight.
    #[serde(skip)]
    elev_grid: Vec<u16>,
    #[serde(skip)]
    elev_w: usize,
    #[serde(skip)]
    elev_h: usize,
    /// Pathfinding cache (derived, not saved).
    #[serde(skip)]
    lane_cache: HashMap<(u32, u32), LaneCacheEntry>,
    last_snapshot_day: Option<f64>,
    ai_turn_rr: usize,
    /// Demographic health (0..1) of every `SNAP_W x SNAP_H` cell: the fraction
    /// of its levy-eligible men at home. Drained by musters, refilled by
    /// disbands and slow regrowth. Saved sparsely (depleted cells only).
    #[serde(default, with = "manpower_serde")]
    pub(crate) manpower_health: Vec<f32>,
    /// Reconnaissance detachments of every realm.
    #[serde(default)]
    pub scouts: Vec<Scout>,
    /// Military fog of war: rival units outside the player's live vision are
    /// hidden (terrain, rival territory and cities always stay visible).
    #[serde(default = "default_true")]
    pub fog_enabled: bool,
    /// The player's sightings of rival units (live and last-seen ghosts).
    #[serde(default)]
    pub intel: Vec<IntelContact>,
    /// Player's live vision (0..1) on the `SNAP_W x SNAP_H` grid (row 0 =
    /// north): the snapshot base maxed with unit / site sight discs.
    #[serde(skip)]
    pub vision: Vec<f32>,
    /// Vision from the player's own fluid fields (rebuilt each snapshot).
    #[serde(skip)]
    vision_base: Vec<f32>,
    /// Symmetric `N x N` diplomatic relation matrix (Peace, War, Alliance).
    #[serde(default)]
    pub relations: Vec<Vec<DipRelation>>,
    /// Pending diplomatic proposals addressed to the player (or awaiting reply).
    #[serde(default)]
    pub proposals: Vec<DipProposal>,
    /// Allied war targets marked on the globe so coalition armies converge.
    #[serde(default)]
    pub war_targets: Vec<WarTarget>,
    /// Cooldown (sim-days) until the next AI diplomatic evaluation pass.
    #[serde(default)]
    ai_dip_cd: f32,
    /// Per-polity symmetric fog-of-war intel memory (shared by human and AI realms).
    #[serde(default)]
    pub intel_by_polity: Vec<Vec<IntelContact>>,
    /// City-to-city Stone Highways and Railways.
    #[serde(default)]
    pub roads: Vec<Road>,
    /// Roads changed: `road_grid` & GPU `infra_tex` + globe road ribbons must refresh.
    #[serde(skip)]
    pub roads_dirty: bool,
    /// Optional list of dirty pixel rects `[x0, y0, x1, y1]` (inclusive) in `road_grid`
    /// for incremental GPU `infra_tex` uploads (`None` = upload full grid when `roads_dirty`).
    #[serde(skip)]
    pub road_dirty_rects: Option<Vec<[usize; 4]>>,
    /// Rasterized `SIM_W x SIM_H` road/rail conductance grid (0 = none, 115 = Road, 255 = Rail).
    #[serde(skip)]
    pub road_grid: Vec<u8>,
    /// The realm currently bidding to win outright, if any.
    #[serde(default)]
    pub supremacy: Option<SupremacyClaim>,
    /// The realm that won by supremacy.
    #[serde(default)]
    pub winner: Option<usize>,
    /// True during the peaceful opening stages of the Tutorial scenario: blocks
    /// surprise AI war declarations and premature alliance breaks until the war stage.
    #[serde(default)]
    pub tutorial_peace_guard: bool,
    /// Derived per-cell urban/harbour levy capacity cache (rebuilt on demand, never cloned/saved).
    #[serde(skip)]
    urban_levy_cache: Transient<UrbanLevyCache>,
    /// Derived per-cell Granary/Depot manpower regrowth multiplier grid (never cloned/saved).
    #[serde(skip)]
    regrow_mult_cache: Transient<RegrowMultCache>,
    /// Derived city-catchment outlook cache for AI expansion sweeps (never cloned/saved).
    #[serde(skip)]
    outlook_cache: Transient<CityOutlookCache>,
}

/// Wrapper for derived scratch/cache state that resets to `Default` on `Clone`
/// so `Campaign::clone()` (used for saves/telemetry) copies zero cache memory.
#[derive(Default)]
struct Transient<T>(T);

impl<T: Default> Clone for Transient<T> {
    fn clone(&self) -> Self {
        Self(T::default())
    }
}

impl<T> std::fmt::Debug for Transient<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Transient(..)")
    }
}

#[derive(Default)]
struct UrbanLevyCache {
    fingerprint: u64,
    grid: Vec<f32>,
    touched: Vec<usize>,
}

#[derive(Default)]
struct RegrowMultCache {
    fingerprint: u64,
    grid: Vec<f32>,
}

/// A sea route: `(lat, lon)` waypoints and length in km.
type SeaRoute = (Vec<(f32, f32)>, f32);

#[derive(Clone, Debug)]
enum LaneCacheEntry {
    Route(SeaRoute),
    /// Confirmed no sea route exists with length <= `f32` (`f32::INFINITY` if disconnected).
    NoneUpTo(f32),
}

/// Seed data: `(name, lat_deg, lon_deg)`.
type Site = (&'static str, f32, f32);

struct PolitySeed {
    name: &'static str,
    color: [f32; 3],
    /// First city is the capital.
    cities: &'static [Site],
    ports: &'static [Site],
    armies: &'static [Site],
    /// Fleets spawn at the water anchor nearest to the site.
    fleets: &'static [Site],
}

const C_BLUE: [f32; 3] = [0.22, 0.46, 0.94];
const C_RED: [f32; 3] = [0.88, 0.22, 0.24];
const C_GOLD: [f32; 3] = [0.96, 0.78, 0.20];
const C_GREEN: [f32; 3] = [0.12, 0.68, 0.42];
const C_ORANGE: [f32; 3] = [0.96, 0.50, 0.14];
const C_PURPLE: [f32; 3] = [0.60, 0.34, 0.86];
const C_TEAL: [f32; 3] = [0.18, 0.76, 0.84];
const C_PINK: [f32; 3] = [0.90, 0.44, 0.70];

pub fn palette() -> [[f32; 3]; MAX_POLITIES] {
    let base: [[f32; 3]; 8] = [C_BLUE, C_RED, C_GOLD, C_GREEN, C_ORANGE, C_PURPLE, C_TEAL, C_PINK];
    let mut out = [[0.5; 3]; MAX_POLITIES];
    for i in 0..MAX_POLITIES {
        if i < base.len() {
            out[i] = base[i];
        } else {
            let h = ((i as f32) * 137.508) % 360.0;
            let s = match i % 3 {
                0 => 0.74,
                1 => 0.58,
                _ => 0.84,
            };
            let v = match (i / 3) % 3 {
                0 => 0.88,
                1 => 0.72,
                _ => 0.94,
            };
            let c = v * s;
            let x = c * (1.0 - (((h / 60.0) % 2.0) - 1.0).abs());
            let m = v - c;
            let (r, g, b) = match (h as u32 / 60) % 6 {
                0 => (c, x, 0.0),
                1 => (x, c, 0.0),
                2 => (0.0, c, x),
                3 => (0.0, x, c),
                4 => (x, 0.0, c),
                _ => (c, 0.0, x),
            };
            out[i] = [r + m, g + m, b + m];
        }
    }
    out
}

pub fn palette_color(idx: usize) -> [f32; 3] {
    palette()[idx % MAX_POLITIES]
}

const TUTORIAL: &[PolitySeed] = &[
    PolitySeed {
        name: "France",
        color: C_BLUE,
        cities: &[("Paris", 48.86, 2.35), ("Lyon", 45.76, 4.84), ("Bordeaux", 44.84, -0.58)],
        ports: &[("Marseille", 43.30, 5.37), ("Brest", 48.39, -4.49)],
        armies: &[("Armée du Nord", 47.60, 2.50)],
        fleets: &[("Marseille Squadron", 43.10, 5.90)],
    },
    PolitySeed {
        name: "Britain",
        color: C_RED,
        cities: &[("London", 51.51, -0.13), ("Manchester", 53.48, -2.24), ("Edinburgh", 55.95, -3.19)],
        ports: &[("Portsmouth", 50.80, -1.09), ("Dublin", 53.34, -6.20)],
        armies: &[("Home Army", 51.30, 0.40)],
        fleets: &[("Channel Fleet", 50.40, -1.20)],
    },
    PolitySeed {
        name: "Spain",
        color: C_ORANGE,
        cities: &[("Madrid", 40.42, -3.70), ("Zaragoza", 41.65, -0.89), ("Seville", 37.39, -5.98)],
        ports: &[("Barcelona", 41.39, 2.17), ("Cadiz", 36.53, -6.29)],
        armies: &[("Army of Aragon", 41.30, -1.20)],
        fleets: &[("Barcelona Flotilla", 41.00, 2.70)],
    },
];

const EUROPE: &[PolitySeed] = &[
    PolitySeed {
        name: "France",
        color: C_BLUE,
        cities: &[("Paris", 48.86, 2.35), ("Lyon", 45.76, 4.84), ("Bordeaux", 44.84, -0.58), ("Toulouse", 43.60, 1.44), ("Strasbourg", 48.57, 7.75)],
        ports: &[("Marseille", 43.30, 5.37), ("Brest", 48.39, -4.49)],
        armies: &[("Armée du Rhin", 48.70, 7.20), ("Armée d'Italie", 45.30, 5.90)],
        fleets: &[("Toulon Squadron", 43.10, 5.90), ("Brest Squadron", 48.30, -4.80)],
    },
    PolitySeed {
        name: "Britain",
        color: C_RED,
        cities: &[("London", 51.51, -0.13), ("Manchester", 53.48, -2.24), ("Edinburgh", 55.95, -3.19), ("Dublin", 53.35, -6.26)],
        ports: &[("Portsmouth", 50.80, -1.09), ("Dublin", 53.34, -6.20), ("Gibraltar", 36.14, -5.35), ("Malta", 35.90, 14.51)],
        armies: &[("Home Army", 51.30, 0.40)],
        fleets: &[("Channel Fleet", 50.40, -1.20), ("Mediterranean Fleet", 36.05, -5.10)],
    },
    PolitySeed {
        name: "Austria",
        color: C_GOLD,
        cities: &[("Vienna", 48.21, 16.37), ("Prague", 50.08, 14.44), ("Budapest", 47.50, 19.04), ("Milan", 45.46, 9.19), ("Lemberg", 49.84, 24.03)],
        ports: &[("Trieste", 45.65, 13.78), ("Ragusa", 42.65, 18.09)],
        armies: &[("Army of Bohemia", 49.20, 13.60), ("Army of Italy", 45.30, 10.20)],
        fleets: &[("Adriatic Squadron", 45.30, 13.30)],
    },
    PolitySeed {
        name: "Ottomans",
        color: C_GREEN,
        cities: &[("Istanbul", 41.01, 28.98), ("Ankara", 39.93, 32.86), ("Sofia", 42.70, 23.32), ("Athens", 37.98, 23.73), ("Damascus", 33.51, 36.29)],
        ports: &[("Istanbul", 41.00, 28.97), ("Smyrna", 38.42, 27.14), ("Beirut", 33.89, 35.50)],
        armies: &[("Army of Rumelia", 42.40, 24.80), ("Army of Syria", 34.20, 36.60)],
        fleets: &[("Aegean Fleet", 38.60, 26.40)],
    },
    PolitySeed {
        name: "Spain",
        color: C_ORANGE,
        cities: &[("Madrid", 40.42, -3.70), ("Seville", 37.39, -5.98), ("Zaragoza", 41.65, -0.89), ("Valladolid", 41.65, -4.72)],
        ports: &[("Cadiz", 36.53, -6.29), ("Barcelona", 41.39, 2.17)],
        armies: &[("Army of Castile", 41.20, -2.40)],
        fleets: &[("Cadiz Squadron", 36.40, -6.60)],
    },
    PolitySeed {
        name: "Russia",
        color: C_PURPLE,
        cities: &[("St. Petersburg", 59.94, 30.31), ("Moscow", 55.76, 37.62), ("Kiev", 50.45, 30.52), ("Warsaw", 52.23, 21.01), ("Minsk", 53.90, 27.56)],
        ports: &[("Kronstadt", 59.99, 29.77), ("Sevastopol", 44.62, 33.53)],
        armies: &[("Army of the West", 52.60, 22.80), ("Army of the South", 48.50, 30.80)],
        fleets: &[("Black Sea Fleet", 44.40, 33.20)],
    },
    PolitySeed {
        name: "Egypt",
        color: C_TEAL,
        cities: &[("Cairo", 30.04, 31.24), ("Asyut", 27.18, 31.18), ("Gaza", 31.50, 34.47)],
        ports: &[("Alexandria", 31.20, 29.92), ("Acre", 32.93, 35.08), ("Suez", 29.97, 32.55)],
        armies: &[("Army of Egypt", 30.90, 32.80)],
        fleets: &[("Alexandria Squadron", 31.50, 29.80)],
    },
];

const EURASIA: &[PolitySeed] = &[
    PolitySeed {
        name: "Russia",
        color: C_PURPLE,
        cities: &[("St. Petersburg", 59.94, 30.31), ("Moscow", 55.76, 37.62), ("Kazan", 55.79, 49.12), ("Tobolsk", 58.20, 68.25), ("Kiev", 50.45, 30.52), ("Orenburg", 51.77, 55.10)],
        ports: &[("Kronstadt", 59.99, 29.77), ("Odessa", 46.48, 30.73)],
        armies: &[("Army of the Caucasus", 46.00, 42.00), ("Army of the Steppe", 51.50, 56.50)],
        fleets: &[("Black Sea Fleet", 45.80, 31.20)],
    },
    PolitySeed {
        name: "Qing China",
        color: C_GOLD,
        cities: &[("Beijing", 39.90, 116.40), ("Nanjing", 32.06, 118.80), ("Xi'an", 34.34, 108.94), ("Chengdu", 30.57, 104.07), ("Wuhan", 30.59, 114.31)],
        ports: &[("Guangzhou", 23.13, 113.26), ("Tianjin", 39.08, 117.70), ("Shanghai", 31.23, 121.47)],
        armies: &[("Green Standard Army", 38.50, 112.50), ("Southern Banner", 25.50, 112.00)],
        fleets: &[("Beiyang Squadron", 38.80, 118.80)],
    },
    PolitySeed {
        name: "Ottomans",
        color: C_GREEN,
        cities: &[("Istanbul", 41.01, 28.98), ("Ankara", 39.93, 32.86), ("Baghdad", 33.31, 44.37), ("Damascus", 33.51, 36.29)],
        ports: &[("Istanbul", 41.00, 28.97), ("Smyrna", 38.42, 27.14), ("Basra", 30.51, 47.81)],
        armies: &[("Army of Anatolia", 39.50, 38.50)],
        fleets: &[("Aegean Fleet", 38.60, 26.40)],
    },
    PolitySeed {
        name: "Persia",
        color: C_TEAL,
        cities: &[
            ("Tehran", 35.69, 51.39),
            ("Isfahan", 32.65, 51.67),
            ("Tabriz", 38.08, 46.29),
            ("Mashhad", 36.30, 59.60),
            ("Shiraz", 29.59, 52.58),
        ],
        ports: &[("Bushehr", 28.92, 50.84), ("Bandar Abbas", 27.18, 56.27)],
        armies: &[("Qizilbash Host", 37.20, 49.00)],
        fleets: &[],
    },
    PolitySeed {
        name: "Mughal India",
        color: C_ORANGE,
        cities: &[("Delhi", 28.61, 77.21), ("Lahore", 31.55, 74.34), ("Pune", 18.52, 73.86), ("Kolkata", 22.57, 88.36), ("Hyderabad", 17.39, 78.49)],
        ports: &[("Mumbai", 18.94, 72.84), ("Madras", 13.08, 80.27), ("Kolkata", 22.00, 88.10)],
        armies: &[("Army of Hindustan", 27.50, 77.60), ("Deccan Army", 19.00, 76.50)],
        fleets: &[("Bombay Marine", 18.80, 72.40)],
    },
    PolitySeed {
        name: "Japan",
        color: C_RED,
        cities: &[("Edo", 35.68, 139.69), ("Osaka", 34.69, 135.50), ("Sendai", 38.27, 140.87)],
        ports: &[("Edo Bay", 35.45, 139.75), ("Nagasaki", 32.75, 129.88)],
        armies: &[("Shogunate Army", 35.20, 137.00)],
        fleets: &[("Edo Squadron", 35.00, 139.80)],
    },
    PolitySeed {
        name: "Siam",
        color: C_PINK,
        cities: &[("Bangkok", 13.75, 100.50), ("Chiang Mai", 18.79, 98.98), ("Nakhon Ratchasima", 14.97, 102.10)],
        ports: &[("Bangkok", 13.55, 100.55), ("Malacca", 2.19, 102.25)],
        armies: &[("Royal Siamese Army", 14.50, 100.80)],
        fleets: &[("Gulf Squadron", 12.80, 100.70)],
    },
];

const AMERICAS: &[PolitySeed] = &[
    PolitySeed {
        name: "United States",
        color: C_BLUE,
        cities: &[("Washington", 38.90, -77.04), ("New York", 40.71, -74.00), ("Pittsburgh", 40.44, -79.99), ("Nashville", 36.16, -86.78), ("St. Louis", 38.63, -90.20)],
        ports: &[("New York", 40.60, -74.00), ("Charleston", 32.78, -79.93), ("New Orleans", 29.95, -90.07)],
        armies: &[("Army of the Ohio", 39.50, -84.00), ("Army of the Southwest", 32.50, -92.50)],
        fleets: &[("Atlantic Squadron", 40.30, -73.60), ("Gulf Squadron", 29.20, -89.40)],
    },
    PolitySeed {
        name: "British Canada",
        color: C_RED,
        cities: &[("Montreal", 45.50, -73.57), ("Toronto", 43.65, -79.38), ("Quebec", 46.81, -71.21)],
        ports: &[("Halifax", 44.65, -63.58), ("Quebec", 46.80, -71.20)],
        armies: &[("Army of Upper Canada", 44.20, -77.50)],
        fleets: &[("North America Station", 44.40, -63.20)],
    },
    PolitySeed {
        name: "Mexico",
        color: C_GREEN,
        cities: &[("Mexico City", 19.43, -99.13), ("Guadalajara", 20.67, -103.35), ("Monterrey", 25.69, -100.32), ("San Antonio", 29.42, -98.49)],
        ports: &[("Veracruz", 19.17, -96.13), ("Acapulco", 16.85, -99.88)],
        armies: &[("Army of the North", 27.50, -99.50)],
        fleets: &[("Gulf Flotilla", 19.40, -95.80)],
    },
    PolitySeed {
        name: "Gran Colombia",
        color: C_GOLD,
        cities: &[("Bogota", 4.71, -74.07), ("Caracas", 10.48, -66.90), ("Quito", -0.18, -78.47)],
        ports: &[("Cartagena", 10.39, -75.51), ("Panama", 8.98, -79.52), ("Guayaquil", -2.19, -79.89)],
        armies: &[("Liberation Army", 7.00, -72.50)],
        fleets: &[("Caribbean Squadron", 10.80, -75.80)],
    },
    PolitySeed {
        name: "Brazil",
        color: C_TEAL,
        cities: &[("Rio de Janeiro", -22.91, -43.17), ("Salvador", -12.97, -38.50), ("Sao Paulo", -23.55, -46.63), ("Recife", -8.05, -34.88)],
        ports: &[("Rio de Janeiro", -22.95, -43.10), ("Salvador", -12.97, -38.52)],
        armies: &[("Imperial Army", -21.50, -45.00)],
        fleets: &[("Imperial Squadron", -23.20, -42.80)],
    },
    PolitySeed {
        name: "Argentina",
        color: C_PURPLE,
        cities: &[("Buenos Aires", -34.60, -58.38), ("Cordoba", -31.42, -64.18), ("Mendoza", -32.89, -68.84)],
        ports: &[("Buenos Aires", -34.60, -58.30), ("Bahia Blanca", -38.72, -62.27)],
        armies: &[("Army of the Andes", -32.50, -66.00)],
        fleets: &[("River Plate Squadron", -35.00, -56.80)],
    },
    PolitySeed {
        name: "Peru",
        color: C_ORANGE,
        cities: &[
            ("Lima", -12.05, -77.04),
            ("Cusco", -13.53, -71.97),
            ("Arequipa", -16.40, -71.54),
            ("Trujillo", -8.11, -79.03),
            ("Santa Cruz", -17.78, -63.18),
        ],
        ports: &[("Callao", -12.05, -77.15), ("Arica", -18.48, -70.32)],
        armies: &[("Army of Peru", -13.00, -75.50)],
        fleets: &[],
    },
];

const ANCIENT_MED: &[PolitySeed] = &[
    PolitySeed {
        name: "Rome",
        color: C_RED,
        cities: &[("Rome", 41.90, 12.50), ("Naples", 40.85, 14.27), ("Ravenna", 44.42, 12.20), ("Syracuse", 37.08, 15.29)],
        ports: &[("Ostia", 41.73, 12.28), ("Brundisium", 40.63, 17.94)],
        armies: &[("Legio I Italica", 42.50, 12.60), ("Legio II Gallica", 44.30, 11.40)],
        fleets: &[("Classis Misenensis", 40.60, 13.80)],
    },
    PolitySeed {
        name: "Carthage",
        color: C_PURPLE,
        cities: &[("Carthage", 36.85, 10.32), ("Cirta", 36.36, 6.61), ("Leptis Magna", 32.64, 14.29), ("Palermo", 38.12, 13.36)],
        ports: &[("Carthage", 36.85, 10.35), ("Cartagena", 37.60, -0.99)],
        armies: &[("Sacred Band", 36.60, 9.80)],
        fleets: &[("Punic War Fleet", 37.20, 10.60), ("Western Squadron", 37.30, -0.60)],
    },
    PolitySeed {
        name: "Ptolemaic Egypt",
        color: C_GOLD,
        cities: &[("Alexandria", 31.20, 29.92), ("Memphis", 29.85, 31.25), ("Thebes", 25.69, 32.64), ("Cyrene", 32.82, 21.86)],
        ports: &[("Alexandria", 31.22, 29.90), ("Pelusium", 31.04, 32.55)],
        armies: &[("Royal Phalanx", 30.40, 31.40)],
        fleets: &[("Alexandrian Fleet", 31.60, 29.80)],
    },
    PolitySeed {
        name: "Macedon",
        color: C_BLUE,
        cities: &[("Pella", 40.76, 22.52), ("Larissa", 39.64, 22.42), ("Athens", 37.98, 23.73), ("Byzantium", 41.01, 28.98)],
        ports: &[("Piraeus", 37.94, 23.64), ("Thessaloniki", 40.60, 22.94)],
        armies: &[("Companion Host", 40.50, 22.20)],
        fleets: &[("Aegean Fleet", 38.30, 24.40)],
    },
    PolitySeed {
        name: "Seleucid Empire",
        color: C_TEAL,
        cities: &[("Antioch", 36.20, 36.16), ("Damascus", 33.51, 36.29), ("Pergamon", 39.12, 27.18), ("Tarsus", 36.92, 34.90), ("Babylon", 32.54, 44.42)],
        ports: &[("Seleucia", 36.12, 35.92), ("Ephesus", 37.94, 27.34)],
        armies: &[("Syrian Phalanx", 36.40, 36.80), ("Anatolian Host", 38.80, 29.50)],
        fleets: &[("Levantine Squadron", 35.80, 35.50)],
    },
    PolitySeed {
        name: "Gaul",
        color: C_GREEN,
        cities: &[("Lutetia", 48.86, 2.35), ("Lugdunum", 45.76, 4.84), ("Burdigala", 44.84, -0.58), ("Gergovia", 45.71, 3.12)],
        ports: &[("Massalia", 43.30, 5.37)],
        armies: &[("Arverni Host", 46.20, 3.80), ("Cisalpine Warband", 45.60, 6.20)],
        fleets: &[],
    },
    PolitySeed {
        name: "Iberia",
        color: C_ORANGE,
        cities: &[("Toletum", 39.86, -4.02), ("Corduba", 37.88, -4.78), ("Numantia", 41.81, -2.44), ("Tarraco", 41.12, 1.24)],
        ports: &[("Gades", 36.53, -6.29), ("Tarraco", 41.10, 1.26)],
        armies: &[("Celtiberian Host", 40.50, -3.20)],
        fleets: &[("Gades Flotilla", 36.30, -6.50)],
    },
];

const WORLD_POWERS: &[PolitySeed] = &[
    PolitySeed {
        name: "Britain",
        color: C_RED,
        cities: &[("London", 51.51, -0.13), ("Edinburgh", 55.95, -3.19), ("Dublin", 53.35, -6.26), ("Montreal", 45.50, -73.57)],
        ports: &[("Portsmouth", 50.80, -1.09), ("Gibraltar", 36.14, -5.35), ("Halifax", 44.65, -63.58), ("Cape Town", -33.92, 18.42)],
        armies: &[("Home Army", 51.80, -1.00)],
        fleets: &[("Home Fleet", 50.30, -1.40), ("Atlantic Fleet", 43.80, -62.80)],
    },
    PolitySeed {
        name: "France",
        color: C_BLUE,
        cities: &[("Paris", 48.86, 2.35), ("Lyon", 45.76, 4.84), ("Bordeaux", 44.84, -0.58), ("Algiers", 36.75, 3.06)],
        ports: &[("Brest", 48.39, -4.49), ("Marseille", 43.30, 5.37), ("Algiers", 36.77, 3.06)],
        armies: &[("Grande Armée", 48.60, 5.40), ("Armée d'Afrique", 36.50, 3.20)],
        fleets: &[("Toulon Squadron", 43.00, 5.80)],
    },
    PolitySeed {
        name: "Russia",
        color: C_PURPLE,
        cities: &[("St. Petersburg", 59.94, 30.31), ("Moscow", 55.76, 37.62), ("Kiev", 50.45, 30.52), ("Kazan", 55.79, 49.12), ("Irkutsk", 52.29, 104.28)],
        ports: &[("Kronstadt", 59.99, 29.77), ("Sevastopol", 44.62, 33.53), ("Vladivostok", 43.12, 131.89)],
        armies: &[("Imperial Guard", 55.40, 36.20), ("Siberian Corps", 53.00, 83.00)],
        fleets: &[("Baltic Fleet", 59.95, 29.00)],
    },
    PolitySeed {
        name: "Ottomans",
        color: C_GREEN,
        cities: &[("Istanbul", 41.01, 28.98), ("Ankara", 39.93, 32.86), ("Cairo", 30.04, 31.24), ("Baghdad", 33.31, 44.37)],
        ports: &[("Istanbul", 41.00, 28.97), ("Alexandria", 31.20, 29.92), ("Basra", 30.51, 47.81)],
        armies: &[("Army of Anatolia", 39.40, 35.00), ("Army of the Nile", 30.20, 31.80)],
        fleets: &[("Mediterranean Squadron", 36.50, 27.50)],
    },
    PolitySeed {
        name: "Qing China",
        color: C_GOLD,
        cities: &[("Beijing", 39.90, 116.40), ("Nanjing", 32.06, 118.80), ("Xi'an", 34.34, 108.94), ("Chengdu", 30.57, 104.07)],
        ports: &[("Shanghai", 31.23, 121.47), ("Guangzhou", 23.13, 113.26), ("Tianjin", 39.08, 117.70)],
        armies: &[("Banner Army", 38.80, 114.50), ("Southern Host", 26.50, 113.00)],
        fleets: &[("Beiyang Fleet", 38.60, 119.20)],
    },
    PolitySeed {
        name: "Mughal India",
        color: C_ORANGE,
        cities: &[("Delhi", 28.61, 77.21), ("Lahore", 31.55, 74.34), ("Kolkata", 22.57, 88.36), ("Hyderabad", 17.39, 78.49)],
        ports: &[("Mumbai", 18.94, 72.84), ("Madras", 13.08, 80.27), ("Kolkata", 22.00, 88.10)],
        armies: &[("Army of Hindustan", 27.80, 77.50), ("Deccan Corps", 18.80, 76.50)],
        fleets: &[("Indian Ocean Fleet", 18.60, 72.20)],
    },
    PolitySeed {
        name: "United States",
        color: C_TEAL,
        cities: &[("Washington", 38.90, -77.04), ("New York", 40.71, -74.00), ("St. Louis", 38.63, -90.20), ("San Francisco", 37.77, -122.42)],
        ports: &[("New York", 40.60, -74.00), ("New Orleans", 29.95, -90.07), ("San Francisco", 37.78, -122.50)],
        armies: &[("Continental Army", 39.20, -79.50), ("Western Army", 38.50, -93.00)],
        fleets: &[("Atlantic Squadron", 40.20, -73.40), ("Pacific Squadron", 37.60, -123.00)],
    },
    PolitySeed {
        name: "Brazil",
        color: C_PINK,
        cities: &[("Rio de Janeiro", -22.91, -43.17), ("Salvador", -12.97, -38.50), ("Sao Paulo", -23.55, -46.63), ("Recife", -8.05, -34.88)],
        ports: &[("Rio de Janeiro", -22.95, -43.10), ("Salvador", -12.97, -38.52)],
        armies: &[("Imperial Army", -21.50, -45.00)],
        fleets: &[("South Atlantic Fleet", -23.20, -42.50)],
    },
];

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Point `km` along the great circle from `(lat, lon)` at `bearing` (rad, 0 = north).
pub fn destination(lat: f32, lon: f32, bearing: f32, km: f32) -> (f32, f32) {
    let d = km / crate::continuum::EARTH_RADIUS_KM;
    let lat2 = (lat.sin() * d.cos() + lat.cos() * d.sin() * bearing.cos()).clamp(-1.0, 1.0).asin();
    let lon2 = lon + (bearing.sin() * d.sin() * lat.cos()).atan2(d.cos() - lat.sin() * lat2.sin());
    let lon2 = (lon2 + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    (lat2, lon2)
}

/// Move from `a` toward `b` by `km` along the great circle.
fn step_toward(a: (f32, f32), b: (f32, f32), km: f32) -> ((f32, f32), bool) {
    let dist = great_circle_km(a.0, a.1, b.0, b.1);
    if dist <= km || dist < 1e-3 {
        return (b, true);
    }
    let ua = latlon_to_unit(a.0, a.1);
    let ub = latlon_to_unit(b.0, b.1);
    let ang = ua.dot(ub).clamp(-1.0, 1.0).acos();
    let t = km / dist;
    let p = if ang < 1e-5 {
        ua.lerp(ub, t)
    } else {
        (ua * ((1.0 - t) * ang).sin() + ub * (t * ang).sin()) / ang.sin()
    };
    (unit_to_latlon(p), false)
}

/// Fog-honest lead-intercept point computed solely from the quarry's observed
/// `(speed_km_per_day, bearing_rad)` and the pursuer's effective speed.
/// Falls back toward the quarry's current position if the lead point lands on
/// impassable terrain (land for fleets, water for land armies).
fn compute_intercept_point(
    world: &ContinuumWorld,
    era: Era,
    pursuer: (f32, f32),
    pursuer_speed: f32,
    quarry: (f32, f32),
    quarry_vel: (f32, f32),
    is_sea: bool,
) -> (f32, f32) {
    let (v_q, q_bearing) = quarry_vel;
    let v_p = pursuer_speed.max(1.0);
    let dist = great_circle_km(pursuer.0, pursuer.1, quarry.0, quarry.1);
    if v_q < 2.0 || dist < 10.0 {
        return quarry;
    }
    let b_pq = bearing(pursuer.0, pursuer.1, quarry.0, quarry.1);
    let rx = dist * b_pq.sin();
    let ry = dist * b_pq.cos();
    let vx = v_q * q_bearing.sin();
    let vy = v_q * q_bearing.cos();

    let a = v_q * v_q - v_p * v_p;
    let b = 2.0 * (rx * vx + ry * vy);
    let c = dist * dist;

    let exact_t = if a.abs() < 1e-2 {
        if b < -1e-2 {
            Some(-c / b)
        } else {
            None
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sd = disc.sqrt();
            let t1 = (-b - sd) / (2.0 * a);
            let t2 = (-b + sd) / (2.0 * a);
            match (t1 > 0.0, t2 > 0.0) {
                (true, true) => Some(t1.min(t2)),
                (true, false) => Some(t1),
                (false, true) => Some(t2),
                (false, false) => None,
            }
        } else {
            None
        }
    };

    let raw_t = exact_t.unwrap_or(0.65 * dist / v_p);
    let t_lead = raw_t.clamp(0.0, PURSUIT_MAX_LEAD_DAYS);
    let lead_km = (v_q * t_lead).min(dist * 0.85).min(PURSUIT_MAX_LEAD_KM);
    if lead_km < 5.0 {
        return quarry;
    }

    let valid = |la: f32, lo: f32| -> bool {
        if is_sea {
            world.is_navigable_water(la, lo, era)
        } else {
            world.is_land(la, lo, era)
        }
    };
    for frac in [1.0_f32, 0.5] {
        let cand = destination(quarry.0, quarry.1, q_bearing, lead_km * frac);
        if valid(cand.0, cand.1) {
            return cand;
        }
    }
    quarry
}

/// Resample a polyline to points at most `step_km` apart.
fn resample(points: &[(f32, f32)], step_km: f32) -> Vec<(f32, f32)> {
    let mut out = Vec::new();
    for w in points.windows(2) {
        let km = great_circle_km(w[0].0, w[0].1, w[1].0, w[1].1);
        let n = ((km / step_km).ceil() as usize).max(1);
        let ua = latlon_to_unit(w[0].0, w[0].1);
        let ub = latlon_to_unit(w[1].0, w[1].1);
        for k in 0..n {
            out.push(unit_to_latlon(ua.lerp(ub, k as f32 / n as f32)));
        }
    }
    if let Some(&l) = points.last() {
        out.push(l);
    }
    out
}

/// Cross-border gravity catchment for cities: every fertile land cell allocates
/// its rural surplus across nearby cities (friendly and rival alike) weighted by
/// `gravity * proximity * political_access`, capped by the strongest single reach.
/// Metropolises therefore dominate shared basins and stunt nearby villages, while
/// spreading cities into separate basins captures fresh economic potential.
/// Coarse spatial tile grid over the `240x120` snapshot (`4x4` snap cells per tile)
/// so city catchment and port hinterland spread only visit nearby sites.
const SPATIAL_TILE_SHIFT: usize = 2; // 4 snap cells per tile (6 deg x 6 deg)
const SPATIAL_W: usize = SNAP_W >> SPATIAL_TILE_SHIFT; // 60
const SPATIAL_H: usize = SNAP_H >> SPATIAL_TILE_SHIFT; // 30
const SPATIAL_TILES: usize = SPATIAL_W * SPATIAL_H; // 1800

struct SpatialIndex {
    offsets: [u32; SPATIAL_TILES + 1],
    entries: Vec<u16>,
}

impl SpatialIndex {
    fn build(coords: impl Iterator<Item = (usize, f32, f32)>, radius_km: f32) -> Self {
        let mut counts = [0u32; SPATIAL_TILES];
        let mut items: Vec<(usize, f32, f32)> = Vec::new();
        let row_deg = 180.0 / SNAP_H as f32;
        let col_deg = 360.0 / SNAP_W as f32;
        let tile_deg_lat = row_deg * (1 << SPATIAL_TILE_SHIFT) as f32;
        let tile_deg_lon = col_deg * (1 << SPATIAL_TILE_SHIFT) as f32;
        let dlat_deg = radius_km / 111.2 + tile_deg_lat * 0.5;

        let mut spans: Vec<(usize, usize, i32, i32, bool)> = Vec::new();
        for (idx, lat, lon) in coords {
            let lat_deg = lat.to_degrees();
            let ty0 = (((90.0 - (lat_deg + dlat_deg)) / tile_deg_lat).floor().max(0.0)) as usize;
            let ty1 = (((90.0 - (lat_deg - dlat_deg)) / tile_deg_lat).floor().max(0.0) as usize).min(SPATIAL_H - 1);
            let max_abs_lat = (lat_deg.abs() + dlat_deg).min(89.0).to_radians();
            let dlon_deg = radius_km / (111.2 * max_abs_lat.cos().max(0.02)) + tile_deg_lon * 0.5;
            let full = dlon_deg >= 179.0;
            let (u, _) = crate::continuum::latlon_to_uv(lat, lon);
            let ctx = (u * SPATIAL_W as f32).floor() as i32;
            let tspan = (dlon_deg / tile_deg_lon).ceil() as i32 + 1;
            let full = full || (2 * tspan + 1 >= SPATIAL_W as i32);
            let (tx0, tx1) = if full { (0, SPATIAL_W as i32 - 1) } else { (ctx - tspan, ctx + tspan) };
            for ty in ty0..=ty1 {
                let row = ty * SPATIAL_W;
                if full {
                    for tx in 0..SPATIAL_W {
                        counts[row + tx] += 1;
                    }
                } else {
                    for txx in tx0..=tx1 {
                        let tx = txx.rem_euclid(SPATIAL_W as i32) as usize;
                        counts[row + tx] += 1;
                    }
                }
            }
            items.push((idx, lat, lon));
            spans.push((ty0, ty1, tx0, tx1, full));
        }

        let mut offsets = [0u32; SPATIAL_TILES + 1];
        let mut total = 0u32;
        for t in 0..SPATIAL_TILES {
            offsets[t] = total;
            total += counts[t];
        }
        offsets[SPATIAL_TILES] = total;

        let mut entries = vec![0u16; total as usize];
        let mut cursor = offsets;
        for ((idx, _, _), (ty0, ty1, tx0, tx1, full)) in items.into_iter().zip(spans) {
            let v = idx as u16;
            for ty in ty0..=ty1 {
                let row = ty * SPATIAL_W;
                if full {
                    for tx in 0..SPATIAL_W {
                        let c = &mut cursor[row + tx];
                        entries[*c as usize] = v;
                        *c += 1;
                    }
                } else {
                    for txx in tx0..=tx1 {
                        let tx = txx.rem_euclid(SPATIAL_W as i32) as usize;
                        let c = &mut cursor[row + tx];
                        entries[*c as usize] = v;
                        *c += 1;
                    }
                }
            }
        }
        Self { offsets, entries }
    }

    #[inline]
    fn tile_of_cell(cell_idx: usize) -> usize {
        let sx = cell_idx % SNAP_W;
        let sy = cell_idx / SNAP_W;
        (sy >> SPATIAL_TILE_SHIFT) * SPATIAL_W + (sx >> SPATIAL_TILE_SHIFT)
    }

    #[inline]
    fn tile_of_latlon(lat: f32, lon: f32) -> usize {
        let (u, v) = crate::continuum::latlon_to_uv(lat, lon);
        let tx = ((u * SPATIAL_W as f32) as usize).min(SPATIAL_W - 1);
        let ty = ((v * SPATIAL_H as f32) as usize).min(SPATIAL_H - 1);
        ty * SPATIAL_W + tx
    }

    #[inline]
    fn slice(&self, tile: usize) -> &[u16] {
        let a = self.offsets[tile] as usize;
        let b = self.offsets[tile + 1] as usize;
        &self.entries[a..b]
    }
}

struct SightDisc {
    u: Vec3,
    cos_r: f32,
    r: f32,
    lat: f32,
    lon: f32,
    ridge_mult: f32,
}

struct PolitySightCache {
    pid: usize,
    friendly_mask: u64,
    discs: Vec<SightDisc>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

#[derive(Default)]
struct CityOutlookCache {
    fingerprint: u64,
    ctx: Option<CityOutlookCtx>,
}

struct CityOutlookCtx {
    n: usize,
    war_mask: [u64; MAX_POLITIES],
    friend_mask: [u64; MAX_POLITIES],
    catchment: CityCatchment,
}

struct CityCatchment {
    /// `(owner, unit vector, gravity)` per city, in `Campaign::cities` order.
    cities: Vec<(usize, Vec3, f32)>,
    /// Spatial lookup of cities within `CITY_BASIN_KM` of each `4x4` snapshot tile.
    grid: SpatialIndex,
    /// `cos` of [`CITY_BASIN_KM`] as an angle.
    cos_radius: f32,
}

impl CityCatchment {
    fn new(cities: &[City], roads: &[Road]) -> Self {
        let mut city_road_bonus: HashMap<u32, f32> = HashMap::new();
        for r in roads {
            let Some(tier) = r.completed_tier() else { continue };
            let add = match tier {
                RoadTier::Road => 0.06,
                RoadTier::Rail => 0.14,
            };
            let SiteRef::City(id) = r.from;
            *city_road_bonus.entry(id).or_insert(0.0) += add;
            let SiteRef::City(id) = r.to;
            *city_road_bonus.entry(id).or_insert(0.0) += add;
        }
        let mut entries = Vec::with_capacity(cities.len());
        let mut active_coords: Vec<(usize, f32, f32)> = Vec::with_capacity(cities.len());
        for (k, c) in cities.iter().enumerate() {
            if c.is_under_construction() {
                entries.push((c.owner, latlon_to_unit(c.lat, c.lon), 0.0));
                continue;
            }
            let cap_mult = if c.is_capital { 1.15 } else { 1.0 };
            let mut b_mult = 1.0f32;
            if c.has_building(CityBuilding::Market) {
                b_mult += 0.15;
            }
            if c.has_building(CityBuilding::Granary) {
                b_mult += 0.08;
            }
            let road_bonus = city_road_bonus.get(&c.id).copied().unwrap_or(0.0).min(0.35);
            let gravity = c.size.max(CITY_SIZE_MIN).powf(CITY_GRAVITY_EXP) * cap_mult * (b_mult + road_bonus);
            entries.push((c.owner, latlon_to_unit(c.lat, c.lon), gravity));
            active_coords.push((k, c.lat, c.lon));
        }
        let grid = SpatialIndex::build(active_coords.into_iter(), CITY_BASIN_KM);
        Self {
            cities: entries,
            grid,
            cos_radius: (CITY_BASIN_KM / crate::continuum::EARTH_RADIUS_KM).cos(),
        }
    }

    /// Political access factor (`0..=1`) for polity `owner` drawing catchment
    /// from a cell whose dominant holder is `dom_owner` and where `owner` holds
    /// `own_share` of the land fluid.
    #[inline]
    fn access(
        owner: usize,
        own_share: f32,
        dom_owner: usize,
        war_mask: &[u64; MAX_POLITIES],
        friend_mask: &[u64; MAX_POLITIES],
    ) -> f32 {
        let cross = if owner == dom_owner {
            1.0
        } else if owner < MAX_POLITIES && dom_owner < MAX_POLITIES {
            let bit = 1u64 << dom_owner;
            if (war_mask[owner] & bit) != 0 {
                0.20
            } else if (friend_mask[owner] & bit) != 0 {
                0.75
            } else {
                0.60
            }
        } else {
            0.60
        };
        (own_share + (1.0 - own_share) * cross).clamp(0.0, 1.0)
    }

    /// Credit `surplus` at snapshot cell `cell_idx` (`at`) across all cities within [`CITY_BASIN_KM`].
    #[allow(clippy::too_many_arguments)]
    fn spread(
        &self,
        cell_idx: usize,
        at: Vec3,
        surplus: f32,
        land_row: &FieldCell,
        denom: f32,
        dom_owner: usize,
        war_mask: &[u64; MAX_POLITIES],
        friend_mask: &[u64; MAX_POLITIES],
        out: &mut [f32],
    ) {
        if surplus <= 0.0 || self.cities.is_empty() {
            return;
        }
        let tile = SpatialIndex::tile_of_cell(cell_idx);
        let cands = self.grid.slice(tile);
        if cands.is_empty() {
            return;
        }
        let mut hits: [(usize, f32); 24] = [(0, 0.0); 24];
        let (mut count, mut sum_pull, mut max_reach) = (0usize, 0.0f32, 0.0f32);
        const INV_F2: f32 = (crate::continuum::EARTH_RADIUS_KM * crate::continuum::EARTH_RADIUS_KM * 2.0)
            / (CITY_BASIN_FALLOFF_KM * CITY_BASIN_FALLOFF_KM);
        let single_owner = land_row.ids[1] == crate::gpu_sim::EMPTY_POLITY;
        let inv_denom = 1.0 / denom;
        for &ck in cands {
            let k = ck as usize;
            let (owner, u, gravity) = self.cities[k];
            let dot = at.dot(u);
            if dot < self.cos_radius {
                continue;
            }
            // For d <= 450 km (theta <= 0.07 rad), chord^2 = 2*(1-dot) matches arc^2 to <0.04%.
            let prox = 1.0 / (1.0 + (1.0 - dot).max(0.0) * INV_F2);
            let own_share = if single_owner {
                if owner == dom_owner { land_row.vals[0] * inv_denom } else { 0.0 }
            } else if owner < MAX_POLITIES {
                land_row[owner] * inv_denom
            } else {
                0.0
            };
            let access = Self::access(owner, own_share, dom_owner, war_mask, friend_mask);
            let reach = prox * access;
            let pull = gravity * reach;
            if pull <= 1e-6 {
                continue;
            }
            if count < hits.len() {
                hits[count] = (k, pull);
                count += 1;
                sum_pull += pull;
                max_reach = max_reach.max(reach);
            }
        }
        if sum_pull <= 0.0 {
            return;
        }
        let mobilized = surplus * max_reach;
        let scale = mobilized / sum_pull;
        for &(k, pull) in &hits[..count] {
            out[k] += scale * pull;
        }
    }

    /// Feed maritime trade handled by a friendly port into cities within
    /// [`PORT_CITY_TRADE_KM`], split by urban gravity so sister villages do not
    /// multiply a single harbour's commerce.
    fn spread_port_trade(&self, port_owner: usize, lat: f32, lon: f32, at: Vec3, trade_bonus: f32, out: &mut [f32]) {
        if trade_bonus <= 0.0 || self.cities.is_empty() {
            return;
        }
        let cos_port = (PORT_CITY_TRADE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cands = self.grid.slice(SpatialIndex::tile_of_latlon(lat, lon));
        if cands.is_empty() {
            return;
        }
        let mut hits: [(usize, f32); 16] = [(0, 0.0); 16];
        let (mut count, mut sum_pull, mut max_prox) = (0usize, 0.0f32, 0.0f32);
        for &ck in cands {
            let k = ck as usize;
            let (owner, u, gravity) = self.cities[k];
            if owner != port_owner {
                continue;
            }
            let dot = at.dot(u);
            if dot < cos_port {
                continue;
            }
            let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
            let prox = 1.0 / (1.0 + (d / 95.0).powi(2));
            let pull = gravity * prox;
            if count < hits.len() && pull > 1e-6 {
                hits[count] = (k, pull);
                count += 1;
                sum_pull += pull;
                max_prox = max_prox.max(prox);
            }
        }
        if sum_pull <= 0.0 {
            return;
        }
        let mobilized = trade_bonus * max_prox;
        for &(k, pull) in &hits[..count] {
            out[k] += mobilized * pull / sum_pull;
        }
    }
}

/// Coastal city anchors for hinterland export-wealth attribution.
struct Hinterland {
    /// `(owner, land anchor unit vector, operational_port)` per city, in `Campaign::cities` order.
    ports: Vec<(usize, Vec3, bool)>,
    /// Spatial lookup of operational coastal cities within `PORT_HINTERLAND_KM` of each `8x8` tile.
    grid: SpatialIndex,
    /// `cos` of the hinterland radius as an angle.
    cos_radius: f32,
}

impl Hinterland {
    fn new(cities: &[City]) -> Self {
        let mut entries = Vec::with_capacity(cities.len());
        let mut active_coords = Vec::with_capacity(cities.len());
        for (k, c) in cities.iter().enumerate() {
            let active = !c.is_under_construction() && c.is_port();
            entries.push((c.owner, latlon_to_unit(c.lat, c.lon), active));
            if active {
                active_coords.push((k, c.lat, c.lon));
            }
        }
        let grid = SpatialIndex::build(active_coords.into_iter(), PORT_HINTERLAND_KM);
        Self {
            ports: entries,
            grid,
            cos_radius: (PORT_HINTERLAND_KM / crate::continuum::EARTH_RADIUS_KM).cos(),
        }
    }

    /// Credit `prod` produced at `at` (in spatial tile `tile`) to `owner`'s ports within
    /// [`PORT_HINTERLAND_KM`], plus any direct road/rail port corridors
    /// (`extra_links`: `(port_idx, corridor_reach)`).
    fn spread_with_links_in_tile(
        &self,
        tile: usize,
        owner: usize,
        at: Vec3,
        prod: f32,
        extra_links: &[(usize, f32)],
        out: &mut [f32],
    ) {
        if prod <= 0.0 {
            return;
        }
        let cands = self.grid.slice(tile);
        if cands.is_empty() && extra_links.is_empty() {
            return;
        }
        let mut hits: [(usize, f32); 24] = [(0, 0.0); 24];
        let mut n = 0usize;
        const INV_H2: f32 = (crate::continuum::EARTH_RADIUS_KM * crate::continuum::EARTH_RADIUS_KM * 2.0)
            / (HINTERLAND_FALLOFF_KM * HINTERLAND_FALLOFF_KM);
        for &pk in cands {
            let k = pk as usize;
            let (o, u, active) = self.ports[k];
            if !active || o != owner {
                continue;
            }
            let dot = at.dot(u);
            if dot < self.cos_radius {
                continue;
            }
            let w = 1.0 / (1.0 + (1.0 - dot).max(0.0) * INV_H2);
            if n < hits.len() {
                hits[n] = (k, w);
                n += 1;
            }
        }
        for &(pi, rw) in extra_links {
            if rw <= 0.0 || pi >= out.len() {
                continue;
            }
            if let Some(slot) = hits[..n].iter_mut().find(|(k, _)| *k == pi) {
                slot.1 = slot.1.max(rw);
            } else if n < hits.len() {
                hits[n] = (pi, rw);
                n += 1;
            }
        }
        let mut sum = 0.0f32;
        let mut reach = 0.0f32;
        for &(_, w) in &hits[..n] {
            sum += w;
            reach = reach.max(w);
        }
        if sum <= 0.0 {
            return;
        }
        reach = reach.min(1.0);
        for &(k, w) in &hits[..n] {
            out[k] += prod * reach * w / sum;
        }
    }

    fn spread_with_links(
        &self,
        owner: usize,
        lat: f32,
        lon: f32,
        at: Vec3,
        prod: f32,
        extra_links: &[(usize, f32)],
        out: &mut [f32],
    ) {
        self.spread_with_links_in_tile(SpatialIndex::tile_of_latlon(lat, lon), owner, at, prod, extra_links, out);
    }

    fn spread_cell(&self, cell_idx: usize, owner: usize, at: Vec3, prod: f32, out: &mut [f32]) {
        self.spread_with_links_in_tile(SpatialIndex::tile_of_cell(cell_idx), owner, at, prod, &[], out);
    }
}

/// Cheapest walk (cost `sea_km / max(throughput, 0.1)`) from local node `src`
/// to every node using at most `max_hops` legs: `Some((nodes, lane indices))`
/// with `nodes[0] == src`, or `None` when unreachable. `adj[u]` lists
/// `(neighbour, lane index)`.
fn hop_limited_paths(
    src: usize,
    adj: &[Vec<(usize, usize)>],
    lanes: &[ShippingLane],
    max_hops: usize,
) -> Vec<Option<(Vec<usize>, Vec<usize>)>> {
    let m = adj.len();
    // dist[k][v]: best cost reaching v in exactly k legs; pred[k][v] = (u, lane).
    let mut dist = vec![vec![f32::INFINITY; m]; max_hops + 1];
    let mut pred = vec![vec![None::<(usize, usize)>; m]; max_hops + 1];
    dist[0][src] = 0.0;
    for k in 1..=max_hops {
        for (u, nbrs) in adj.iter().enumerate() {
            let du = dist[k - 1][u];
            if !du.is_finite() {
                continue;
            }
            for &(v, li) in nbrs {
                let l = &lanes[li];
                let c = du + l.sea_km / l.throughput.max(0.10);
                if c < dist[k][v] {
                    dist[k][v] = c;
                    pred[k][v] = Some((u, li));
                }
            }
        }
    }
    (0..m)
        .map(|v| {
            if v == src {
                return None;
            }
            let k = (1..=max_hops).filter(|&k| dist[k][v].is_finite()).min_by(|&a, &b| dist[a][v].total_cmp(&dist[b][v]))?;
            let (mut nodes, mut legs) = (vec![v], Vec::with_capacity(k));
            let mut cur = v;
            for kk in (1..=k).rev() {
                let (u, li) = pred[kk][cur]?;
                legs.push(li);
                nodes.push(u);
                cur = u;
            }
            nodes.reverse();
            legs.reverse();
            // A walk that loops back through a port is never cheaper than the
            // simple path, but guard against ties anyway.
            let mut seen = nodes.clone();
            seen.sort_unstable();
            seen.dedup();
            (seen.len() == nodes.len()).then_some((nodes, legs))
        })
        .collect()
}

fn ll(lat_deg: f32, lon_deg: f32) -> (f32, f32) {
    (lat_deg.to_radians(), lon_deg.to_radians())
}

impl Campaign {
    fn empty(world: &ContinuumWorld, era: Era, theater: &str) -> Self {
        Self {
            era,
            theater: theater.to_string(),
            difficulty: Difficulty::Standard,
            polities: Vec::new(),
            cities: Vec::new(),
            legacy_ports: Vec::new(),
            lanes: Vec::new(),
            trunks: Vec::new(),
            overland_trunks: Vec::new(),
            armies: Vec::new(),
            fleets: Vec::new(),
            pulses: Vec::new(),
            log: Vec::new(),
            sim_days: 0.0,
            lanes_dirty: true,
            awaiting_capital: false,
            placement: PlacementState::default(),
            observer: false,
            game_over: None,
            outcome: None,
            start_era: Some(era),
            history: CampaignHistory::default(),
            log_seq: 0,
            alerts: Vec::new(),
            alert_watch: AlertWatch::default(),
            next_id: 1,
            rng: 0x9E37_79B9_7F4A_7C15,
            snap_cells: build_snap_cells(world),
            elev_grid: build_elev_grid(world),
            elev_w: world.width,
            elev_h: world.height,
            lane_cache: HashMap::new(),
            last_snapshot_day: None,
            ai_turn_rr: 0,
            manpower_health: vec![1.0; SNAP_CELLS],
            scouts: Vec::new(),
            fog_enabled: true,
            intel: Vec::new(),
            vision: vec![0.0; SNAP_CELLS],
            vision_base: vec![0.0; SNAP_CELLS],
            relations: Vec::new(),
            proposals: Vec::new(),
            war_targets: Vec::new(),
            ai_dip_cd: 25.0,
            intel_by_polity: Vec::new(),
            roads: Vec::new(),
            roads_dirty: true,
            road_dirty_rects: None,
            road_grid: vec![0u8; SIM_W * SIM_H],
            supremacy: None,
            winner: None,
            tutorial_peace_guard: false,
            urban_levy_cache: Transient::default(),
            regrow_mult_cache: Transient::default(),
            outlook_cache: Transient::default(),
        }
    }

    /// Start a preset theater (`THEATERS`) playing as its first polity;
    /// "Custom Start" waits for [`Campaign::found_custom_capital`].
    pub fn new(world: &ContinuumWorld, era: Era, theater: &str) -> Self {
        Self::new_for_player(world, era, theater, 0)
    }

    /// Start a preset theater (`THEATERS`) playing as `player_idx` (clamped to
    /// the theater's polity roster); "Custom Start" waits for
    /// [`Campaign::found_custom_capital`].
    pub fn new_for_player(world: &ContinuumWorld, era: Era, theater: &str, player_idx: usize) -> Self {
        let mut c = Self::empty(world, era, theater);
        let seeds = match theater {
            "Eurasia" => EURASIA,
            "Americas" => AMERICAS,
            "Ancient Med" => ANCIENT_MED,
            "World Powers" => WORLD_POWERS,
            TUTORIAL_THEATER => TUTORIAL,
            "Global 64" => {
                c.awaiting_capital = true;
                c.push_log(
                    None,
                    "Global 64: click any land on Earth to found your capital — 63 rival realms will rise across the globe.".into(),
                );
                return c;
            }
            "Custom Start" => {
                c.awaiting_capital = true;
                c.push_log(None, "Custom Start: click any land on Earth to found your capital.".into());
                return c;
            }
            _ => EUROPE,
        };
        let count = seeds.len().min(MAX_POLITIES);
        let chosen = if player_idx < count { player_idx } else { 0 };
        for (i, seed) in seeds.iter().enumerate().take(MAX_POLITIES) {
            c.add_polity(seed.name, seed.color, i == chosen);
            for (k, &(name, la, lo)) in seed.cities.iter().enumerate() {
                c.seed_city(world, i, name, ll(la, lo), k == 0);
            }
            for &(name, la, lo) in seed.ports {
                c.seed_port(world, i, name, ll(la, lo));
            }
            for &(name, la, lo) in seed.armies {
                c.seed_army(world, i, name, ll(la, lo));
            }
            for &(name, la, lo) in seed.fleets {
                c.seed_fleet(world, i, name, ll(la, lo));
            }
        }
        c.ensure_relations(DipState::Peace);
        if theater == TUTORIAL_THEATER {
            c.tutorial_peace_guard = true;
            // Give the player a generous treasury cushion so every tutorial army, city,
            // upgrade, road, fleet, scout, and subsidy step can be practiced without hitting a gold wall.
            if let Some(p) = c.polities.get_mut(chosen) {
                p.treasury = START_TREASURY + 380.0;
            }
            // Keep Spain's opening frontier host modest so a new commander's first war is fair.
            for a in &mut c.armies {
                if a.owner == 2 {
                    a.men_k = 16.0;
                }
            }
            if c.polities.len() >= 3 {
                c.adjust_goodwill(0, 1, 35.0);
                c.adjust_goodwill(0, 2, -15.0);
            }
            let player = c.polities[chosen].name.clone();
            c.push_log(
                Some(chosen),
                format!("Tutorial: you lead {player} on a 3-power Western Europe map. Follow the stage guide at your own pace."),
            );
        } else {
            let player = &c.polities[chosen].name;
            c.push_log(
                Some(chosen),
                format!("{theater}: you lead {player}. All realms begin at peace — open Diplomacy [D] to forge alliances or declare war."),
            );
        }
        c.refresh_vision();
        c.sync_peak_stats();
        c
    }

    /// Whether this campaign is the dedicated interactive Tutorial scenario.
    pub fn is_tutorial(&self) -> bool {
        self.theater == TUTORIAL_THEATER
    }

    /// Enable or lift the Tutorial's peaceful opening guard.
    pub fn set_tutorial_peace_guard(&mut self, guarded: bool) {
        self.tutorial_peace_guard = guarded;
    }

    /// True in the Tutorial scenario while Spain (polity 2) still stands, so an allied
    /// Britain stays loyal through the war and war-target stages instead of dissolving
    /// the pact over 3-power balance-of-power fear.
    pub fn tutorial_ally_protected(&self, partner: usize) -> bool {
        self.is_tutorial()
            && self.polities.get(partner).is_some_and(|p| p.is_player)
            && self.polities.get(2).is_some_and(|p| p.alive)
    }

    /// Top up a Tutorial player's treasury to `target_gold` if it fell below `min_gold`.
    pub fn grant_tutorial_stipend(&mut self, pid: usize, min_gold: f32, target_gold: f32) -> bool {
        if !self.is_tutorial() {
            return false;
        }
        if let Some(p) = self.polities.get_mut(pid) {
            if p.is_player && p.alive && p.treasury < min_gold {
                p.treasury = target_gold;
                return true;
            }
        }
        false
    }

    /// Start a theater in Observer Mode where every realm is AI-controlled.
    /// `"Global 64"` seeds all 64 realms immediately; `"Custom Start"` waits for
    /// a click on Earth to seed 6 regional AI powers around that spot.
    pub fn new_observer(world: &ContinuumWorld, era: Era, theater: &str) -> Self {
        let mut c = Self::empty(world, era, theater);
        c.observer = true;
        let seeds = match theater {
            "Eurasia" => EURASIA,
            "Americas" => AMERICAS,
            "Ancient Med" => ANCIENT_MED,
            "World Powers" => WORLD_POWERS,
            TUTORIAL_THEATER => TUTORIAL,
            "Global 64" => {
                c.awaiting_capital = true;
                let (anchor_lat, anchor_lon) = ll(41.9, 12.5);
                if c.found_global_64_capital(world, anchor_lat, anchor_lon, false).is_err() {
                    if let Some(p) = world.places.first() {
                        let _ = c.found_global_64_capital(world, p.lat_rad, p.lon_rad, false);
                    }
                }
                c.push_log(
                    None,
                    format!(
                        "Global 64 (Observer Mode): {} AI powers rise across the globe.",
                        c.polities.len()
                    ),
                );
                return c;
            }
            "Custom Start" => {
                c.awaiting_capital = true;
                c.push_log(
                    None,
                    "Custom Start (Observer Mode): click any land on Earth to seed regional AI powers.".into(),
                );
                return c;
            }
            _ => EUROPE,
        };
        let count = seeds.len().min(MAX_POLITIES);
        for (i, seed) in seeds.iter().enumerate().take(MAX_POLITIES) {
            c.add_polity(seed.name, seed.color, false);
            for (k, &(name, la, lo)) in seed.cities.iter().enumerate() {
                c.seed_city(world, i, name, ll(la, lo), k == 0);
            }
            for &(name, la, lo) in seed.ports {
                c.seed_port(world, i, name, ll(la, lo));
            }
            for &(name, la, lo) in seed.armies {
                c.seed_army(world, i, name, ll(la, lo));
            }
            for &(name, la, lo) in seed.fleets {
                c.seed_fleet(world, i, name, ll(la, lo));
            }
        }
        c.ensure_relations(DipState::Peace);
        c.push_log(
            None,
            format!("{theater} (Observer Mode): all {count} powers are AI-controlled. Sit back and watch history unfold."),
        );
        c.refresh_vision();
        c.sync_peak_stats();
        c
    }

    /// Custom Start / Global 64: found the anchor capital at `(lat, lon)` and
    /// seed AI rivals around the region or across the whole Earth.
    pub fn found_custom_capital(&mut self, world: &ContinuumWorld, lat: f32, lon: f32) -> Result<(), String> {
        if !self.awaiting_capital {
            return Err("Capital already founded".into());
        }
        let player_human = !self.observer;
        if self.theater == "Global 64" {
            return self.found_global_64_capital(world, lat, lon, player_human);
        }
        let era = self.era;
        let (lat, lon) = world.nearest_land_near(lat, lon, era, 1).ok_or("Pick a land location")?;
        let name = world
            .nearest_unused_place(lat, lon, PLACE_NAME_RADIUS_KM, |n| self.name_in_use(n))
            .map(|c| c.name.clone())
            .unwrap_or_else(|| "New Capital".to_string());
        let p0_name = if player_human {
            "Your Realm".to_string()
        } else {
            format!("Realm of {name}")
        };
        self.add_polity(&p0_name, palette_color(0), player_human);
        self.seed_city(world, 0, &name, (lat, lon), true);
        self.seed_army(
            world,
            0,
            if player_human { "Royal Guard" } else { "Imperial Guard" },
            (lat, lon),
        );
        if player_human {
            self.polities[0].treasury = START_TREASURY + 40.0;
        }

        // Rivals: real cities 650..2800 km away, spread apart.
        let mut cands: Vec<(f32, f32, String, f32)> = world
            .overlays
            .cities
            .iter()
            .filter(|c| world.nearest_land_near(c.lat_rad, c.lon_rad, era, 1).is_some())
            .map(|c| (c.lat_rad, c.lon_rad, c.name.clone(), great_circle_km(lat, lon, c.lat_rad, c.lon_rad)))
            .filter(|c| (650.0..2800.0).contains(&c.3))
            .collect();
        cands.sort_by(|a, b| a.3.total_cmp(&b.3));
        let mut chosen: Vec<(f32, f32, String)> = Vec::new();
        for c in cands {
            if chosen.len() >= 5 {
                break;
            }
            if chosen.iter().all(|o| great_circle_km(o.0, o.1, c.0, c.1) > 650.0) {
                chosen.push((c.0, c.1, c.2));
            }
        }
        // Not enough real cities nearby: fertile spots on random bearings.
        let mut tries = 0;
        while chosen.len() < 4 && tries < 200 {
            tries += 1;
            let b = self.rand() * std::f32::consts::TAU;
            let d = 700.0 + 1500.0 * self.rand();
            let (pl, po) = destination(lat, lon, b, d);
            if !world.is_land(pl, po, era) || world.arability_at(pl, po) < 0.35 {
                continue;
            }
            if chosen.iter().all(|o| great_circle_km(o.0, o.1, pl, po) > 650.0) {
                chosen.push((pl, po, format!("Realm {}", chosen.len() + 1)));
            }
        }
        for (k, (cl, co, cname)) in chosen.into_iter().enumerate() {
            let pid = k + 1;
            let Some((cl, co)) = world.nearest_land_near(cl, co, era, 1) else { continue };
            self.add_polity(&format!("Realm of {cname}"), palette_color(pid), false);
            self.seed_city(world, pid, &cname, (cl, co), true);
            // A second city toward the player, if it lands on fertile ground.
            let b = bearing(cl, co, lat, lon) + (self.rand() - 0.5) * 1.6;
            let (sl, so) = destination(cl, co, b, 260.0);
            if world.is_land(sl, so, era) && world.arability_at(sl, so) > 0.2 {
                self.seed_city(world, pid, &format!("{cname} March"), (sl, so), false);
            }
            self.seed_army(world, pid, &format!("Host of {cname}"), (cl, co));
        }
        self.awaiting_capital = false;
        self.ensure_relations(DipState::Peace);
        self.lanes_dirty = true;
        if player_human {
            self.push_log(Some(0), format!("{name} founded as your capital; {} rivals rise around you.", self.polities.len() - 1));
        } else {
            self.push_log(
                None,
                format!("Observer Mode: {} AI realms rise around {name}.", self.polities.len()),
            );
        }
        self.refresh_vision();
        self.sync_peak_stats();
        Ok(())
    }

    /// Seed a full 64-realm global campaign anchored by `(lat, lon)` for polity 0
    /// (human when `player_human`, else AI) and 63 well-spaced AI realms across
    /// every inhabited continent with neighbor-contrasting colors.
    pub fn found_global_64_capital(
        &mut self,
        world: &ContinuumWorld,
        lat: f32,
        lon: f32,
        player_human: bool,
    ) -> Result<(), String> {
        if !self.awaiting_capital {
            return Err("Capital already founded".into());
        }
        let era = self.era;
        let (lat, lon) = world.nearest_land_near(lat, lon, era, 1).ok_or("Pick a land location")?;
        let name = world
            .nearest_unused_place(lat, lon, PLACE_NAME_RADIUS_KM, |n| self.name_in_use(n))
            .map(|c| c.name.clone())
            .unwrap_or_else(|| "New Capital".to_string());

        let pal = palette();
        let mut color_used = [false; MAX_POLITIES];
        color_used[0] = true;
        let p0_name = if player_human {
            "Your Realm".to_string()
        } else {
            format!("Realm of {name}")
        };
        self.add_polity(&p0_name, pal[0], player_human);
        self.seed_city(world, 0, &name, (lat, lon), true);
        self.seed_army(world, 0, if player_human { "Royal Guard" } else { "Imperial Guard" }, (lat, lon));
        if player_human {
            self.polities[0].treasury = START_TREASURY + 40.0;
        }

        // Helper: score local fertile land basin within ~180 km so tiny mid-ocean
        // speck islands (Honolulu, Suva, Mauritius) never spawn as doomed empires.
        let basin_score = |la: f32, lo: f32| -> f32 {
            let mut s = world.arability_at(la, lo);
            for &dist in &[90.0f32, 180.0] {
                for k in 0..8 {
                    let b = (k as f32) * std::f32::consts::FRAC_PI_4;
                    let (pla, plo) = destination(la, lo, b, dist);
                    if world.is_land(pla, plo, era) {
                        s += world.arability_at(pla, plo);
                    }
                }
            }
            s
        };

        // Gather habitable real-world city candidates from `places.bin` (1,400+ global places).
        let mut pool: Vec<(f32, f32, String, u8, f32, f32)> = world
            .places
            .iter()
            .filter_map(|p| {
                let (la, lo) = world.nearest_land_near(p.lat_rad, p.lon_rad, era, 1)?;
                let arab = world.arability_at(la, lo);
                if arab < 0.20 || la.to_degrees() < -52.0 || la.to_degrees() > 65.0 {
                    return None;
                }
                let basin = basin_score(la, lo);
                if basin < 2.2 {
                    return None;
                }
                Some((la, lo, p.name.clone(), p.pop_rank, arab, basin))
            })
            .collect();

        // Keep track of placed capitals `(lat, lon, color)` for spacing & neighbor color contrast.
        let mut placed: Vec<(f32, f32, [f32; 3])> = vec![(lat, lon, pal[0])];
        let mut chosen: Vec<(f32, f32, String)> = Vec::with_capacity(MAX_POLITIES - 1);

        // Greedy farthest-point + importance + basin hybrid so realms span all continents naturally.
        let min_spacings = [620.0f32, 480.0, 360.0, 260.0];
        for &min_sep in &min_spacings {
            while chosen.len() + 1 < MAX_POLITIES {
                let mut best_idx: Option<usize> = None;
                let mut best_score = f32::NEG_INFINITY;
                for (i, &(la, lo, ref cname, pop, arab, basin)) in pool.iter().enumerate() {
                    if cname == &name || chosen.iter().any(|o| o.2 == *cname) {
                        continue;
                    }
                    let min_d = placed
                        .iter()
                        .map(|&(pla, plo, _)| great_circle_km(pla, plo, la, lo))
                        .fold(f32::INFINITY, f32::min);
                    if min_d < min_sep {
                        continue;
                    }
                    // Cap distance bonus at 1,400 km and reward fertile heartland basins.
                    let score = min_d.min(1400.0) + (pop as f32) * 145.0 + arab * 260.0 + basin.min(10.0) * 65.0;
                    if score > best_score {
                        best_score = score;
                        best_idx = Some(i);
                    }
                }
                let Some(idx) = best_idx else { break };
                let (la, lo, cname, _, _, _) = pool.swap_remove(idx);
                chosen.push((la, lo, cname));
                placed.push((la, lo, [0.0; 3]));
            }
            if chosen.len() + 1 >= MAX_POLITIES {
                break;
            }
        }

        // Assign each rival the unused palette color with maximum RGB contrast against neighbors.
        let mut placed_colored: Vec<(f32, f32, [f32; 3])> = vec![(lat, lon, pal[0])];
        let mut capitals: Vec<(usize, f32, f32, String)> = vec![(0, lat, lon, name.clone())];
        for (k, (cl, co, cname)) in chosen.into_iter().enumerate() {
            let pid = k + 1;
            let mut best_c = pid % MAX_POLITIES;
            let mut best_dist = -1.0f32;
            for ci in 0..MAX_POLITIES {
                if color_used[ci] {
                    continue;
                }
                let cand = pal[ci];
                let min_rgb = placed_colored
                    .iter()
                    .filter(|&&(pla, plo, _)| great_circle_km(pla, plo, cl, co) < 2800.0)
                    .map(|&(_, _, oc)| {
                        let dr = cand[0] - oc[0];
                        let dg = cand[1] - oc[1];
                        let db = cand[2] - oc[2];
                        dr * dr + dg * dg + db * db
                    })
                    .fold(f32::INFINITY, f32::min);
                if min_rgb > best_dist {
                    best_dist = min_rgb;
                    best_c = ci;
                }
            }
            color_used[best_c] = true;
            let col = pal[best_c];
            placed_colored.push((cl, co, col));

            self.add_polity(&cname, col, false);
            self.seed_city(world, pid, &cname, (cl, co), true);
            self.seed_army(world, pid, &format!("Host of {cname}"), (cl, co));
            capitals.push((pid, cl, co, cname));
        }

        // Give each realm a 2nd regional town (~160-320 km away on fertile land, keeping clear
        // of other capitals) and a second coastal port when reachable, so 64-realm economies
        // fund real armies and domestic sea lanes instead of stalling in 1-city poverty.
        for &(pid, cl, co, ref cname) in &capitals {
            let mut best_sub: Option<(f32, f32, String, f32)> = None;
            for p in &world.places {
                let d = great_circle_km(cl, co, p.lat_rad, p.lon_rad);
                if !(150.0..=340.0).contains(&d) || self.name_in_use(&p.name) {
                    continue;
                }
                let Some((la, lo)) = world.nearest_land_near(p.lat_rad, p.lon_rad, era, 1) else { continue };
                let arab = world.arability_at(la, lo);
                if arab < 0.22 {
                    continue;
                }
                if self.cities.iter().any(|c| great_circle_km(c.lat, c.lon, la, lo) < 150.0) {
                    continue;
                }
                let score = arab * 100.0 + (p.pop_rank as f32) * 18.0 - (d - 220.0).abs() * 0.2;
                if best_sub.as_ref().map_or(true, |b| score > b.3) {
                    best_sub = Some((la, lo, p.name.clone(), score));
                }
            }
            if let Some((sla, slo, sname, _)) = best_sub {
                self.seed_city(world, pid, &sname, (sla, slo), false);
            } else {
                // Fallback: fertile point ~210 km out on the best bearing.
                for k in 0..8 {
                    let b = (k as f32) * std::f32::consts::FRAC_PI_4;
                    let (sla, slo) = destination(cl, co, b, 210.0);
                    if world.is_land(sla, slo, era)
                        && world.arability_at(sla, slo) >= 0.22
                        && !self.cities.iter().any(|c| great_circle_km(c.lat, c.lon, sla, slo) < 150.0)
                    {
                        self.seed_city(world, pid, &format!("{cname} March"), (sla, slo), false);
                        break;
                    }
                }
            }
        }

        self.awaiting_capital = false;
        self.ensure_relations(DipState::Peace);
        self.lanes_dirty = true;
        self.push_log(
            Some(0),
            format!(
                "Global 64: {name} founded; {} realms rise across Earth!",
                self.polities.len()
            ),
        );
        self.refresh_vision();
        self.sync_peak_stats();
        Ok(())
    }

    /// Headless constructor for `"Global 64"` (used by `soak_sim` and tests):
    /// seeds Paris as polity 0 and 63 global rivals immediately.
    pub fn new_global_64(world: &ContinuumWorld, era: Era, with_player: bool) -> Self {
        let mut c = Self::new(world, era, "Global 64");
        let _ = c.found_global_64_capital(world, 48.86_f32.to_radians(), 2.35_f32.to_radians(), with_player);
        c
    }

    /// Initialize simultaneous blind capital placement for `players` in
    /// Custom Start or Global 64.
    pub fn begin_multiplayer_placement(
        &mut self,
        players: &[(PlayerId, String)],
        min_separation_km: f32,
    ) {
        self.awaiting_capital = true;
        self.observer = false;
        let sep = if min_separation_km.is_finite() && min_separation_km > 0.0 {
            min_separation_km
        } else {
            PLACEMENT_MIN_SEP_KM
        };
        let pins = players
            .iter()
            .map(|(pid, name)| PlacementPin {
                player_id: *pid,
                player_name: name.clone(),
                lat: f32::NAN,
                lon: f32::NAN,
                ready: false,
            })
            .collect();
        self.placement = PlacementState {
            active: true,
            min_separation_km: sep,
            pins,
        };
    }

    /// Submit or update a player's hidden capital pin (snapped to nearby land).
    pub fn submit_placement_pin(
        &mut self,
        world: &ContinuumWorld,
        player_id: PlayerId,
        lat: f32,
        lon: f32,
    ) -> Result<(f32, f32), String> {
        if !self.placement.active || !self.awaiting_capital {
            return Err("Capital placement is not active".into());
        }
        if !lat.is_finite() || !lon.is_finite() {
            return Err("Coordinates must be finite".into());
        }
        let (sla, slo) = world
            .nearest_land_near(lat, lon, self.era, 1)
            .ok_or("Pick a land location")?;
        let pin = self
            .placement
            .pins
            .iter_mut()
            .find(|p| p.player_id == player_id)
            .ok_or("Player is not registered in placement phase")?;
        pin.lat = sla;
        pin.lon = slo;
        pin.ready = false;
        Ok((sla, slo))
    }

    /// Toggle a player's ready state during simultaneous placement; returns
    /// whether every registered player has pinned land and marked ready.
    pub fn set_placement_ready(&mut self, player_id: PlayerId, ready: bool) -> Result<bool, String> {
        if !self.placement.active || !self.awaiting_capital {
            return Err("Capital placement is not active".into());
        }
        let pin = self
            .placement
            .pins
            .iter_mut()
            .find(|p| p.player_id == player_id)
            .ok_or("Player is not registered in placement phase")?;
        if ready && (!pin.lat.is_finite() || !pin.lon.is_finite()) {
            return Err("Place a capital pin on land first".into());
        }
        pin.ready = ready;
        Ok(self.all_placements_ready())
    }

    /// True when placement is active, has at least one player, and all pins are ready.
    pub fn all_placements_ready(&self) -> bool {
        self.placement.active
            && !self.placement.pins.is_empty()
            && self
                .placement
                .pins
                .iter()
                .all(|p| p.ready && p.lat.is_finite() && p.lon.is_finite())
    }

    /// Reveal all blind human pins simultaneously, resolve minimum-separation
    /// collisions deterministically, seed every human realm, and backfill AI rivals.
    pub fn resolve_multiplayer_placements(
        &mut self,
        world: &ContinuumWorld,
    ) -> Result<Vec<(PlayerId, usize)>, String> {
        if !self.placement.active || !self.awaiting_capital {
            return Err("Capital placement is not active".into());
        }
        if self.placement.pins.is_empty() {
            return Err("No players registered for placement".into());
        }
        let mut pins = self.placement.pins.clone();
        pins.sort_by_key(|p| p.player_id);
        if pins.iter().any(|p| !p.lat.is_finite() || !p.lon.is_finite()) {
            return Err("Every player must place a capital pin on land first".into());
        }

        let era = self.era;
        let min_sep = self.placement.min_separation_km.max(150.0);
        let pal = palette();
        let mut color_used = [false; MAX_POLITIES];
        let mut placed_colored: Vec<(f32, f32, [f32; 3])> = Vec::new();
        let mut assignments: Vec<(PlayerId, usize)> = Vec::with_capacity(pins.len());
        let mut used_names: Vec<String> = Vec::new();

        for (idx, pin) in pins.iter().enumerate().take(MAX_POLITIES) {
            let (mut la, mut lo) = world
                .nearest_land_near(pin.lat, pin.lon, era, 1)
                .ok_or("Pick a land location")?;
            let collides = |cand_la: f32, cand_lo: f32, existing: &[(f32, f32, [f32; 3])]| -> bool {
                existing
                    .iter()
                    .any(|&(ela, elo, _)| great_circle_km(ela, elo, cand_la, cand_lo) < min_sep)
            };
            if collides(la, lo, &placed_colored) {
                let mut nudged: Option<(f32, f32, f32)> = None;
                for ring in 0..8 {
                    let dist = min_sep + 60.0 + ring as f32 * 140.0;
                    for step in 0..24 {
                        let b = (step as f32) * std::f32::consts::TAU / 24.0;
                        let (tla, tlo) = destination(la, lo, b, dist);
                        let Some((cla, clo)) = world.nearest_land_near(tla, tlo, era, 1) else {
                            continue;
                        };
                        if collides(cla, clo, &placed_colored) {
                            continue;
                        }
                        let arab = world.arability_at(cla, clo);
                        if nudged.map_or(true, |best| arab > best.2) {
                            nudged = Some((cla, clo, arab));
                        }
                    }
                    if nudged.is_some() {
                        break;
                    }
                }
                if let Some((nla, nlo, _)) = nudged {
                    la = nla;
                    lo = nlo;
                }
            }

            let city_name = world
                .nearest_unused_place(la, lo, PLACE_NAME_RADIUS_KM, |n| {
                    self.name_in_use(n) || used_names.iter().any(|u| u == n)
                })
                .map(|c| c.name.clone())
                .unwrap_or_else(|| format!("Capital {}", idx + 1));
            used_names.push(city_name.clone());

            let col_idx = idx % MAX_POLITIES;
            color_used[col_idx] = true;
            let col = pal[col_idx];
            let realm_name = if pin.player_name.trim().is_empty() {
                format!("Realm of {city_name}")
            } else {
                pin.player_name.trim().to_string()
            };
            let pid = self.add_polity_with_controller(&realm_name, col, Controller::Human(pin.player_id));
            self.seed_city(world, pid, &city_name, (la, lo), true);
            self.seed_army(world, pid, "Royal Guard", (la, lo));
            self.polities[pid].treasury = START_TREASURY + 40.0;
            placed_colored.push((la, lo, col));
            assignments.push((pin.player_id, pid));
        }

        // Backfill AI rivals around the globe (Global 64) or region (Custom Start).
        let target_total = if self.theater == "Global 64" {
            MAX_POLITIES
        } else {
            (assignments.len() + 4).max(6).min(MAX_POLITIES)
        };
        let mut pool: Vec<(f32, f32, String, u8, f32)> = world
            .places
            .iter()
            .filter_map(|p| {
                let (la, lo) = world.nearest_land_near(p.lat_rad, p.lon_rad, era, 1)?;
                let arab = world.arability_at(la, lo);
                if arab < 0.20 || la.to_degrees() < -52.0 || la.to_degrees() > 65.0 {
                    return None;
                }
                Some((la, lo, p.name.clone(), p.pop_rank, arab))
            })
            .collect();

        let global = self.theater == "Global 64";
        let min_spacings: &[f32] = if global { &[620.0, 480.0, 360.0, 260.0] } else { &[560.0, 400.0, 280.0] };
        let mut chosen: Vec<(f32, f32, String)> = Vec::new();
        for &sep in min_spacings {
            while self.polities.len() + chosen.len() < target_total {
                let mut best_idx: Option<usize> = None;
                let mut best_score = f32::NEG_INFINITY;
                for (i, &(la, lo, ref cname, pop, arab)) in pool.iter().enumerate() {
                    if used_names.iter().any(|u| u == cname) {
                        continue;
                    }
                    let min_d = placed_colored
                        .iter()
                        .map(|&(pla, plo, _)| great_circle_km(pla, plo, la, lo))
                        .fold(f32::INFINITY, f32::min);
                    if min_d < sep {
                        continue;
                    }
                    if !global && min_d > 2800.0 {
                        continue;
                    }
                    let score = min_d.min(1400.0) + (pop as f32) * 145.0 + arab * 260.0;
                    if score > best_score {
                        best_score = score;
                        best_idx = Some(i);
                    }
                }
                let Some(idx) = best_idx else { break };
                let (la, lo, cname, _, _) = pool.swap_remove(idx);
                used_names.push(cname.clone());
                chosen.push((la, lo, cname));
                placed_colored.push((la, lo, [0.0; 3]));
            }
            if self.polities.len() + chosen.len() >= target_total {
                break;
            }
        }
        // Trim temporary uncolored placeholders before picking high-contrast colors.
        placed_colored.truncate(assignments.len());
        for (cl, co, cname) in chosen {
            let mut best_c = self.polities.len() % MAX_POLITIES;
            let mut best_dist = -1.0f32;
            for ci in 0..MAX_POLITIES {
                if color_used[ci] {
                    continue;
                }
                let cand = pal[ci];
                let min_rgb = placed_colored
                    .iter()
                    .filter(|&&(pla, plo, _)| great_circle_km(pla, plo, cl, co) < 2800.0)
                    .map(|&(_, _, oc)| {
                        let dr = cand[0] - oc[0];
                        let dg = cand[1] - oc[1];
                        let db = cand[2] - oc[2];
                        dr * dr + dg * dg + db * db
                    })
                    .fold(f32::INFINITY, f32::min);
                if min_rgb > best_dist {
                    best_dist = min_rgb;
                    best_c = ci;
                }
            }
            color_used[best_c] = true;
            let col = pal[best_c];
            placed_colored.push((cl, co, col));
            let pid = self.add_polity_with_controller(&format!("Realm of {cname}"), col, Controller::Ai);
            self.seed_city(world, pid, &cname, (cl, co), true);
            self.seed_army(world, pid, &format!("{cname} Guard"), (cl, co));
        }

        self.awaiting_capital = false;
        self.placement.active = false;
        self.ensure_relations(DipState::Peace);
        self.lanes_dirty = true;
        self.push_log(
            None,
            format!(
                "{} capitals revealed: {} humans and {} AI realms enter the campaign!",
                assignments.len(),
                assignments.len(),
                self.polities.len().saturating_sub(assignments.len())
            ),
        );
        self.refresh_vision();
        self.sync_peak_stats();
        self.record_history_sample();
        Ok(assignments)
    }

    fn add_polity(&mut self, name: &str, color: [f32; 3], is_player: bool) -> usize {
        let controller = if is_player { Controller::Human(LOCAL_PLAYER_ID) } else { Controller::Ai };
        self.add_polity_with_controller(name, color, controller)
    }

    fn add_polity_with_controller(&mut self, name: &str, color: [f32; 3], controller: Controller) -> usize {
        let id = self.polities.len();
        let cooldown = 2.0 + 3.0 * self.rand();
        let is_player = matches!(controller, Controller::Human(_));
        self.polities.push(Polity {
            id,
            is_player,
            controller,
            name: name.to_string(),
            color,
            treasury: START_TREASURY,
            harvest_income: 0.0,
            trade_income: 0.0,
            overland_trade_income: 0.0,
            upkeep: 0.0,
            net_income: 0.0,
            gross_income: 0.0,
            admin_cost: 0.0,
            graft: 0.0,
            land_mass: 0.0,
            sea_mass: 0.0,
            manpower_avail_k: 0.0,
            manpower_max_k: 0.0,
            soldiers_in_arms_k: 0.0,
            sailors_at_sea_k: 0.0,
            casualties_k: 0.0,
            alive: true,
            ai_cooldown: cooldown,
            raised: 0,
            launched: 0,
            disbanded: 0,
            merged: 0,
            scouts_raised: 0,
            tech: TechState::for_start_era(self.era),
            stats: PolityStats::for_start_era(self.era, START_TREASURY),
        });
        id
    }

    fn next_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn rand(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn push_log(&mut self, polity: Option<usize>, text: String) {
        self.log_seq += 1;
        self.log.push(LogEntry {
            day: self.sim_days as f32,
            polity,
            text,
            seq: self.log_seq,
        });
        if self.log.len() > LOG_CAP {
            let drop = self.log.len() - LOG_CAP;
            self.log.drain(0..drop);
        }
    }

    /// Nearest navigable water anchor within [`CITY_PORT_COAST_PX`] of `(lat, lon)`.
    /// Any city founded where this returns `Some` automatically counts as a coastal port.
    pub fn coastal_water_for(&self, world: &ContinuumWorld, lat: f32, lon: f32) -> Option<(f32, f32)> {
        world.nearest_water_near(lat, lon, self.era, CITY_PORT_COAST_PX)
    }

    fn seed_city(&mut self, world: &ContinuumWorld, owner: usize, name: &str, at: (f32, f32), capital: bool) {
        let Some((lat, lon)) = world.nearest_land_near(at.0, at.1, self.era, 3) else { return };
        let id = self.next_id();
        let arability = world.arability_at(lat, lon).max(0.15);
        let size = if capital { CITY_CAPITAL_SEED_SIZE } else { 1.15 };
        let harbour = self
            .coastal_water_for(world, lat, lon)
            .map(|(wl, wo)| Harbour::new(wl, wo));
        if harbour.is_some() {
            self.lanes_dirty = true;
        }
        let mut city = City {
            id,
            owner,
            name: name.to_string(),
            lat,
            lon,
            is_capital: capital,
            arability,
            size,
            local_influence: 0.0,
            siege: 0.0,
            siege_by: None,
            buildings: Vec::new(),
            build_remaining: 0.0,
            build_total: 0.0,
            building_in_progress: None,
            building_queue: Vec::new(),
            harbour,
            basin_wealth: 0.0,
            target_size: size,
            road_trade: 0.0,
            road_transit: 0.0,
            unrest: 0.0,
            native_owner: None,
            revolt_days: 0.0,
            upgrade_paid: Vec::new(),
        };
        city.basin_wealth = city.estimate_initial_basin();
        city.target_size = city_target_size(city.basin_wealth, 1.0, capital, false, false);
        self.cities.push(city);
    }

    /// Seed a coastal harbour settlement from scenario data: if an existing city of `owner`
    /// already sits within ~50 km (e.g. Dublin, Istanbul, Alexandria), attach a Harbour to it
    /// rather than duplicating the site; otherwise seed a coastal City there.
    fn seed_port(&mut self, world: &ContinuumWorld, owner: usize, name: &str, at: (f32, f32)) {
        let Some((wl, wo)) = world.nearest_water_near(at.0, at.1, self.era, 6) else { return };
        let (ll_, lo) = world.nearest_land_near(at.0, at.1, self.era, 2).unwrap_or(at);
        if let Some(existing) = self
            .cities
            .iter_mut()
            .filter(|c| c.owner == owner && great_circle_km(c.lat, c.lon, ll_, lo) <= 50.0)
            .min_by(|a, b| great_circle_km(a.lat, a.lon, ll_, lo).total_cmp(&great_circle_km(b.lat, b.lon, ll_, lo)))
        {
            if existing.harbour.is_none() {
                existing.harbour = Some(Harbour::new(wl, wo));
                self.lanes_dirty = true;
            }
            return;
        }
        let id = self.next_id();
        let arability = world.arability_at(ll_, lo).max(0.15);
        let size = 0.75;
        let mut city = City {
            id,
            owner,
            name: name.to_string(),
            lat: ll_,
            lon: lo,
            is_capital: false,
            arability,
            size,
            local_influence: 0.0,
            siege: 0.0,
            siege_by: None,
            buildings: Vec::new(),
            build_remaining: 0.0,
            build_total: 0.0,
            building_in_progress: None,
            building_queue: Vec::new(),
            harbour: Some(Harbour::new(wl, wo)),
            basin_wealth: 0.0,
            target_size: size,
            road_trade: 0.0,
            road_transit: 0.0,
            unrest: 0.0,
            native_owner: None,
            revolt_days: 0.0,
            upgrade_paid: Vec::new(),
        };
        city.basin_wealth = city.estimate_initial_basin();
        city.target_size = city_target_size(city.basin_wealth, 1.0, false, false, false);
        self.cities.push(city);
        self.lanes_dirty = true;
    }

    fn seed_army(&mut self, world: &ContinuumWorld, owner: usize, name: &str, at: (f32, f32)) {
        let Some((lat, lon)) = world.nearest_land_near(at.0, at.1, self.era, 4) else { return };
        let id = self.next_id();
        self.polities[owner].raised += 1;
        self.armies.push(Army::new(id, owner, name.to_string(), lat, lon, TARGET_ARMY_LEVY_K));
    }

    fn seed_fleet(&mut self, world: &ContinuumWorld, owner: usize, name: &str, at: (f32, f32)) {
        let Some((lat, lon)) = world.nearest_water_near(at.0, at.1, self.era, 6) else { return };
        let id = self.next_id();
        self.polities[owner].launched += 1;
        self.fleets.push(Fleet {
            id,
            owner,
            name: name.to_string(),
            lat,
            lon,
            strength: 100.0,
            waypoints: Vec::new(),
            supply: SupplyStatus::Supplied(1.0),
            in_combat: false,
            pursue: None,
            pursue_repath_cd: 0.0,
            order_cooldown: 0.0,
            order_editable_day: default_editable_day(),
            posture: UnitPosture::Engage,
            vel_km_per_day: 0.0,
            vel_bearing: 0.0,
            auto_pursue_origin: None,
        });
    }

    /// Sequence number of the newest log entry (0 if nothing was logged yet).
    pub fn log_seq(&self) -> u64 {
        self.log_seq
    }

    /// Log entries newer than `seq`, oldest first. Entries already evicted by
    /// the log cap are gone; compare `seq` gaps to detect that.
    pub fn log_since(&self, seq: u64) -> impl Iterator<Item = &LogEntry> {
        self.log.iter().filter(move |e| e.seq > seq)
    }

    /// Rebuild the derived (non-serialized) state after deserializing a save:
    /// snapshot-cell statistics, lane security samples and pathfinding caches.
    pub fn restore_after_load(&mut self, world: &ContinuumWorld) {
        self.snap_cells = build_snap_cells(world);
        self.elev_grid = build_elev_grid(world);
        self.elev_w = world.width;
        self.elev_h = world.height;
        // Phase 0 saves have no demographic grid: every basin starts healthy.
        if self.manpower_health.len() != SNAP_CELLS {
            self.manpower_health = vec![1.0; SNAP_CELLS];
        }
        // Phase 0 armies carried an abstract 0..100 `strength`: 100 = a full corps.
        for a in &mut self.armies {
            if a.men_k < 0.0 {
                let s = a.legacy_strength.take().unwrap_or(100.0);
                a.men_k = (TARGET_ARMY_LEVY_K * s / 100.0).clamp(ARMY_DISSOLVE_K + 0.1, MAX_CORPS_MEN_K);
            }
            if a.target_men_k <= 0.0 {
                a.target_men_k = a.men_k.max(TARGET_ARMY_LEVY_K).min(MAX_CORPS_MEN_K);
            } else {
                a.target_men_k = a.target_men_k.clamp(ARMY_DISSOLVE_K, MAX_CORPS_MEN_K);
            }
            a.legacy_strength = None;
        }
        self.lane_cache.clear();
        let port_sea_comp: HashMap<u32, u32> = self
            .cities
            .iter()
            .filter_map(|c| {
                let (wl, wo) = c.water_pos()?;
                let (wx, wy) = world.latlon_to_px(wl, wo);
                let comp = world.sea_component(wx, wy, self.era);
                (comp != 0).then_some((c.id, comp))
            })
            .collect();
        for lane in &mut self.lanes {
            lane.samples = resample(&lane.waypoints, 60.0);
            if lane.waypoints.len() >= 2 && lane.sea_km > 0.0 {
                if let (Some(&ca), Some(&cb)) = (port_sea_comp.get(&lane.from_port_id), port_sea_comp.get(&lane.to_port_id)) {
                    if ca == cb {
                        let key = (lane.from_port_id.min(lane.to_port_id), lane.from_port_id.max(lane.to_port_id));
                        let mut pts = lane.waypoints.clone();
                        if lane.from_port_id > lane.to_port_id {
                            pts.reverse();
                        }
                        self.lane_cache.insert(key, LaneCacheEntry::Route((pts, lane.sea_km)));
                    }
                }
            }
        }
        // Re-plan the sea-leg graph with this build's rules (older saves carry
        // lanes built with a longer era reach); throughputs carry over.
        self.lanes_dirty = true;
        // Saves written before `seq` existed: renumber so tailing still works.
        if self.log.iter().any(|e| e.seq == 0) {
            let base = self.log_seq.saturating_sub(self.log.len() as u64);
            for (i, e) in self.log.iter_mut().enumerate() {
                e.seq = base + i as u64 + 1;
            }
            self.log_seq = self.log_seq.max(base + self.log.len() as u64);
        }
        // Pre-Phase-4a saves have no diplomacy matrix: default to War so older
        // campaigns keep fighting seamlessly on load.
        if self.relations.len() != self.polities.len() {
            self.relations.clear();
            self.ensure_relations(DipState::War);
        }
        // Pre-tech-tree saves have empty `tech.unlocked` even in later eras: seed
        // from the saved era so loaded campaigns keep their era capabilities.
        let era = self.era;
        if self.start_era.is_none() {
            self.start_era = Some(era);
        }
        for p in &mut self.polities {
            if p.is_player {
                if matches!(p.controller, Controller::Ai) {
                    p.controller = Controller::Human(LOCAL_PLAYER_ID);
                }
            } else {
                p.controller = Controller::Ai;
            }
            if p.tech.unlocked.is_empty() && era != Era::Ancient && p.tech.progress_rp == 0.0 && p.tech.active.is_none() {
                p.tech = TechState::for_start_era(era);
            } else if p.tech.active.is_none() {
                p.tech.active = p.tech.next_default_tech();
            }
            p.tech.backfill_prereqs();
            if p.stats.start_era.is_none() {
                let derived = p.tech.derived_era();
                p.stats.start_era = self.start_era;
                for e in Era::ALL {
                    if e.index() <= derived.index() && p.stats.epoch_days[e.index()].is_none() {
                        p.stats.epoch_days[e.index()] = Some(0.0);
                    }
                }
            }
        }
        if !self.awaiting_capital && !self.polities.is_empty() && !self.polities.iter().any(|p| p.is_player) {
            self.observer = true;
        }
        if self.outcome.is_none() && self.game_over.is_some() {
            if self.observer {
                let alive = self.polities.iter().filter(|p| p.alive).count();
                self.outcome = Some(if alive <= 1 && self.polities.len() > 1 {
                    CampaignOutcome::Victory
                } else {
                    CampaignOutcome::Resigned
                });
            } else {
                let player_alive = self.polities.iter().any(|p| p.is_player && p.alive);
                let rivals_alive = self.polities.iter().any(|p| !p.is_player && p.alive);
                self.outcome = Some(if !player_alive {
                    CampaignOutcome::Defeat
                } else if !rivals_alive && self.polities.len() > 1 {
                    CampaignOutcome::Victory
                } else {
                    CampaignOutcome::Resigned
                });
            }
        }
        if self.history.sample_interval_days < 1.0 {
            self.history.sample_interval_days = INITIAL_HISTORY_INTERVAL_DAYS;
        }
        let min_next = self.sim_days as f32 + self.history.sample_interval_days;
        if self.history.next_sample_day < self.sim_days as f32 {
            self.history.next_sample_day = min_next;
        }
        // Migrate any legacy standalone `ports` from pre-merge saves into coastal cities.
        let legacy_ports = std::mem::take(&mut self.legacy_ports);
        for lp in legacy_ports {
            let harbour = Harbour {
                water_lat: lp.water_lat,
                water_lon: lp.water_lon,
                incoming_lane_feed: lp.incoming_lane_feed,
                blockade: lp.blockade,
                shipyard_cooldown: lp.shipyard_cooldown,
                export_wealth: lp.export_wealth,
                transit_cargo: lp.transit_cargo,
                own_trade: lp.own_trade,
            };
            if let Some(existing) = self
                .cities
                .iter_mut()
                .filter(|c| c.owner == lp.owner && great_circle_km(c.lat, c.lon, lp.land_lat, lp.land_lon) <= 50.0)
                .min_by(|a, b| {
                    great_circle_km(a.lat, a.lon, lp.land_lat, lp.land_lon)
                        .total_cmp(&great_circle_km(b.lat, b.lon, lp.land_lat, lp.land_lon))
                })
            {
                if existing.harbour.is_none() {
                    existing.harbour = Some(harbour);
                }
                for b in lp.buildings {
                    if !existing.buildings.contains(&b) {
                        existing.buildings.push(b);
                    }
                }
            } else {
                let arability = world.arability_at(lp.land_lat, lp.land_lon).max(0.15);
                let mut city = City {
                    id: lp.id,
                    owner: lp.owner,
                    name: lp.name,
                    lat: lp.land_lat,
                    lon: lp.land_lon,
                    is_capital: false,
                    arability,
                    size: 1.0,
                    local_influence: 0.0,
                    siege: lp.siege,
                    siege_by: lp.siege_by,
                    buildings: lp.buildings,
                    build_remaining: lp.build_remaining,
                    build_total: lp.build_total,
                    building_in_progress: lp.building_in_progress,
                    building_queue: Vec::new(),
                    harbour: Some(harbour),
                    basin_wealth: 0.0,
                    target_size: 1.0,
                    road_trade: 0.0,
                    road_transit: 0.0,
                    unrest: 0.0,
                    native_owner: None,
                    revolt_days: 0.0,
                    upgrade_paid: Vec::new(),
                };
                city.basin_wealth = city.estimate_initial_basin();
                city.target_size = city_target_size(city.basin_wealth, 0.45, false, false, false);
                self.cities.push(city);
            }
            self.lanes_dirty = true;
        }
        // Older saves lack `basin_wealth` / `target_size` or coastal `harbour`: seed sensible priors.
        let era_now = self.era;
        for c in &mut self.cities {
            if c.harbour.is_none() {
                if let Some((wl, wo)) = world.nearest_water_near(c.lat, c.lon, era_now, CITY_PORT_COAST_PX) {
                    c.harbour = Some(Harbour::new(wl, wo));
                    self.lanes_dirty = true;
                }
            }
            if c.basin_wealth <= 0.0 {
                c.basin_wealth = c.estimate_initial_basin();
            }
            if c.target_size < CITY_SIZE_MIN {
                c.target_size = city_target_size(
                    c.basin_wealth,
                    c.local_influence.max(0.45),
                    c.is_capital,
                    c.has_building(CityBuilding::Granary),
                    c.has_building(CityBuilding::Market),
                );
            }
        }
        // Rebuild the 1440x720 road/rail raster from saved corridors.
        for r in &mut self.roads {
            r.last_raster_frac = r.built_frac;
        }
        self.rebuild_road_grid(world);
        self.roads_dirty = true;
        // Vision is derived: sight discs now, the fluid base on the next snapshot.
        self.vision_base = vec![0.0; SNAP_CELLS];
        self.vision = vec![0.0; SNAP_CELLS];
        if self.intel_by_polity.len() < self.polities.len() {
            self.intel_by_polity.resize_with(self.polities.len(), Vec::new);
        }
        if let Some(me) = self.live_player() {
            if self.intel_by_polity[me].is_empty() && !self.intel.is_empty() {
                self.intel_by_polity[me] = self.intel.clone();
            }
        }
        self.refresh_vision();
        self.sync_peak_stats();
        if self.history.samples.is_empty() && !self.awaiting_capital && !self.polities.is_empty() {
            self.record_history_sample();
        }
    }

    /// Concluded outcome (`Victory`, `Defeat`, `Resigned`), inferring cleanly on older saves.
    pub fn resolved_outcome(&self) -> Option<CampaignOutcome> {
        if self.outcome.is_some() {
            return self.outcome;
        }
        self.game_over.as_ref().map(|_| {
            if self.observer {
                let alive = self.polities.iter().filter(|p| p.alive).count();
                if alive <= 1 && self.polities.len() > 1 {
                    CampaignOutcome::Victory
                } else {
                    CampaignOutcome::Resigned
                }
            } else {
                let player_alive = self.polities.iter().any(|p| p.is_player && p.alive);
                let rivals_alive = self.polities.iter().any(|p| !p.is_player && p.alive);
                if !player_alive {
                    CampaignOutcome::Defeat
                } else if !rivals_alive && self.polities.len() > 1 {
                    CampaignOutcome::Victory
                } else {
                    CampaignOutcome::Resigned
                }
            }
        })
    }

    /// Voluntarily conclude the active campaign to inspect the end-of-campaign summary.
    pub fn resign(&mut self) {
        if self.game_over.is_some() || self.awaiting_capital {
            return;
        }
        let dur = format_duration(self.sim_days);
        self.outcome = Some(CampaignOutcome::Resigned);
        if self.observer {
            self.game_over = Some(format!("Observation concluded on {dur}."));
            self.push_log(None, format!("Observation concluded ({dur})."));
        } else {
            let pname = self
                .polities
                .iter()
                .find(|p| p.is_player)
                .map_or_else(|| "Your realm".to_string(), |p| p.name.clone());
            self.game_over = Some(format!("{pname} concluded the campaign on {dur}."));
            self.push_log(
                self.polities.iter().position(|p| p.is_player),
                format!("{pname} concludes the campaign ({dur})."),
            );
        }
        self.record_history_sample();
    }

    /// Resign a specific actor polity: in single-player/observer mode this ends
    /// the campaign identically to [`Campaign::resign`]; in a multi-human match
    /// it hands that realm to the AI caretaker without ending the match for
    /// surviving human players.
    pub fn resign_polity(&mut self, actor: usize) {
        if self.game_over.is_some() || self.awaiting_capital {
            return;
        }
        if self.observer || !self.is_multiplayer() {
            self.resign();
            return;
        }
        if let Some(p) = self.polities.get_mut(actor) {
            if p.is_player {
                let pname = p.name.clone();
                p.is_player = false;
                p.controller = Controller::Ai;
                self.push_log(Some(actor), format!("{pname} resigns from the table; AI assumes command."));
                self.record_history_sample();
            }
        }
    }

    /// Update per-polity peak trackers (cities, ports, land/sea mass, armies, fleets, treasury).
    pub fn sync_peak_stats(&mut self) {
        let n = self.polities.len();
        let mut city_counts = vec![0u32; n];
        let mut port_counts = vec![0u32; n];
        let mut fleet_counts = vec![0u32; n];
        let mut soldier_totals = vec![0.0f32; n];
        for c in &self.cities {
            if let Some(x) = city_counts.get_mut(c.owner) {
                *x += 1;
            }
            if c.is_port() {
                if let Some(x) = port_counts.get_mut(c.owner) {
                    *x += 1;
                }
            }
        }
        for f in &self.fleets {
            if let Some(x) = fleet_counts.get_mut(f.owner) {
                *x += 1;
            }
        }
        for a in &self.armies {
            if let Some(x) = soldier_totals.get_mut(a.owner) {
                *x += a.men_k.max(0.0);
            }
        }
        for (pid, p) in self.polities.iter_mut().enumerate() {
            if p.alive {
                p.stats.peak_land_mass = p.stats.peak_land_mass.max(p.land_mass);
                p.stats.peak_sea_mass = p.stats.peak_sea_mass.max(p.sea_mass);
                p.stats.peak_cities = p.stats.peak_cities.max(city_counts[pid]);
                p.stats.peak_ports = p.stats.peak_ports.max(port_counts[pid]);
                p.stats.peak_fleets = p.stats.peak_fleets.max(fleet_counts[pid]);
                p.stats.peak_soldiers_k = p.stats.peak_soldiers_k.max(soldier_totals[pid]);
                p.stats.peak_treasury = p.stats.peak_treasury.max(p.treasury);
                p.stats.peak_net_income = p.stats.peak_net_income.max(p.net_income);
            }
        }
    }

    /// Capture the current state into `self.history`.
    pub fn record_history_sample(&mut self) {
        if self.polities.is_empty() || self.awaiting_capital {
            return;
        }
        self.sync_peak_stats();
        let sample = build_history_sample(self);
        self.history.push_sample(sample);
    }

    // ---- Queries ----------------------------------------------------------

    pub fn is_observer(&self) -> bool {
        self.observer
    }

    pub fn player(&self) -> Option<&Polity> {
        self.polities.iter().find(|p| p.is_player)
    }

    pub fn player_id(&self) -> usize {
        self.polities.iter().position(|p| p.is_player).unwrap_or(0)
    }

    /// Switch into Observer Mode: every polity becomes AI-controlled and full map
    /// visibility opens for the spectator while AIs retain symmetric fog-of-war.
    pub fn set_observer(&mut self) {
        self.observer = true;
        for p in &mut self.polities {
            p.is_player = false;
            p.controller = Controller::Ai;
        }
        self.alerts.clear();
        self.alert_watch = AlertWatch::default();
        self.vision_base.fill(0.0);
        self.refresh_vision();
    }

    /// Reassign which polity is controlled by the single local human player
    /// (clamped to valid polities) and rebuild live vision around the newly selected realm.
    pub fn set_player(&mut self, player_idx: usize) {
        if self.polities.is_empty() {
            return;
        }
        self.observer = false;
        let chosen = if player_idx < self.polities.len() { player_idx } else { 0 };
        for (i, p) in self.polities.iter_mut().enumerate() {
            p.is_player = i == chosen;
            p.controller = if i == chosen {
                Controller::Human(LOCAL_PLAYER_ID)
            } else {
                Controller::Ai
            };
        }
        self.alerts.clear();
        self.alert_watch = AlertWatch::default();
        self.vision_base.fill(0.0);
        self.refresh_vision();
    }

    /// Assign polity `pid` to human participant `player_id` (releasing any prior
    /// polity owned by `player_id` back to AI control).
    pub fn set_human_controller(&mut self, pid: usize, player_id: PlayerId) -> Result<(), String> {
        if pid >= self.polities.len() {
            return Err(format!("Unknown polity {pid}"));
        }
        self.observer = false;
        for p in &mut self.polities {
            if p.controller == Controller::Human(player_id) {
                p.is_player = false;
                p.controller = Controller::Ai;
            }
        }
        let p = &mut self.polities[pid];
        p.is_player = true;
        p.controller = Controller::Human(player_id);
        Ok(())
    }

    /// Hand polity `pid` back to AI control (e.g. AI Caretaker on disconnect).
    pub fn set_ai_controller(&mut self, pid: usize) {
        if let Some(p) = self.polities.get_mut(pid) {
            p.is_player = false;
            p.controller = Controller::Ai;
        }
    }

    /// Whether polity `pid` is commanded by any human participant.
    pub fn is_human_controlled(&self, pid: usize) -> bool {
        self.polities.get(pid).is_some_and(Polity::is_human)
    }

    /// Polity index currently controlled by `player_id`, if any.
    pub fn polity_of_player(&self, player_id: PlayerId) -> Option<usize> {
        self.polities
            .iter()
            .position(|p| p.controller == Controller::Human(player_id))
    }

    /// All `(polity_id, player_id)` pairs currently commanded by human participants.
    pub fn human_polities(&self) -> Vec<(usize, PlayerId)> {
        self.polities
            .iter()
            .enumerate()
            .filter_map(|(i, p)| match p.controller {
                Controller::Human(pid) => Some((i, pid)),
                Controller::Ai if p.is_player => Some((i, LOCAL_PLAYER_ID)),
                Controller::Ai => None,
            })
            .collect()
    }

    /// Number of human-controlled polities (alive or fallen).
    pub fn human_count(&self) -> usize {
        self.polities.iter().filter(|p| p.is_human()).count()
    }

    /// True when two or more polities are controlled by distinct human players.
    pub fn is_multiplayer(&self) -> bool {
        self.human_count() > 1
    }

    pub fn polity_name(&self, pid: usize) -> &str {
        self.polities.get(pid).map_or("?", |p| p.name.as_str())
    }

    pub fn army(&self, id: u32) -> Option<&Army> {
        self.armies.iter().find(|a| a.id == id)
    }

    pub fn fleet(&self, id: u32) -> Option<&Fleet> {
        self.fleets.iter().find(|f| f.id == id)
    }

    pub fn scout(&self, id: u32) -> Option<&Scout> {
        self.scouts.iter().find(|s| s.id == id)
    }

    pub fn city(&self, id: u32) -> Option<&City> {
        self.cities.iter().find(|c| c.id == id)
    }

    pub fn port_cities(&self) -> impl Iterator<Item = &City> {
        self.cities.iter().filter(|c| c.is_port())
    }

    // ---- Technology, Organic Era Evolution & Per-Polity GPU Params --------

    /// Effective simulation modifiers derived from `pid`'s unlocked technologies.
    pub fn polity_effects(&self, pid: usize) -> PolityTechEffects {
        self.polities
            .get(pid)
            .map_or_else(PolityTechEffects::ancient_base, |p| p.tech.effects())
    }

    /// Organic epoch reached by polity `pid` through its technology tree.
    pub fn polity_era(&self, pid: usize) -> Era {
        self.polities
            .get(pid)
            .map_or(self.era, |p| p.tech.derived_era())
    }

    /// Daily research points `(base, universities, patronage)` for polity `pid`.
    pub fn polity_research_rate(&self, pid: usize) -> (f32, f32, f32) {
        let Some(p) = self.polities.get(pid) else {
            return (0.0, 0.0, 0.0);
        };
        if !p.alive {
            return (0.0, 0.0, 0.0);
        }
        let eff = p.tech.effects();
        let base = BASE_RESEARCH_RP_PER_DAY;
        let mut uni_outputs: Vec<f32> = self
            .cities
            .iter()
            .filter(|c| c.owner == pid)
            .map(|c| c.university_rp(eff.university_rp))
            .filter(|&rp| rp > 0.0)
            .collect();
        uni_outputs.sort_by(|a, b| b.total_cmp(a));
        let unis: f32 = uni_outputs
            .into_iter()
            .enumerate()
            .map(|(rank, rp)| rp * UNIVERSITY_DIMINISHING_FACTOR.powi(rank as i32))
            .sum();
        let patronage = if p.treasury > 0.0 { p.tech.funding.bonus_rp_per_day() } else { 0.0 };
        (base, unis, patronage)
    }

    /// Select which technology polity `pid` is actively researching.
    pub fn set_active_tech(&mut self, pid: usize, tech: TechId) -> Result<String, String> {
        let p = self.polities.get_mut(pid).ok_or("No such polity")?;
        if !p.alive {
            return Err("Realm has fallen".into());
        }
        if p.tech.has(tech) {
            return Err(format!("{} is already researched", tech.label()));
        }
        if !p.tech.can_research(tech) {
            let need = tech.prereq().map_or("prerequisite", TechId::label);
            return Err(format!("Requires {} first", need));
        }
        p.tech.active = Some(tech);
        Ok(format!("Researching {}", tech.label()))
    }

    /// Set daily treasury patronage toward research (`0g`, `1.5g`, `3.0g`, or `6.0g/d`).
    pub fn set_research_funding(&mut self, pid: usize, funding: ResearchFunding) {
        if let Some(p) = self.polities.get_mut(pid) {
            p.tech.funding = funding;
        }
    }

    /// Advance research for every living polity; unlock completed techs and evolve epochs.
    fn step_research(&mut self, dt: f32) {
        let n = self.polities.len();
        let mut uni_rp_each = [0.0f32; MAX_POLITIES];
        for (pid, p) in self.polities.iter().enumerate().take(MAX_POLITIES) {
            if p.alive {
                uni_rp_each[pid] = p.tech.effects().university_rp;
            }
        }
        let mut uni_outputs: Vec<Vec<f32>> = vec![Vec::new(); n];
        for c in &self.cities {
            if c.owner < n && self.polities[c.owner].alive && !c.is_under_construction() && c.has_building(CityBuilding::University) {
                let urp = if c.owner < MAX_POLITIES {
                    uni_rp_each[c.owner]
                } else {
                    self.polities[c.owner].tech.effects().university_rp
                };
                let rp = c.university_rp(urp);
                if rp > 0.0 {
                    uni_outputs[c.owner].push(rp);
                }
            }
        }
        let mut completed: Vec<(usize, TechId, Era, Era)> = Vec::new();
        for pid in 0..n {
            if !self.polities[pid].alive {
                continue;
            }
            let unis: f32 = if uni_outputs[pid].is_empty() {
                0.0
            } else {
                uni_outputs[pid].sort_by(|a, b| b.total_cmp(a));
                uni_outputs[pid]
                    .iter()
                    .enumerate()
                    .map(|(rank, &rp)| rp * UNIVERSITY_DIMINISHING_FACTOR.powi(rank as i32))
                    .sum()
            };
            let p = &mut self.polities[pid];
            let patronage = if p.treasury > 0.0 { p.tech.funding.bonus_rp_per_day() } else { 0.0 };
            let rate = BASE_RESEARCH_RP_PER_DAY + unis + patronage;
            p.tech.rp_per_day = rate;
            if p.tech.active.is_none() || p.tech.active.is_some_and(|t| !p.tech.can_research(t)) {
                p.tech.active = p.tech.next_default_tech();
            }
            let Some(active) = p.tech.active else { continue };
            p.tech.progress_rp += rate * dt;
            let cost = active.cost_rp();
            if p.tech.progress_rp >= cost {
                let old_era = p.tech.derived_era();
                p.tech.progress_rp -= cost;
                p.tech.unlocked.push(active);
                p.tech.active = p.tech.next_default_tech();
                let new_era = p.tech.derived_era();
                completed.push((pid, active, old_era, new_era));
            }
        }
        let mut any_maritime = false;
        let mut highest_era = self.era;
        for (pid, tech, old_era, new_era) in completed {
            let nm = self.polity_name(pid).to_string();
            self.push_log(Some(pid), format!("{nm} unlocks {}! ({})", tech.label(), tech.summary()));
            if new_era.index() > old_era.index() {
                let day = self.sim_days as f32;
                self.polities[pid].stats.record_epoch(new_era, day);
                self.history.push_milestone(
                    day,
                    pid,
                    MilestoneKind::EpochAdvance,
                    format!("{nm} entered the {} era", new_era.short_label()),
                );
                self.push_log(Some(pid), format!("{nm} entered the {} era!", new_era.short_label()));
            }
            if new_era.index() > highest_era.index() {
                highest_era = new_era;
            }
            if matches!(tech, TechId::Cartography | TechId::Steamships | TechId::BlueWater) {
                any_maritime = true;
            }
        }
        if highest_era.index() > self.era.index() {
            self.era = highest_era;
            self.lane_cache.clear();
            any_maritime = true;
        }
        if any_maritime {
            self.lanes_dirty = true;
        }
    }

    /// Build per-polity GPU PDE parameters reflecting each realm's own technology.
    pub fn gpu_sim_params(&self, dt_days: f32) -> GpuSimParams {
        let mut params = GpuSimParams::from_era(self.era, dt_days);
        let base_sea_coast = Era::Ancient.params().sea_coastal_diff;
        let base_sea_ocean = Era::Ancient.params().sea_ocean_diff;
        let mut max_diff = 0.0f32;
        let mut any_sea_ice = false;
        // Use the Ancient baseline sea diffusivities and let each polity's `polity_sea_scale`
        // scale coastal & ocean projection cleanly per realm!
        params.sea_coastal_diff = base_sea_coast;
        params.sea_ocean_diff = base_sea_ocean.max(0.65);
        for pid in 0..MAX_POLITIES {
            if let Some(p) = self.polities.get(pid) {
                let eff = p.tech.effects();
                params.polity_land_diff[pid] = eff.land_diff_rate;
                params.polity_land_decay[pid] = eff.land_decay;
                params.polity_sea_scale[pid] = eff.sea_diff_scale;
                params.polity_sea_decay[pid] = eff.sea_decay;
                max_diff = max_diff.max(eff.land_diff_rate);
                any_sea_ice |= eff.sea_ice_passable;
            } else {
                let base = PolityTechEffects::ancient_base();
                params.polity_land_diff[pid] = base.land_diff_rate;
                params.polity_land_decay[pid] = base.land_decay;
                params.polity_sea_scale[pid] = base.sea_diff_scale;
                params.polity_sea_decay[pid] = base.sea_decay;
            }
        }
        params.land_diff = max_diff.max(0.7);
        params.sea_ice_diff = if any_sea_ice { 0.25 * params.sea_ocean_diff } else { 0.0 };
        params
    }

    /// Safe GPU PDE substep cap for the most advanced polity's land diffusion rate.
    pub fn max_gpu_substep_days(&self) -> f32 {
        let max_diff = self
            .polities
            .iter()
            .filter(|p| p.alive)
            .map(|p| p.tech.effects().land_diff_rate)
            .fold(Era::Ancient.params().land_diff_rate, f32::max);
        GpuSimParams::max_substep_days_for_diff(max_diff)
    }

    // ---- City & Harbour Upgrades (with Build Queue) -----------------------

    pub fn can_build_city_upgrade(&self, pid: usize, city_id: u32, b: CityBuilding) -> Result<f32, String> {
        let p = self.polities.get(pid).ok_or("No such polity")?;
        if !p.alive {
            return Err("Your realm has fallen".into());
        }
        let c = self.city(city_id).ok_or("No such city")?;
        if c.owner != pid {
            return Err("You do not control this city".into());
        }
        if c.is_under_construction() {
            return Err(format!("Finish founding {} first ({:.0} d left)", c.name, c.build_remaining.ceil()));
        }
        if c.siege > 0.0 {
            return Err("Cannot build while under siege".into());
        }
        if b.requires_port() && !c.is_port() {
            return Err("Requires a coastal port city".into());
        }
        if c.has_building(b) {
            return Err(format!("{} already built here", b.label()));
        }
        if c.is_building(b) {
            return Err(format!("{} already under construction here", b.label()));
        }
        if c.is_queued(b) {
            return Err(format!("{} already queued here", b.label()));
        }
        if c.is_restless() {
            return Err(format!("{} is too restless to build ({:.0}% unrest)", c.name, c.unrest * 100.0));
        }
        let min_size = b.min_city_size();
        if c.size + 1e-4 < min_size {
            let need = b.min_tier_label().unwrap_or("larger settlement");
            return Err(format!(
                "Requires {need} size {min_size:.2}+ (currently {:.2} {})",
                c.size,
                c.tier_label()
            ));
        }
        if let Some(req_b) = b.requires_building() {
            if !c.has_or_queued(req_b) {
                return Err(format!("Build or queue {} here first", req_b.label()));
            }
        }
        if let Some(req_t) = b.required_tech() {
            if !p.tech.has(req_t) {
                return Err(format!("Requires {} technology", req_t.label()));
            }
        }
        let extra = p.tech.effects().extra_slots;
        if b.takes_slot() && !c.has_free_slot(extra) {
            return Err(format!(
                "No free building slot ({}/{} used): grow {} or demolish something",
                c.used_slots(),
                c.building_slots(extra),
                c.name
            ));
        }
        let cost = self.upgrade_price(pid, b);
        if p.treasury < cost {
            return Err(format!("Needs {cost:.0}g (have {:.0}g)", p.treasury));
        }
        Ok(cost)
    }

    /// Start building `b` immediately if idle, or append it to the city's construction queue.
    pub fn build_city_upgrade(&mut self, pid: usize, city_id: u32, b: CityBuilding) -> Result<String, String> {
        let cost = self.can_build_city_upgrade(pid, city_id, b)?;
        let days = b.build_days();
        self.polities[pid].treasury -= cost;
        let (cname, queued_pos) = {
            let c = self.cities.iter_mut().find(|c| c.id == city_id).unwrap();
            c.note_paid(b, cost);
            if c.building_in_progress.is_none() {
                c.building_in_progress = Some(Construction::new(b, days));
                (c.name.clone(), None)
            } else {
                c.building_queue.push(b);
                (c.name.clone(), Some(c.building_queue.len()))
            }
        };
        let pn = self.polity_name(pid).to_string();
        if let Some(pos) = queued_pos {
            self.push_log(Some(pid), format!("{pn} queues a {} in {cname} (#{pos}, {days:.0} d).", b.label()));
            Ok(format!("Queued {} in {cname} (#{pos})", b.label()))
        } else {
            self.push_log(Some(pid), format!("{pn} begins building a {} in {cname} ({days:.0} d).", b.label()));
            Ok(format!("Building {} in {cname} ({days:.0} d)", b.label()))
        }
    }

    /// Cancel an active city upgrade construction, refunding 50% of remaining work,
    /// removing & refunding (100%) any queued dependent upgrades, and starting the next queued item.
    pub fn cancel_city_upgrade(&mut self, pid: usize, city_id: u32) -> Result<String, String> {
        let c = self.city(city_id).ok_or("No such city")?;
        if c.owner != pid {
            return Err("You do not control this city".into());
        }
        if c.siege > 0.0 {
            return Err("Cannot cancel while under siege".into());
        }
        let proj = c.building_in_progress.ok_or("No active construction here")?;
        let mut refund = (c.paid_for(proj.item) * 0.5 * (1.0 - proj.progress())).round();
        let (cname, promoted) = {
            let c = self.cities.iter_mut().find(|c| c.id == city_id).unwrap();
            c.take_paid(proj.item);
            c.building_in_progress = None;
            // Drop any queued upgrade whose prerequisite was the cancelled project (100% refund).
            let mut i = 0;
            while i < c.building_queue.len() {
                let qb = c.building_queue[i];
                if qb.requires_building() == Some(proj.item) && !c.has_building(proj.item) {
                    refund += c.take_paid(qb).round();
                    c.building_queue.remove(i);
                } else {
                    i += 1;
                }
            }
            let next = if !c.building_queue.is_empty() {
                let nb = c.building_queue.remove(0);
                c.building_in_progress = Some(Construction::new(nb, nb.build_days()));
                Some(nb)
            } else {
                None
            };
            (c.name.clone(), next)
        };
        self.polities[pid].treasury += refund;
        self.push_log(
            Some(pid),
            format!(
                "{} cancels {} in {cname} (+{refund:.0}g refunded).",
                self.polity_name(pid),
                proj.item.label()
            ),
        );
        if let Some(nb) = promoted {
            Ok(format!("Cancelled {} (+{refund:.0}g) • Started {}", proj.item.label(), nb.label()))
        } else {
            Ok(format!("Cancelled {} (+{refund:.0}g)", proj.item.label()))
        }
    }

    /// Remove a queued (not yet started) upgrade at `queue_idx`, refunding 100% of its cost
    /// (plus 100% of any later queued upgrade that depended on it).
    pub fn cancel_queued_city_upgrade(&mut self, pid: usize, city_id: u32, queue_idx: usize) -> Result<String, String> {
        let c = self.city(city_id).ok_or("No such city")?;
        if c.owner != pid {
            return Err("You do not control this city".into());
        }
        let removed = *c.building_queue.get(queue_idx).ok_or("Invalid queue slot")?;
        let mut refund = c.paid_for(removed).round();
        let cname = {
            let c = self.cities.iter_mut().find(|c| c.id == city_id).unwrap();
            c.take_paid(removed);
            c.building_queue.remove(queue_idx);
            let mut i = 0;
            while i < c.building_queue.len() {
                let qb = c.building_queue[i];
                if qb.requires_building() == Some(removed) && !c.has_or_building(removed) {
                    refund += c.take_paid(qb).round();
                    c.building_queue.remove(i);
                } else {
                    i += 1;
                }
            }
            c.name.clone()
        };
        self.polities[pid].treasury += refund;
        Ok(format!("Unqueued {} in {cname} (+{refund:.0}g)", removed.label()))
    }

    // ---- City-to-City Roads & Railways ------------------------------------

    /// `(owner, land_lat, land_lon, name)` for a land site endpoint.
    pub fn site_info(&self, site: SiteRef) -> Option<(usize, f32, f32, String)> {
        match site {
            SiteRef::City(id) => self.city(id).map(|c| (c.owner, c.lat, c.lon, c.name.clone())),
        }
    }

    /// Whether a City site is still under initial founding construction.
    pub fn site_under_construction(&self, site: SiteRef) -> bool {
        match site {
            SiteRef::City(id) => self.city(id).is_some_and(|c| c.is_under_construction()),
        }
    }

    fn site_siege(&self, site: SiteRef) -> f32 {
        match site {
            SiteRef::City(id) => self.city(id).map_or(0.0, |c| c.siege),
        }
    }

    /// Validate laying or upgrading a road/railway between two non-hostile sites
    /// (at least one owned by `pid`; the other may be domestic, allied, or peaceful).
    /// Returns `(gold_cost, length_km, is_upgrade, waypoints)` with `waypoints` ordered
    /// outward from `pid`'s origin site toward the destination.
    pub fn can_build_road(
        &self,
        world: &ContinuumWorld,
        pid: usize,
        from: SiteRef,
        to: SiteRef,
        tier: RoadTier,
    ) -> Result<(f32, f32, bool, Vec<(f32, f32)>), String> {
        if from == to {
            return Err("Pick two different sites".into());
        }
        let p = self.polities.get(pid).ok_or("No such polity")?;
        if !p.alive {
            return Err("Your realm has fallen".into());
        }
        let req = tier.required_tech();
        if !p.tech.has(req) {
            return Err(format!("Requires {} technology", req.label()));
        }
        let (o1, la1, lo1, _) = self.site_info(from).ok_or("Origin site missing")?;
        let (o2, la2, lo2, _) = self.site_info(to).ok_or("Destination site missing")?;
        if (o1 != pid && o2 != pid) || self.are_at_war(pid, o1) || self.are_at_war(pid, o2) {
            return Err("Connect one of your own sites to a friendly, allied, or peaceful site".into());
        }
        if self.site_under_construction(from) || self.site_under_construction(to) {
            return Err("Finish constructing both sites first".into());
        }
        // Always orient construction from `pid`'s own site outward toward the destination.
        let (start_site, end_site, (sla, slo), (ela, elo)) = if o1 == pid {
            (from, to, (la1, lo1), (la2, lo2))
        } else {
            (to, from, (la2, lo2), (la1, lo1))
        };
        if self.site_siege(start_site) > 0.0 {
            return Err("Cannot begin construction while origin is under siege".into());
        }
        let existing = self.roads.iter().find(|r| r.connects(start_site, end_site));
        if let Some(ex) = existing {
            if !ex.is_complete() {
                return Err(format!(
                    "{} already under construction ({:.0}%)",
                    ex.tier.label(),
                    ex.built_frac * 100.0
                ));
            }
            if ex.tier >= tier {
                return Err(format!("{} already links these sites", ex.tier.label()));
            }
            let upgrade_cost = (tier.build_cost(ex.length_km) - ex.tier.build_cost(ex.length_km) * 0.65).max(25.0).round();
            if p.treasury < upgrade_cost {
                return Err(format!("Needs {upgrade_cost:.0}g to upgrade (have {:.0}g)", p.treasury));
            }
            let mut wps = ex.waypoints.clone();
            if ex.from != start_site {
                wps.reverse();
            }
            return Ok((upgrade_cost, ex.length_km, true, wps));
        }
        let straight_km = great_circle_km(sla, slo, ela, elo);
        if straight_km > tier.max_length_km() {
            return Err(format!("Too far ({straight_km:.0} km; max {:.0} km)", tier.max_length_km()));
        }
        let wps = find_land_path(world, self.era, (sla, slo), (ela, elo)).ok_or("No overland path between these sites")?;
        let length_km = crate::pathfind::polyline_km(&wps);
        if length_km > tier.max_length_km() * 1.35 {
            return Err(format!("Overland route too long ({length_km:.0} km)"));
        }
        let cost = tier.build_cost(length_km);
        if p.treasury < cost {
            return Err(format!("Needs {cost:.0}g (have {:.0}g)", p.treasury));
        }
        Ok((cost, length_km, false, wps))
    }

    /// Begin laying or upgrading a Stone Highway / Railway growing outward from `pid`'s site toward the destination.
    pub fn build_road(
        &mut self,
        world: &ContinuumWorld,
        pid: usize,
        from: SiteRef,
        to: SiteRef,
        tier: RoadTier,
    ) -> Result<String, String> {
        let (cost, length_km, is_upgrade, wps) = self.can_build_road(world, pid, from, to, tier)?;
        let o1 = self.site_info(from).map(|x| x.0);
        let (start_site, end_site) = if o1 == Some(pid) { (from, to) } else { (to, from) };
        let n1 = self.site_info(start_site).map_or_else(|| "?".into(), |x| x.3);
        let n2 = self.site_info(end_site).map_or_else(|| "?".into(), |x| x.3);
        let days = if is_upgrade { tier.upgrade_days(length_km) } else { tier.build_days(length_km) };
        self.polities[pid].treasury -= cost;
        if is_upgrade {
            if let Some(r) = self.roads.iter_mut().find(|r| r.connects(start_site, end_site)) {
                let old_tier = r.tier;
                r.from = start_site;
                r.to = end_site;
                r.waypoints = wps;
                r.base_tier = Some(old_tier);
                r.tier = tier;
                r.owner = pid;
                r.built_frac = 0.0;
                r.build_total_days = days;
                r.build_stalled = false;
                r.last_raster_frac = 0.0;
            }
        } else {
            let id = self.next_id();
            self.roads.push(Road {
                id,
                owner: pid,
                from: start_site,
                to: end_site,
                tier,
                waypoints: wps,
                length_km,
                throughput: 1.0,
                built_frac: 0.0,
                build_total_days: days,
                base_tier: None,
                build_stalled: false,
                last_raster_frac: 0.0,
                cargo_value: 0.0,
                trunk_count: 0,
                samples_60km: Vec::new(),
            });
        }
        self.rebuild_road_grid(world);
        self.roads_dirty = true;
        let pn = self.polity_name(pid).to_string();
        let verb = if is_upgrade { "begins upgrading to a" } else { "begins laying a" };
        self.push_log(
            Some(pid),
            format!("{pn} {verb} {} from {n1} toward {n2} ({length_km:.0} km, {days:.0} d).", tier.label()),
        );
        Ok(format!("Building {}: {n1} -> {n2} ({days:.0} d)", tier.label()))
    }

    /// Cancel an unfinished road or railway construction, refunding 50% of remaining work.
    pub fn cancel_road_construction(&mut self, world: &ContinuumWorld, pid: usize, road_id: u32) -> Result<String, String> {
        let idx = self.roads.iter().position(|r| r.id == road_id).ok_or("No such road")?;
        let r = &self.roads[idx];
        if r.owner != pid {
            return Err("You do not own this construction".into());
        }
        if r.is_complete() {
            return Err("Corridor is already complete".into());
        }
        let cost_basis = if let Some(base) = r.base_tier {
            (r.tier.build_cost(r.length_km) - base.build_cost(r.length_km) * 0.65).max(25.0).round()
        } else {
            r.tier.build_cost(r.length_km)
        };
        let refund = (cost_basis * 0.5 * (1.0 - r.built_frac).max(0.0)).round();
        let lbl = r.tier.label();
        let n1 = self.site_info(r.from).map_or_else(|| "?".into(), |x| x.3);
        let n2 = self.site_info(r.to).map_or_else(|| "?".into(), |x| x.3);
        if let Some(base) = r.base_tier {
            let rm = &mut self.roads[idx];
            rm.tier = base;
            rm.base_tier = None;
            rm.built_frac = 1.0;
            rm.build_total_days = 0.0;
            rm.build_stalled = false;
            rm.last_raster_frac = 1.0;
        } else {
            self.roads.remove(idx);
        }
        self.polities[pid].treasury += refund;
        self.rebuild_road_grid(world);
        self.roads_dirty = true;
        self.push_log(
            Some(pid),
            format!("{} cancels {lbl} construction ({n1} -> {n2}, +{refund:.0}g).", self.polity_name(pid)),
        );
        Ok(format!("Cancelled {lbl} (+{refund:.0}g)"))
    }

    /// Economic base of a City (including harbour commerce if coastal) for overland road/rail trade pricing.
    fn city_overland_wealth_fast(c: &City, basin_override: Option<f32>) -> f32 {
        if c.is_under_construction() {
            return 0.0;
        }
        let basin = basin_override
            .unwrap_or_else(|| if c.basin_wealth > 0.0 { c.basin_wealth } else { c.estimate_initial_basin() });
        let mut bmult = 1.0f32;
        if c.has_building(CityBuilding::Market) {
            bmult *= 1.35;
        }
        if c.has_building(CityBuilding::Granary) {
            bmult *= 1.12;
        }
        if c.has_building(CityBuilding::CustomHouse) {
            bmult *= 1.20;
        }
        let size_fac = (0.45 + 0.35 * c.size).min(1.5);
        let harbour_bonus = c.harbour.as_ref().map_or(0.0, |h| {
            h.export_wealth * 0.30 + h.own_trade * 0.35 + h.transit_cargo * 0.15
        });
        (basin.max(0.0) * bmult * size_fac + harbour_bonus).max(0.0)
    }

    fn site_overland_wealth(&self, site: SiteRef, city_land_basin: Option<&[f32]>) -> f32 {
        match site {
            SiteRef::City(id) => {
                let Some((idx, c)) = self.cities.iter().enumerate().find(|(_, c)| c.id == id) else {
                    return 0.0;
                };
                Self::city_overland_wealth_fast(c, city_land_basin.and_then(|lb| lb.get(idx).copied()))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate_road_trade_delta_fast(
        &self,
        pid: usize,
        o1: usize,
        la1: f32,
        wa: f32,
        o2: usize,
        la2: f32,
        wb: f32,
        span: f32,
        tier: RoadTier,
        est_km: f32,
        is_upgrade: bool,
    ) -> f32 {
        if self.are_at_war(o1, o2) || span < OVERLAND_MIN_SPAN_KM || wa < OVERLAND_MIN_WEALTH || wb < OVERLAND_MIN_WEALTH {
            return 0.0;
        }
        let dip_mult = if o1 == o2 {
            1.0
        } else if self.is_friendly(o1, o2) {
            1.15
        } else {
            0.85
        };
        let split = if o1 == o2 && o1 == pid { 1.0 } else { 0.5 };
        let lat_diff = (la1 - la2).abs().to_degrees();
        let climate = 1.0 + 0.40 * (lat_diff / 22.0).min(1.0) + 0.30 * (est_km / 1800.0).min(1.0);
        let can_rail = self.polities.get(o1).is_some_and(|p| p.tech.has(TechId::Railways))
            || self.polities.get(o2).is_some_and(|p| p.tech.has(TechId::Railways));
        let eval_tier = |t: RoadTier| -> f32 {
            let rail_eff = if t == RoadTier::Rail && can_rail { 1.0 } else { 0.0 };
            let reach_km = OVERLAND_ROAD_REACH_KM + (OVERLAND_RAIL_REACH_KM - OVERLAND_ROAD_REACH_KM) * rail_eff;
            let decay = 1.0 / (1.0 + (est_km / (1.35 * reach_km)).powf(1.4));
            let tier_mult = 1.0 + 0.85 * rail_eff;
            let reach = climate * decay * tier_mult * dip_mult;
            let fill_a = (wb.min(wa) / wa.max(1e-6)) * reach;
            let fill_b = (wa.min(wb) / wb.max(1e-6)) * reach;
            let share_a = OVERLAND_TRADE_SHARE * wa * (fill_a / OVERLAND_SATURATION).min(1.0);
            let share_b = OVERLAND_TRADE_SHARE * wb * (fill_b / OVERLAND_SATURATION).min(1.0);
            let rail_cap = 1.0 + 0.65 * rail_eff;
            (share_a + share_b) * rail_cap * dip_mult * split
        };
        let new_val = eval_tier(tier);
        if is_upgrade {
            (new_val - eval_tier(RoadTier::Road)).max(0.0)
        } else {
            new_val
        }
    }

    /// Quick estimate of daily overland trade revenue (`pid`'s share, gold/day) earned by a
    /// direct road/rail link `(from, to)` at `tier` (or the incremental gain when upgrading).
    pub fn estimate_road_trade_delta(
        &self,
        pid: usize,
        from: SiteRef,
        to: SiteRef,
        tier: RoadTier,
        est_km: f32,
        is_upgrade: bool,
    ) -> f32 {
        let Some((o1, la1, lo1, _)) = self.site_info(from) else { return 0.0 };
        let Some((o2, la2, lo2, _)) = self.site_info(to) else { return 0.0 };
        let span = great_circle_km(la1, lo1, la2, lo2);
        let wa = self.site_overland_wealth(from, None);
        let wb = self.site_overland_wealth(to, None);
        self.estimate_road_trade_delta_fast(pid, o1, la1, wa, o2, la2, wb, span, tier, est_km, is_upgrade)
    }

    /// Nearby sites eligible for a new/upgraded road from `from`:
    /// `(to, name, approx_cost, straight_km, is_upgrade, est_trade_delta)`.
    pub fn road_candidates_from(
        &self,
        world: &ContinuumWorld,
        pid: usize,
        from: SiteRef,
        tier: RoadTier,
    ) -> Vec<(SiteRef, String, f32, f32, bool, f32)> {
        if self.site_under_construction(from) {
            return Vec::new();
        }
        let Some((o1, la1, lo1, _)) = self.site_info(from) else { return Vec::new() };
        if self.are_at_war(pid, o1) {
            return Vec::new();
        }
        let (sx, sy) = world.latlon_to_px(la1, lo1);
        let c1 = world.land_component(sx, sy, self.era);
        let max_km = tier.max_length_km();
        let mut cands: Vec<(SiteRef, String, f32, f32, bool, f32)> = Vec::new();
        let mut consider = |to: SiteRef, o2: usize, la2: f32, lo2: f32, name: &str| {
            if to == from || (o1 != pid && o2 != pid) || self.are_at_war(pid, o2) {
                return;
            }
            let d = great_circle_km(la1, lo1, la2, lo2);
            if d < 55.0 || d > max_km {
                return;
            }
            let (gx, gy) = world.latlon_to_px(la2, lo2);
            if world.land_component(gx, gy, self.era) != c1 {
                return;
            }
            let label = if o2 != pid {
                format!("{name} ({})", self.polity_name(o2))
            } else {
                name.to_string()
            };
            if let Some(ex) = self.roads.iter().find(|r| r.connects(from, to)) {
                if !ex.is_complete() || ex.tier >= tier {
                    return;
                }
                let upg = (tier.build_cost(ex.length_km) - ex.tier.build_cost(ex.length_km) * 0.65).max(25.0).round();
                let est_tr = self.estimate_road_trade_delta(pid, from, to, tier, ex.length_km, true);
                cands.push((to, label, upg, ex.length_km, true, est_tr));
            } else {
                // Estimate ~1.12x overland detour factor for quick preview.
                let est_km = d * 1.12;
                let est_tr = self.estimate_road_trade_delta(pid, from, to, tier, est_km, false);
                cands.push((to, label, tier.build_cost(est_km), d, false, est_tr));
            }
        };
        for c in self.cities.iter().filter(|c| !c.is_under_construction()) {
            consider(SiteRef::City(c.id), c.owner, c.lat, c.lon, &c.name);
        }
        cands.sort_by(|a, b| a.3.total_cmp(&b.3));
        cands
    }

    /// Rasterize a single polyline into `self.road_grid`, returning the touched
    /// inclusive bounding box `[x0, y0, x1, y1]` (if any pixel changed).
    fn rasterize_poly_into_grid(grid: &mut [u8], world: &ContinuumWorld, wps: &[(f32, f32)], val: u8) -> Option<[usize; 4]> {
        let mut rect: Option<[usize; 4]> = None;
        for win in wps.windows(2) {
            let (a, b) = (win[0], win[1]);
            let dist = great_circle_km(a.0, a.1, b.0, b.1);
            let steps = ((dist / 12.0).ceil() as usize).max(1);
            let mut dlon = b.1 - a.1;
            if dlon > std::f32::consts::PI {
                dlon -= std::f32::consts::TAU;
            } else if dlon < -std::f32::consts::PI {
                dlon += std::f32::consts::TAU;
            }
            for s in 0..=steps {
                let t = s as f32 / steps as f32;
                let lat = a.0 + (b.0 - a.0) * t;
                let lon = a.1 + dlon * t;
                let (cx, cy) = world.latlon_to_px(lat, lon);
                for dy in -1i32..=1 {
                    let ny = cy as i32 + dy;
                    if ny < 0 || ny >= SIM_H as i32 {
                        continue;
                    }
                    let ny_u = ny as usize;
                    for dx in -1i32..=1 {
                        let nx = (cx as i32 + dx).rem_euclid(SIM_W as i32) as usize;
                        let idx = ny_u * SIM_W + nx;
                        if grid[idx] < val {
                            grid[idx] = val;
                            rect = match rect {
                                Some([x0, y0, x1, y1]) => Some([x0.min(nx), y0.min(ny_u), x1.max(nx), y1.max(ny_u)]),
                                None => Some([nx, ny_u, nx, ny_u]),
                            };
                        }
                    }
                }
            }
        }
        rect
    }

    fn push_dirty_rect(rects: &mut Vec<[usize; 4]>, r: [usize; 4]) {
        const PAD: usize = 12;
        for ex in rects.iter_mut() {
            if r[0] <= ex[2] + PAD && ex[0] <= r[2] + PAD && r[1] <= ex[3] + PAD && ex[1] <= r[3] + PAD {
                ex[0] = ex[0].min(r[0]);
                ex[1] = ex[1].min(r[1]);
                ex[2] = ex[2].max(r[2]);
                ex[3] = ex[3].max(r[3]);
                return;
            }
        }
        rects.push(r);
    }

    /// Rasterize all constructed road/railway segments (including the laid prefix of
    /// actively growing corridors) onto `self.road_grid` (`SIM_W x SIM_H`).
    pub fn rebuild_road_grid(&mut self, world: &ContinuumWorld) {
        if self.road_grid.len() != SIM_W * SIM_H {
            self.road_grid = vec![0u8; SIM_W * SIM_H];
        } else {
            self.road_grid.fill(0);
        }
        for road in &self.roads {
            if let Some(base) = road.base_tier {
                Self::rasterize_poly_into_grid(&mut self.road_grid, world, &road.waypoints, base.raster_value());
            }
            if road.is_complete() {
                Self::rasterize_poly_into_grid(&mut self.road_grid, world, &road.waypoints, road.tier.raster_value());
            } else if road.built_frac > 0.01 {
                let (prefix, _) = road.split_at_frac(road.built_frac);
                if prefix.len() >= 2 {
                    Self::rasterize_poly_into_grid(&mut self.road_grid, world, &prefix, road.tier.raster_value());
                }
            }
        }
        self.road_dirty_rects = None; // full upload on next sync
    }

    /// Whether any constructed Railway segment currently sits on the map.
    pub fn has_any_rail(&self) -> bool {
        self.roads.iter().any(|r| r.has_any_rail_segment())
    }

    /// Whether any Road or Railway corridor is actively under construction.
    pub fn has_growing_roads(&self) -> bool {
        self.roads.iter().any(|r| !r.is_complete())
    }

    /// Advance all active construction projects: newly founded Cities & Ports,
    /// City/Port upgrades, and growing Stone Highways / Railways.
    fn step_construction(&mut self, dt: f32, world: &ContinuumWorld) {
        let mut logs: Vec<(Option<usize>, String)> = Vec::new();
        let mut cities_done: Vec<usize> = Vec::new();
        let mut ports_done: Vec<usize> = Vec::new();
        let mut upgrades_done: Vec<usize> = Vec::new();
        let mut roads_done: Vec<usize> = Vec::new();

        // 1. City founding & queued city/harbour upgrades (paused while under siege;
        //    harbour upgrades also pause under heavy naval blockade).
        let mut any_port_opened = false;
        for c in &mut self.cities {
            if c.siege > 0.0 {
                continue;
            }
            if c.build_remaining > 0.0 {
                if c.is_port() && c.shipyard_halted() {
                    continue;
                }
                c.build_remaining = (c.build_remaining - dt).max(0.0);
                if c.build_remaining <= 0.0 {
                    c.build_total = 0.0;
                    cities_done.push(c.owner);
                    if c.is_port() {
                        any_port_opened = true;
                        ports_done.push(c.owner);
                    }
                    let pn = self.polities.get(c.owner).map_or("?", |p| p.name.as_str());
                    if c.is_port() {
                        logs.push((Some(c.owner), format!("{pn} completes founding the port city of {}.", c.name)));
                    } else {
                        logs.push((Some(c.owner), format!("{pn} completes founding {}.", c.name)));
                    }
                }
            } else {
                if c.building_in_progress.is_none() && !c.building_queue.is_empty() {
                    let next_b = c.building_queue.remove(0);
                    c.building_in_progress = Some(Construction::new(next_b, next_b.build_days()));
                }
                let yard_halted = c.shipyard_halted();
                if let Some(proj) = &mut c.building_in_progress {
                    if proj.item.requires_port() && yard_halted {
                        continue;
                    }
                    proj.remaining_days = (proj.remaining_days - dt).max(0.0);
                    if proj.remaining_days <= 0.0 {
                        let b = proj.item;
                        c.buildings.push(b);
                        c.building_in_progress = None;
                        c.upgrade_paid.retain(|x| x.0 != b);
                        upgrades_done.push(c.owner);
                        let pn = self.polities.get(c.owner).map_or("?", |p| p.name.as_str());
                        logs.push((Some(c.owner), format!("{pn} completes a {} in {}.", b.label(), c.name)));
                        if !c.building_queue.is_empty() {
                            let next_b = c.building_queue.remove(0);
                            c.building_in_progress = Some(Construction::new(next_b, next_b.build_days()));
                        }
                    }
                }
            }
        }
        if any_port_opened {
            self.lanes_dirty = true;
        }

        // 3. Growing Roads & Railways: advance outward from `from` toward `to`.
        // Losing `from` (or missing endpoint) cancels unfinished work; war with `to`,
        // siege on `from`, or hostile armies near the active construction head pauses it.
        if self.roads.iter().any(|r| !r.is_complete()) {
            let n_pol = self.polities.len().min(MAX_POLITIES);
            let mut war_mask = [0u64; MAX_POLITIES];
            for a in 0..n_pol {
                let mut wm = 0u64;
                for b in 0..n_pol {
                    if self.are_at_war(a, b) {
                        wm |= 1u64 << b;
                    }
                }
                war_mask[a] = wm;
            }
            let cos_head_threat = (ROAD_HEAD_THREAT_KM / crate::continuum::EARTH_RADIUS_KM).cos();
            let land_armies: Vec<(usize, Vec3)> = self
                .armies
                .iter()
                .filter(|a| !a.embarked && a.men_k > 0.5 && a.owner < n_pol && war_mask[a.owner] != 0)
                .map(|a| (a.owner, latlon_to_unit(a.lat, a.lon)))
                .collect();
            // Index cities by id once so incomplete-road lookups are O(1) with no String clones.
            let city_lookup: HashMap<u32, (usize, f32, usize)> = self
                .cities
                .iter()
                .enumerate()
                .map(|(idx, c)| (c.id, (c.owner, c.siege, idx)))
                .collect();

            let mut remove_ids: Vec<u32> = Vec::new();
            let mut need_full_rebuild = false;
            let mut incremental_polys: Vec<(Vec<(f32, f32)>, u8)> = Vec::new();

            for r in &mut self.roads {
                if r.is_complete() {
                    continue;
                }
                let SiteRef::City(from_id) = r.from;
                let SiteRef::City(to_id) = r.to;
                let from_info = city_lookup.get(&from_id).copied();
                let to_info = city_lookup.get(&to_id).copied();
                let alive = self.polities.get(r.owner).is_some_and(|p| p.alive);
                let lost_origin = !alive
                    || from_info.map_or(true, |(fo, _, _)| fo != r.owner)
                    || to_info.is_none();
                if lost_origin {
                    if let Some(base) = r.base_tier.take() {
                        r.tier = base;
                        r.built_frac = 1.0;
                        r.build_total_days = 0.0;
                        r.build_stalled = false;
                        r.last_raster_frac = 1.0;
                    } else {
                        remove_ids.push(r.id);
                    }
                    need_full_rebuild = true;
                    continue;
                }
                let (_, from_siege, from_ci) = from_info.unwrap();
                let (to_owner, _, to_ci) = to_info.unwrap();
                let wmask = if r.owner < n_pol { war_mask[r.owner] } else { 0 };
                let war_with_to = to_owner < n_pol && (wmask & (1u64 << to_owner)) != 0;
                let head_threat = wmask != 0
                    && !land_armies.is_empty()
                    && r.head_pos().is_some_and(|(hla, hlo)| {
                        let hu = latlon_to_unit(hla, hlo);
                        land_armies.iter().any(|&(ao, au)| (wmask & (1u64 << ao)) != 0 && hu.dot(au) >= cos_head_threat)
                    });
                if from_siege > 0.0 || war_with_to || head_threat {
                    r.build_stalled = true;
                    continue;
                }
                r.build_stalled = false;
                let total = r.build_total_days.max(1.0);
                let prev_raster = r.last_raster_frac;
                r.built_frac = (r.built_frac + dt / total).min(1.0);
                if r.is_complete() {
                    r.built_frac = 1.0;
                    r.build_total_days = 0.0;
                    let was_upg = r.base_tier.take().is_some();
                    r.last_raster_frac = 1.0;
                    let (_, tail) = r.split_at_frac(prev_raster.clamp(0.0, 0.99));
                    if tail.len() >= 2 {
                        incremental_polys.push((tail, r.tier.raster_value()));
                    } else {
                        incremental_polys.push((r.waypoints.clone(), r.tier.raster_value()));
                    }
                    roads_done.push(r.owner);
                    let pn = self.polities.get(r.owner).map_or("?", |p| p.name.as_str());
                    let n1 = &self.cities[from_ci].name;
                    let n2 = &self.cities[to_ci].name;
                    let verb = if was_upg { "finishes upgrading to a" } else { "completes the" };
                    logs.push((
                        Some(r.owner),
                        format!("{pn} {verb} {} linking {n1} and {n2} ({:.0} km).", r.tier.label(), r.length_km),
                    ));
                } else if (r.built_frac - prev_raster).abs() >= 0.02 {
                    let (prefix, _) = r.split_at_frac(r.built_frac);
                    let seg = if prev_raster > 0.01 && prefix.len() >= 2 {
                        // Extract just the newly laid tail from prev_raster..built_frac.
                        let sub_frac = (prev_raster / r.built_frac).clamp(0.0, 0.99);
                        crate::tech::split_polyline_at_frac(&prefix, sub_frac).1
                    } else {
                        prefix
                    };
                    r.last_raster_frac = r.built_frac;
                    if seg.len() >= 2 {
                        incremental_polys.push((seg, r.tier.raster_value()));
                    }
                }
            }
            if !remove_ids.is_empty() {
                self.roads.retain(|r| !remove_ids.contains(&r.id));
            }
            if need_full_rebuild || self.road_grid.len() != SIM_W * SIM_H {
                self.rebuild_road_grid(world);
                self.roads_dirty = true;
            } else if !incremental_polys.is_empty() {
                let mut rects = if self.roads_dirty {
                    self.road_dirty_rects.take()
                } else {
                    Some(Vec::new())
                };
                let mut any_changed = false;
                for (poly, val) in incremental_polys {
                    if let Some(r) = Self::rasterize_poly_into_grid(&mut self.road_grid, world, &poly, val) {
                        any_changed = true;
                        if let Some(list) = rects.as_mut() {
                            Self::push_dirty_rect(list, r);
                        }
                    }
                }
                if any_changed {
                    self.road_dirty_rects = rects.filter(|v| v.len() <= 24);
                    self.roads_dirty = true;
                }
            }
        }

        for pid in cities_done {
            if let Some(p) = self.polities.get_mut(pid) {
                p.stats.cities_founded += 1;
            }
        }
        for pid in ports_done {
            if let Some(p) = self.polities.get_mut(pid) {
                p.stats.ports_built += 1;
            }
        }
        for pid in upgrades_done {
            if let Some(p) = self.polities.get_mut(pid) {
                p.stats.upgrades_built += 1;
            }
        }
        for pid in roads_done {
            if let Some(p) = self.polities.get_mut(pid) {
                p.stats.roads_built += 1;
            }
        }
        for (pid, msg) in logs {
            self.push_log(pid, msg);
        }
    }

    /// Polity's [`RoadSpeedProfile`] masked against map rail presence so A* heuristics stay tight.
    pub fn road_profile_for_map(&self, pid: usize) -> RoadSpeedProfile {
        self.polity_effects(pid).road_profile.for_map(self.has_any_rail())
    }

    /// Tight corridor-scoped `(road_grid_opt, road_profile)` for A* between `start` and `goal`:
    /// ignores distant roads/railways on other continents so the A* heuristic stays sharp.
    pub fn road_grid_and_profile_for_corridor(
        &self,
        pid: usize,
        start: (f32, f32),
        goal: (f32, f32),
    ) -> (Option<&[u8]>, RoadSpeedProfile) {
        if self.roads.is_empty() || self.road_grid.len() != SIM_W * SIM_H {
            return (None, RoadSpeedProfile::foot_base());
        }
        let direct_km = great_circle_km(start.0, start.1, goal.0, goal.1);
        let max_sum_km = direct_km * 1.85 + 260.0;
        let su = latlon_to_unit(start.0, start.1);
        let gu = latlon_to_unit(goal.0, goal.1);
        let cos_bound = (max_sum_km / crate::continuum::EARTH_RADIUS_KM).min(std::f32::consts::PI).cos();
        let in_ellipse = |p: (f32, f32)| -> bool {
            let u = latlon_to_unit(p.0, p.1);
            let ds = su.dot(u);
            if ds < cos_bound {
                return false;
            }
            let dg = gu.dot(u);
            if dg < cos_bound {
                return false;
            }
            let km = (ds.clamp(-1.0, 1.0).acos() + dg.clamp(-1.0, 1.0).acos()) * crate::continuum::EARTH_RADIUS_KM;
            km <= max_sum_km
        };
        let mut any_road = false;
        let mut any_rail = false;
        let base_profile = self.polity_effects(pid).road_profile;
        for r in &self.roads {
            let wlen = r.waypoints.len();
            if wlen == 0 || r.built_frac <= 0.01 {
                continue;
            }
            let near = in_ellipse(r.waypoints[0])
                || (wlen > 1 && in_ellipse(r.waypoints[wlen - 1]))
                || (wlen > 2 && in_ellipse(r.waypoints[wlen / 2]));
            if near {
                any_road = true;
                if !base_profile.can_use_rail {
                    break;
                }
                if r.has_any_rail_segment() {
                    any_rail = true;
                    break;
                }
            }
        }
        if !any_road {
            (None, RoadSpeedProfile::foot_base())
        } else {
            (Some(self.road_grid.as_slice()), base_profile.for_map(any_rail))
        }
    }

    /// Road/rail movement multiplier at `(lat, lon)` for polity `pid`.
    /// Stone Highways boost every realm symmetrically; Railways require `TechId::Railways`
    /// to operate trains (other realms walk the graded rail bed at Stone Highway speed).
    pub fn road_speed_at_for(&self, world: &ContinuumWorld, pid: usize, lat: f32, lon: f32) -> f32 {
        if self.road_grid.len() != SIM_W * SIM_H {
            return 1.0;
        }
        let (x, y) = world.latlon_to_px(lat, lon);
        self.polity_effects(pid).road_profile.for_byte(self.road_grid[y * SIM_W + x]).0
    }

    // ---- Signaling / Order Cooldown Helpers -------------------------------

    /// Check whether a unit may receive a fresh command now.
    /// Free while paused (or within `ORDER_GRACE_DAYS` of issuing the order) so
    /// players can revise waypoints without misclick frustration.
    fn check_order_ready(&self, order_cooldown: f32, editable_day: f64) -> Result<(), String> {
        if order_cooldown <= 0.05 || self.sim_days <= editable_day + ORDER_GRACE_DAYS {
            Ok(())
        } else {
            Err(format!("Orders locked — courier cooldown {:.1}d left", order_cooldown))
        }
    }

    /// Record a new command timestamp & signaling cooldown on a unit.
    fn mark_order_issued(&self, owner: usize, is_scout: bool, order_cooldown: &mut f32, editable_day: &mut f64) {
        let eff = self.polity_effects(owner);
        let cd = if is_scout { eff.scout_order_cooldown_days } else { eff.order_cooldown_days };
        // Only open a fresh grace window when starting from a ready state, so rapid
        // clicks while unpaused cannot extend the grace window forever.
        if *order_cooldown <= 0.05 {
            *editable_day = self.sim_days;
        }
        *order_cooldown = cd;
    }

    /// `(cooldown_days_left, editable_now)` for UI inspection of any unit.
    pub fn unit_order_status(&self, unit: PursuitTarget) -> (f32, bool) {
        let (cd, ed) = match unit {
            PursuitTarget::Army(id) => self.army(id).map_or((0.0, -100.0), |a| (a.order_cooldown, a.order_editable_day)),
            PursuitTarget::Fleet(id) => self.fleet(id).map_or((0.0, -100.0), |f| (f.order_cooldown, f.order_editable_day)),
            PursuitTarget::Scout(id) => self.scout(id).map_or((0.0, -100.0), |s| (s.order_cooldown, s.order_editable_day)),
        };
        let editable = cd <= 0.05 || self.sim_days <= ed + ORDER_GRACE_DAYS;
        (cd.max(0.0), editable)
    }

    // ---- Diplomacy, alliances & coalitions (Phase 4a) ---------------------

    fn ensure_relations(&mut self, default_state: DipState) {
        let n = self.polities.len();
        if self.relations.len() == n && self.relations.iter().all(|r| r.len() == n) {
            return;
        }
        self.relations = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            DipRelation::new(DipState::Alliance)
                        } else {
                            DipRelation::new(default_state)
                        }
                    })
                    .collect()
            })
            .collect();
    }

    pub fn dip_state(&self, a: usize, b: usize) -> DipState {
        if a == b {
            return DipState::Alliance;
        }
        self.relations
            .get(a)
            .and_then(|row| row.get(b))
            .map_or(DipState::War, |r| r.state)
    }

    pub fn are_at_war(&self, a: usize, b: usize) -> bool {
        a != b && self.dip_state(a, b) == DipState::War
    }

    pub fn are_allied(&self, a: usize, b: usize) -> bool {
        a != b && self.dip_state(a, b) == DipState::Alliance
    }

    pub fn is_friendly(&self, a: usize, b: usize) -> bool {
        a == b || self.are_allied(a, b)
    }

    pub fn allies_of(&self, pid: usize) -> Vec<usize> {
        (0..self.polities.len())
            .filter(|&o| o != pid && self.polities[o].alive && self.are_allied(pid, o))
            .collect()
    }

    pub fn enemies_of(&self, pid: usize) -> Vec<usize> {
        (0..self.polities.len())
            .filter(|&o| o != pid && self.polities[o].alive && self.are_at_war(pid, o))
            .collect()
    }

    pub fn truce_remaining(&self, a: usize, b: usize) -> f64 {
        self.relations
            .get(a)
            .and_then(|r| r.get(b))
            .map_or(0.0, |rel| (rel.truce_until - self.sim_days).max(0.0))
    }

    pub fn border_friction(&self, a: usize, b: usize) -> f32 {
        self.relations
            .get(a)
            .and_then(|r| r.get(b))
            .map_or(0.0, |rel| rel.friction)
    }

    pub fn relation_goodwill(&self, a: usize, b: usize) -> f32 {
        self.relations
            .get(a)
            .and_then(|r| r.get(b))
            .map_or(0.0, |rel| rel.goodwill)
    }

    /// Grievance realm `victim` holds against `intruder` for peacetime troops on its soil.
    pub fn trespass_grievance(&self, victim: usize, intruder: usize) -> f32 {
        self.relations
            .get(victim)
            .and_then(|r| r.get(intruder))
            .map_or(0.0, |rel| rel.trespass)
    }

    fn adjust_goodwill(&mut self, a: usize, b: usize, delta: f32) {
        if a == b || a >= self.polities.len() || b >= self.polities.len() {
            return;
        }
        self.ensure_relations(DipState::Peace);
        for (i, j) in [(a, b), (b, a)] {
            self.relations[i][j].goodwill = (self.relations[i][j].goodwill + delta).clamp(-GOODWILL_MAX, GOODWILL_MAX);
        }
    }

    /// Count living polities with at least one site, total living cities, and living cities per polity.
    fn living_realm_city_stats(&self) -> (usize, usize, Vec<usize>) {
        let n = self.polities.len();
        let mut cities = vec![0usize; n];
        let mut has_site = vec![false; n];
        let mut total_cities = 0usize;
        for c in &self.cities {
            if self.polities.get(c.owner).is_some_and(|p| p.alive) {
                cities[c.owner] += 1;
                has_site[c.owner] = true;
                total_cities += 1;
            }
        }
        let alive_realms = has_site.into_iter().filter(|&x| x).count();
        (alive_realms, total_cities, cities)
    }

    /// Holistic live share (`0..1`) of world strength held by each living polity,
    /// blending urban/civic base (35%), gross daily income (30%), military & reserve
    /// firepower (20%), territorial reach (15%), and relative tech lead.
    /// When snapshot-derived pillars (`econ` / `terr`) have not populated yet, their
    /// weight folds into the urban pillar rather than distorting military share.
    pub fn polity_power_shares(&self) -> Vec<f32> {
        let n = self.polities.len();
        let mut shares = vec![0.0f32; n];
        let alive_pids: Vec<usize> = (0..n).filter(|&i| self.polities[i].alive).collect();
        if alive_pids.is_empty() {
            return shares;
        }

        let mut urban = vec![0.0f32; n];
        let mut econ = vec![0.0f32; n];
        let mut terr = vec![0.0f32; n];
        let mut mil = vec![0.0f32; n];
        let mut market_tax = vec![0.0f32; n];
        let mut army_men = vec![0.0f32; n];
        let mut fleet_str = vec![0.0f32; n];

        for c in &self.cities {
            if self.polities.get(c.owner).is_some_and(|p| p.alive) {
                urban[c.owner] += c.size.max(0.0) + if c.is_port() { 0.15 } else { 0.0 } + 0.25 * c.buildings.len() as f32;
                market_tax[c.owner] += c.market_tax();
            }
        }
        for a in &self.armies {
            if self.polities.get(a.owner).is_some_and(|p| p.alive) {
                army_men[a.owner] += a.men_k.max(0.0);
            }
        }
        for f in &self.fleets {
            if self.polities.get(f.owner).is_some_and(|p| p.alive) {
                fleet_str[f.owner] += f.strength.max(0.0);
            }
        }

        let mut min_techs = usize::MAX;
        for &pid in &alive_pids {
            let p = &self.polities[pid];
            let fx = p.tech.effects();
            econ[pid] = (p.harvest_income + p.trade_income + market_tax[pid]).max(0.0);
            terr[pid] = p.land_mass.max(0.0) + 0.25 * p.sea_mass.max(0.0);
            mil[pid] = army_men[pid] * fx.army_combat_mult
                + fleet_str[pid] * 0.12 * fx.fleet_combat_mult
                + 0.20 * p.manpower_max_k.max(0.0) * fx.army_combat_mult;
            min_techs = min_techs.min(p.tech.unlocked.len());
        }

        let tot_urban: f32 = alive_pids.iter().map(|&i| urban[i]).sum();
        let tot_econ: f32 = alive_pids.iter().map(|&i| econ[i]).sum();
        let tot_terr: f32 = alive_pids.iter().map(|&i| terr[i]).sum();
        let tot_mil: f32 = alive_pids.iter().map(|&i| mil[i]).sum();

        let w_econ = if tot_econ > 1e-3 { 0.30 } else { 0.0 };
        let w_terr = if tot_terr > 1e-3 { 0.15 } else { 0.0 };
        let w_mil = if tot_mil > 1e-3 { 0.20 } else { 0.0 };
        let w_urban = if tot_urban > 1e-3 {
            0.35 + (0.30 - w_econ) + (0.15 - w_terr)
        } else {
            0.0
        };
        let w_sum = w_urban + w_econ + w_terr + w_mil;
        if w_sum <= 1e-6 {
            return shares;
        }

        let mut weighted = vec![0.0f32; n];
        let mut tot_weighted = 0.0f32;
        for &pid in &alive_pids {
            let mut base = 0.0f32;
            if w_urban > 0.0 {
                base += w_urban * (urban[pid] / tot_urban);
            }
            if w_econ > 0.0 {
                base += w_econ * (econ[pid] / tot_econ);
            }
            if w_terr > 0.0 {
                base += w_terr * (terr[pid] / tot_terr);
            }
            if w_mil > 0.0 {
                base += w_mil * (mil[pid] / tot_mil);
            }
            let tech_lead = self.polities[pid].tech.unlocked.len().saturating_sub(min_techs) as f32;
            let tech_mult = 1.0 + 0.02 * tech_lead;
            let score = (base / w_sum) * tech_mult;
            weighted[pid] = score;
            tot_weighted += score;
        }
        if tot_weighted > 1e-6 {
            for &pid in &alive_pids {
                shares[pid] = weighted[pid] / tot_weighted;
            }
        }
        shares
    }

    /// Whether `partner` has grown so dominant (or so few powers remain) that `ally`'s
    /// balance-of-power fear outgrows any subsidy or goodwill.
    pub fn endgame_break_reason(&self, ally: usize, partner: usize) -> Option<String> {
        if self.tutorial_peace_guard || self.tutorial_ally_protected(partner) || self.sim_days < 120.0 || ally == partner {
            return None;
        }
        if !self.polities.get(ally).is_some_and(|p| p.alive) || !self.polities.get(partner).is_some_and(|p| p.alive) {
            return None;
        }
        if self.is_supremacy_claimant(partner) {
            return Some(format!("{} is about to win outright", self.polity_name(partner)));
        }
        let (alive_realms, total_cities, _) = self.living_realm_city_stats();
        if alive_realms <= 2 {
            return Some("only two great powers remain to contest the world".to_string());
        }
        if total_cities >= 6 {
            let shares = self.polity_power_shares();
            let p_share = shares[partner];
            let a_share = shares[ally];
            let pct = (p_share * 100.0).round() as u32;
            if p_share >= ENDGAME_HEGEMON_POWER_SHARE && p_share >= a_share * 1.65 {
                return Some(format!(
                    "{} holds {pct}% of world power — too mighty to trust as an ally",
                    self.polity_name(partner)
                ));
            }
            if alive_realms == 3 && p_share >= ENDGAME_THREE_POWER_SHARE && p_share >= a_share * 1.45 {
                return Some(format!(
                    "with only three powers left, {}'s {pct}% share of world power threatens the balance of power",
                    self.polity_name(partner)
                ));
            }
        }
        None
    }

    /// Whether an alliance between `ally` and `partner` currently feels strained enough
    /// for `ally` to expect subsidies (hegemon fear, border friction, or strapped treasury).
    pub fn alliance_strain_reason(&self, ally: usize, partner: usize) -> Option<String> {
        if !self.are_allied(ally, partner) {
            return None;
        }
        let op = self.opinion(ally, partner);
        let fr = self.border_friction(ally, partner);
        if op < ALLIANCE_STRAIN_OPINION {
            if self.ai_hegemon() == Some(partner) {
                return Some(format!(
                    "Fears {}'s growing dominance (opinion {op:+.0})",
                    self.polity_name(partner)
                ));
            }
            if fr >= 25.0 {
                return Some(format!("Border friction along shared frontiers (friction {fr:.0}, opinion {op:+.0})"));
            }
            return Some(format!("Strained alliance relations (opinion {op:+.0})"));
        }
        let a = self.polities.get(ally)?;
        let b = self.polities.get(partner)?;
        let ally_strapped = a.treasury < 35.0 || (a.treasury < 65.0 && a.net_income < -0.2);
        let partner_wealthy = b.treasury >= 140.0 && b.treasury >= a.treasury * 2.5 + 80.0;
        if ally_strapped && partner_wealthy && op < 15.0 {
            return Some(format!("Treasury strained while {} prospers (opinion {op:+.0})", b.name));
        }
        None
    }

    /// Gold subsidy demanded by a strained `ally` from `partner`, scaled to `partner`'s economy.
    pub fn alliance_subsidy_demand_gold(&self, ally: usize, partner: usize) -> u32 {
        let Some(b) = self.polities.get(partner) else {
            return 50;
        };
        let gross = (b.harvest_income + b.trade_income).max(1.5);
        let op = self.opinion(ally, partner);
        let strain = ((-op - 15.0).max(0.0) / 35.0).clamp(0.0, 1.5);
        let heg_bonus = if self.ai_hegemon() == Some(partner) { 0.25 } else { 0.0 };
        let mult = 1.0 + 0.55 * strain + heg_bonus;
        let raw = (gross * 22.0).max(b.treasury * 0.22) * mult;
        (((raw / 5.0).round() as u32) * 5).clamp(35, 500)
    }

    /// Standard proactive subsidy gift amount sent by `sender`, scaled to `sender`'s economy.
    pub fn proactive_subsidy_gold(&self, sender: usize, _target: usize) -> u32 {
        let Some(s) = self.polities.get(sender) else {
            return 40;
        };
        let gross = (s.harvest_income + s.trade_income).max(2.0);
        let raw = gross * 10.0;
        (((raw / 10.0).round() as u32) * 10).clamp(40, 150)
    }

    /// Check whether `sender` can send a proactive gold subsidy to `target`.
    pub fn can_send_subsidy(&self, sender: usize, target: usize) -> Result<u32, String> {
        if sender == target || sender >= self.polities.len() || target >= self.polities.len() {
            return Err("Invalid realm".into());
        }
        if !self.polities[sender].alive || !self.polities[target].alive {
            return Err("Realm has fallen".into());
        }
        if self.are_at_war(sender, target) {
            return Err("Cannot subsidize an enemy at war".into());
        }
        if self
            .proposals
            .iter()
            .any(|p| p.from == target && p.to == sender && matches!(p.kind, ProposalKind::SubsidyDemand(_)))
        {
            return Err("Respond to their pending subsidy demand above".into());
        }
        let cd = self
            .relations
            .get(sender)
            .and_then(|r| r.get(target))
            .map_or(0.0, |rel| (rel.subsidy_cd_until - self.sim_days).max(0.0));
        if cd > 0.5 {
            return Err(format!("Recent subsidy sent ({:.0}d cooldown)", cd.ceil()));
        }
        let amt = self.proactive_subsidy_gold(sender, target);
        if self.polities[sender].treasury < amt as f32 {
            return Err(format!("Need {amt}g in treasury (have {:.0}g)", self.polities[sender].treasury));
        }
        Ok(amt)
    }

    /// Send a proactive gold subsidy from `sender` to `target` (neutral or allied),
    /// transferring gold, boosting goodwill, and calming allied strain.
    pub fn send_subsidy(&mut self, sender: usize, target: usize) -> Result<String, String> {
        let amt = self.can_send_subsidy(sender, target)?;
        self.ensure_relations(DipState::Peace);
        self.polities[sender].treasury -= amt as f32;
        self.polities[target].treasury += amt as f32;
        self.polities[sender].stats.subsidies_sent += amt as f32;
        self.polities[target].stats.subsidies_received += amt as f32;
        self.adjust_goodwill(sender, target, PROACTIVE_SUBSIDY_GOODWILL);
        let cd_until = self.sim_days + PROACTIVE_SUBSIDY_COOLDOWN_DAYS;
        let allied = self.are_allied(sender, target);
        let loy_until = self.sim_days + PROACTIVE_SUBSIDY_LOYALTY_DAYS;
        for (i, j) in [(sender, target), (target, sender)] {
            self.relations[i][j].subsidy_cd_until = cd_until;
            if allied {
                self.relations[i][j].loyalty_until = self.relations[i][j].loyalty_until.max(loy_until);
            }
        }
        self.refresh_opinions();
        let (snm, tnm) = (self.polity_name(sender).to_string(), self.polity_name(target).to_string());
        let extra = if allied { ", 45d pact reassurance" } else { "" };
        self.push_log(
            Some(sender),
            format!("{snm} sends {amt}g in subsidies to {tnm} (+{PROACTIVE_SUBSIDY_GOODWILL:.0} opinion{extra})."),
        );
        Ok(format!("Sent {amt}g subsidy to {tnm} (+{PROACTIVE_SUBSIDY_GOODWILL:.0} opinion)"))
    }

    fn war_bitmasks(&self) -> [u64; MAX_POLITIES] {
        let n = self.polities.len().min(MAX_POLITIES);
        let mut masks = [0u64; MAX_POLITIES];
        if self.relations.len() != self.polities.len() {
            return masks;
        }
        for i in 0..n {
            if !self.polities[i].alive {
                continue;
            }
            let mut m = 0u64;
            for j in 0..n {
                if i != j && self.polities[j].alive && self.relations[i][j].state == DipState::War {
                    m |= 1u64 << j;
                }
            }
            masks[i] = m;
        }
        masks
    }

    fn hegemon_from_ctx(&self, alive_realms: usize, total_cities: usize, shares: &[f32]) -> Option<usize> {
        if let Some(claim) = self.supremacy {
            return Some(claim.polity);
        }
        if self.sim_days < 120.0 || alive_realms < 3 || total_cities < 6 {
            return None;
        }
        let mut top_id = 0usize;
        let mut top_s = 0.0f32;
        let mut second_s = 0.0f32;
        let mut count = 0usize;
        for (pid, &s) in shares.iter().enumerate() {
            if self.polities.get(pid).is_some_and(|p| p.alive) && s > 0.0 {
                count += 1;
                if s > top_s {
                    second_s = top_s;
                    top_s = s;
                    top_id = pid;
                } else if s > second_s {
                    second_s = s;
                }
            }
        }
        if count >= 3
            && top_s >= HEGEMON_POWER_SHARE
            && top_s >= second_s * HEGEMON_POWER_RATIO
            && (top_s - second_s) >= HEGEMON_POWER_MARGIN
        {
            Some(top_id)
        } else {
            None
        }
    }

    fn endgame_break_with_ctx(
        &self,
        ally: usize,
        partner: usize,
        alive_realms: usize,
        total_cities: usize,
        shares: &[f32],
    ) -> Option<String> {
        if self.tutorial_peace_guard || self.tutorial_ally_protected(partner) || self.sim_days < 120.0 || ally == partner {
            return None;
        }
        if !self.polities.get(ally).is_some_and(|p| p.alive) || !self.polities.get(partner).is_some_and(|p| p.alive) {
            return None;
        }
        if self.is_supremacy_claimant(partner) {
            return Some(format!("{} is about to win outright", self.polity_name(partner)));
        }
        if alive_realms <= 2 {
            return Some("only two great powers remain to contest the world".to_string());
        }
        if total_cities >= 6 && partner < shares.len() && ally < shares.len() {
            let p_share = shares[partner];
            let a_share = shares[ally];
            let pct = (p_share * 100.0).round() as u32;
            if p_share >= ENDGAME_HEGEMON_POWER_SHARE && p_share >= a_share * 1.65 {
                return Some(format!(
                    "{} holds {pct}% of world power — too mighty to trust as an ally",
                    self.polity_name(partner)
                ));
            }
            if alive_realms == 3 && p_share >= ENDGAME_THREE_POWER_SHARE && p_share >= a_share * 1.45 {
                return Some(format!(
                    "with only three powers left, {}'s {pct}% share of world power threatens the balance of power",
                    self.polity_name(partner)
                ));
            }
        }
        None
    }

    fn opinion_breakdown_with_ctx(
        &self,
        a: usize,
        b: usize,
        war_masks: &[u64; MAX_POLITIES],
        heg: Option<usize>,
        two_power_endgame: bool,
    ) -> OpinionBreakdown {
        let base = 10.0;
        let friction = self.border_friction(a, b);
        let friction_pen = -0.8 * friction;
        let common_enemies = if a < MAX_POLITIES && b < MAX_POLITIES {
            let exclude = (1u64 << a) | (1u64 << b);
            ((war_masks[a] & war_masks[b]) & !exclude).count_ones() as usize
        } else {
            (0..self.polities.len())
                .filter(|&k| k != a && k != b && self.polities[k].alive && self.are_at_war(a, k) && self.are_at_war(b, k))
                .count()
        };
        let shared_enemies = (common_enemies as f32 * 35.0).min(70.0);
        let hegemon_mod = match heg {
            Some(h) if h == a || h == b => -45.0,
            Some(_) => 35.0,
            None if two_power_endgame
                && a != b
                && self.polities.get(a).is_some_and(|p| p.alive)
                && self.polities.get(b).is_some_and(|p| p.alive) =>
            {
                -45.0
            }
            None => 0.0,
        };
        let state_mod = match self.dip_state(a, b) {
            DipState::Alliance => 25.0,
            DipState::Peace => 0.0,
            DipState::War => -45.0,
        };
        let goodwill_mod = self.relation_goodwill(a, b);
        let trespass_mod = -(self.trespass_grievance(a, b) + self.trespass_grievance(b, a)).min(TRESPASS_MAX);
        let total =
            (base + friction_pen + shared_enemies + hegemon_mod + state_mod + goodwill_mod + trespass_mod).clamp(-100.0, 100.0);
        OpinionBreakdown {
            base,
            friction_pen,
            shared_enemies,
            hegemon_mod,
            state_mod,
            goodwill_mod,
            trespass_mod,
            total,
        }
    }

    pub fn opinion_breakdown(&self, a: usize, b: usize) -> OpinionBreakdown {
        let war_masks = self.war_bitmasks();
        let (alive_realms, total_cities, _) = if self.sim_days >= 120.0 {
            self.living_realm_city_stats()
        } else {
            (self.polities.len(), 0, Vec::new())
        };
        let shares = if self.sim_days >= 120.0 && alive_realms >= 3 && total_cities >= 6 {
            self.polity_power_shares()
        } else {
            Vec::new()
        };
        let heg = self.hegemon_from_ctx(alive_realms, total_cities, &shares);
        let two_power_endgame = self.sim_days >= 120.0 && alive_realms <= 2;
        self.opinion_breakdown_with_ctx(a, b, &war_masks, heg, two_power_endgame)
    }

    pub fn opinion(&self, a: usize, b: usize) -> f32 {
        self.opinion_breakdown(a, b).total
    }

    /// Force a diplomatic state directly (internal + tests).
    pub fn set_relation_state(&mut self, a: usize, b: usize, state: DipState, truce_until: f64) {
        if a == b || a >= self.polities.len() || b >= self.polities.len() {
            return;
        }
        self.ensure_relations(DipState::Peace);
        let day = self.sim_days;
        for (i, j) in [(a, b), (b, a)] {
            if self.relations[i][j].state != state {
                self.relations[i][j].war_points = 0.0;
            }
            self.relations[i][j].state = state;
            self.relations[i][j].truce_until = truce_until.max(self.relations[i][j].truce_until);
            self.relations[i][j].changed_day = day;
        }
        if state != DipState::War {
            self.clear_hostilities_between(a, b);
        }
        self.lanes_dirty = true;
        self.refresh_opinions();
        self.refresh_vision();
    }

    /// Clear active sieges, pursuits, and war targets when two realms stop fighting.
    fn clear_hostilities_between(&mut self, a: usize, b: usize) {
        for c in &mut self.cities {
            if (c.owner == a && c.siege_by == Some(b)) || (c.owner == b && c.siege_by == Some(a)) {
                c.siege = 0.0;
                c.siege_by = None;
            }
        }
        let target_owner = |armies: &[Army], fleets: &[Fleet], scouts: &[Scout], t: PursuitTarget| -> Option<usize> {
            match t {
                PursuitTarget::Army(id) => armies.iter().find(|x| x.id == id).map(|x| x.owner),
                PursuitTarget::Fleet(id) => fleets.iter().find(|x| x.id == id).map(|x| x.owner),
                PursuitTarget::Scout(id) => scouts.iter().find(|x| x.id == id).map(|x| x.owner),
            }
        };
        let armies_snap = self.armies.clone();
        let fleets_snap = self.fleets.clone();
        let scouts_snap = self.scouts.clone();
        for x in &mut self.armies {
            if let Some(t) = x.pursue {
                if let Some(to) = target_owner(&armies_snap, &fleets_snap, &scouts_snap, t) {
                    if (x.owner == a && to == b) || (x.owner == b && to == a) {
                        x.pursue = None;
                        x.pursue_overland = false;
                        x.auto_pursue_origin = None;
                    }
                }
            }
        }
        for x in &mut self.fleets {
            if let Some(t) = x.pursue {
                if let Some(to) = target_owner(&armies_snap, &fleets_snap, &scouts_snap, t) {
                    if (x.owner == a && to == b) || (x.owner == b && to == a) {
                        x.pursue = None;
                        x.auto_pursue_origin = None;
                    }
                }
            }
        }
        // Clear pending proposals of superseded kinds between a and b.
        self.proposals.retain(|p| {
            let same_pair = (p.from == a && p.to == b) || (p.from == b && p.to == a);
            !same_pair
        });
    }

    fn refresh_opinions(&mut self) {
        let n = self.polities.len();
        if self.relations.len() != n {
            return;
        }
        let war_masks = self.war_bitmasks();
        let (alive_realms, total_cities, _) = if self.sim_days >= 120.0 {
            self.living_realm_city_stats()
        } else {
            (n, 0, Vec::new())
        };
        let shares = if self.sim_days >= 120.0 && alive_realms >= 3 && total_cities >= 6 {
            self.polity_power_shares()
        } else {
            Vec::new()
        };
        let heg = self.hegemon_from_ctx(alive_realms, total_cities, &shares);
        let two_power_endgame = self.sim_days >= 120.0 && alive_realms <= 2;
        for i in 0..n {
            for j in (i + 1)..n {
                let op = self.opinion_breakdown_with_ctx(i, j, &war_masks, heg, two_power_endgame).total;
                self.relations[i][j].opinion = op;
                self.relations[j][i].opinion = op;
            }
        }
    }

    /// Put all living realms at war with one another (used in combat/soak tests).
    pub fn declare_war_all(&mut self) {
        let n = self.polities.len();
        self.ensure_relations(DipState::War);
        for i in 0..n {
            for j in (i + 1)..n {
                self.set_relation_state(i, j, DipState::War, 0.0);
            }
        }
    }

    pub fn can_declare_war(&self, a: usize, b: usize) -> Result<(), String> {
        if a == b || a >= self.polities.len() || b >= self.polities.len() {
            return Err("Invalid realm".into());
        }
        if !self.polities[a].alive || !self.polities[b].alive {
            return Err("That realm has fallen".into());
        }
        match self.dip_state(a, b) {
            DipState::War => return Err(format!("Already at war with {}", self.polity_name(b))),
            DipState::Alliance => return Err(format!("Break your alliance with {} first", self.polity_name(b))),
            DipState::Peace => {}
        }
        let rem = self.truce_remaining(a, b);
        if rem > 0.5 {
            return Err(format!("Truce with {} holds for {:.0} more days", self.polity_name(b), rem.ceil()));
        }
        Ok(())
    }

    /// Declare war between `a` (aggressor) and `b` (defender), invoking defensive
    /// and coalition calls to arms for their allies.
    pub fn declare_war(&mut self, a: usize, b: usize) -> Result<String, String> {
        self.can_declare_war(a, b)?;
        if self.tutorial_peace_guard && (self.polities[a].is_player || self.polities[b].is_player) {
            self.tutorial_peace_guard = false;
        }
        self.set_relation_state(a, b, DipState::War, 0.0);
        self.polities[a].stats.wars_declared += 1;
        let (an, bn) = (self.polity_name(a).to_string(), self.polity_name(b).to_string());
        self.history.push_milestone(
            self.sim_days as f32,
            a,
            MilestoneKind::WarDeclared,
            format!("{an} declared war on {bn}"),
        );
        self.push_log(Some(a), format!("{an} declares war on {bn}!"));
        if self.live_player() == Some(a) {
            self.note_player_war(b);
        }

        // Defensive call to arms: b's allies join against a (unless also allied to a).
        let b_allies = self.allies_of(b);
        for ally in b_allies {
            if ally != a && !self.are_allied(ally, a) && !self.are_at_war(ally, a) {
                self.set_relation_state(ally, a, DipState::War, 0.0);
                let aln = self.polity_name(ally).to_string();
                self.push_log(Some(ally), format!("{aln} honors its alliance with {bn} and joins the war against {an}!"));
            }
        }
        // Offensive coalition call: a's allies join against b if b is a hegemon or they have no truce/alliance with b.
        let heg = self.ai_hegemon();
        let a_allies = self.allies_of(a);
        for ally in a_allies {
            if ally != b
                && !self.are_allied(ally, b)
                && !self.are_at_war(ally, b)
                && (heg == Some(b) || self.truce_remaining(ally, b) <= 0.0)
            {
                self.set_relation_state(ally, b, DipState::War, 0.0);
                let aln = self.polity_name(ally).to_string();
                self.push_log(Some(ally), format!("{aln} marches alongside {an} against {bn}!"));
            }
        }
        Ok(format!("{an} declared war on {bn}"))
    }

    /// Evaluate whether `target` will accept an Alliance from `proposer`.
    pub fn will_accept_alliance(&self, proposer: usize, target: usize) -> (bool, String) {
        if proposer == target || proposer >= self.polities.len() || target >= self.polities.len() {
            return (false, "Invalid realm".into());
        }
        if !self.polities[proposer].alive || !self.polities[target].alive {
            return (false, "Realm has fallen".into());
        }
        if self.are_allied(proposer, target) {
            return (false, "Already allied".into());
        }
        if self.are_at_war(proposer, target) {
            return (false, "Make peace first".into());
        }
        let heg = self.ai_hegemon();
        let anti_heg = heg.is_some_and(|h| h != proposer && h != target);
        if let Some(why) = self
            .endgame_break_reason(target, proposer)
            .or_else(|| self.endgame_break_reason(proposer, target))
        {
            return (false, format!("Refuses — {why}"));
        }
        let rem = self.truce_remaining(proposer, target);
        if rem > 0.5 && !anti_heg {
            return (false, format!("Cooling off after recent truce ({:.0}d left)", rem.ceil()));
        }
        if !anti_heg && self.allies_of(target).len() >= 2 {
            return (false, format!("{} already holds 2 alliances", self.polity_name(target)));
        }
        let op = self.opinion(proposer, target);
        let threshold = if anti_heg { -10.0 } else { 5.0 };
        if op >= threshold {
            let why = if anti_heg {
                format!("Will accept (opinion {op:+.0}; united against {})", self.polity_name(heg.unwrap()))
            } else {
                format!("Will accept (opinion {op:+.0})")
            };
            (true, why)
        } else {
            (false, format!("Refuses (opinion {op:+.0}, needs {threshold:+.0}+)"))
        }
    }

    pub fn propose_alliance(&mut self, proposer: usize, target: usize) -> Result<String, String> {
        if self.is_human_controlled(target) {
            if proposer == target {
                return Err("Cannot ally with yourself".into());
            }
            if !self.polities.get(proposer).is_some_and(|p| p.alive)
                || !self.polities.get(target).is_some_and(|p| p.alive)
            {
                return Err("That realm has fallen".into());
            }
            if self.are_allied(proposer, target) {
                return Err("Already allied".into());
            }
            if self.are_at_war(proposer, target) {
                return Err("Sign Peace before proposing an Alliance".into());
            }
            let truce = self.truce_remaining(proposer, target);
            if truce > 0.0 {
                return Err(format!("Truce active ({:.0}d left)", truce.ceil()));
            }
            if self.proposals.iter().any(|p| {
                p.from == proposer && p.to == target && matches!(p.kind, ProposalKind::Alliance)
            }) {
                return Err("Alliance proposal already pending".into());
            }
            let (pn, tn) = (self.polity_name(proposer).to_string(), self.polity_name(target).to_string());
            let id = self.next_id();
            self.proposals.push(DipProposal {
                id,
                from: proposer,
                to: target,
                kind: ProposalKind::Alliance,
                created_day: self.sim_days,
                expires_day: self.sim_days + PROPOSAL_EXPIRY_DAYS,
                reason: format!("{pn} proposes a bilateral Alliance (shared vision, supply & trade)"),
                terms: PeaceTerms::default(),
            });
            return Ok(format!("Alliance proposal sent to {tn}"));
        }
        let (ok, why) = self.will_accept_alliance(proposer, target);
        if !ok {
            return Err(why);
        }
        self.set_relation_state(proposer, target, DipState::Alliance, 0.0);
        self.polities[proposer].stats.alliances_formed += 1;
        self.polities[target].stats.alliances_formed += 1;
        let (pn, tn) = (self.polity_name(proposer).to_string(), self.polity_name(target).to_string());
        self.history.push_milestone(
            self.sim_days as f32,
            proposer,
            MilestoneKind::AllianceFormed,
            format!("{pn} & {tn} forged an Alliance"),
        );
        self.push_log(Some(proposer), format!("{pn} and {tn} forge an Alliance! (Shared vision, supply & trade)"));
        // If either ally is already fighting a hegemon that isn't allied to the other, share the coalition war.
        if let Some(h) = self.ai_hegemon() {
            if h != proposer && h != target && (self.are_at_war(proposer, h) || self.are_at_war(target, h)) {
                let hn = self.polity_name(h).to_string();
                for joiner in [proposer, target] {
                    if !self.are_at_war(joiner, h) && !self.are_allied(joiner, h) {
                        self.set_relation_state(joiner, h, DipState::War, 0.0);
                        let jn = self.polity_name(joiner).to_string();
                        self.push_log(Some(joiner), format!("{jn} joins the coalition war against {hn}!"));
                    }
                }
            }
        }
        Ok(format!("Alliance signed with {tn}"))
    }

    /// Propose a joint coalition (alliance + shared war against `hegemon`).
    /// Targets controlled by another human receive a timed dispatch; AI targets
    /// accept immediately when willing.
    pub fn propose_coalition(&mut self, proposer: usize, target: usize, hegemon: usize) -> Result<String, String> {
        if proposer == target || hegemon == proposer || hegemon == target {
            return Err("Invalid coalition participants".into());
        }
        if !self.polities.get(proposer).is_some_and(|p| p.alive)
            || !self.polities.get(target).is_some_and(|p| p.alive)
            || !self.polities.get(hegemon).is_some_and(|p| p.alive)
        {
            return Err("That realm has fallen".into());
        }
        if self.are_at_war(proposer, target) {
            return Err("Sign Peace before proposing a Coalition".into());
        }
        if self.are_allied(target, hegemon) {
            return Err(format!("{} is allied to {}", self.polity_name(target), self.polity_name(hegemon)));
        }
        if self.is_human_controlled(target) {
            if self.proposals.iter().any(|p| {
                p.from == proposer && p.to == target && p.kind == ProposalKind::Coalition(hegemon)
            }) {
                return Err("Coalition invite already pending".into());
            }
            let (pn, tn, hn) = (
                self.polity_name(proposer).to_string(),
                self.polity_name(target).to_string(),
                self.polity_name(hegemon).to_string(),
            );
            let id = self.next_id();
            self.proposals.push(DipProposal {
                id,
                from: proposer,
                to: target,
                kind: ProposalKind::Coalition(hegemon),
                created_day: self.sim_days,
                expires_day: self.sim_days + PROPOSAL_EXPIRY_DAYS,
                reason: format!("{pn} invites you into a Grand Coalition against {hn}"),
                terms: PeaceTerms::default(),
            });
            return Ok(format!("Coalition invite vs {hn} sent to {tn}"));
        }
        let op = self.opinion(proposer, target);
        if op < -15.0 {
            return Err(format!("{} refuses coalition (opinion {op:+.0})", self.polity_name(target)));
        }
        self.set_relation_state(proposer, target, DipState::Alliance, 0.0);
        if !self.are_at_war(proposer, hegemon) {
            self.set_relation_state(proposer, hegemon, DipState::War, 0.0);
        }
        if !self.are_at_war(target, hegemon) {
            self.set_relation_state(target, hegemon, DipState::War, 0.0);
        }
        let (pn, tn, hn) = (
            self.polity_name(proposer).to_string(),
            self.polity_name(target).to_string(),
            self.polity_name(hegemon).to_string(),
        );
        self.push_log(Some(proposer), format!("{pn} and {tn} form a Grand Coalition against {hn}!"));
        Ok(format!("Coalition formed with {tn} vs {hn}"))
    }

    fn break_alliance_with_reason(&mut self, a: usize, b: usize, log_msg: String) -> Result<String, String> {
        if !self.are_allied(a, b) {
            return Err(format!("Not allied with {}", self.polity_name(b)));
        }
        let until = self.sim_days + BREAK_ALLIANCE_TRUCE_DAYS;
        self.adjust_goodwill(a, b, BROKEN_PACT_GOODWILL_PEN);
        self.set_relation_state(a, b, DipState::Peace, until);
        let bn = self.polity_name(b).to_string();
        self.push_log(Some(a), log_msg);
        Ok(format!("Alliance with {bn} ended"))
    }

    pub fn break_alliance(&mut self, a: usize, b: usize) -> Result<String, String> {
        let (an, bn) = (self.polity_name(a).to_string(), self.polity_name(b).to_string());
        self.break_alliance_with_reason(
            a,
            b,
            format!("{an} dissolves its alliance with {bn} ({BREAK_ALLIANCE_TRUCE_DAYS:.0}d truce)."),
        )
    }

    /// Offer a white peace: both sides keep what they hold.
    pub fn offer_peace(&mut self, proposer: usize, target: usize) -> Result<String, String> {
        self.propose_peace(proposer, target, PeaceTerms::default())
    }

    /// Withdraw an outgoing diplomatic proposal sent by `actor`.
    pub fn cancel_proposal(&mut self, actor: usize, id: u32) -> Result<String, String> {
        let idx = self.proposals.iter().position(|p| p.id == id).ok_or("Dispatch expired")?;
        if self.proposals[idx].from != actor {
            return Err("Only the sender can withdraw that dispatch".into());
        }
        let prop = self.proposals.remove(idx);
        let tnm = self.polity_name(prop.to).to_string();
        Ok(format!("Withdrew proposal to {tnm}"))
    }

    pub fn accept_proposal(&mut self, id: u32) -> Result<String, String> {
        let idx = self.proposals.iter().position(|p| p.id == id).ok_or("Dispatch expired")?;
        let prop = self.proposals[idx].clone();
        if !self.polities.get(prop.from).is_some_and(|p| p.alive) || !self.polities.get(prop.to).is_some_and(|p| p.alive) {
            self.proposals.remove(idx);
            return Err("That realm has fallen".into());
        }
        if let ProposalKind::SubsidyDemand(gold) = prop.kind {
            if !self.are_allied(prop.from, prop.to) {
                self.proposals.remove(idx);
                return Err("You are no longer allied".into());
            }
            if self.polities[prop.to].treasury < gold as f32 {
                return Err(format!(
                    "Need {gold}g in treasury (have {:.0}g)",
                    self.polities[prop.to].treasury
                ));
            }
        }
        if matches!(prop.kind, ProposalKind::Peace) {
            if let Err(why) = self.check_peace_terms(prop.from, prop.to, &prop.terms) {
                // Keep the dispatch open while the signer can still find the gold.
                if self.polities[prop.to].treasury >= prop.terms.take_gold as f32 {
                    self.proposals.remove(idx);
                }
                return Err(why);
            }
        }
        self.proposals.remove(idx);
        let fnm = self.polity_name(prop.from).to_string();
        let tnm = self.polity_name(prop.to).to_string();
        match prop.kind {
            ProposalKind::Alliance => {
                self.set_relation_state(prop.from, prop.to, DipState::Alliance, 0.0);
                self.polities[prop.from].stats.alliances_formed += 1;
                self.polities[prop.to].stats.alliances_formed += 1;
                self.history.push_milestone(
                    self.sim_days as f32,
                    prop.to,
                    MilestoneKind::AllianceFormed,
                    format!("{tnm} & {fnm} forged an Alliance"),
                );
                self.push_log(Some(prop.to), format!("{tnm} accepts {fnm}'s Alliance! (Shared vision, supply & trade)"));
                Ok(format!("Allied with {fnm}"))
            }
            ProposalKind::Peace => {
                self.sign_peace(prop.from, prop.to, &prop.terms)?;
                Ok(format!("Peace signed with {fnm}"))
            }
            ProposalKind::Coalition(heg) => {
                self.set_relation_state(prop.from, prop.to, DipState::Alliance, 0.0);
                self.polities[prop.from].stats.alliances_formed += 1;
                self.polities[prop.to].stats.alliances_formed += 1;
                if heg != prop.from && heg != prop.to && self.polities.get(heg).is_some_and(|p| p.alive) {
                    if !self.are_at_war(prop.to, heg) {
                        self.set_relation_state(prop.to, heg, DipState::War, 0.0);
                    }
                    if !self.are_at_war(prop.from, heg) {
                        self.set_relation_state(prop.from, heg, DipState::War, 0.0);
                    }
                }
                let hnm = self.polity_name(heg).to_string();
                self.history.push_milestone(
                    self.sim_days as f32,
                    prop.to,
                    MilestoneKind::CoalitionFormed,
                    format!("{tnm} & {fnm} formed Coalition vs {hnm}"),
                );
                self.push_log(Some(prop.to), format!("{tnm} joins {fnm}'s Grand Coalition against {hnm}!"));
                Ok(format!("Joined Coalition with {fnm} vs {hnm}"))
            }
            ProposalKind::SubsidyDemand(gold) => {
                self.ensure_relations(DipState::Peace);
                self.polities[prop.to].treasury -= gold as f32;
                self.polities[prop.from].treasury += gold as f32;
                self.polities[prop.to].stats.subsidies_sent += gold as f32;
                self.polities[prop.from].stats.subsidies_received += gold as f32;
                self.adjust_goodwill(prop.from, prop.to, SUBSIDY_DEMAND_GOODWILL);
                let loy_until = self.sim_days + SUBSIDY_LOYALTY_DAYS;
                for (i, j) in [(prop.from, prop.to), (prop.to, prop.from)] {
                    self.relations[i][j].loyalty_until = self.relations[i][j].loyalty_until.max(loy_until);
                }
                self.refresh_opinions();
                self.push_log(
                    Some(prop.to),
                    format!(
                        "{tnm} pays {gold}g in alliance subsidies to {fnm} (+{SUBSIDY_DEMAND_GOODWILL:.0} opinion, {SUBSIDY_LOYALTY_DAYS:.0}d pact reassurance)."
                    ),
                );
                Ok(format!("Paid {gold}g subsidy to {fnm}"))
            }
        }
    }

    pub fn decline_proposal(&mut self, id: u32) -> Result<String, String> {
        let idx = self.proposals.iter().position(|p| p.id == id).ok_or("Dispatch expired")?;
        let prop = self.proposals.remove(idx);
        let fnm = self.polity_name(prop.from).to_string();
        let tnm = self.polity_name(prop.to).to_string();
        if let ProposalKind::SubsidyDemand(gold) = prop.kind {
            if self.are_allied(prop.from, prop.to) {
                let _ = self.break_alliance_with_reason(
                    prop.from,
                    prop.to,
                    format!(
                        "{fnm} dissolves its alliance with {tnm} after {tnm} refused its {gold}g subsidy demand ({BREAK_ALLIANCE_TRUCE_DAYS:.0}d truce)."
                    ),
                );
                return Ok(format!(
                    "Refused {fnm}'s {gold}g demand — alliance dissolved ({BREAK_ALLIANCE_TRUCE_DAYS:.0}d truce)"
                ));
            }
        }
        Ok(format!("Declined proposal from {fnm}"))
    }

    pub fn set_war_target(&mut self, owner: usize, lat: f32, lon: f32, label: String) {
        self.war_targets.retain(|w| w.owner != owner);
        self.war_targets.push(WarTarget {
            owner,
            lat,
            lon,
            label: label.clone(),
            set_day: self.sim_days,
        });
        let nm = self.polity_name(owner).to_string();
        self.push_log(Some(owner), format!("{nm} marks {label} as the Allied War Target."));
    }

    pub fn clear_war_target(&mut self, owner: usize) {
        self.war_targets.retain(|w| w.owner != owner);
    }

    pub fn war_target_of(&self, owner: usize) -> Option<&WarTarget> {
        self.war_targets.iter().find(|w| w.owner == owner)
    }

    /// War targets set by any ally of `pid` (used by allied AI realms to converge).
    pub fn allied_war_targets(&self, pid: usize) -> Vec<WarTarget> {
        self.war_targets
            .iter()
            .filter(|w| self.are_allied(pid, w.owner))
            .cloned()
            .collect()
    }

    // ---- Military fog of war ------------------------------------------------

    /// The living player realm, if any.
    pub fn live_player(&self) -> Option<usize> {
        self.polities.iter().position(|p| p.is_player && p.alive)
    }

    /// Fog applies: enabled and a living player realm to see for.
    pub fn fog_active(&self) -> bool {
        self.fog_enabled && self.live_player().is_some()
    }

    /// Player's live visibility (0..1) at `(lat, lon)`, bilinear on the
    /// snapshot grid. 1.0 when fog is off or there is no living player.
    pub fn vision_at(&self, lat: f32, lon: f32) -> f32 {
        if !self.fog_active() || self.vision.len() != SNAP_CELLS {
            return 1.0;
        }
        let (u, v) = crate::continuum::latlon_to_uv(lat, lon);
        let (w, h) = (SNAP_W as i32, SNAP_H as i32);
        let fx = u * w as f32 - 0.5;
        let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let xa = (x0 as i32).rem_euclid(w) as usize;
        let xb = (x0 as i32 + 1).rem_euclid(w) as usize;
        let ya = y0 as usize;
        let yb = (y0 as i32 + 1).min(h - 1) as usize;
        let at = |x: usize, y: usize| self.vision[y * SNAP_W + x];
        let top = at(xa, ya) + (at(xb, ya) - at(xa, ya)) * tx;
        let bot = at(xa, yb) + (at(xb, yb) - at(xa, yb)) * tx;
        (top + (bot - top) * ty).clamp(0.0, 1.0)
    }

    /// Live sight of the player at `(lat, lon)` (always true with fog off).
    pub fn is_visible_to_player(&self, lat: f32, lon: f32) -> bool {
        !self.fog_enabled || self.vision_at(lat, lon) >= VISIBLE_LEVEL
    }

    /// Exact symmetric fog-of-war sight check for ANY polity `pid` (including AI).
    /// Applies the same fluid territory, allied shared vision, elevation-boosted
    /// sight discs, and mountain-ridge LOS shadowing that govern the player.
    pub fn polity_sees_point(&self, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> bool {
        if !self.fog_enabled {
            return true;
        }
        if self.live_player() == Some(pid) {
            return self.is_visible_to_player(lat, lon);
        }
        let n = self.polities.len().min(MAX_POLITIES);
        let land = snap.sample_land(lat, lon);
        for (o, v) in land.iter() {
            if o < n && v >= 0.10 && self.is_friendly(pid, o) {
                return true;
            }
        }
        let sea = snap.sample_sea(lat, lon);
        for (o, v) in sea.iter() {
            if o < n && v >= 0.12 && self.is_friendly(pid, o) {
                return true;
            }
        }
        let eff = self.polity_effects(pid);
        let target_u = latlon_to_unit(lat, lon);
        let mut eff_cache: [Option<(f32, f32)>; MAX_POLITIES] = [None; MAX_POLITIES];
        let mut get_v_r = |owner: usize| -> (f32, f32) {
            if owner < MAX_POLITIES {
                if let Some(vr) = eff_cache[owner] {
                    return vr;
                }
                let e = self.polity_effects(owner);
                let vr = (e.vision_mult, eff.ridge_shadow_mult.min(e.ridge_shadow_mult));
                eff_cache[owner] = Some(vr);
                vr
            } else {
                (1.0, eff.ridge_shadow_mult)
            }
        };
        let mut check = |obs_la: f32, obs_lo: f32, base_r: f32, hg: bool, obs_owner: usize| -> bool {
            let (vmult, ridge_mult) = get_v_r(obs_owner);
            let max_r = base_r * vmult * if hg { 1.35 } else { 1.0 };
            let cos_max = (max_r / crate::continuum::EARTH_RADIUS_KM).cos();
            let obs_u = latlon_to_unit(obs_la, obs_lo);
            let dot = target_u.dot(obs_u);
            if dot < cos_max {
                return false;
            }
            let r = if hg {
                self.effective_vision_km(obs_la, obs_lo, base_r * vmult)
            } else {
                base_r * vmult
            };
            let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
            if d >= r {
                return false;
            }
            let falloff = 1.0 - smoothstep(0.78 * r, r, d);
            if falloff < VISIBLE_LEVEL {
                return false;
            }
            falloff * self.los_transmittance_scaled(obs_la, obs_lo, lat, lon, ridge_mult) >= VISIBLE_LEVEL
        };
        for c in &self.cities {
            if self.is_friendly(pid, c.owner) {
                let r = if c.is_port() { PORT_VISION_KM } else { CITY_VISION_KM };
                if check(c.lat, c.lon, r, !c.is_port(), c.owner) {
                    return true;
                }
            }
        }
        for a in &self.armies {
            if self.is_friendly(pid, a.owner) && check(a.lat, a.lon, ARMY_VISION_KM, !a.embarked, a.owner) {
                return true;
            }
        }
        for f in &self.fleets {
            if self.is_friendly(pid, f.owner) && check(f.lat, f.lon, FLEET_VISION_KM, false, f.owner) {
                return true;
            }
        }
        for s in &self.scouts {
            if self.is_friendly(pid, s.owner) && check(s.lat, s.lon, SCOUT_VISION_KM, !s.embarked, s.owner) {
                return true;
            }
        }
        for l in &self.lanes {
            if l.throughput > LANE_VISION_MIN_THROUGHPUT
                && (self.is_friendly(pid, l.owner) || l.partner_owner.is_some_and(|p| self.is_friendly(pid, p)))
            {
                for &(sla, slo) in l.samples.iter().step_by(2) {
                    if check(sla, slo, LANE_VISION_KM, false, l.owner) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Build a reusable per-polity sight cache for batch visibility queries during an AI turn.
    fn build_sight_cache(&self, pid: usize) -> PolitySightCache {
        let n = self.polities.len().min(MAX_POLITIES);
        let mut friendly_mask = 0u64;
        let mut vr = [(1.0f32, 1.0f32); MAX_POLITIES];
        let own_ridge = self.polity_effects(pid).ridge_shadow_mult;
        for o in 0..n {
            if self.is_friendly(pid, o) {
                friendly_mask |= 1u64 << o;
                let e = self.polity_effects(o);
                vr[o] = (e.vision_mult, own_ridge.min(e.ridge_shadow_mult));
            }
        }
        let mut discs = Vec::new();
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let mut push_disc = |lat: f32, lon: f32, base_r: f32, hg: bool, owner: usize| {
            let (vm, rm) = if owner < MAX_POLITIES { vr[owner] } else { (1.0, own_ridge) };
            let r = if hg {
                self.effective_vision_km(lat, lon, base_r * vm)
            } else {
                base_r * vm
            };
            let u = latlon_to_unit(lat, lon);
            let half_ang = (0.5 * r / crate::continuum::EARTH_RADIUS_KM).min(std::f32::consts::FRAC_PI_2);
            let chord_r = 2.0 * half_ang.sin();
            let ext = Vec3::splat(chord_r);
            aabb_min = aabb_min.min(u - ext);
            aabb_max = aabb_max.max(u + ext);
            discs.push(SightDisc {
                u,
                cos_r: (r / crate::continuum::EARTH_RADIUS_KM).cos(),
                r,
                lat,
                lon,
                ridge_mult: rm,
            });
        };
        let is_fr = |owner: usize| owner < MAX_POLITIES && (friendly_mask & (1u64 << owner)) != 0;
        for c in &self.cities {
            if is_fr(c.owner) {
                let r = if c.is_port() { PORT_VISION_KM } else { CITY_VISION_KM };
                push_disc(c.lat, c.lon, r, !c.is_port(), c.owner);
            }
        }
        for a in &self.armies {
            if is_fr(a.owner) {
                push_disc(a.lat, a.lon, ARMY_VISION_KM, !a.embarked, a.owner);
            }
        }
        for f in &self.fleets {
            if is_fr(f.owner) {
                push_disc(f.lat, f.lon, FLEET_VISION_KM, false, f.owner);
            }
        }
        for s in &self.scouts {
            if is_fr(s.owner) {
                push_disc(s.lat, s.lon, SCOUT_VISION_KM, !s.embarked, s.owner);
            }
        }
        for l in &self.lanes {
            if l.throughput > LANE_VISION_MIN_THROUGHPUT
                && (is_fr(l.owner) || l.partner_owner.is_some_and(is_fr))
            {
                for &(sla, slo) in l.samples.iter().step_by(2) {
                    push_disc(sla, slo, LANE_VISION_KM, false, l.owner);
                }
            }
        }
        PolitySightCache {
            pid,
            friendly_mask,
            discs,
            aabb_min,
            aabb_max,
        }
    }

    fn sight_cache_sees(&self, cache: &PolitySightCache, snap: &FieldSnapshot, lat: f32, lon: f32) -> bool {
        if !self.fog_enabled {
            return true;
        }
        if self.live_player() == Some(cache.pid) {
            return self.is_visible_to_player(lat, lon);
        }
        let fm = cache.friendly_mask;
        let land = snap.sample_land(lat, lon);
        for (o, v) in land.iter() {
            if o < MAX_POLITIES && v >= 0.10 && (fm & (1u64 << o)) != 0 {
                return true;
            }
        }
        let sea = snap.sample_sea(lat, lon);
        for (o, v) in sea.iter() {
            if o < MAX_POLITIES && v >= 0.12 && (fm & (1u64 << o)) != 0 {
                return true;
            }
        }
        if cache.discs.is_empty() {
            return false;
        }
        let target_u = latlon_to_unit(lat, lon);
        if target_u.x < cache.aabb_min.x
            || target_u.x > cache.aabb_max.x
            || target_u.y < cache.aabb_min.y
            || target_u.y > cache.aabb_max.y
            || target_u.z < cache.aabb_min.z
            || target_u.z > cache.aabb_max.z
        {
            return false;
        }
        for d in &cache.discs {
            let dot = target_u.dot(d.u);
            if dot < d.cos_r {
                continue;
            }
            let dist = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
            if dist >= d.r {
                continue;
            }
            let falloff = 1.0 - smoothstep(0.78 * d.r, d.r, dist);
            if falloff < VISIBLE_LEVEL {
                continue;
            }
            if falloff * self.los_transmittance_scaled(d.lat, d.lon, lat, lon, d.ridge_mult) >= VISIBLE_LEVEL {
                return true;
            }
        }
        false
    }

    /// Refresh polity `pid`'s intel contacts using its own live vision (symmetric for humans and AI).
    fn update_ai_intel_with_cache(&mut self, snap: &FieldSnapshot, pid: usize, cache: &PolitySightCache) {
        if self.intel_by_polity.len() < self.polities.len() {
            self.intel_by_polity.resize_with(self.polities.len(), Vec::new);
        }
        let now = self.sim_days;
        struct SeenUnit {
            id: u32,
            kind: ContactKind,
            owner: usize,
            idx: usize,
            lat: f32,
            lon: f32,
            size: f32,
            live: bool,
        }
        let mut seen: Vec<SeenUnit> = Vec::with_capacity(self.armies.len() + self.fleets.len() + self.scouts.len());
        let fm = cache.friendly_mask;
        let is_fr = |owner: usize| owner < MAX_POLITIES && (fm & (1u64 << owner)) != 0;
        for (idx, a) in self.armies.iter().enumerate() {
            if is_fr(a.owner) {
                continue;
            }
            let live = self.sight_cache_sees(cache, snap, a.lat, a.lon);
            seen.push(SeenUnit {
                id: a.id,
                kind: ContactKind::Army,
                owner: a.owner,
                idx,
                lat: a.lat,
                lon: a.lon,
                size: a.men_k,
                live,
            });
        }
        for (idx, f) in self.fleets.iter().enumerate() {
            if is_fr(f.owner) {
                continue;
            }
            let live = self.sight_cache_sees(cache, snap, f.lat, f.lon);
            seen.push(SeenUnit {
                id: f.id,
                kind: ContactKind::Fleet,
                owner: f.owner,
                idx,
                lat: f.lat,
                lon: f.lon,
                size: f.strength,
                live,
            });
        }
        for (idx, s) in self.scouts.iter().enumerate() {
            if is_fr(s.owner) {
                continue;
            }
            let live = self.sight_cache_sees(cache, snap, s.lat, s.lon);
            seen.push(SeenUnit {
                id: s.id,
                kind: ContactKind::Scout,
                owner: s.owner,
                idx,
                lat: s.lat,
                lon: s.lon,
                size: 1.0,
                live,
            });
        }
        let mut intel = std::mem::take(&mut self.intel_by_polity[pid]);
        for c in &mut intel {
            if !seen.iter().any(|s| s.id == c.entity_id) {
                c.live_visible = false;
            }
        }
        for s in &seen {
            match intel.iter_mut().find(|c| c.entity_id == s.id) {
                Some(c) if s.live => {
                    c.lat = s.lat;
                    c.lon = s.lon;
                    c.size_val = s.size;
                    c.owner = s.owner;
                    c.last_seen_day = now;
                    c.live_visible = true;
                }
                Some(c) => c.live_visible = false,
                None if s.live => {
                    let name = match s.kind {
                        ContactKind::Army => self.armies[s.idx].name.clone(),
                        ContactKind::Fleet => self.fleets[s.idx].name.clone(),
                        ContactKind::Scout => self.scouts[s.idx].name.clone(),
                    };
                    intel.push(IntelContact {
                        entity_id: s.id,
                        kind: s.kind,
                        owner: s.owner,
                        name,
                        lat: s.lat,
                        lon: s.lon,
                        size_val: s.size,
                        last_seen_day: now,
                        live_visible: true,
                    });
                }
                None => {}
            }
        }
        let mut kept = Vec::with_capacity(intel.len());
        for c in intel {
            if c.live_visible {
                kept.push(c);
                continue;
            }
            if now - c.last_seen_day > INTEL_FADE_DAYS || !self.polities.get(c.owner).is_some_and(|p| p.alive) {
                continue;
            }
            if self.sight_cache_sees(cache, snap, c.lat, c.lon) {
                let near = seen
                    .iter()
                    .find(|s| s.id == c.entity_id)
                    .is_some_and(|s| great_circle_km(s.lat, s.lon, c.lat, c.lon) <= INTEL_CLEAR_KM);
                if !near {
                    continue;
                }
            }
            kept.push(c);
        }
        self.intel_by_polity[pid] = kept;
    }

    /// Recompute live + ghost intel contacts for any polity `pid`.
    pub fn refresh_polity_intel(&mut self, snap: &FieldSnapshot, pid: usize) {
        if pid >= self.polities.len() || !self.polities[pid].alive {
            if let Some(slot) = self.intel_by_polity.get_mut(pid) {
                slot.clear();
            }
            return;
        }
        let cache = self.build_sight_cache(pid);
        self.update_ai_intel_with_cache(snap, pid, &cache);
    }

    /// All intel contacts (live and last-seen ghosts) recorded for `pid`.
    pub fn intel_for(&self, pid: usize) -> &[IntelContact] {
        self.intel_by_polity.get(pid).map_or(&[], Vec::as_slice)
    }

    /// Last-seen ghost contacts for polity `pid` (fog only).
    pub fn ghost_contacts_for(&self, pid: usize) -> impl Iterator<Item = &IntelContact> {
        let fog = self.fog_enabled && self.polities.get(pid).is_some_and(|p| p.alive);
        self.intel_for(pid).iter().filter(move |c| fog && !c.live_visible)
    }

    /// Sight radius (km) of one of the player's units on flat ground.
    pub fn sight_km(target: PursuitTarget) -> f32 {
        match target {
            PursuitTarget::Army(_) => ARMY_VISION_KM,
            PursuitTarget::Fleet(_) => FLEET_VISION_KM,
            PursuitTarget::Scout(_) => SCOUT_VISION_KM,
        }
    }

    /// Exact raster elevation (m, >= 0) at `(lat, lon)` from the cached 0.25 deg grid.
    fn elev_m_at(&self, lat: f32, lon: f32) -> f32 {
        if self.elev_w == 0 || self.elev_h == 0 || self.elev_grid.len() != self.elev_w * self.elev_h {
            return 0.0;
        }
        let (u, v) = crate::continuum::latlon_to_uv(lat, lon);
        let x = ((u * self.elev_w as f32) as usize).min(self.elev_w - 1);
        let y = ((v * self.elev_h as f32) as usize).min(self.elev_h - 1);
        self.elev_grid[y * self.elev_w + x] as f32
    }

    /// Elevation-boosted sight radius (km) from `(lat, lon)` for a given flat-ground `base_r`.
    /// Standing on highlands/ridges expands the horizon by up to +35% at 2,000 m.
    pub fn effective_vision_km(&self, lat: f32, lon: f32, base_r: f32) -> f32 {
        let elev = self.elev_m_at(lat, lon);
        base_r * (1.0 + 0.35 * (elev / 2000.0).clamp(0.0, 1.0))
    }

    /// Elevation- and optics-boosted sight radius (km) of a specific unit at its current position.
    pub fn unit_vision_km(&self, target: PursuitTarget, lat: f32, lon: f32) -> f32 {
        let owner = match target {
            PursuitTarget::Army(id) => self.army(id).map(|u| u.owner),
            PursuitTarget::Fleet(id) => self.fleet(id).map(|u| u.owner),
            PursuitTarget::Scout(id) => self.scout(id).map(|u| u.owner),
        };
        let vmult = owner.map_or(1.0, |o| self.polity_effects(o).vision_mult);
        let base = Self::sight_km(target) * vmult;
        if matches!(target, PursuitTarget::Fleet(_)) {
            base
        } else {
            self.effective_vision_km(lat, lon, base)
        }
    }

    /// Line-of-sight transmittance (`0.0` blocked by a mountain wall .. `1.0` clear)
    /// between an observer at `(lat1, lon1)` and a target at `(lat2, lon2)`.
    /// Samples the 0.25 deg (~27 km) elevation grid along 7 intermediate steps.
    pub fn los_transmittance(&self, lat1: f32, lon1: f32, lat2: f32, lon2: f32) -> f32 {
        self.los_transmittance_scaled(lat1, lon1, lat2, lon2, 1.0)
    }

    /// Mountain-ridge line-of-sight transmittance with `ridge_shadow_mult`
    /// (`1.0` full ground shadow, `0.5` with Aerial Recon).
    pub fn los_transmittance_scaled(&self, lat1: f32, lon1: f32, lat2: f32, lon2: f32, ridge_shadow_mult: f32) -> f32 {
        if self.elev_grid.is_empty() {
            return 1.0;
        }
        let d = great_circle_km(lat1, lon1, lat2, lon2);
        if d <= 65.0 {
            return 1.0;
        }
        let obs_h = self.elev_m_at(lat1, lon1);
        let tgt_h = self.elev_m_at(lat2, lon2);
        let mut dlon = lon2 - lon1;
        if dlon > std::f32::consts::PI {
            dlon -= std::f32::consts::TAU;
        } else if dlon < -std::f32::consts::PI {
            dlon += std::f32::consts::TAU;
        }
        let mut max_obstruction = 0.0f32;
        for step in 1..=7 {
            let t = step as f32 / 8.0;
            let ml = lat1 + (lat2 - lat1) * t;
            let mo = lon1 + dlon * t;
            let ridge_h = self.elev_m_at(ml, mo);
            let los_h = obs_h * (1.0 - t) + tgt_h * t + 220.0;
            let over = ridge_h - los_h;
            if over > max_obstruction {
                max_obstruction = over;
            }
        }
        1.0 - ridge_shadow_mult.clamp(0.0, 1.0) * smoothstep(550.0, 1250.0, max_obstruction)
    }

    /// Distance (km) along `bearing_rad` from `(lat, lon)` where live vision drops
    /// below `VISIBLE_LEVEL` (used to draw the true mountain-clipped sight contour).
    pub fn horizon_distance_km(&self, lat: f32, lon: f32, bearing_rad: f32, base_r: f32, high_ground: bool) -> f32 {
        let ridge_mult = self
            .live_player()
            .map_or(1.0, |me| self.polity_effects(me).ridge_shadow_mult);
        let max_r = if high_ground {
            self.effective_vision_km(lat, lon, base_r)
        } else {
            base_r
        };
        let inner = 0.78 * max_r;
        let steps = 24;
        let mut prev_d = 0.0f32;
        let mut prev_v = 1.0f32;
        let mut reach = max_r;
        for s in 1..=steps {
            let d = max_r * (s as f32 / steps as f32);
            let (la, lo) = destination_ll(lat, lon, bearing_rad, d);
            let v = (1.0 - smoothstep(inner, max_r, d)) * self.los_transmittance_scaled(lat, lon, la, lo, ridge_mult);
            if v < VISIBLE_LEVEL {
                let denom = (prev_v - v).max(1e-4);
                let frac = ((prev_v - VISIBLE_LEVEL) / denom).clamp(0.0, 1.0);
                reach = prev_d + (d - prev_d) * frac;
                break;
            }
            prev_d = d;
            prev_v = v;
        }
        reach.max(60.0)
    }

    /// Sight discs `(lat, lon, optics_scaled_radius_km, high_ground_bonus, ridge_shadow_mult)`
    /// of `pid`'s and its allies' assets (allies share live vision through the fog).
    fn sight_discs(&self, pid: usize) -> Vec<(f32, f32, f32, bool, f32)> {
        let mut d = Vec::new();
        let own_ridge = self.polity_effects(pid).ridge_shadow_mult;
        let rad = |owner: usize, base: f32| -> (f32, f32) {
            let eff = self.polity_effects(owner);
            (base * eff.vision_mult, eff.ridge_shadow_mult.min(own_ridge))
        };
        d.extend(self.cities.iter().filter(|c| self.is_friendly(pid, c.owner)).map(|c| {
            let base = if c.is_under_construction() {
                90.0
            } else if c.is_port() {
                PORT_VISION_KM
            } else {
                CITY_VISION_KM
            };
            let (r, rm) = rad(c.owner, base);
            (c.lat, c.lon, r, !c.is_under_construction() && !c.is_port(), rm)
        }));
        d.extend(self.armies.iter().filter(|a| self.is_friendly(pid, a.owner)).map(|a| {
            let (r, rm) = rad(a.owner, ARMY_VISION_KM);
            (a.lat, a.lon, r, !a.embarked, rm)
        }));
        d.extend(self.fleets.iter().filter(|f| self.is_friendly(pid, f.owner)).map(|f| {
            let (r, rm) = rad(f.owner, FLEET_VISION_KM);
            (f.lat, f.lon, r, false, rm)
        }));
        d.extend(self.scouts.iter().filter(|s| self.is_friendly(pid, s.owner)).map(|s| {
            let (r, rm) = rad(s.owner, SCOUT_VISION_KM);
            (s.lat, s.lon, r, !s.embarked, rm)
        }));
        for l in self.lanes.iter().filter(|l| {
            (self.is_friendly(pid, l.owner) || l.partner_owner.is_some_and(|p| self.is_friendly(pid, p)))
                && l.throughput > LANE_VISION_MIN_THROUGHPUT
        }) {
            let (r, rm) = rad(l.owner, LANE_VISION_KM);
            d.extend(l.samples.iter().step_by(2).map(move |&(la, lo)| (la, lo, r, false, rm)));
        }
        d
    }

    /// Recompute the player's live vision grid: the snapshot base (own land /
    /// sea fields) maxed with elevation-aware, optics-scaled, ridge-shadowed sight discs.
    pub fn refresh_vision(&mut self) {
        if self.vision.len() != SNAP_CELLS {
            self.vision = vec![0.0; SNAP_CELLS];
        }
        if self.vision_base.len() != SNAP_CELLS {
            self.vision_base = vec![0.0; SNAP_CELLS];
        }
        let Some(me) = self.live_player() else {
            self.vision.fill(1.0);
            return;
        };
        let discs = self.sight_discs(me);
        let mut vis = std::mem::take(&mut self.vision);
        vis.copy_from_slice(&self.vision_base);
        let row_deg = 180.0 / SNAP_H as f32;
        let col_deg = 360.0 / SNAP_W as f32;
        for (lat, lon, base_r, hg, ridge_mult) in discs {
            let r = if hg { self.effective_vision_km(lat, lon, base_r) } else { base_r };
            let inner = 0.78 * r;
            let disc_u = latlon_to_unit(lat, lon);
            let cos_r = (r / crate::continuum::EARTH_RADIUS_KM).cos();
            let dlat_deg = r / 111.2 + row_deg;
            let lat_deg = lat.to_degrees();
            let y0 = (((90.0 - (lat_deg + dlat_deg)) / row_deg).floor().max(0.0)) as usize;
            let y1 = ((((90.0 - (lat_deg - dlat_deg)) / row_deg).ceil()) as usize).min(SNAP_H - 1);
            let (u, _) = crate::continuum::latlon_to_uv(lat, lon);
            let cx = (u * SNAP_W as f32) as i32;
            for y in y0..=y1 {
                let (clat, _) = snap_cell_center(y * SNAP_W);
                let span = ((r / (111.2 * clat.cos().max(0.02))) / col_deg).ceil() as i32 + 1;
                let full_row = 2 * span + 1 >= SNAP_W as i32;
                let (xa, xb) = if full_row { (0, SNAP_W as i32 - 1) } else { (cx - span, cx + span) };
                for xx in xa..=xb {
                    let x = xx.rem_euclid(SNAP_W as i32) as usize;
                    let i = y * SNAP_W + x;
                    let dot = self.snap_cells[i].center.dot(disc_u);
                    if dot < cos_r {
                        continue;
                    }
                    let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                    if d >= r {
                        continue;
                    }
                    let falloff = 1.0 - smoothstep(inner, r, d);
                    if falloff <= vis[i] {
                        continue;
                    }
                    let (la, lo) = snap_cell_center(i);
                    let v = falloff * self.los_transmittance_scaled(lat, lon, la, lo, ridge_mult);
                    if v > vis[i] {
                        vis[i] = v;
                    }
                }
            }
        }
        self.vision = vis;
    }

    /// Compute the full `SNAP_W x SNAP_H` live vision grid for any polity `pid`
    /// (for per-client fog rendering and server-side fog-masked snapshots).
    pub fn vision_grid_for(&self, snap: &FieldSnapshot, pid: usize) -> Vec<f32> {
        if !self.fog_enabled || !self.polities.get(pid).is_some_and(|p| p.alive) || pid >= MAX_POLITIES {
            return vec![1.0; SNAP_CELLS];
        }
        let shared: Vec<usize> = (0..self.polities.len().min(MAX_POLITIES))
            .filter(|&p| self.is_friendly(pid, p))
            .collect();
        let mut vis = vec![0.0f32; SNAP_CELLS];
        for (i, v) in vis.iter_mut().enumerate() {
            let land = snap
                .land
                .get(i)
                .map_or(0.0, |c| shared.iter().map(|&p| c[p]).fold(0.0f32, f32::max));
            let sea = snap
                .sea
                .get(i)
                .map_or(0.0, |c| shared.iter().map(|&p| c[p]).fold(0.0f32, f32::max));
            *v = smoothstep(0.05, 0.14, land).max(smoothstep(0.06, 0.16, sea));
        }
        let discs = self.sight_discs(pid);
        let row_deg = 180.0 / SNAP_H as f32;
        let col_deg = 360.0 / SNAP_W as f32;
        for (lat, lon, base_r, hg, ridge_mult) in discs {
            let r = if hg { self.effective_vision_km(lat, lon, base_r) } else { base_r };
            let inner = 0.78 * r;
            let disc_u = latlon_to_unit(lat, lon);
            let cos_r = (r / crate::continuum::EARTH_RADIUS_KM).cos();
            let dlat_deg = r / 111.2 + row_deg;
            let lat_deg = lat.to_degrees();
            let y0 = (((90.0 - (lat_deg + dlat_deg)) / row_deg).floor().max(0.0)) as usize;
            let y1 = ((((90.0 - (lat_deg - dlat_deg)) / row_deg).ceil()) as usize).min(SNAP_H - 1);
            let (u, _) = crate::continuum::latlon_to_uv(lat, lon);
            let cx = (u * SNAP_W as f32) as i32;
            for y in y0..=y1 {
                let (clat, _) = snap_cell_center(y * SNAP_W);
                let span = ((r / (111.2 * clat.cos().max(0.02))) / col_deg).ceil() as i32 + 1;
                let full_row = 2 * span + 1 >= SNAP_W as i32;
                let (xa, xb) = if full_row { (0, SNAP_W as i32 - 1) } else { (cx - span, cx + span) };
                for xx in xa..=xb {
                    let x = xx.rem_euclid(SNAP_W as i32) as usize;
                    let i = y * SNAP_W + x;
                    let dot = self.snap_cells[i].center.dot(disc_u);
                    if dot < cos_r {
                        continue;
                    }
                    let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                    if d >= r {
                        continue;
                    }
                    let falloff = 1.0 - smoothstep(inner, r, d);
                    if falloff <= vis[i] {
                        continue;
                    }
                    let (la, lo) = snap_cell_center(i);
                    let v = falloff * self.los_transmittance_scaled(lat, lon, la, lo, ridge_mult);
                    if v > vis[i] {
                        vis[i] = v;
                    }
                }
            }
        }
        vis
    }

    /// Rebuild the fluid part of the player's vision from a fresh snapshot
    /// (including allied polities' territory & sea control).
    fn rebuild_vision_base(&mut self, snap: &FieldSnapshot) {
        if self.vision_base.len() != SNAP_CELLS {
            self.vision_base = vec![0.0; SNAP_CELLS];
        }
        let Some(me) = self.live_player().filter(|&p| p < MAX_POLITIES) else { return };
        let shared: Vec<usize> = (0..self.polities.len().min(MAX_POLITIES))
            .filter(|&p| self.is_friendly(me, p))
            .collect();
        for (i, v) in self.vision_base.iter_mut().enumerate() {
            let land = snap
                .land
                .get(i)
                .map_or(0.0, |c| shared.iter().map(|&p| c[p]).fold(0.0f32, f32::max));
            let sea = snap
                .sea
                .get(i)
                .map_or(0.0, |c| shared.iter().map(|&p| c[p]).fold(0.0f32, f32::max));
            *v = smoothstep(0.05, 0.14, land).max(smoothstep(0.06, 0.16, sea));
        }
    }

    /// `(owner, lat, lon, name, embarked)` of a pursuit target, if it exists.
    pub fn target_info(&self, t: PursuitTarget) -> Option<(usize, f32, f32, &str, bool)> {
        match t {
            PursuitTarget::Army(id) => self.army(id).map(|a| (a.owner, a.lat, a.lon, a.name.as_str(), a.embarked)),
            PursuitTarget::Fleet(id) => self.fleet(id).map(|f| (f.owner, f.lat, f.lon, f.name.as_str(), true)),
            PursuitTarget::Scout(id) => self.scout(id).map(|s| (s.owner, s.lat, s.lon, s.name.as_str(), s.embarked)),
        }
    }

    /// The live rival unit `t` is visible to the player (and exists).
    pub fn target_visible(&self, t: PursuitTarget) -> bool {
        self.target_info(t).is_some_and(|(_, la, lo, _, _)| self.is_visible_to_player(la, lo))
    }

    /// Last-seen ghost contacts (fog only).
    pub fn ghost_contacts(&self) -> impl Iterator<Item = &IntelContact> {
        let fog = self.fog_active();
        self.intel.iter().filter(move |c| fog && !c.live_visible)
    }

    /// Track rival units through the player's live vision: refresh sightings,
    /// leave ghosts where units slip into the fog, and drop ghosts that faded
    /// (45 days), whose spot was scouted empty, or whose realm fell.
    fn update_intel(&mut self) {
        let Some(me) = self.live_player() else {
            self.intel.clear();
            return;
        };
        let now = self.sim_days;
        let mut seen: Vec<(u32, ContactKind, usize, String, f32, f32, f32)> = Vec::new();
        for a in self.armies.iter().filter(|a| a.owner != me) {
            seen.push((a.id, ContactKind::Army, a.owner, a.name.clone(), a.lat, a.lon, a.men_k));
        }
        for f in self.fleets.iter().filter(|f| f.owner != me) {
            seen.push((f.id, ContactKind::Fleet, f.owner, f.name.clone(), f.lat, f.lon, f.strength));
        }
        for s in self.scouts.iter().filter(|s| s.owner != me) {
            seen.push((s.id, ContactKind::Scout, s.owner, s.name.clone(), s.lat, s.lon, 1.0));
        }
        let mut intel = std::mem::take(&mut self.intel);
        // Units no longer on the map are no longer live (were they seen dying?
        // the sweep rule below decides).
        for c in &mut intel {
            if !seen.iter().any(|s| s.0 == c.entity_id) {
                c.live_visible = false;
            }
        }
        for (id, kind, owner, name, lat, lon, size) in &seen {
            let live = self.vision_at(*lat, *lon) >= VISIBLE_LEVEL;
            match intel.iter_mut().find(|c| c.entity_id == *id) {
                Some(c) if live => {
                    c.lat = *lat;
                    c.lon = *lon;
                    c.size_val = *size;
                    c.owner = *owner;
                    c.name.clone_from(name);
                    c.last_seen_day = now;
                    c.live_visible = true;
                }
                Some(c) => c.live_visible = false,
                None if live => intel.push(IntelContact {
                    entity_id: *id,
                    kind: *kind,
                    owner: *owner,
                    name: name.clone(),
                    lat: *lat,
                    lon: *lon,
                    size_val: *size,
                    last_seen_day: now,
                    live_visible: true,
                }),
                None => {}
            }
        }
        intel.retain(|c| {
            if c.live_visible {
                return true;
            }
            if now - c.last_seen_day > INTEL_FADE_DAYS {
                return false;
            }
            if !self.polities.get(c.owner).is_some_and(|p| p.alive) {
                return false;
            }
            if self.vision_at(c.lat, c.lon) >= SWEEP_LEVEL {
                // We can see the spot: keep the ghost only if the unit is still there.
                let near = seen
                    .iter()
                    .find(|s| s.0 == c.entity_id)
                    .is_some_and(|s| great_circle_km(s.4, s.5, c.lat, c.lon) <= INTEL_CLEAR_KM);
                return near;
            }
            true
        });
        self.intel = intel;
        if self.intel_by_polity.len() < self.polities.len() {
            self.intel_by_polity.resize_with(self.polities.len(), Vec::new);
        }
        if me < self.intel_by_polity.len() {
            self.intel_by_polity[me] = self.intel.clone();
        }
    }

    pub fn polity_colors(&self) -> [[f32; 3]; MAX_POLITIES] {
        let mut out = palette();
        for p in self.polities.iter().take(MAX_POLITIES) {
            out[p.id] = p.color;
        }
        out
    }

    /// `(land_lat, land_lon, water_lat, water_lon)` of `pid`'s and its allies' operational coastal cities.
    pub fn friendly_ports(&self, pid: usize) -> Vec<(f32, f32, f32, f32)> {
        self.cities
            .iter()
            .filter(|c| !c.is_under_construction() && self.is_friendly(pid, c.owner))
            .filter_map(|c| c.harbour.as_ref().map(|h| (c.lat, c.lon, h.water_lat, h.water_lon)))
            .collect()
    }

    fn nearest_friendly_port_km(&self, pid: usize, lat: f32, lon: f32) -> f32 {
        self.cities
            .iter()
            .filter(|c| !c.is_under_construction() && self.is_friendly(pid, c.owner))
            .filter_map(|c| c.harbour.as_ref().map(|h| great_circle_km(lat, lon, h.water_lat, h.water_lon)))
            .fold(f32::INFINITY, f32::min)
    }

    // ---- Manpower ---------------------------------------------------------

    /// Demographic health (0..1) of the snapshot cell under `(lat, lon)`.
    pub fn manpower_health_at(&self, lat: f32, lon: f32) -> f32 {
        self.manpower_health.get(snap_cell_of(lat, lon)).copied().unwrap_or(1.0)
    }

    /// Demographic health grid (`SNAP_W x SNAP_H`, row-major from the north).
    pub fn manpower_grid(&self) -> &[f32] {
        &self.manpower_health
    }

    #[inline]
    fn fnv_mix(h: &mut u64, v: u64) {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    }

    /// Lightweight fingerprint of every city/harbour field that affects `urban_levy`.
    fn urban_levy_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        Self::fnv_mix(&mut h, self.cities.len() as u64);
        for c in &self.cities {
            if c.is_under_construction() {
                continue;
            }
            let bflags = (u64::from(c.has_building(CityBuilding::Granary)))
                | (u64::from(c.has_building(CityBuilding::Drydock)) << 1);
            let hfeed = c.harbour.as_ref().map_or(u64::MAX, |hb| hb.incoming_lane_feed.to_bits() as u64);
            Self::fnv_mix(&mut h, ((c.id as u64) << 32) | (c.owner as u64) | (bflags << 24));
            Self::fnv_mix(&mut h, ((c.lat.to_bits() as u64) << 32) | (c.lon.to_bits() as u64));
            Self::fnv_mix(&mut h, ((c.size.to_bits() as u64) << 32) | (c.basin_wealth.to_bits() as u64));
            Self::fnv_mix(&mut h, ((c.arability.to_bits() as u64) << 32) ^ hfeed);
        }
        h | 1
    }

    /// Populate `out_add(cell, extra_k)` for all operational cities and coastal harbours.
    /// Groups ports by owner in a single flat buffer so sister-port overlap runs in
    /// O(sum(ports_per_owner^2)) without per-polity heap allocations.
    fn emit_urban_levy(&self, mut add: impl FnMut(usize, f32)) {
        let n_pol = self.polities.len().min(MAX_POLITIES);
        let mut port_cnt = [0usize; MAX_POLITIES];
        for c in &self.cities {
            if c.is_under_construction() {
                continue;
            }
            let cell = snap_cell_of(c.lat, c.lon);
            let basin = if c.basin_wealth > 0.0 { c.basin_wealth } else { c.estimate_initial_basin() };
            let basin_mult = (basin / 3.0).clamp(0.15, 1.05).sqrt();
            let urban = URBAN_LEVY_K * (c.size - 0.75).max(0.0) * basin_mult;
            let city_k = urban + c.granary_levy_k();
            if city_k > 0.0 {
                add(cell, city_k);
            }
            if let Some(h) = &c.harbour {
                if c.owner < n_pol {
                    port_cnt[c.owner] += 1;
                } else {
                    let feed = h.incoming_lane_feed.clamp(0.0, 2.0);
                    let dd = if c.has_building(CityBuilding::Drydock) { 3.0 } else { 0.0 };
                    add(cell, HARBOUR_LEVY_K * (1.0 + 0.5 * feed) + dd);
                }
            }
        }
        let mut port_off = [0usize; MAX_POLITIES + 1];
        for i in 0..n_pol {
            port_off[i + 1] = port_off[i] + port_cnt[i];
        }
        let total_ports = port_off[n_pol];
        if total_ports == 0 {
            return;
        }
        let mut ports = vec![(0usize, Vec3::ZERO, 0.0f32, false); total_ports];
        let mut pw = port_off;
        for c in &self.cities {
            if c.is_under_construction() || c.owner >= n_pol {
                continue;
            }
            if let Some(h) = &c.harbour {
                let feed = h.incoming_lane_feed.clamp(0.0, 2.0);
                let drydock = c.has_building(CityBuilding::Drydock);
                ports[pw[c.owner]] = (snap_cell_of(c.lat, c.lon), latlon_to_unit(c.lat, c.lon), feed, drydock);
                pw[c.owner] += 1;
            }
        }
        let cos_sister = (LANE_SISTER_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        const INV_110_2: f32 =
            (crate::continuum::EARTH_RADIUS_KM * crate::continuum::EARTH_RADIUS_KM * 2.0) / (110.0 * 110.0);
        for o in 0..n_pol {
            let slice = &ports[port_off[o]..port_off[o + 1]];
            for (i, &(cell, pu, feed, drydock)) in slice.iter().enumerate() {
                let mut overlap = 1.0f32;
                for (j, &(_, ou, _, _)) in slice.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let dot = pu.dot(ou);
                    if dot > cos_sister {
                        overlap += 1.0 / (1.0 + (1.0 - dot).max(0.0) * INV_110_2);
                    }
                }
                let sister_share = 1.0 / overlap;
                let dd = if drydock { 3.0 * sister_share } else { 0.0 };
                add(cell, HARBOUR_LEVY_K * (sister_share + 0.5 * feed) + dd);
            }
        }
    }

    /// Refresh the O(1) `SNAP_CELLS` urban/harbour levy cache when cities/harbours changed.
    fn refresh_urban_levy_cache(&mut self) {
        let fp = self.urban_levy_fingerprint();
        if self.urban_levy_cache.0.fingerprint == fp && self.urban_levy_cache.0.grid.len() == SNAP_CELLS {
            return;
        }
        let mut cache = std::mem::take(&mut self.urban_levy_cache.0);
        if cache.grid.len() != SNAP_CELLS {
            cache.grid = vec![0.0f32; SNAP_CELLS];
            cache.touched.clear();
        } else {
            for idx in cache.touched.drain(..) {
                cache.grid[idx] = 0.0;
            }
        }
        self.emit_urban_levy(|cell, k| {
            if cell < SNAP_CELLS && k > 0.0 {
                if cache.grid[cell] == 0.0 {
                    cache.touched.push(cell);
                }
                cache.grid[cell] += k;
            }
        });
        cache.fingerprint = fp;
        self.urban_levy_cache.0 = cache;
    }

    /// Sorted, cell-merged urban levy fallback for immutable `&self` queries when cache is cold.
    fn urban_levy_sorted(&self) -> Vec<(usize, f32)> {
        let mut out: Vec<(usize, f32)> = Vec::with_capacity(self.cities.len());
        self.emit_urban_levy(|cell, k| out.push((cell, k)));
        out.sort_unstable_by_key(|x| x.0);
        let mut merged: Vec<(usize, f32)> = Vec::with_capacity(out.len());
        for (cell, k) in out {
            if let Some(last) = merged.last_mut().filter(|m| m.0 == cell) {
                last.1 += k;
            } else {
                merged.push((cell, k));
            }
        }
        merged
    }

    /// `pid`'s land share of cell `i` (same normalisation as the economy).
    #[inline]
    fn land_share(snap: &FieldSnapshot, i: usize, pid: usize) -> f32 {
        if pid >= MAX_POLITIES {
            return 0.0;
        }
        let l = &snap.land[i];
        let total = l.total();
        if total <= 0.02 {
            return 0.0;
        }
        l[pid] / total.max(1.0)
    }

    #[inline]
    fn snap_row_cos(y: usize) -> f32 {
        static TABLE: std::sync::OnceLock<[f32; SNAP_H]> = std::sync::OnceLock::new();
        TABLE.get_or_init(|| {
            let mut t = [0.0f32; SNAP_H];
            for (row, slot) in t.iter_mut().enumerate() {
                let (clat, _) = snap_cell_center(row * SNAP_W);
                *slot = clat.cos().max(0.02);
            }
            t
        })[y]
    }

    /// Core basin-cell gather into `out` using either the O(1) cached grid or a sorted fallback slice.
    #[allow(clippy::too_many_arguments)]
    fn basin_cells_into(
        &self,
        snap: &FieldSnapshot,
        pid: usize,
        lat: f32,
        lon: f32,
        radius_km: f32,
        urban_grid: Option<&[f32]>,
        urban_sorted: &[(usize, f32)],
        out: &mut Vec<(usize, f32, f32)>,
    ) {
        out.clear();
        let center_u = latlon_to_unit(lat, lon);
        let cos_r = (radius_km / crate::continuum::EARTH_RADIUS_KM).cos();
        let row_deg = 180.0 / SNAP_H as f32;
        let dlat = (radius_km / 111.2).to_radians() + row_deg.to_radians();
        let (y0, y1) = {
            let (_, v0) = crate::continuum::latlon_to_uv((lat + dlat).min(std::f32::consts::FRAC_PI_2), 0.0);
            let (_, v1) = crate::continuum::latlon_to_uv((lat - dlat).max(-std::f32::consts::FRAC_PI_2), 0.0);
            (((v0 * SNAP_H as f32) as usize).min(SNAP_H - 1), ((v1 * SNAP_H as f32) as usize).min(SNAP_H - 1))
        };
        let (u_lon, _) = crate::continuum::latlon_to_uv(lat, lon);
        let cx = (u_lon * SNAP_W as f32) as i32;
        let deg_scale = radius_km / (111.2 * (360.0 / SNAP_W as f32));
        let snap_w_i = SNAP_W as i32;
        let cells = &self.snap_cells;
        for y in y0..=y1 {
            let cos = Self::snap_row_cos(y);
            let span = (deg_scale / cos).ceil() as i32 + 1;
            let full_row = 2 * span + 1 >= snap_w_i;
            let (xa, xb) = if full_row { (0, snap_w_i - 1) } else { (cx - span, cx + span) };
            let row_base = y * SNAP_W;
            for xx in xa..=xb {
                let x = if xx < 0 {
                    (xx + snap_w_i) as usize
                } else if xx >= snap_w_i {
                    (xx - snap_w_i) as usize
                } else {
                    xx as usize
                };
                let i = row_base + x;
                if cells[i].center.dot(center_u) < cos_r {
                    continue;
                }
                let share = Self::land_share(snap, i, pid);
                if share <= 1e-3 {
                    continue;
                }
                let base = cells[i].levy_k;
                let extra = match urban_grid {
                    Some(g) => g[i],
                    None => urban_sorted.binary_search_by_key(&i, |u| u.0).map_or(0.0, |idx| urban_sorted[idx].1),
                };
                let cap = base + extra;
                if cap <= 1e-4 {
                    continue;
                }
                out.push((i, cap, share));
            }
        }
    }

    /// Core basin-cell gather using either the O(1) cached grid or a sorted fallback slice.
    fn basin_cells_inner(
        &self,
        snap: &FieldSnapshot,
        pid: usize,
        lat: f32,
        lon: f32,
        radius_km: f32,
        urban_grid: Option<&[f32]>,
        urban_sorted: &[(usize, f32)],
    ) -> Vec<(usize, f32, f32)> {
        let mut out = Vec::new();
        self.basin_cells_into(snap, pid, lat, lon, radius_km, urban_grid, urban_sorted, &mut out);
        out
    }

    /// Cells of `pid`'s recruitment basin: `(cell, total cap k, share)` for
    /// every snapshot cell centred within `radius_km` that `pid` holds.
    fn basin_cells(&self, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32, radius_km: f32) -> Vec<(usize, f32, f32)> {
        if self.urban_levy_cache.0.grid.len() == SNAP_CELLS
            && self.urban_levy_cache.0.fingerprint == self.urban_levy_fingerprint()
        {
            self.basin_cells_inner(snap, pid, lat, lon, radius_km, Some(&self.urban_levy_cache.0.grid), &[])
        } else {
            let sorted = self.urban_levy_sorted();
            self.basin_cells_inner(snap, pid, lat, lon, radius_km, None, &sorted)
        }
    }

    /// Fast basin query assuming `self.refresh_urban_levy_cache()` was just called.
    #[inline]
    fn basin_cells_cached(&self, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32, radius_km: f32) -> Vec<(usize, f32, f32)> {
        self.basin_cells_inner(snap, pid, lat, lon, radius_km, Some(&self.urban_levy_cache.0.grid), &[])
    }

    /// Levy-eligible men of `pid` within `radius_km` of `(lat, lon)`.
    pub fn basin_manpower(&self, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32, radius_km: f32) -> BasinManpower {
        let (mut avail, mut max) = (0.0f32, 0.0f32);
        for (i, cap, share) in self.basin_cells(snap, pid, lat, lon, radius_km) {
            let h = self.manpower_health.get(i).copied().unwrap_or(1.0);
            avail += cap * share * h;
            max += cap * share;
        }
        BasinManpower {
            available_k: avail,
            max_k: max,
            avg_health: if max > 1e-4 { (avail / max).clamp(0.0, 1.0) } else { 1.0 },
        }
    }

    /// Draw up to `want_k` men from `pid`'s basin; returns the men drawn.
    ///
    /// Draws lean on the cells `pid` holds most firmly, so a realm mobilizes
    /// its heartland before thinly held marches (see `basin_flow`). The realm's
    /// own pool shrinks by exactly the men it drafts; rival claimants on a
    /// shared cell feel the lost labour too.
    pub fn draw_basin_manpower(&mut self, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32, radius_km: f32, want_k: f32) -> f32 {
        self.refresh_urban_levy_cache();
        let cells = self.basin_cells_cached(snap, pid, lat, lon, radius_km);
        self.basin_flow(&cells, want_k, true)
    }

    /// Send `men_k` home into the depleted cells of `pid`'s basin (mirror of
    /// [`Campaign::draw_basin_manpower`]); men beyond the basin's deficit are
    /// absorbed elsewhere and not tracked. Returns the men resettled.
    pub fn return_basin_manpower(&mut self, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32, radius_km: f32, men_k: f32) -> f32 {
        self.refresh_urban_levy_cache();
        let cells = self.basin_cells_cached(snap, pid, lat, lon, radius_km);
        self.basin_flow(&cells, men_k, false)
    }

    /// Move `amount` k men out of (`draw`) or back into basin `cells`, reusing `rooms` scratch.
    fn basin_flow_with_buf(
        &mut self,
        cells: &[(usize, f32, f32)],
        amount: f32,
        draw: bool,
        rooms: &mut Vec<(usize, f32, f32)>,
    ) -> f32 {
        if amount <= 0.0 || cells.is_empty() {
            return 0.0;
        }
        rooms.clear();
        let mut total = 0.0f32;
        let mut min_share = 1.0f32;
        let mut max_share = 0.0f32;
        let mut linear_denom = 0.0f32;
        for &(i, cap, share) in cells {
            let h = self.manpower_health.get(i).copied().unwrap_or(1.0);
            let room = cap * share * if draw { h } else { 1.0 - h };
            if room > 0.0 {
                total += room;
                if share < min_share {
                    min_share = share;
                }
                if share > max_share {
                    max_share = share;
                }
                linear_denom += room * share;
                rooms.push((i, room, share));
            }
        }
        if total <= 1e-6 {
            return 0.0;
        }
        let f = if amount >= total {
            f32::INFINITY
        } else {
            // Exact closed-form solution whenever no cell saturates (`share * f <= 1` for all cells),
            // which holds for 99.9%+ of per-tick reinforcement draws.
            let f_lin = if linear_denom > 1e-12 { amount / linear_denom } else { f32::INFINITY };
            if f_lin * max_share <= 1.0 {
                f_lin
            } else {
                let (mut lo, mut hi) = (0.0f32, 1.0 / min_share.max(1e-3));
                for _ in 0..28 {
                    let mid = 0.5 * (lo + hi);
                    let mut m = 0.0f32;
                    for &(_, room, share) in rooms.iter() {
                        m += room * (share * mid).min(1.0);
                    }
                    if m < amount {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                    if (hi - lo) <= 1e-5 * hi.max(1.0) {
                        break;
                    }
                }
                hi
            }
        };
        let mut moved = 0.0;
        for &(i, room, share) in rooms.iter() {
            let frac = (share * f).min(1.0);
            let Some(h) = self.manpower_health.get_mut(i) else { continue };
            *h = if draw { *h * (1.0 - frac) } else { *h + (1.0 - *h) * frac }.clamp(0.0, 1.0);
            moved += room * frac;
        }
        moved.min(amount)
    }

    fn basin_flow(&mut self, cells: &[(usize, f32, f32)], amount: f32, draw: bool) -> f32 {
        let mut rooms = Vec::with_capacity(cells.len());
        self.basin_flow_with_buf(cells, amount, draw, &mut rooms)
    }

    /// Slow demographic regrowth toward full health; Granaries (+60%) and Supply
    /// Depots (+25%) accelerate recovery across their regional basins.
    fn regrow_manpower(&mut self, dt: f32) {
        let mut fp = 0xcbf2_9ce4_8422_2325u64;
        for c in &self.cities {
            let g = c.has_building(CityBuilding::Granary);
            let d = c.has_building(CityBuilding::Depot);
            if g || d {
                let flags = u64::from(g) | (u64::from(d) << 1);
                Self::fnv_mix(&mut fp, ((c.id as u64) << 2) | flags);
                Self::fnv_mix(&mut fp, ((c.lat.to_bits() as u64) << 32) | (c.lon.to_bits() as u64));
            }
        }
        fp |= 1;
        if self.regrow_mult_cache.0.fingerprint != fp || self.regrow_mult_cache.0.grid.len() != SNAP_CELLS {
            let mut grid = std::mem::take(&mut self.regrow_mult_cache.0.grid);
            if grid.len() != SNAP_CELLS {
                grid = vec![1.0f32; SNAP_CELLS];
            } else {
                grid.fill(1.0);
            }
            let cos_r = (GRANARY_RECOVERY_KM / crate::continuum::EARTH_RADIUS_KM).cos();
            let row_deg = 180.0 / SNAP_H as f32;
            let dlat = (GRANARY_RECOVERY_KM / 111.2).to_radians() + row_deg.to_radians();
            for c in &self.cities {
                let mut bonus = 0.0f32;
                if c.has_building(CityBuilding::Granary) {
                    bonus += 0.60;
                }
                if c.has_building(CityBuilding::Depot) {
                    bonus += 0.25;
                }
                if bonus <= 0.0 {
                    continue;
                }
                let mult = 1.0 + bonus;
                let bu = latlon_to_unit(c.lat, c.lon);
                let (_, v0) = crate::continuum::latlon_to_uv((c.lat + dlat).min(std::f32::consts::FRAC_PI_2), 0.0);
                let (_, v1) = crate::continuum::latlon_to_uv((c.lat - dlat).max(-std::f32::consts::FRAC_PI_2), 0.0);
                let y0 = ((v0 * SNAP_H as f32) as usize).min(SNAP_H - 1);
                let y1 = ((v1 * SNAP_H as f32) as usize).min(SNAP_H - 1);
                let (u_lon, _) = crate::continuum::latlon_to_uv(c.lat, c.lon);
                let cx = (u_lon * SNAP_W as f32) as i32;
                for y in y0..=y1 {
                    let (clat, _) = snap_cell_center(y * SNAP_W);
                    let cos = clat.cos().max(0.02);
                    let span = ((GRANARY_RECOVERY_KM / (111.2 * cos)) / (360.0 / SNAP_W as f32)).ceil() as i32 + 1;
                    let full_row = 2 * span + 1 >= SNAP_W as i32;
                    let (xa, xb) = if full_row { (0, SNAP_W as i32 - 1) } else { (cx - span, cx + span) };
                    for xx in xa..=xb {
                        let x = xx.rem_euclid(SNAP_W as i32) as usize;
                        let i = y * SNAP_W + x;
                        if self.snap_cells[i].center.dot(bu) >= cos_r && mult > grid[i] {
                            grid[i] = mult;
                        }
                    }
                }
            }
            self.regrow_mult_cache.0.grid = grid;
            self.regrow_mult_cache.0.fingerprint = fp;
        }
        let base_step = dt / MANPOWER_RECOVERY_DAYS;
        let mults = &self.regrow_mult_cache.0.grid;
        for (h, &m) in self.manpower_health.iter_mut().zip(mults.iter()) {
            if *h < 1.0 {
                *h = (*h + base_step * m).min(1.0);
            }
        }
    }

    // ---- GPU sources ------------------------------------------------------

    /// `(land_sources, sea_sources)` for [`crate::gpu_sim::GpuFieldSim::set_sources`].
    pub fn build_gpu_sources(&self) -> (Vec<FieldSource>, Vec<FieldSource>) {
        let mut land = Vec::with_capacity(self.cities.len() + self.armies.len());
        let mut sea = Vec::with_capacity(self.cities.len() + self.fleets.len());
        // Mobile units first, then cities ranked by power so metropolises and
        // capitals never clip behind tiny satellite villages if MAX_SOURCES is approached.
        for a in self.armies.iter().filter(|a| !a.embarked && a.men_k > 0.5) {
            land.push(army_source(a));
        }
        let mut city_order: Vec<&City> = self.cities.iter().filter(|c| !c.is_under_construction()).collect();
        city_order.sort_by(|a, b| b.power().total_cmp(&a.power()));
        for c in city_order {
            land.push(city_source(c));
        }
        for f in self.fleets.iter().filter(|f| f.strength > 0.5) {
            sea.push(fleet_source(f));
        }
        for c in self.cities.iter().filter(|c| !c.is_under_construction()) {
            if let Some(s) = city_sea_source(c) {
                sea.push(s);
            }
        }
        (land, sea)
    }

    // ---- Era ---------------------------------------------------------------

    pub fn set_era(&mut self, world: &ContinuumWorld, era: Era) {
        if era == self.era {
            return;
        }
        self.era = era;
        let floor = TechState::for_start_era(era);
        for p in &mut self.polities {
            for &t in &floor.unlocked {
                if !p.tech.has(t) {
                    p.tech.unlocked.push(t);
                }
            }
            if p.tech.active.is_some_and(|t| p.tech.has(t)) || p.tech.active.is_none() {
                p.tech.active = p.tech.next_default_tech();
            }
        }
        self.lane_cache.clear();
        self.lanes_dirty = true;
        // Newly opened canals (Suez / Panama) can grant harbour access to nearby cities.
        for c in &mut self.cities {
            if c.harbour.is_none() {
                if let Some((wl, wo)) = world.nearest_water_near(c.lat, c.lon, era, CITY_PORT_COAST_PX) {
                    c.harbour = Some(Harbour::new(wl, wo));
                }
            }
        }
        // Re-route units with standing orders under the new era's geography.
        let army_orders: Vec<(u32, (f32, f32))> = self
            .armies
            .iter()
            .filter_map(|a| a.waypoints.last().map(|w| (a.id, (w.0, w.1))))
            .collect();
        for (id, (la, lo)) in army_orders {
            if self.order_army_inner(world, id, la, lo, false, false).is_err() {
                if let Some(a) = self.armies.iter_mut().find(|a| a.id == id) {
                    a.waypoints.clear();
                }
            }
        }
        let fleet_orders: Vec<(u32, (f32, f32))> =
            self.fleets.iter().filter_map(|f| f.waypoints.last().map(|w| (f.id, *w))).collect();
        for (id, (la, lo)) in fleet_orders {
            if self.order_fleet_inner(world, id, la, lo, false).is_err() {
                if let Some(f) = self.fleets.iter_mut().find(|f| f.id == id) {
                    f.waypoints.clear();
                }
            }
        }
        self.push_log(None, format!("The world enters the {} era.", era.short_label()));
    }

    // ---- Shipping lanes ---------------------------------------------------

    fn lane_path(&mut self, world: &ContinuumWorld, a: &City, b: &City, max_km: f32) -> Option<SeaRoute> {
        let (wa, wb) = (a.water_pos()?, b.water_pos()?);
        let key = (a.id.min(b.id), a.id.max(b.id));
        if let Some(entry) = self.lane_cache.get(&key) {
            match entry {
                LaneCacheEntry::Route((pts, km)) => {
                    let mut pts = pts.clone();
                    if a.id > b.id {
                        pts.reverse();
                    }
                    return Some((pts, *km));
                }
                LaneCacheEntry::NoneUpTo(tested) if max_km <= *tested => return None,
                LaneCacheEntry::NoneUpTo(_) => {}
            }
        }
        let (lo, hi) = if a.id <= b.id { (wa, wb) } else { (wb, wa) };
        let (sx, sy) = world.latlon_to_px(lo.0, lo.1);
        let (gx, gy) = world.latlon_to_px(hi.0, hi.1);
        let (cs, cg) = (world.sea_component(sx, sy, self.era), world.sea_component(gx, gy, self.era));
        if cs == 0 || cs != cg {
            self.lane_cache.insert(key, LaneCacheEntry::NoneUpTo(f32::INFINITY));
            return None;
        }
        let r = find_sea_path_bounded(world, self.era, lo, hi, max_km);
        match r {
            Some((mut pts, km)) => {
                self.lane_cache.insert(key, LaneCacheEntry::Route((pts.clone(), km)));
                if a.id > b.id {
                    pts.reverse();
                }
                Some((pts, km))
            }
            None => {
                self.lane_cache.insert(key, LaneCacheEntry::NoneUpTo(max_km));
                None
            }
        }
    }

    /// Rebuild every polity's sea-leg graph (cheap when routes are cached).
    ///
    /// Per realm: route direct legs (`LANE_MIN_KM ..= shipping_max_km`, or a
    /// shorter coastal feeder between sister ports) to each port's nearest
    /// partners, keep a Kruskal spanning forest so waystation
    /// chains (Brest -> Greenland -> Newfoundland) always survive, add local
    /// legs up to [`LANE_MAX_LEGS`] per port (no triangles, no legs "behind" a
    /// nearer neighbour, no parallel long hauls from sister ports), then up to
    /// [`LANE_MAX_SHORTCUTS`] cross-links that cut a long detour.
    pub fn rebuild_lanes(&mut self, world: &ContinuumWorld) {
        self.lanes_dirty = false;
        let old: HashMap<(u32, u32), f32> = self
            .lanes
            .iter()
            .map(|l| ((l.from_port_id.min(l.to_port_id), l.from_port_id.max(l.to_port_id)), l.throughput))
            .collect();
        let mut lanes = Vec::new();
        for pid in 0..self.polities.len() {
            let max_km = self.polity_effects(pid).shipping_max_km;
            let ports: Vec<City> = self
                .cities
                .iter()
                .filter(|c| c.owner == pid && !c.is_under_construction() && c.is_port())
                .cloned()
                .collect();
            let m = ports.len();
            if m < 2 {
                continue;
            }
            let water_km = |i: usize, j: usize| {
                let (wi, wj) = (ports[i].water_pos().unwrap(), ports[j].water_pos().unwrap());
                great_circle_km(wi.0, wi.1, wj.0, wj.1)
            };
            let land_km = |i: usize, j: usize| {
                great_circle_km(ports[i].lat, ports[i].lon, ports[j].lat, ports[j].lon)
            };

            // 1. Routable direct legs, keyed (i < j).
            let mut routes: HashMap<(usize, usize), SeaRoute> = HashMap::new();
            for i in 0..m {
                let mut near: Vec<(usize, f32)> =
                    (0..m).filter(|&j| j != i).map(|j| (j, water_km(i, j))).filter(|c| c.1 <= max_km).collect();
                near.sort_by(|a, b| a.1.total_cmp(&b.1));
                for &(j, _) in near.iter().take(LANE_CANDIDATES) {
                    let key = (i.min(j), i.max(j));
                    if routes.contains_key(&key) {
                        continue;
                    }
                    if let Some((pts, km)) = self.lane_path(world, &ports[key.0], &ports[key.1], max_km) {
                        // Sister ports get a short feeder so one long haul serves the basin.
                        let min_km = if land_km(i, j) < LANE_SISTER_KM { SISTER_FEEDER_MIN_KM } else { LANE_MIN_KM };
                        if (min_km..=max_km).contains(&km) {
                            routes.insert(key, (pts, km));
                        }
                    }
                }
            }
            let mut edges: Vec<(usize, usize, f32)> = routes.iter().map(|(&(i, j), r)| (i, j, r.1)).collect();
            edges.sort_by(|a, b| a.2.total_cmp(&b.2).then((a.0, a.1).cmp(&(b.0, b.1))));

            let mut adj = vec![vec![false; m]; m];
            let mut deg = vec![0usize; m];
            let mut chosen: Vec<(usize, usize)> = Vec::new();
            let link = |adj: &mut Vec<Vec<bool>>, deg: &mut Vec<usize>, chosen: &mut Vec<(usize, usize)>, i: usize, j: usize| {
                adj[i][j] = true;
                adj[j][i] = true;
                deg[i] += 1;
                deg[j] += 1;
                chosen.push((i.min(j), i.max(j)));
            };

            // 2. Spanning forest: connectivity first, so no relay is ever dropped.
            let mut uf: Vec<usize> = (0..m).collect();
            fn find(uf: &mut [usize], mut x: usize) -> usize {
                while uf[x] != x {
                    uf[x] = uf[uf[x]];
                    x = uf[x];
                }
                x
            }
            for &(i, j, _) in &edges {
                let (ri, rj) = (find(&mut uf, i), find(&mut uf, j));
                if ri != rj {
                    uf[ri] = rj;
                    link(&mut adj, &mut deg, &mut chosen, i, j);
                }
            }

            // A sister of `i` (within LANE_SISTER_KM) already sails to `j` or to a sister of `j`.
            let sister_dup = |adj: &Vec<Vec<bool>>, i: usize, j: usize| {
                (0..m).any(|k| {
                    k != i
                        && k != j
                        && land_km(i, k) < LANE_SISTER_KM
                        && (0..m).any(|l| adj[k][l] && (l == j || (l != i && land_km(l, j) < LANE_SISTER_KM)))
                })
            };

            // 3. Local legs, shortest first.
            for i in 0..m {
                let mut mine: Vec<(usize, f32)> = edges
                    .iter()
                    .filter_map(|&(a, b, km)| match (a == i, b == i) {
                        (true, _) => Some((b, km)),
                        (_, true) => Some((a, km)),
                        _ => None,
                    })
                    .collect();
                mine.sort_by(|a, b| a.1.total_cmp(&b.1));
                let shortest = mine.first().map_or(0.0, |c| c.1);
                for (j, km) in mine {
                    if deg[i] >= LANE_MAX_LEGS {
                        break;
                    }
                    if adj[i][j] || deg[j] > LANE_MAX_LEGS || km > 3.0 * shortest {
                        continue;
                    }
                    let triangle = (0..m).any(|k| adj[i][k] && adj[k][j]);
                    let wi = ports[i].water_pos().unwrap();
                    let wj = ports[j].water_pos().unwrap();
                    let bearing_ij = bearing(wi.0, wi.1, wj.0, wj.1);
                    // A nearer neighbour on (almost) the same heading already relays this way.
                    let behind = (0..m).any(|k| {
                            adj[i][k] && water_km(i, k) < water_km(i, j) && {
                                let wk = ports[k].water_pos().unwrap();
                                let b = bearing(wi.0, wi.1, wk.0, wk.1);
                                let d = (b - bearing_ij).rem_euclid(std::f32::consts::TAU);
                                d.min(std::f32::consts::TAU - d) < 25.0_f32.to_radians()
                            }
                        });
                    let dup = km > LANE_LONG_HAUL_KM && sister_dup(&adj, i, j);
                    if !(triangle || behind || dup) {
                        link(&mut adj, &mut deg, &mut chosen, i, j);
                    }
                }
            }

            // 4. Shortcut cross-links that cut a long detour on the graph.
            for _ in 0..LANE_MAX_SHORTCUTS {
                let mut dist = vec![vec![f32::INFINITY; m]; m];
                for (i, row) in dist.iter_mut().enumerate() {
                    row[i] = 0.0;
                }
                for &(i, j) in &chosen {
                    let km = routes[&(i, j)].1;
                    dist[i][j] = km;
                    dist[j][i] = km;
                }
                for k in 0..m {
                    for i in 0..m {
                        for j in 0..m {
                            let via = dist[i][k] + dist[k][j];
                            if via < dist[i][j] {
                                dist[i][j] = via;
                            }
                        }
                    }
                }
                let best = edges
                    .iter()
                    .filter(|&&(i, j, km)| {
                        !adj[i][j] && dist[i][j].is_finite() && dist[i][j] > LANE_SHORTCUT_RATIO * km
                            && !(km > LANE_LONG_HAUL_KM && (sister_dup(&adj, i, j) || sister_dup(&adj, j, i)))
                    })
                    .max_by(|a, b| (dist[a.0][a.1] / a.2).total_cmp(&(dist[b.0][b.1] / b.2)))
                    .copied();
                match best {
                    Some((i, j, _)) => link(&mut adj, &mut deg, &mut chosen, i, j),
                    None => break,
                }
            }

            chosen.sort_unstable();
            for (i, j) in chosen {
                let (pts, km) = routes.remove(&(i, j)).expect("chosen leg was routed");
                let (a, b) = (ports[i].id, ports[j].id);
                let thr = old.get(&(a.min(b), a.max(b))).copied().unwrap_or(1.0);
                lanes.push(ShippingLane {
                    owner: pid,
                    from_port_id: a,
                    to_port_id: b,
                    samples: resample(&pts, 60.0),
                    waypoints: pts,
                    sea_km: km,
                    throughput: thr,
                    min_security_pos: None,
                    cargo_value: 0.0,
                    trunk_count: 0,
                    partner_owner: None,
                });
            }
        }
        // Cross-realm allied sea lanes: each allied pair links its closest reachable
        // ports within era range, opening shared international maritime trade!
        let np = self.polities.len();
        for p1 in 0..np {
            if !self.polities[p1].alive {
                continue;
            }
            for p2 in (p1 + 1)..np {
                if !self.polities[p2].alive || !self.are_allied(p1, p2) {
                    continue;
                }
                let max_km = self.polity_effects(p1).shipping_max_km.max(self.polity_effects(p2).shipping_max_km);
                let ports1: Vec<City> = self
                    .cities
                    .iter()
                    .filter(|c| c.owner == p1 && !c.is_under_construction() && c.is_port())
                    .cloned()
                    .collect();
                let ports2: Vec<City> = self
                    .cities
                    .iter()
                    .filter(|c| c.owner == p2 && !c.is_under_construction() && c.is_port())
                    .cloned()
                    .collect();
                let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
                for (i, a) in ports1.iter().enumerate() {
                    let (wa_l, wa_o) = a.water_pos().unwrap();
                    for (j, b) in ports2.iter().enumerate() {
                        let (wb_l, wb_o) = b.water_pos().unwrap();
                        let d = great_circle_km(wa_l, wa_o, wb_l, wb_o);
                        if d >= LANE_MIN_KM && d <= max_km {
                            pairs.push((i, j, d));
                        }
                    }
                }
                pairs.sort_by(|a, b| a.2.total_cmp(&b.2));
                for (i, j, _) in pairs.into_iter().take(4) {
                    let (pa, pb) = (&ports1[i], &ports2[j]);
                    if let Some((pts, km)) = self.lane_path(world, pa, pb, max_km) {
                        if (LANE_MIN_KM..=max_km).contains(&km) {
                            let thr = old.get(&(pa.id.min(pb.id), pa.id.max(pb.id))).copied().unwrap_or(1.0);
                            lanes.push(ShippingLane {
                                owner: p1,
                                from_port_id: pa.id,
                                to_port_id: pb.id,
                                samples: resample(&pts, 60.0),
                                waypoints: pts,
                                sea_km: km,
                                throughput: thr,
                                min_security_pos: None,
                                cargo_value: 0.0,
                                trunk_count: 0,
                                partner_owner: Some(p2),
                            });
                            break;
                        }
                    }
                }
            }
        }
        self.lanes = lanes;
    }

    // ---- Snapshot integration ---------------------------------------------

    /// Lane security, hinterland export wealth, trade trunks, port feeds and
    /// the economy from a fresh GPU readback.
    pub fn on_snapshot(&mut self, snap: &FieldSnapshot) {
        let dt = match self.last_snapshot_day {
            Some(d) => (self.sim_days - d).max(0.0) as f32,
            None => 1e3,
        };
        self.last_snapshot_day = Some(self.sim_days);
        let rate = 1.0 - (-dt * 0.6).exp();
        let n = self.polities.len().min(MAX_POLITIES);
        let alive: Vec<bool> = self.polities.iter().map(|p| p.alive).collect();

        // Snapshot diplomatic bitmasks (stack-allocated, zero heap allocs).
        let mut war_mask = [0u64; MAX_POLITIES];
        let mut friend_mask = [0u64; MAX_POLITIES];
        for a in 0..n {
            let mut wm = 0u64;
            let mut fm = 0u64;
            for b in 0..n {
                if alive[a] && alive[b] && self.are_at_war(a, b) {
                    wm |= 1u64 << b;
                }
                if alive[b] && self.is_friendly(a, b) {
                    fm |= 1u64 << b;
                }
            }
            war_mask[a] = wm;
            friend_mask[a] = fm;
        }

        // Physical sea legs: throughput from naval control along the route.
        for lane in &mut self.lanes {
            let o = lane.owner.min(n.saturating_sub(1));
            let partner = lane.partner_owner.map(|p| p.min(n.saturating_sub(1)));
            let fmask = friend_mask[o] | partner.map_or(0, |q| friend_mask[q]);
            let wmask = war_mask[o] | partner.map_or(0, |q| war_mask[q]);
            if wmask == 0 {
                lane.throughput = (lane.throughput + (1.0 - lane.throughput) * rate).clamp(0.0, 1.0);
                lane.min_security_pos = None;
                continue;
            }
            let mut worst = 0.0f32;
            let mut worst_pos = None;
            for &(la, lo) in &lane.samples {
                let s = snap.sample_sea(la, lo);
                let mut friendly = 0.0f32;
                let mut hostile = 0.0f32;
                for (p, v) in s.iter() {
                    if p >= n {
                        continue;
                    }
                    let bit = 1u64 << p;
                    if (fmask & bit) != 0 {
                        friendly += v;
                    }
                    if (wmask & bit) != 0 {
                        hostile = hostile.max(v);
                    }
                }
                // Only clear enemy naval domination chokes a lane; contested water dims it.
                let risk = smoothstep(0.30, 0.85, hostile - friendly);
                if risk > worst {
                    worst = risk;
                    worst_pos = Some((la, lo));
                }
            }
            let target = 0.02 + 0.98 * (1.0 - worst).powf(1.4);
            lane.throughput = (lane.throughput + (target - lane.throughput) * rate).clamp(0.0, 1.0);
            lane.min_security_pos = if worst > 0.05 { worst_pos } else { None };
        }

        // Road & railway corridor security: war between endpoints shuts a cross-border
        // corridor; hostile land influence or raiding enemy armies choke its throughput.
        let land_armies: Vec<(usize, Vec3, f32)> = self
            .armies
            .iter()
            .filter(|a| !a.embarked && a.men_k > 0.5)
            .map(|a| (a.owner, latlon_to_unit(a.lat, a.lon), a.men_k))
            .collect();
        let cos_90 = (90.0 / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_65 = (65.0 / crate::continuum::EARTH_RADIUS_KM).cos();
        let city_owner_by_id: HashMap<u32, usize> = self
            .cities
            .iter()
            .filter(|c| !c.is_under_construction())
            .map(|c| (c.id, c.owner))
            .collect();
        let site_owners: Vec<(Option<usize>, Option<usize>)> = self
            .roads
            .iter()
            .map(|r| {
                let SiteRef::City(fa) = r.from;
                let SiteRef::City(fb) = r.to;
                (city_owner_by_id.get(&fa).copied(), city_owner_by_id.get(&fb).copied())
            })
            .collect();
        for (road, (o_from, o_to)) in self.roads.iter_mut().zip(site_owners) {
            let (Some(oa), Some(ob)) = (o_from, o_to) else {
                road.throughput = 0.0;
                continue;
            };
            let oa_i = oa.min(n.saturating_sub(1));
            let ob_i = ob.min(n.saturating_sub(1));
            if (war_mask[oa_i] & (1u64 << ob_i)) != 0 {
                road.throughput = 0.0;
                continue;
            }
            let fmask = friend_mask[oa_i] | friend_mask[ob_i];
            let wmask = war_mask[oa_i] | war_mask[ob_i];
            if wmask == 0 {
                road.throughput = (road.throughput + (1.0 - road.throughput) * rate).clamp(0.0, 1.0);
                continue;
            }
            let mut worst = 0.0f32;
            if road.samples_60km.is_empty() && road.waypoints.len() >= 2 {
                road.samples_60km = resample(&road.waypoints, 60.0);
            }
            for &(la, lo) in &road.samples_60km {
                let l = snap.sample_land(la, lo);
                let mut safe = 0.0f32;
                let mut hostile = 0.0f32;
                for (p, v) in l.iter() {
                    if p >= n {
                        continue;
                    }
                    let bit = 1u64 << p;
                    if (fmask & bit) != 0 {
                        safe += v;
                    }
                    if (wmask & bit) != 0 {
                        hostile = hostile.max(v);
                    }
                }
                let risk_inf = smoothstep(0.22, 0.75, hostile - safe);
                let mut risk_army = 0.0f32;
                let mut hostile_men = 0.0f32;
                let mut guard_men = 0.0f32;
                let sample_u = latlon_to_unit(la, lo);
                for &(ao, au, men) in &land_armies {
                    let dot = sample_u.dot(au);
                    if dot < cos_90 {
                        continue;
                    }
                    let ao_i = ao.min(n.saturating_sub(1));
                    let bit = 1u64 << ao_i;
                    let is_hostile = (wmask & bit) != 0;
                    let is_guard = (fmask & bit) != 0;
                    if !is_hostile && !is_guard {
                        continue;
                    }
                    if is_hostile {
                        let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                        hostile_men += men * ((90.0 - d) / 50.0).clamp(0.0, 1.0);
                    } else if is_guard && dot >= cos_65 {
                        guard_men += men;
                    }
                }
                if hostile_men > guard_men * 0.75 && hostile_men > 0.5 {
                    let dom = ((hostile_men - guard_men * 0.5) / (hostile_men + 6.0)).clamp(0.0, 1.0);
                    risk_army = (0.35 + 0.60 * dom).min(0.95);
                }
                worst = worst.max(risk_inf).max(risk_army);
            }
            let target = (0.02 + 0.98 * (1.0 - worst).powf(1.4)).clamp(0.0, 1.0);
            road.throughput = (road.throughput + (target - road.throughput) * rate).clamp(0.0, 1.0);
        }

        // Cities.
        for c in &mut self.cities {
            c.local_influence = snap.sample_land(c.lat, c.lon)[c.owner.min(MAX_POLITIES - 1)];
        }

        // Economy integral over the 240x120 snapshot; each cell's harvest also
        // feeds the export wealth of its owners' nearby ports and the cross-border
        // gravity catchment of nearby cities.
        let mut harvest = [0.0f32; MAX_POLITIES];
        let mut land_mass = [0.0f32; MAX_POLITIES];
        let mut sea_mass = [0.0f32; MAX_POLITIES];
        let mut levy_avail = [0.0f32; MAX_POLITIES];
        let mut levy_max = [0.0f32; MAX_POLITIES];
        let hinterland = Hinterland::new(&self.cities);
        let catchment = CityCatchment::new(&self.cities, &self.roads);
        let mut wealth = vec![0.0f32; self.cities.len()];
        let mut land_basin = vec![0.0f32; self.cities.len()];
        let mut friction_acc = vec![0.0f32; n * n];
        let mut snap_has_land = false;
        for (i, cell) in self.snap_cells.iter().enumerate() {
            if cell.land_frac > 0.0 {
                let l = &snap.land[i];
                let total = l.total();
                if total > 0.02 {
                    snap_has_land = true;
                    let denom = total.max(1.0);
                    let inv_denom = 1.0 / denom;
                    let health = self.manpower_health.get(i).copied().unwrap_or(1.0);
                    // Fields lie fallow while their men are under arms.
                    let labor_mult = 0.35 + 0.65 * health;
                    let prod = cell.area * cell.land_frac * cell.arability * labor_mult;
                    let dom_owner = l.dominant().map_or(0, |d| d.0.min(n.saturating_sub(1)));
                    let mut active = [(0usize, 0.0f32); 4];
                    let mut an = 0usize;
                    for (p, v) in l.iter() {
                        if p >= n {
                            continue;
                        }
                        let share = v * inv_denom;
                        harvest[p] += prod * share;
                        land_mass[p] += cell.area * cell.land_frac * share;
                        levy_max[p] += cell.levy_k * share;
                        levy_avail[p] += cell.levy_k * share * health;
                        if share > 0.01 {
                            hinterland.spread_cell(i, p, cell.center, EXPORT_LAND_RATE * prod * share, &mut wealth);
                        }
                        if v > 0.06 && an < active.len() {
                            active[an] = (p, v);
                            an += 1;
                        }
                    }
                    // Organic border friction: overlapping land influence on fertile/inhabited frontiers.
                    for a in 0..an {
                        let (pa, va) = active[a];
                        for &(pb, vb) in &active[a + 1..an] {
                            let (lo, hi) = if pa < pb { (pa, pb) } else { (pb, pa) };
                            friction_acc[lo * n + hi] += va.min(vb) * cell.area * cell.land_frac;
                        }
                    }
                    // Structural basin capacity uses base cell fertility (not `labor_mult`)
                    // so raising an army drains `manpower_health` without double-shrinking max levies.
                    let base_prod = cell.area * cell.land_frac * cell.arability;
                    let active_frac = (total / 0.35).clamp(0.0, 1.0);
                    catchment.spread(
                        i,
                        cell.center,
                        base_prod * active_frac,
                        l,
                        denom,
                        dom_owner,
                        &war_mask,
                        &friend_mask,
                        &mut land_basin,
                    );
                }
            }
            if cell.sea_frac > 0.0 {
                let s = &snap.sea[i];
                let total = s.total();
                if total > 0.02 {
                    let denom = total.max(1.0);
                    let mut active = [(0usize, 0.0f32); 4];
                    let mut an = 0usize;
                    for (p, v) in s.iter() {
                        if p >= n {
                            continue;
                        }
                        sea_mass[p] += cell.area * cell.sea_frac * v / denom;
                        if v > 0.14 && an < active.len() {
                            active[an] = (p, v);
                            an += 1;
                        }
                    }
                    for a in 0..an {
                        let (pa, va) = active[a];
                        for &(pb, vb) in &active[a + 1..an] {
                            let (lo, hi) = if pa < pb { (pa, pb) } else { (pb, pa) };
                            friction_acc[lo * n + hi] += 0.18 * va.min(vb) * cell.area * cell.sea_frac;
                        }
                    }
                }
            }
        }
        // Pre-warmup empty snapshot fallback: preserve initial basin priors until
        // the GPU fluid paints land cells.
        if !snap_has_land {
            for (k, c) in self.cities.iter().enumerate() {
                land_basin[k] = c.estimate_initial_basin();
            }
        }
        // Update organic border friction (0..100) and refresh diplomatic opinions.
        if self.relations.len() == self.polities.len() {
            for p in 0..n {
                for q in (p + 1)..n {
                    let f = (friction_acc[p * n + q] * 2.4).clamp(0.0, 100.0);
                    self.relations[p][q].friction = f;
                    self.relations[q][p].friction = f;
                }
            }
            self.refresh_opinions();
        }
        // Pre-index road bonuses and inland-city -> coastal-port corridor links in a single O(roads) pass.
        let port_idx_by_id: HashMap<u32, usize> = self
            .cities
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_under_construction() && c.is_port())
            .map(|(i, c)| (c.id, i))
            .collect();
        let mut city_road_bonus: HashMap<u32, f32> = HashMap::new();
        let mut city_port_links: HashMap<u32, Vec<(usize, f32)>> = HashMap::new();
        for r in &self.roads {
            let Some(tier) = r.completed_tier() else { continue };
            let r_add = match tier {
                RoadTier::Road => 0.10,
                RoadTier::Rail => 0.20,
            };
            let (SiteRef::City(a_id), SiteRef::City(b_id)) = (r.from, r.to);
            *city_road_bonus.entry(a_id).or_insert(0.0) += r_add;
            *city_road_bonus.entry(b_id).or_insert(0.0) += r_add;
            if r.throughput > 0.05 {
                let corridor_reach = match tier {
                    RoadTier::Road => 0.45,
                    RoadTier::Rail => 0.85,
                } * r.throughput;
                if let Some(&pi) = port_idx_by_id.get(&b_id) {
                    city_port_links.entry(a_id).or_default().push((pi, corridor_reach));
                }
                if let Some(&pi) = port_idx_by_id.get(&a_id) {
                    city_port_links.entry(b_id).or_default().push((pi, corridor_reach));
                }
            }
        }
        let mut filtered_links: Vec<(usize, f32)> = Vec::new();
        for (k, c) in self.cities.iter().enumerate() {
            if c.is_under_construction() {
                continue;
            }
            let mut bmult = 1.0f32;
            if c.has_building(CityBuilding::Granary) {
                bmult += 0.30;
            }
            if c.has_building(CityBuilding::Market) {
                bmult += 0.40;
            }
            let road_bonus = city_road_bonus.get(&c.id).copied().unwrap_or(0.0).min(0.50);
            let lb = land_basin.get(k).copied().unwrap_or(0.0);
            let prod = EXPORT_CITY_RATE * lb * (0.25 + 0.30 * c.size) * (bmult + road_bonus);
            filtered_links.clear();
            if let Some(links) = city_port_links.get(&c.id) {
                let cmask = friend_mask[c.owner.min(n.saturating_sub(1))];
                for &(pi, reach) in links {
                    if pi == k {
                        continue;
                    }
                    let po = self.cities[pi].owner;
                    if po == c.owner || (po < n && (cmask & (1u64 << po)) != 0) {
                        filtered_links.push((pi, reach));
                    }
                }
            }
            hinterland.spread_with_links(c.owner, c.lat, c.lon, latlon_to_unit(c.lat, c.lon), prod, &filtered_links, &mut wealth);
        }
        for (city, w) in self.cities.iter_mut().zip(wealth) {
            let custom_mult = if city.has_building(CityBuilding::CustomHouse) { 1.35 } else { 1.0 };
            let under_const = city.is_under_construction();
            if let Some(h) = &mut city.harbour {
                h.export_wealth = if under_const { 0.0 } else { w * custom_mult * (1.0 - 0.7 * city.unrest) };
            }
        }

        let sea_trade = self.route_trade();
        let overland_trade = self.route_overland_trade(&land_basin, &war_mask, &friend_mask);

        // Maritime commerce feeds nearby friendly cities (coastal metropolises
        // thrive on sea trade even with water on half their perimeter, while
        // gravity splitting keeps sister villages from multiplying the bonus).
        let mut sea_basin = vec![0.0f32; self.cities.len()];
        for c in self.cities.iter().filter(|c| !c.is_under_construction()) {
            let Some(h) = &c.harbour else { continue };
            let flow = h.own_trade + 0.35 * h.transit_cargo;
            if flow > 1e-4 {
                catchment.spread_port_trade(
                    c.owner,
                    c.lat,
                    c.lon,
                    latlon_to_unit(c.lat, c.lon),
                    0.65 * flow,
                    &mut sea_basin,
                );
            }
        }
        for (k, c) in self.cities.iter_mut().enumerate() {
            if c.is_under_construction() {
                continue;
            }
            let road_basin = 0.45 * (c.road_trade + 0.30 * c.road_transit);
            c.basin_wealth = land_basin[k] + sea_basin[k] + road_basin;
            c.target_size = city_target_size(
                c.basin_wealth,
                c.local_influence,
                c.is_capital,
                c.has_building(CityBuilding::Granary),
                c.has_building(CityBuilding::Market),
            );
        }

        // Add urban/harbour levy capacity AFTER `c.basin_wealth` is refreshed so `on_snapshot`
        // and `basin_manpower` always agree on urban levy capacity in the same frame.
        // Base rural `cell.levy_k` was already accumulated in Pass 1 above.
        self.refresh_urban_levy_cache();
        for &i in &self.urban_levy_cache.0.touched {
            let cap = self.urban_levy_cache.0.grid[i];
            if cap > 0.0 && self.snap_cells.get(i).is_some_and(|c| c.land_frac > 0.0) {
                let l = &snap.land[i];
                let total = l.total();
                if total > 0.02 {
                    let inv_denom = 1.0 / total.max(1.0);
                    let health = self.manpower_health.get(i).copied().unwrap_or(1.0);
                    for (p, v) in l.iter() {
                        if p >= n {
                            continue;
                        }
                        let share = v * inv_denom;
                        levy_max[p] += cap * share;
                        levy_avail[p] += cap * share * health;
                    }
                }
            }
        }

        // Coastal city harbours: land pump from the cargo actually handled; blockade from
        // hostile water at the harbour mouth (choked lanes cut feed/trade
        // without freezing uncontested harbours).
        for city in &mut self.cities {
            let under_const = city.is_under_construction();
            let cid = city.id;
            let owner = city.owner;
            let has_battery = city.has_building(CityBuilding::HarbourFort);
            let Some(h) = &mut city.harbour else { continue };
            if under_const {
                h.incoming_lane_feed = 0.0;
            } else {
                let open = self
                    .lanes
                    .iter()
                    .any(|l| (l.from_port_id == cid || l.to_port_id == cid) && l.throughput > 0.5);
                let lifeline = if open { FEED_LIFELINE } else { 0.0 };
                let target = ((h.own_trade + h.transit_cargo) / FEED_PER_GOLD + lifeline).clamp(0.0, 2.0);
                h.incoming_lane_feed = (h.incoming_lane_feed + (target - h.incoming_lane_feed) * rate).clamp(0.0, 2.0);
            }
            let o = owner.min(n.saturating_sub(1));
            let wmask = war_mask[o];
            if wmask == 0 {
                h.blockade = 0.0;
                continue;
            }
            let fmask = friend_mask[o];
            let s = snap.sample_sea(h.water_lat, h.water_lon);
            let mut friendly = 0.0f32;
            let mut hostile = 0.0f32;
            for (p, v) in s.iter() {
                if p >= n {
                    continue;
                }
                let bit = 1u64 << p;
                if (fmask & bit) != 0 {
                    friendly += v;
                }
                if (wmask & bit) != 0 {
                    hostile = hostile.max(v);
                }
            }
            let local = smoothstep(0.05, 0.40, hostile - friendly);
            let fort_scale = if has_battery { 0.65 } else { 1.0 };
            h.blockade = (local * fort_scale).clamp(0.0, 1.0);
        }

        for p in self.polities.iter_mut().take(MAX_POLITIES) {
            let sea_inc = sea_trade.get(p.id).copied().unwrap_or(0.0);
            let trade_mult = p.tech.effects().trade_mult;
            let sea_inc = sea_inc * trade_mult;
            let land_inc = overland_trade.get(p.id).copied().unwrap_or(0.0) * trade_mult;
            p.harvest_income = HARVEST_RATE * harvest[p.id];
            p.overland_trade_income = land_inc;
            p.trade_income = sea_inc + land_inc;
            p.land_mass = land_mass[p.id] * SNAP_CELL_KKM2;
            p.sea_mass = sea_mass[p.id] * SNAP_CELL_KKM2;
            p.manpower_avail_k = levy_avail[p.id];
            p.manpower_max_k = levy_max[p.id];
            if p.alive {
                p.stats.peak_land_mass = p.stats.peak_land_mass.max(p.land_mass);
                p.stats.peak_sea_mass = p.stats.peak_sea_mass.max(p.sea_mass);
            }
        }
        self.refresh_budgets();
        self.rebuild_vision_base(snap);
        self.refresh_vision();
        if !self.awaiting_capital && !self.polities.is_empty() {
            let need_day0 = self.history.samples.is_empty()
                || (self.sim_days == 0.0 && self.history.samples.len() == 1 && self.history.samples[0].day == 0.0);
            if need_day0 {
                self.record_history_sample();
            }
        }
    }

    /// Route every realm's trade trunks over its sea-leg graph and price them
    /// (gravity x climate complementarity x distance decay x hop overhead,
    /// budgeted per endpoint by export wealth, choked by the weakest leg).
    /// Fills `trunks`, lane `cargo_value` / `trunk_count` and port
    /// `own_trade` / `transit_cargo`; returns trade income per polity.
    fn route_trade(&mut self) -> Vec<f32> {
        let max_km = self.era.params().shipping_max_km;
        let mut income = vec![0.0f32; self.polities.len()];
        let mut trunks: Vec<TradeTrunk> = Vec::new();
        for l in &mut self.lanes {
            l.cargo_value = 0.0;
            l.trunk_count = 0;
        }
        for c in &mut self.cities {
            if let Some(h) = &mut c.harbour {
                h.own_trade = 0.0;
                h.transit_cargo = 0.0;
            }
        }

        struct Cand {
            a: usize,
            b: usize,
            /// Global port indices along the chain, `a` first.
            nodes: Vec<usize>,
            legs: Vec<usize>,
            km: f32,
            thr: f32,
            /// Climate complementarity x distance decay x hop overhead.
            reach: f32,
            /// `sqrt(w_a * w_b) * reach`: gravity used to rank and split trade.
            potential: f32,
        }

        for pid in 0..self.polities.len() {
            let max_km = self.polity_effects(pid).shipping_max_km;
            let owned: Vec<usize> = (0..self.cities.len())
                .filter(|&k| self.cities[k].owner == pid && !self.cities[k].is_under_construction() && self.cities[k].is_port())
                .collect();
            if owned.len() < 2 {
                continue;
            }
            let local: HashMap<u32, usize> = owned.iter().enumerate().map(|(li, &g)| (self.cities[g].id, li)).collect();
            // adjacency: local node -> (neighbour local node, lane index)
            let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); owned.len()];
            for (li, l) in self.lanes.iter().enumerate() {
                if l.owner != pid {
                    continue;
                }
                if let (Some(&a), Some(&b)) = (local.get(&l.from_port_id), local.get(&l.to_port_id)) {
                    adj[a].push((b, li));
                    adj[b].push((a, li));
                }
            }
            let wealth: Vec<f32> = owned
                .iter()
                .map(|&g| self.cities[g].harbour.as_ref().map_or(0.0, |h| h.export_wealth))
                .collect();
            let owned_u: Vec<Vec3> = owned
                .iter()
                .map(|&g| {
                    let c = &self.cities[g];
                    latlon_to_unit(c.lat, c.lon)
                })
                .collect();
            let cos_sister = (LANE_SISTER_KM / crate::continuum::EARTH_RADIUS_KM).cos();
            let cos_min_span = (TRUNK_MIN_SPAN_KM / crate::continuum::EARTH_RADIUS_KM).cos();
            // Sister clusters: ports sharing one hinterland count as one basin
            // when budgeting trade, so splitting a basin across harbours never
            // mints extra gold.
            let mut cluster: Vec<usize> = (0..owned.len()).collect();
            for a in 0..owned.len() {
                for b in 0..a {
                    if owned_u[a].dot(owned_u[b]) > cos_sister {
                        let (ra, rb) = (cluster[a], cluster[b]);
                        cluster.iter_mut().filter(|c| **c == ra).for_each(|c| *c = rb);
                    }
                }
            }
            let mut cluster_w = vec![0.0f32; owned.len()];
            for (p, &cl) in cluster.iter().enumerate() {
                cluster_w[cl] += wealth[p];
            }
            let mut cands: Vec<Cand> = Vec::new();
            for a in 0..owned.len() {
                if wealth[a] < TRUNK_MIN_WEALTH {
                    continue;
                }
                let paths = hop_limited_paths(a, &adj, &self.lanes, TRUNK_MAX_HOPS);
                for b in a + 1..owned.len() {
                    if wealth[b] < TRUNK_MIN_WEALTH {
                        continue;
                    }
                    if owned_u[a].dot(owned_u[b]) > cos_min_span {
                        continue;
                    }
                    let (pa, pb) = (&self.cities[owned[a]], &self.cities[owned[b]]);
                    let Some((nodes, legs)) = paths[b].clone() else { continue };
                    let km: f32 = legs.iter().map(|&li| self.lanes[li].sea_km).sum();
                    if km > TRUNK_MAX_REACH * max_km {
                        continue;
                    }
                    let thr = legs.iter().map(|&li| self.lanes[li].throughput).fold(1.0, f32::min);
                    let lat_diff_deg = (pa.lat - pb.lat).abs().to_degrees();
                    let climate = 1.0 + 0.55 * (lat_diff_deg / 28.0).min(1.0) + 0.35 * (km / 3500.0).min(1.0);
                    let decay = 1.0 / (1.0 + (km / (1.6 * max_km)).powf(1.4));
                    let hop_overhead = 0.90_f32.powi(legs.len() as i32 - 1);
                    cands.push(Cand {
                        a,
                        b,
                        nodes: nodes.iter().map(|&li| owned[li]).collect(),
                        legs,
                        km,
                        thr,
                        reach: climate * decay * hop_overhead,
                        potential: (wealth[a] * wealth[b]).sqrt() * climate * decay * hop_overhead,
                    });
                }
            }
            // Keep each port's strongest trunks; budget each endpoint's trade by
            // its export wealth so 20 ports don't mean 190 gold-printing pairs.
            let mut keep = vec![false; cands.len()];
            for p in 0..owned.len() {
                let mut mine: Vec<usize> = (0..cands.len()).filter(|&t| cands[t].a == p || cands[t].b == p).collect();
                mine.sort_by(|&x, &y| cands[y].potential.total_cmp(&cands[x].potential));
                for &t in mine.iter().take(TRUNKS_PER_PORT) {
                    keep[t] = true;
                }
            }
            // Each endpoint's budget `TRADE_SHARE * w` fills as partner wealth
            // times reach accumulates, up to TRADE_SATURATION; it is then split
            // across its trunks by potential. Fill is linear in partner wealth
            // and capped per partner *cluster* at the endpoint's own cluster
            // wealth, so it is invariant to splitting either basin into sisters.
            let mut pot_sum = vec![0.0f32; owned.len()];
            // (endpoint, partner cluster) -> (sum partner wealth, sum wealth * reach)
            let mut by_cluster: BTreeMap<(usize, usize), (f32, f32)> = BTreeMap::new();
            for c in cands.iter().zip(&keep).filter(|(_, &k)| k).map(|(c, _)| c) {
                for (p, q) in [(c.a, c.b), (c.b, c.a)] {
                    pot_sum[p] += c.potential;
                    let e = by_cluster.entry((p, cluster[q])).or_default();
                    e.0 += wealth[q];
                    e.1 += wealth[q] * c.reach;
                }
            }
            let mut fill = vec![0.0f32; owned.len()];
            for (&(p, _), &(wq, wr)) in &by_cluster {
                let own = cluster_w[cluster[p]].max(1e-6);
                fill[p] += wq.min(own) / own * (wr / wq.max(1e-6));
            }
            let share = |p: usize, pot: f32| {
                TRADE_SHARE * wealth[p] * (fill[p] / TRADE_SATURATION).min(1.0) * pot / pot_sum[p].max(1e-6)
            };
            for (t, c) in cands.into_iter().enumerate() {
                if !keep[t] {
                    continue;
                }
                let vias = c.nodes.len().saturating_sub(2);
                let base = share(c.a, c.potential) + share(c.b, c.potential);
                let (ga, gb) = (owned[c.a], owned[c.b]);
                let custom_bonus = 1.0
                    + if self.cities[ga].has_building(CityBuilding::CustomHouse) { 0.25 } else { 0.0 }
                    + if self.cities[gb].has_building(CityBuilding::CustomHouse) { 0.25 } else { 0.0 };
                let value = base * c.thr * (1.0 + ENTREPOT_BONUS * vias.min(ENTREPOT_MAX_VIAS) as f32) * custom_bonus;
                for &li in &c.legs {
                    self.lanes[li].cargo_value += value;
                    self.lanes[li].trunk_count = self.lanes[li].trunk_count.saturating_add(1);
                }
                if let Some(h) = &mut self.cities[ga].harbour {
                    h.own_trade += 0.5 * value;
                }
                if let Some(h) = &mut self.cities[gb].harbour {
                    h.own_trade += 0.5 * value;
                }
                for &g in &c.nodes[1..c.nodes.len() - 1] {
                    if let Some(h) = &mut self.cities[g].harbour {
                        h.transit_cargo += value;
                    }
                }
                trunks.push(TradeTrunk {
                    owner: pid,
                    from_port_id: self.cities[ga].id,
                    to_port_id: self.cities[gb].id,
                    via_port_ids: c.nodes[1..c.nodes.len() - 1].iter().map(|&g| self.cities[g].id).collect(),
                    total_km: c.km,
                    throughput: c.thr,
                    value,
                });
            }
        }
        for t in &trunks {
            income[t.owner] += t.value;
        }
        // Cross-realm allied sea lanes earn international maritime trade split 50/50
        // between the two allied realms.
        for li in 0..self.lanes.len() {
            let Some(p2) = self.lanes[li].partner_owner else { continue };
            let p1 = self.lanes[li].owner;
            let (fa, fb) = (self.lanes[li].from_port_id, self.lanes[li].to_port_id);
            let (Some(ga), Some(gb)) = (
                self.cities.iter().position(|c| c.id == fa && c.is_port()),
                self.cities.iter().position(|c| c.id == fb && c.is_port()),
            ) else {
                continue;
            };
            let wa = self.cities[ga].harbour.as_ref().map_or(0.0, |h| h.export_wealth).max(0.15);
            let wb = self.cities[gb].harbour.as_ref().map_or(0.0, |h| h.export_wealth).max(0.15);
            let km = self.lanes[li].sea_km;
            let thr = self.lanes[li].throughput;
            let lat_diff = (self.cities[ga].lat - self.cities[gb].lat).abs().to_degrees();
            let climate = 1.0 + 0.55 * (lat_diff / 28.0).min(1.0) + 0.35 * (km / 3500.0).min(1.0);
            let decay = 1.0 / (1.0 + (km / (1.6 * max_km)).powf(1.4));
            let val = (TRADE_SHARE * 0.75 * (wa * wb).sqrt() * climate * decay * thr).clamp(0.0, 2.2);
            self.lanes[li].cargo_value = val;
            self.lanes[li].trunk_count = 1;
            if let Some(h) = &mut self.cities[ga].harbour {
                h.own_trade += 0.5 * val;
            }
            if let Some(h) = &mut self.cities[gb].harbour {
                h.own_trade += 0.5 * val;
            }
            if let Some(inc) = income.get_mut(p1) {
                *inc += 0.5 * val;
            }
            if let Some(inc) = income.get_mut(p2) {
                *inc += 0.5 * val;
            }
            for &owner in &[p1, p2] {
                trunks.push(TradeTrunk {
                    owner,
                    from_port_id: fa,
                    to_port_id: fb,
                    via_port_ids: Vec::new(),
                    total_km: km,
                    throughput: thr,
                    value: 0.5 * val,
                });
            }
        }
        trunks.sort_by(|a, b| b.value.total_cmp(&a.value));
        self.trunks = trunks;
        income
    }

    /// Route city-to-city and city-to-port overland trade trunks over the constructed
    /// road/rail graph (domestic, allied, and peaceful cross-border). Fills
    /// `overland_trunks`, road `cargo_value` / `trunk_count`, and city/port overland
    /// trade stats; returns overland trade income per polity.
    fn route_overland_trade(
        &mut self,
        land_basin: &[f32],
        war_mask: &[u64; MAX_POLITIES],
        friend_mask: &[u64; MAX_POLITIES],
    ) -> Vec<f32> {
        let n_pol = self.polities.len();
        let mut income = vec![0.0f32; n_pol];
        for r in &mut self.roads {
            r.cargo_value = 0.0;
            r.trunk_count = 0;
        }
        for c in &mut self.cities {
            c.road_trade = 0.0;
            c.road_transit = 0.0;
        }
        self.overland_trunks.clear();
        if self.roads.is_empty() {
            return income;
        }

        // Collect every active site touched by at least one road/rail leg.
        let city_idx_by_id: HashMap<u32, usize> = self
            .cities
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_under_construction())
            .map(|(i, c)| (c.id, i))
            .collect();
        let mut site_map: HashMap<SiteRef, usize> = HashMap::new();
        let mut sites: Vec<SiteRef> = Vec::new();
        let mut site_owner: Vec<usize> = Vec::new();
        let mut site_pos: Vec<(f32, f32)> = Vec::new();
        let mut site_wealth: Vec<f32> = Vec::new();
        let mut register = |s: SiteRef, camp: &Campaign| -> Option<usize> {
            if let Some(&idx) = site_map.get(&s) {
                return Some(idx);
            }
            let SiteRef::City(id) = s;
            let &ci = city_idx_by_id.get(&id)?;
            let c = &camp.cities[ci];
            let owner = c.owner;
            if !camp.polities.get(owner).is_some_and(|p| p.alive) {
                return None;
            }
            let idx = sites.len();
            site_map.insert(s, idx);
            sites.push(s);
            site_owner.push(owner);
            site_pos.push((c.lat, c.lon));
            let lb = land_basin.get(ci).copied().unwrap_or_else(|| {
                if c.basin_wealth > 0.0 { c.basin_wealth } else { c.estimate_initial_basin() }
            });
            let mut mult = 1.0f32;
            if c.has_building(CityBuilding::Market) {
                mult += 0.35;
            }
            if c.has_building(CityBuilding::Granary) {
                mult += 0.20;
            }
            if c.is_capital {
                mult += 0.15;
            }
            let w = (lb * (0.28 + 0.30 * c.size) * mult).max(0.0);
            site_wealth.push(w);
            Some(idx)
        };
        let mut edge_nodes: Vec<Option<(usize, usize)>> = Vec::with_capacity(self.roads.len());
        for r in &self.roads {
            if r.completed_tier().is_none() {
                edge_nodes.push(None);
                continue;
            }
            let a = register(r.from, self);
            let b = register(r.to, self);
            edge_nodes.push(a.zip(b));
        }
        let ns = sites.len();
        if ns < 2 {
            return income;
        }
        let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ns];
        for (ri, pair) in edge_nodes.into_iter().enumerate() {
            if let Some((a, b)) = pair {
                adj[a].push((b, ri));
                adj[b].push((a, ri));
            }
        }

        let site_u: Vec<Vec3> = site_pos.iter().map(|&(la, lo)| latlon_to_unit(la, lo)).collect();
        let cos_sister = (OVERLAND_SISTER_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_min_span = (OVERLAND_MIN_SPAN_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        // Sister clusters: sites of the same polity within OVERLAND_SISTER_KM share
        // one basin budget so packing villages never mints extra overland gold.
        let mut cluster: Vec<usize> = (0..ns).collect();
        for a in 0..ns {
            for b in 0..a {
                if site_owner[a] == site_owner[b] && site_u[a].dot(site_u[b]) > cos_sister {
                    let (ra, rb) = (cluster[a], cluster[b]);
                    cluster.iter_mut().filter(|c| **c == ra).for_each(|c| *c = rb);
                }
            }
        }
        let mut cluster_w = vec![0.0f32; ns];
        for (i, &cl) in cluster.iter().enumerate() {
            cluster_w[cl] += site_wealth[i];
        }

        let at_war = |a: usize, b: usize| -> bool {
            a < MAX_POLITIES && b < MAX_POLITIES && (war_mask[a] & (1u64 << b)) != 0
        };
        let is_allied = |a: usize, b: usize| -> bool {
            a < MAX_POLITIES && b < MAX_POLITIES && (friend_mask[a] & (1u64 << b)) != 0
        };

        struct Cand {
            a: usize,
            b: usize,
            nodes: Vec<usize>,
            legs: Vec<usize>,
            km: f32,
            thr: f32,
            rail_eff: f32,
            all_rail: bool,
            dip_mult: f32,
            reach: f32,
            potential: f32,
        }

        // Reusable frontier-driven hop-limited shortest paths (O(reachable) instead of O(ns^2 * hops)).
        let layers = OVERLAND_MAX_HOPS + 1;
        let mut dist = vec![f32::INFINITY; layers * ns];
        let mut dist_gen = vec![0u32; layers * ns];
        let mut pred: Vec<Option<(usize, usize)>> = vec![None; layers * ns];
        let mut reached_gen = vec![0u32; ns];
        let mut reached: Vec<usize> = Vec::new();
        let mut frontier: Vec<usize> = Vec::new();
        let mut next_frontier: Vec<usize> = Vec::new();
        let mut gen_id = 0u32;

        let mut cands: Vec<Cand> = Vec::new();
        for a in 0..ns {
            if site_wealth[a] < OVERLAND_MIN_WEALTH {
                continue;
            }
            let oa = site_owner[a];
            gen_id = gen_id.wrapping_add(1);
            if gen_id == 0 {
                dist_gen.fill(0);
                reached_gen.fill(0);
                gen_id = 1;
            }
            reached.clear();
            frontier.clear();
            dist[a] = 0.0;
            dist_gen[a] = gen_id;
            frontier.push(a);

            for k in 1..=OVERLAND_MAX_HOPS {
                if frontier.is_empty() {
                    break;
                }
                next_frontier.clear();
                let prev_off = (k - 1) * ns;
                let cur_off = k * ns;
                for &u in &frontier {
                    let du = dist[prev_off + u];
                    for &(v, ri) in &adj[u] {
                        let road = &self.roads[ri];
                        let Some(tier) = road.completed_tier() else {
                            continue;
                        };
                        if road.throughput <= 0.05 || at_war(oa, site_owner[v]) {
                            continue;
                        }
                        let tier_cost = match tier {
                            RoadTier::Road => 1.0,
                            RoadTier::Rail => 0.50,
                        };
                        let nd = du + road.length_km * tier_cost / road.throughput.max(0.10);
                        let slot = cur_off + v;
                        let prev_d = if dist_gen[slot] == gen_id { dist[slot] } else { f32::INFINITY };
                        if nd < prev_d {
                            if dist_gen[slot] != gen_id {
                                dist_gen[slot] = gen_id;
                                next_frontier.push(v);
                            }
                            dist[slot] = nd;
                            pred[slot] = Some((u, ri));
                            if v > a && reached_gen[v] != gen_id {
                                reached_gen[v] = gen_id;
                                reached.push(v);
                            }
                        }
                    }
                }
                std::mem::swap(&mut frontier, &mut next_frontier);
            }

            for &b in &reached {
                if site_wealth[b] < OVERLAND_MIN_WEALTH {
                    continue;
                }
                let ob = site_owner[b];
                if at_war(oa, ob) {
                    continue;
                }
                if site_u[a].dot(site_u[b]) > cos_min_span {
                    continue;
                }
                let mut best_k = 0usize;
                let mut best_d = f32::INFINITY;
                for k in 1..=OVERLAND_MAX_HOPS {
                    let slot = k * ns + b;
                    if dist_gen[slot] == gen_id && dist[slot] < best_d {
                        best_d = dist[slot];
                        best_k = k;
                    }
                }
                if best_k == 0 {
                    continue;
                }
                let mut nodes = vec![b];
                let mut legs = Vec::with_capacity(best_k);
                let mut cur = b;
                let mut valid = true;
                for kk in (1..=best_k).rev() {
                    let Some((u, ri)) = pred[kk * ns + cur] else {
                        valid = false;
                        break;
                    };
                    if at_war(ob, site_owner[u]) {
                        valid = false;
                        break;
                    }
                    legs.push(ri);
                    nodes.push(u);
                    cur = u;
                }
                if !valid {
                    continue;
                }
                nodes.reverse();
                legs.reverse();
                let mut uniq = nodes.clone();
                uniq.sort_unstable();
                uniq.dedup();
                if uniq.len() != nodes.len() {
                    continue;
                }

                let mut total_km = 0.0f32;
                let mut rail_km = 0.0f32;
                let mut thr = 1.0f32;
                let mut all_rail_track = true;
                for &ri in &legs {
                    let r = &self.roads[ri];
                    total_km += r.length_km;
                    if r.completed_tier() == Some(RoadTier::Rail) {
                        rail_km += r.length_km;
                    } else {
                        all_rail_track = false;
                    }
                    thr = thr.min(r.throughput);
                }
                let can_rail = self.polities.get(oa).is_some_and(|p| p.tech.has(TechId::Railways))
                    || self.polities.get(ob).is_some_and(|p| p.tech.has(TechId::Railways));
                let rail_eff = if can_rail { rail_km / total_km.max(1.0) } else { 0.0 };
                let reach_km = OVERLAND_ROAD_REACH_KM + (OVERLAND_RAIL_REACH_KM - OVERLAND_ROAD_REACH_KM) * rail_eff;
                if total_km > 3.0 * reach_km {
                    continue;
                }
                let dip_mult = if oa == ob {
                    1.0
                } else if is_allied(oa, ob) {
                    1.15
                } else {
                    0.85
                };
                let lat_diff = (site_pos[a].0 - site_pos[b].0).abs().to_degrees();
                let climate = 1.0 + 0.40 * (lat_diff / 22.0).min(1.0) + 0.30 * (total_km / 1800.0).min(1.0);
                let decay = 1.0 / (1.0 + (total_km / (1.35 * reach_km)).powf(1.4));
                let hop_overhead = 0.92_f32.powi(legs.len() as i32 - 1);
                let tier_mult = 1.0 + 0.85 * rail_eff;
                let reach = climate * decay * hop_overhead * tier_mult * dip_mult;
                cands.push(Cand {
                    a,
                    b,
                    nodes,
                    legs,
                    km: total_km,
                    thr,
                    rail_eff,
                    all_rail: all_rail_track && can_rail,
                    dip_mult,
                    reach,
                    potential: (site_wealth[a] * site_wealth[b]).sqrt() * reach,
                });
            }
        }

        // Keep top trunks per site and budget each site by its own basin wealth.
        let mut keep = vec![false; cands.len()];
        for p in 0..ns {
            let mut mine: Vec<usize> = (0..cands.len()).filter(|&t| cands[t].a == p || cands[t].b == p).collect();
            mine.sort_by(|&x, &y| cands[y].potential.total_cmp(&cands[x].potential));
            for &t in mine.iter().take(OVERLAND_TRUNKS_PER_SITE) {
                keep[t] = true;
            }
        }

        let mut pot_sum = vec![0.0f32; ns];
        let mut by_cluster: BTreeMap<(usize, usize), (f32, f32)> = BTreeMap::new();
        for c in cands.iter().zip(&keep).filter(|(_, &k)| k).map(|(c, _)| c) {
            for (p, q) in [(c.a, c.b), (c.b, c.a)] {
                pot_sum[p] += c.potential;
                let e = by_cluster.entry((p, cluster[q])).or_default();
                e.0 += site_wealth[q];
                e.1 += site_wealth[q] * c.reach;
            }
        }
        let mut fill = vec![0.0f32; ns];
        for (&(p, _), &(wq, wr)) in &by_cluster {
            let own = cluster_w[cluster[p]].max(1e-6);
            fill[p] += wq.min(own) / own * (wr / wq.max(1e-6));
        }
        let share = |p: usize, pot: f32| {
            OVERLAND_TRADE_SHARE * site_wealth[p] * (fill[p] / OVERLAND_SATURATION).min(1.0) * pot / pot_sum[p].max(1e-6)
        };

        let mut trunks: Vec<OverlandTrunk> = Vec::new();
        for (t, c) in cands.into_iter().enumerate() {
            if !keep[t] {
                continue;
            }
            let rail_cap = 1.0 + 0.65 * c.rail_eff;
            let endpoint_val = (share(c.a, c.potential) + share(c.b, c.potential)) * rail_cap * c.dip_mult * c.thr;
            if endpoint_val <= 1e-4 {
                continue;
            }
            let via_nodes = &c.nodes[1..c.nodes.len() - 1];
            let n_vias = via_nodes.len().min(OVERLAND_MAX_TRANSIT_VIAS);
            let transit_each = if n_vias > 0 { endpoint_val * OVERLAND_TRANSIT_BONUS } else { 0.0 };
            let total_val = endpoint_val + transit_each * n_vias as f32;

            for &ri in &c.legs {
                self.roads[ri].cargo_value += total_val;
                self.roads[ri].trunk_count = self.roads[ri].trunk_count.saturating_add(1);
            }
            let oa = site_owner[c.a];
            let ob = site_owner[c.b];
            if oa == ob {
                income[oa] += endpoint_val;
            } else {
                income[oa] += 0.5 * endpoint_val;
                income[ob] += 0.5 * endpoint_val;
            }
            for &s in &[sites[c.a], sites[c.b]] {
                let SiteRef::City(id) = s;
                if let Some(ci) = self.cities.iter_mut().find(|x| x.id == id) {
                    ci.road_trade += 0.5 * endpoint_val;
                }
            }
            for (vi, &node_idx) in via_nodes.iter().enumerate() {
                let SiteRef::City(id) = sites[node_idx];
                if let Some(ci) = self.cities.iter_mut().find(|x| x.id == id) {
                    ci.road_transit += total_val;
                }
                if vi < n_vias {
                    income[site_owner[node_idx]] += transit_each;
                }
            }
            trunks.push(OverlandTrunk {
                from_owner: oa,
                to_owner: ob,
                from: sites[c.a],
                to: sites[c.b],
                via: via_nodes.iter().map(|&idx| sites[idx]).collect(),
                total_km: c.km,
                throughput: c.thr,
                value: total_val,
                all_rail: c.all_rail,
            });
        }
        trunks.sort_by(|a, b| b.value.total_cmp(&a.value));
        self.overland_trunks = trunks;
        income
    }

    // ---- Player / AI actions ----------------------------------------------

    /// Fast zero-allocation founding check for AI site sweeps (checks O(1) influence & treasury
    /// before scanning city spacing with unit-vector dot products).
    fn can_found_city_fast(&self, world: &ContinuumWorld, snapshot: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> bool {
        let Some(p) = self.polities.get(pid) else { return false };
        if !p.alive || p.treasury < self.city_price(pid) || !world.is_land(lat, lon, self.era) {
            return false;
        }
        let fresh = !self.cities.iter().any(|c| c.owner == pid);
        if !fresh && snapshot.sample_land(lat, lon)[pid.min(MAX_POLITIES - 1)] < FOUND_CITY_MIN_INFLUENCE {
            return false;
        }
        let u = latlon_to_unit(lat, lon);
        let cos_min = (CITY_MIN_SPACING_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        !self.cities.iter().any(|c| u.dot(latlon_to_unit(c.lat, c.lon)) > cos_min)
    }

    pub fn can_found_city(&self, world: &ContinuumWorld, snapshot: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> Result<f32, String> {
        let p = self.polities.get(pid).ok_or("No such polity")?;
        if !p.alive {
            return Err("Your realm has fallen".into());
        }
        if !world.is_land(lat, lon, self.era) {
            return Err("Cities must be founded on land".into());
        }
        let u = latlon_to_unit(lat, lon);
        let cos_min = (CITY_MIN_SPACING_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        if let Some(c) = self.cities.iter().find(|c| u.dot(latlon_to_unit(c.lat, c.lon)) > cos_min) {
            return Err(format!("Too close to {} (min {CITY_MIN_SPACING_KM:.0} km)", c.name));
        }
        let fresh = !self.cities.iter().any(|c| c.owner == pid);
        if !fresh {
            let f = snapshot.sample_land(lat, lon)[pid.min(MAX_POLITIES - 1)];
            if f < FOUND_CITY_MIN_INFLUENCE {
                return Err(format!("Needs {:.0}% influence here (have {:.0}%)", FOUND_CITY_MIN_INFLUENCE * 100.0, f * 100.0));
            }
        }
        let cost = self.city_price(pid);
        if p.treasury < cost {
            return Err(format!("Needs {cost:.0} treasury (have {:.0})", p.treasury));
        }
        Ok(cost)
    }

    /// Project the economic outlook for founding a fresh settlement at `(lat, lon)`
    /// using prebuilt catchment and diplomatic matrices (fast path for AI site sweeps).
    fn found_city_outlook_with_ctx(
        &self,
        snap: &FieldSnapshot,
        pid: usize,
        lat: f32,
        lon: f32,
        ctx: &CityOutlookCtx,
        need_overshadowed: bool,
    ) -> CityOutlook {
        let n = ctx.n;
        let war_mask = &ctx.war_mask;
        let friend_mask = &ctx.friend_mask;
        let catchment = &ctx.catchment;

        let cand_u = latlon_to_unit(lat, lon);
        let cand_grav = CITY_FOUND_SIZE.powf(CITY_GRAVITY_EXP);
        let cos_r = (CITY_BASIN_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        const INV_F2: f32 = (crate::continuum::EARTH_RADIUS_KM * crate::continuum::EARTH_RADIUS_KM * 2.0)
            / (CITY_BASIN_FALLOFF_KM * CITY_BASIN_FALLOFF_KM);

        let mut captured = 0.0f32;
        let mut solo_potential = 0.0f32;
        let mut rival_bites = if need_overshadowed { vec![0.0f32; self.cities.len()] } else { Vec::new() };

        let row_deg = 180.0 / SNAP_H as f32;
        let dlat = (CITY_BASIN_KM / 111.2).to_radians() + row_deg.to_radians();
        let (_, v0) = crate::continuum::latlon_to_uv((lat + dlat).min(std::f32::consts::FRAC_PI_2), 0.0);
        let (_, v1) = crate::continuum::latlon_to_uv((lat - dlat).max(-std::f32::consts::FRAC_PI_2), 0.0);
        let y0 = ((v0 * SNAP_H as f32) as usize).min(SNAP_H - 1);
        let y1 = ((v1 * SNAP_H as f32) as usize).min(SNAP_H - 1);
        let (u_lon, _) = crate::continuum::latlon_to_uv(lat, lon);
        let cx = (u_lon * SNAP_W as f32) as i32;
        let deg_scale = CITY_BASIN_KM / (111.2 * (360.0 / SNAP_W as f32));
        let snap_w_i = SNAP_W as i32;

        for y in y0..=y1 {
            let cos = Self::snap_row_cos(y);
            let span = (deg_scale / cos).ceil() as i32 + 1;
            let full_row = 2 * span + 1 >= snap_w_i;
            let (xa, xb) = if full_row { (0, snap_w_i - 1) } else { (cx - span, cx + span) };
            for xx in xa..=xb {
                let x = if xx < 0 {
                    (xx + snap_w_i) as usize
                } else if xx >= snap_w_i {
                    (xx - snap_w_i) as usize
                } else {
                    xx as usize
                };
                let i = y * SNAP_W + x;
                let cell = &self.snap_cells[i];
                if cell.land_frac <= 0.0 || cell.arability <= 0.0 {
                    continue;
                }
                let dot_c = cell.center.dot(cand_u);
                if dot_c < cos_r {
                    continue;
                }
                let l = &snap.land[i];
                let total = l.total();
                let denom = total.max(1.0);
                let inv_denom = 1.0 / denom;
                let dom_owner = l
                    .dominant()
                    .map_or(pid.min(n.saturating_sub(1)), |d| d.0.min(n.saturating_sub(1)));
                let health = self.manpower_health.get(i).copied().unwrap_or(1.0);
                let labor_mult = 0.35 + 0.65 * health;
                // A newly founded city will anchor its own surrounding cells up to >= 0.45 presence.
                let prox_c = 1.0 / (1.0 + (1.0 - dot_c).max(0.0) * INV_F2);
                let active_frac = ((total.max(0.45 * prox_c)) / 0.35).clamp(0.0, 1.0);
                let surplus = cell.area * cell.land_frac * cell.arability * labor_mult * active_frac;
                let own_c = if pid < MAX_POLITIES { (l[pid] * inv_denom).max(0.35 * prox_c) } else { 0.0 };
                let acc_c = CityCatchment::access(pid, own_c, dom_owner, war_mask, friend_mask);
                let reach_c = prox_c * acc_c;
                let pull_c = cand_grav * reach_c;

                let mut sum_pull = pull_c;
                let mut max_reach = reach_c;
                let mut hits: [(usize, f32); 24] = [(0, 0.0); 24];
                let mut hc = 0usize;
                for &ck in catchment.grid.slice(SpatialIndex::tile_of_cell(i)) {
                    let k = ck as usize;
                    let (owner, u, grav) = catchment.cities[k];
                    let dot = cell.center.dot(u);
                    if dot < cos_r {
                        continue;
                    }
                    let prox = 1.0 / (1.0 + (1.0 - dot).max(0.0) * INV_F2);
                    let own = if owner < MAX_POLITIES { l[owner] * inv_denom } else { 0.0 };
                    let acc = CityCatchment::access(owner, own, dom_owner, war_mask, friend_mask);
                    let reach = prox * acc;
                    let pull = grav * reach;
                    if pull > 1e-6 {
                        sum_pull += pull;
                        max_reach = max_reach.max(reach);
                        if need_overshadowed && hc < hits.len() {
                            hits[hc] = (k, pull);
                            hc += 1;
                        }
                    }
                }
                let mobilized = surplus * max_reach;
                solo_potential += surplus * reach_c;
                if sum_pull > 0.0 {
                    let inv_sum = 1.0 / sum_pull;
                    captured += mobilized * pull_c * inv_sum;
                    if need_overshadowed {
                        let base_bite = surplus * reach_c * inv_sum;
                        for &(k, pull) in &hits[..hc] {
                            rival_bites[k] += base_bite * pull;
                        }
                    }
                }
            }
        }

        let local_share = if solo_potential > 1e-4 {
            (captured / solo_potential).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let overshadowed_by = if need_overshadowed {
            rival_bites
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .filter(|(_, &bite)| solo_potential > 1e-4 && bite > 0.45 * solo_potential)
                .and_then(|(k, _)| self.cities.get(k).map(|c| (c.name.clone(), c.owner)))
        } else {
            None
        };

        let local_inf = snap.sample_land(lat, lon)[pid.min(MAX_POLITIES - 1)].max(0.45);
        let target_size = city_target_size(captured, local_inf, false, false, false);
        CityOutlook {
            basin_wealth: captured,
            target_size,
            local_share,
            overshadowed_by,
        }
    }

    fn city_outlook_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        Self::fnv_mix(&mut h, self.cities.len() as u64);
        Self::fnv_mix(&mut h, self.roads.len() as u64);
        for c in &self.cities {
            let flags = u64::from(c.is_under_construction())
                | (u64::from(c.is_capital) << 1)
                | (u64::from(c.has_building(CityBuilding::Market)) << 2)
                | (u64::from(c.has_building(CityBuilding::Granary)) << 3);
            let qsize = (c.size * 20.0).round() as u32;
            Self::fnv_mix(&mut h, ((c.id as u64) << 32) | ((c.owner as u64) << 16) | flags);
            Self::fnv_mix(&mut h, qsize as u64);
        }
        for r in &self.roads {
            let tier = match r.completed_tier() {
                None => 0u64,
                Some(RoadTier::Road) => 1,
                Some(RoadTier::Rail) => 2,
            };
            Self::fnv_mix(&mut h, tier);
        }
        let n = self.polities.len().min(MAX_POLITIES);
        for a in 0..n {
            let mut bits = 0u64;
            for b in 0..n {
                if self.are_at_war(a, b) {
                    bits ^= 1u64 << b;
                }
                if self.is_friendly(a, b) {
                    bits ^= (1u64 << b).rotate_left(17);
                }
            }
            Self::fnv_mix(&mut h, bits);
        }
        h | 1
    }

    fn refresh_city_outlook_cache(&mut self) {
        let fp = self.city_outlook_fingerprint();
        if self.outlook_cache.0.fingerprint == fp && self.outlook_cache.0.ctx.is_some() {
            return;
        }
        let ctx = self.build_city_outlook_ctx();
        self.outlook_cache.0.fingerprint = fp;
        self.outlook_cache.0.ctx = Some(ctx);
    }

    fn build_city_outlook_ctx(&self) -> CityOutlookCtx {
        let n = self.polities.len().min(MAX_POLITIES);
        let alive: Vec<bool> = self.polities.iter().map(|p| p.alive).collect();
        let mut war_mask = [0u64; MAX_POLITIES];
        let mut friend_mask = [0u64; MAX_POLITIES];
        for a in 0..n {
            let mut wm = 0u64;
            let mut fm = 0u64;
            for b in 0..n {
                if alive[a] && alive[b] && self.are_at_war(a, b) {
                    wm |= 1u64 << b;
                }
                if alive[b] && self.is_friendly(a, b) {
                    fm |= 1u64 << b;
                }
            }
            war_mask[a] = wm;
            friend_mask[a] = fm;
        }
        let catchment = CityCatchment::new(&self.cities, &self.roads);
        CityOutlookCtx {
            n,
            war_mask,
            friend_mask,
            catchment,
        }
    }

    /// Project the economic outlook for founding a fresh settlement at `(lat, lon)`:
    /// estimates how much of the surrounding [`CITY_BASIN_KM`] basin a new village
    /// would capture against existing friendly and rival cities.
    pub fn found_city_outlook(&self, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> CityOutlook {
        let ctx = self.build_city_outlook_ctx();
        self.found_city_outlook_with_ctx(snap, pid, lat, lon, &ctx, true)
    }

    /// Strongest nearby city `(name, owner)` overshadowing `city_id`'s basin, if any.
    pub fn city_shadow(&self, city_id: u32) -> Option<(String, usize)> {
        let c = self.city(city_id)?;
        let c_grav = c.size.max(CITY_SIZE_MIN).powf(CITY_GRAVITY_EXP) * if c.is_capital { 1.15 } else { 1.0 };
        let mut best: Option<(f32, String, usize)> = None;
        for o in &self.cities {
            if o.id == c.id {
                continue;
            }
            let d = great_circle_km(c.lat, c.lon, o.lat, o.lon);
            if d > CITY_BASIN_KM {
                continue;
            }
            let prox = 1.0 / (1.0 + (d / CITY_BASIN_FALLOFF_KM).powi(2));
            let cross = if o.owner == c.owner {
                1.0
            } else if self.are_at_war(c.owner, o.owner) {
                0.20
            } else if self.is_friendly(c.owner, o.owner) {
                0.75
            } else {
                0.60
            };
            let o_grav = o.size.max(CITY_SIZE_MIN).powf(CITY_GRAVITY_EXP) * if o.is_capital { 1.15 } else { 1.0 };
            let pull = o_grav * prox * cross;
            if pull > c_grav * 1.15 && best.as_ref().map_or(true, |b| pull > b.0) {
                best = Some((pull, o.name.clone(), o.owner));
            }
        }
        best.map(|(_, n, o)| (n, o))
    }

    pub fn found_city(&mut self, world: &ContinuumWorld, snapshot: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> Result<u32, String> {
        let cost = self.can_found_city(world, snapshot, pid, lat, lon)?;
        self.polities[pid].treasury -= cost;
        let name = world
            .nearest_unused_place(lat, lon, PLACE_NAME_RADIUS_KM, |n| self.name_in_use(n))
            .map(|c| c.name.clone())
            .unwrap_or_else(|| self.generate_name(world, lat, lon));
        let capital = !self.cities.iter().any(|c| c.owner == pid);
        let outlook = self.found_city_outlook(snapshot, pid, lat, lon);
        let size = if capital { 1.25 } else { CITY_FOUND_SIZE };
        let arability = world.arability_at(lat, lon).max(0.1);
        let id = self.next_id();
        let basin_wealth = if outlook.basin_wealth > 0.0 {
            outlook.basin_wealth
        } else if capital {
            1.4 + 2.0 * arability
        } else {
            0.35 + 0.5 * arability
        };
        let target_size = city_target_size(
            basin_wealth,
            snapshot.sample_land(lat, lon)[pid.min(MAX_POLITIES - 1)].max(0.45),
            capital,
            false,
            false,
        );
        let build_days = if capital { 0.0 } else { CITY_BUILD_DAYS };
        let harbour = self
            .coastal_water_for(world, lat, lon)
            .map(|(wl, wo)| Harbour::new(wl, wo));
        let is_port = harbour.is_some();
        if capital && is_port {
            self.lanes_dirty = true;
        }
        self.cities.push(City {
            id,
            owner: pid,
            name: name.clone(),
            lat,
            lon,
            is_capital: capital,
            arability,
            size,
            local_influence: snapshot.sample_land(lat, lon)[pid.min(MAX_POLITIES - 1)],
            siege: 0.0,
            siege_by: None,
            buildings: Vec::new(),
            build_remaining: build_days,
            build_total: build_days,
            building_in_progress: None,
            building_queue: Vec::new(),
            harbour,
            basin_wealth,
            target_size,
            road_trade: 0.0,
            road_transit: 0.0,
            unrest: 0.0,
            native_owner: None,
            revolt_days: 0.0,
            upgrade_paid: Vec::new(),
        });
        if capital {
            self.polities[pid].stats.cities_founded += 1;
            if is_port {
                self.polities[pid].stats.ports_built += 1;
            }
            self.push_log(Some(pid), format!("{} founds {name}.", self.polity_name(pid)));
        } else if is_port {
            self.push_log(Some(pid), format!("{} begins founding coastal port city {name} ({build_days:.0} d).", self.polity_name(pid)));
        } else {
            self.push_log(Some(pid), format!("{} begins founding {name} ({build_days:.0} d).", self.polity_name(pid)));
        }
        Ok(id)
    }

    /// A City already carries this name.
    fn name_in_use(&self, name: &str) -> bool {
        self.cities.iter().any(|c| c.name == name)
    }

    /// Last-resort name when every real place within [`PLACE_NAME_RADIUS_KM`]
    /// is taken: a stem on the nearest real place (`"New Hamburg"`).
    fn generate_name(&mut self, world: &ContinuumWorld, lat: f32, lon: f32) -> String {
        const STEMS: [&str; 12] = [
            "Nova", "Fort", "Port", "Saint", "New", "Castel", "Burg", "Villa", "Mount", "Haven", "March", "Gate",
        ];
        // Prefer a far-flung real place nobody uses yet, before stems.
        if let Some(p) = world.nearest_unused_place(lat, lon, 2.0 * PLACE_NAME_RADIUS_KM, |n| self.name_in_use(n)) {
            return p.name.clone();
        }
        let base = world
            .nearest_unused_place(lat, lon, 2500.0, |_| false)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| format!("{:.0}°{:.0}°", lat.to_degrees(), lon.to_degrees()));
        let stem = STEMS[(self.rand() * STEMS.len() as f32) as usize % STEMS.len()];
        let mut name = format!("{stem} {base}");
        let mut k = 2;
        while self.name_in_use(&name) {
            name = format!("{stem} {base} {k}");
            k += 1;
        }
        name
    }

    /// Muster site `(city_id, (lat, lon), name)` of a friendly operational City near `(lat, lon)`.
    fn muster_site(&self, pid: usize, lat: f32, lon: f32) -> Option<(u32, (f32, f32), String)> {
        let mut best: Option<(f32, u32, (f32, f32), String)> = None;
        for c in self.cities.iter().filter(|c| c.owner == pid && !c.is_under_construction()) {
            let d = great_circle_km(lat, lon, c.lat, c.lon);
            if d <= MUSTER_RADIUS_KM && best.as_ref().map_or(true, |b| d < b.0) {
                best = Some((d, c.id, (c.lat, c.lon), c.name.clone()));
            }
        }
        best.map(|(_, id, at, n)| (id, at, n))
    }

    /// Remaining soldiers (k) already committed to active army musters near `(lat, lon)`.
    fn committed_muster_men_k(&self, pid: usize, lat: f32, lon: f32) -> f32 {
        self.armies
            .iter()
            .filter(|a| a.owner == pid)
            .filter_map(|a| a.muster.map(|m| (a, m)))
            .filter(|(a, _)| great_circle_km(lat, lon, a.lat, a.lon) <= 220.0)
            .map(|(a, m)| (m.target_men_k - a.men_k).max(0.0))
            .sum()
    }

    /// Mobilization rate (k soldiers / sim-day) at a city (boosted by Supply Depot, Granary, and tech).
    pub fn city_muster_rate_k_per_day(&self, pid: usize, city_id: u32) -> f32 {
        let tech_mult = self.polity_effects(pid).reinforce_mult;
        let site_mult = self.city(city_id).map_or(1.0, |c| {
            1.0 + if c.has_building(CityBuilding::Depot) { 0.40 } else { 0.0 }
                + if c.has_building(CityBuilding::Granary) { 0.25 } else { 0.0 }
        });
        ARMY_MUSTER_K_PER_DAY * site_mult * tech_mult
    }

    /// Preview the army size (k men) currently raiseable at `city_id` (capped at [`TARGET_ARMY_LEVY_K`]),
    /// along with the raw [`BasinManpower`]. Accounts for men already committed to nearby active musters.
    pub fn city_raiseable_army_k(&self, snap: &FieldSnapshot, pid: usize, city_id: u32) -> Option<(f32, BasinManpower)> {
        let c = self.city(city_id)?;
        if c.owner != pid || c.is_under_construction() {
            return None;
        }
        let basin = self.basin_manpower(snap, pid, c.lat, c.lon, LEVY_RADIUS_KM);
        let committed = self.committed_muster_men_k(pid, c.lat, c.lon);
        let effective = (basin.available_k - committed).max(0.0);
        Some((effective.min(TARGET_ARMY_LEVY_K), basin))
    }

    /// Active mustering army currently raising at `city_id`, if any.
    pub fn city_active_muster(&self, city_id: u32) -> Option<&Army> {
        self.armies
            .iter()
            .find(|a| a.muster.is_some_and(|m| m.city_id == city_id))
    }

    /// Validate starting a continuous army muster near `(lat, lon)`: a friendly operational City
    /// within [`MUSTER_RADIUS_KM`] (idle muster slot, not under siege), [`ARMY_MUSTER_START_GOLD`]
    /// mobilization funds, and at least [`MIN_ARMY_LEVY_K`] men available in its [`LEVY_RADIUS_KM`] basin.
    pub fn can_raise_army(&self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> Result<ArmyMuster, String> {
        let p = self.polities.get(pid).ok_or("No such polity")?;
        if !p.alive {
            return Err("Your realm has fallen".into());
        }
        let (city_id, at, site) = self
            .muster_site(pid, lat, lon)
            .ok_or_else(|| format!("Raise armies within {MUSTER_RADIUS_KM:.0} km of your City"))?;
        if let Some(c) = self.city(city_id) {
            if c.siege > 0.0 {
                return Err(format!("Cannot raise armies while {site} is under siege"));
            }
            if c.is_restless() {
                return Err(format!("{site} is too restless to recruit ({:.0}% unrest)", c.unrest * 100.0));
            }
        }
        if let Some(active) = self.city_active_muster(city_id) {
            let m = active.muster.unwrap();
            let status = if m.paused { "paused" } else { "mustering" };
            return Err(format!(
                "{site} is already raising {} ({} / {}, {status})",
                active.name,
                fmt_men(active.men_k),
                fmt_men(m.target_men_k)
            ));
        }
        let at = world.nearest_land_near(at.0, at.1, self.era, 3).ok_or("No land to muster on")?;
        let basin = self.basin_manpower(snap, pid, at.0, at.1, LEVY_RADIUS_KM);
        let committed = self.committed_muster_men_k(pid, at.0, at.1);
        let effective = (basin.available_k - committed).max(0.0);
        if effective < MIN_ARMY_LEVY_K {
            return Err(format!(
                "Basin manpower too low at {site} ({:.1}k available; need {MIN_ARMY_LEVY_K:.0}k)",
                effective
            ));
        }
        if p.treasury < ARMY_MUSTER_START_GOLD {
            return Err(format!(
                "Needs at least {ARMY_MUSTER_START_GOLD:.0}g to begin mustering (have {:.0}g)",
                p.treasury
            ));
        }
        let men_k = effective.min(TARGET_ARMY_LEVY_K);
        let cost = (men_k * ARMY_GOLD_PER_K).round();
        let rate = self.city_muster_rate_k_per_day(pid, city_id).max(0.1);
        let est_days = (men_k / rate).ceil();
        Ok(ArmyMuster {
            city_id,
            site,
            at,
            basin,
            men_k,
            cost,
            est_days,
        })
    }

    /// Begin continuously raising a levy corps (up to [`TARGET_ARMY_LEVY_K`]) at a City.
    /// Draws soldiers and spends gold continuously over time; can be paused, deployed early, or cancelled.
    pub fn try_raise_army(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> Result<u32, String> {
        let m = self.can_raise_army(world, snap, pid, lat, lon)?;
        self.polities[pid].raised += 1;
        let n = self.polities[pid].raised;
        let id = self.next_id();
        let name = format!("{} Army", ordinal(n));
        self.armies.push(Army {
            men_k: 0.0,
            target_men_k: TARGET_ARMY_LEVY_K,
            muster: Some(ArmyMusterOrder {
                city_id: m.city_id,
                target_men_k: m.men_k,
                gold_per_k: ARMY_GOLD_PER_K,
                gold_spent: 0.0,
                paused: false,
                stalled: false,
            }),
            ..Army::new(id, pid, name.clone(), m.at.0, m.at.1, 0.0)
        });
        self.push_log(
            Some(pid),
            format!(
                "{} begins raising the {name} at {} (target {}, ~{:.0} d).",
                self.polity_name(pid),
                m.site,
                fmt_men(m.men_k),
                m.est_days
            ),
        );
        Ok(id)
    }

    /// Pause or resume an active continuous army muster.
    pub fn set_army_muster_paused(&mut self, pid: usize, army_id: u32, paused: bool) -> Result<String, String> {
        let a = self.armies.iter_mut().find(|a| a.id == army_id).ok_or("No such army")?;
        if a.owner != pid {
            return Err("You do not command this army".into());
        }
        let m = a.muster.as_mut().ok_or("This army is not currently mustering")?;
        m.paused = paused;
        if paused {
            m.stalled = false;
        }
        let verb = if paused { "Paused" } else { "Resumed" };
        Ok(format!("{verb} mustering {}", a.name))
    }

    /// Finish mustering early and field the army immediately with the soldiers raised so far.
    pub fn deploy_mustering_army(&mut self, pid: usize, army_id: u32) -> Result<String, String> {
        let a = self.armies.iter_mut().find(|a| a.id == army_id).ok_or("No such army")?;
        if a.owner != pid {
            return Err("You do not command this army".into());
        }
        if a.muster.is_none() {
            return Err("This army is already deployed".into());
        }
        if a.men_k <= ARMY_DISSOLVE_K + 0.1 {
            return Err(format!("Wait until at least {:.1}k men have mustered before deploying", ARMY_DISSOLVE_K + 0.5));
        }
        a.muster = None;
        let name = a.name.clone();
        let men = a.men_k;
        self.push_log(Some(pid), format!("{} deploys the {name} early ({}).", self.polity_name(pid), fmt_men(men)));
        Ok(format!("Deployed {name} ({})", fmt_men(men)))
    }

    /// Cancel an active army muster: returns 100% of raised soldiers to the local basin and
    /// refunds 50% of gold already spent (unspent gold was never deducted).
    pub fn cancel_army_muster(&mut self, pid: usize, army_id: u32, snap: &FieldSnapshot) -> Result<String, String> {
        let idx = self.armies.iter().position(|a| a.id == army_id).ok_or("No such army")?;
        if self.armies[idx].owner != pid {
            return Err("You do not command this army".into());
        }
        let m = self.armies[idx].muster.ok_or("This army is not currently mustering")?;
        let a = self.armies.remove(idx);
        if a.men_k > 0.0 {
            self.return_basin_manpower(snap, pid, a.lat, a.lon, LEVY_RADIUS_KM, a.men_k);
        }
        let refund = (m.gold_spent * 0.5).round();
        self.polities[pid].treasury += refund;
        self.push_log(
            Some(pid),
            format!(
                "{} cancels mustering {} ({} returned to basin, +{refund:.0}g refunded).",
                self.polity_name(pid),
                a.name,
                fmt_men(a.men_k)
            ),
        );
        Ok(format!("Cancelled {} (+{refund:.0}g, {} returned)", a.name, fmt_men(a.men_k)))
    }

    /// Advance all active continuous army musters by `dt` sim-days.
    fn step_army_musters(&mut self, dt: f32, snap: &FieldSnapshot) {
        let mut logs: Vec<(Option<usize>, String)> = Vec::new();
        let mut drop_ids: Vec<u32> = Vec::new();
        let indices: Vec<usize> = self
            .armies
            .iter()
            .enumerate()
            .filter(|(_, a)| a.muster.is_some())
            .map(|(i, _)| i)
            .collect();

        if indices.is_empty() {
            return;
        }
        self.refresh_urban_levy_cache();

        for i in indices {
            let (aid, owner, lat, lon, men_k, in_combat, embarked, mut m) = {
                let a = &self.armies[i];
                let Some(m) = a.muster else { continue };
                (a.id, a.owner, a.lat, a.lon, a.men_k, a.in_combat, a.embarked, m)
            };
            if embarked || in_combat {
                if men_k > ARMY_DISSOLVE_K {
                    self.armies[i].muster = None;
                } else if embarked {
                    drop_ids.push(aid);
                }
                continue;
            }
            let city_state = self.city(m.city_id).map(|c| (c.owner, c.siege, c.name.clone()));
            let Some((c_owner, c_siege, c_name)) = city_state else {
                if men_k > ARMY_DISSOLVE_K {
                    self.armies[i].muster = None;
                } else {
                    drop_ids.push(aid);
                }
                continue;
            };
            if c_owner != owner {
                if men_k > ARMY_DISSOLVE_K {
                    self.armies[i].muster = None;
                } else {
                    drop_ids.push(aid);
                }
                continue;
            }
            if m.paused {
                m.stalled = false;
                self.armies[i].muster = Some(m);
                continue;
            }
            if c_siege > 0.0 {
                m.stalled = true;
                self.armies[i].muster = Some(m);
                continue;
            }
            let rem = (m.target_men_k - men_k).max(0.0);
            if rem <= 0.05 {
                let aname = self.armies[i].name.clone();
                self.armies[i].muster = None;
                let pn = self.polity_name(owner).to_string();
                logs.push((Some(owner), format!("{pn} completes raising {aname} at {c_name} ({}).", fmt_men(men_k))));
                continue;
            }
            let treasury = self.polities.get(owner).map_or(0.0, |p| p.treasury);
            if treasury <= 0.05 {
                m.stalled = true;
                self.armies[i].muster = Some(m);
                continue;
            }
            let rate = self.city_muster_rate_k_per_day(owner, m.city_id);
            let max_by_gold = treasury / m.gold_per_k.max(0.01);
            let want = (rate * dt).min(rem).min(max_by_gold);
            let cells = self.basin_cells_cached(snap, owner, lat, lon, LEVY_RADIUS_KM);
            let got = self.basin_flow(&cells, want, true);
            if got <= 1e-4 {
                if men_k >= MIN_ARMY_LEVY_K {
                    let aname = self.armies[i].name.clone();
                    self.armies[i].muster = None;
                    let pn = self.polity_name(owner).to_string();
                    logs.push((
                        Some(owner),
                        format!("{pn} completes raising {aname} at {c_name} ({}, basin depleted).", fmt_men(men_k)),
                    ));
                } else {
                    m.stalled = true;
                    self.armies[i].muster = Some(m);
                }
                continue;
            }
            let spent = got * m.gold_per_k;
            if let Some(p) = self.polities.get_mut(owner) {
                p.treasury = (p.treasury - spent).max(0.0);
            }
            let new_men = men_k + got;
            self.armies[i].men_k = new_men;
            m.gold_spent += spent;
            m.stalled = false;
            if new_men >= m.target_men_k - 0.05 {
                let aname = self.armies[i].name.clone();
                self.armies[i].muster = None;
                let pn = self.polity_name(owner).to_string();
                logs.push((Some(owner), format!("{pn} completes raising {aname} at {c_name} ({}).", fmt_men(new_men))));
            } else {
                self.armies[i].muster = Some(m);
            }
        }
        if !drop_ids.is_empty() {
            self.armies.retain(|a| !drop_ids.contains(&a.id));
        }
        for (who, msg) in logs {
            self.push_log(who, msg);
        }
    }

    /// Validate launching a squadron near `(lat, lon)`: a friendly operational coastal City within
    /// [`MUSTER_RADIUS_KM`] whose shipyard is idle and not heavily blockaded,
    /// [`FLEET_COST`] gold and [`FLEET_CREW_K`] sailors in its coastal basin.
    pub fn can_build_fleet(&self, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> Result<FleetLaunch, String> {
        let p = self.polities.get(pid).ok_or("No such polity")?;
        if !p.alive {
            return Err("Your realm has fallen".into());
        }
        let (city, h) = self
            .cities
            .iter()
            .filter(|c| c.owner == pid && !c.is_under_construction())
            .filter_map(|c| c.harbour.as_ref().map(|h| (c, h)))
            .map(|(c, h)| {
                (
                    great_circle_km(lat, lon, c.lat, c.lon).min(great_circle_km(lat, lon, h.water_lat, h.water_lon)),
                    c,
                    h,
                )
            })
            .filter(|(d, _, _)| *d <= MUSTER_RADIUS_KM)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, c, h)| (c, h))
            .ok_or_else(|| format!("Build fleets within {MUSTER_RADIUS_KM:.0} km of your coastal port City"))?;
        if h.blockade >= LAUNCH_MAX_BLOCKADE {
            return Err(format!("{} is heavily blockaded ({:.0}%)", city.name, h.blockade * 100.0));
        }
        if h.shipyard_cooldown > 0.0 {
            return Err(format!("Shipyard at {} busy ({:.0} d left)", city.name, h.shipyard_cooldown.ceil()));
        }
        let sailors = self.basin_manpower(snap, pid, city.lat, city.lon, SAILOR_RADIUS_KM);
        if sailors.available_k < FLEET_CREW_K {
            return Err(format!(
                "Too few sailors near {} ({:.1}k available; need {FLEET_CREW_K:.0}k)",
                city.name, sailors.available_k
            ));
        }
        if city.is_restless() {
            return Err(format!("{} is too restless to fit out a squadron", city.name));
        }
        let cost = self.fleet_price(pid);
        if p.treasury < cost {
            return Err(format!("Needs {cost:.0} treasury (have {:.0})", p.treasury));
        }
        Ok(FleetLaunch {
            port_id: city.id,
            port: city.name.clone(),
            water: (h.water_lat, h.water_lon),
            sailors,
            cost,
        })
    }

    /// Launch a squadron: drafts [`FLEET_CREW_K`] coastal sailors and occupies
    /// the coastal city's slipways for [`shipyard_days`].
    pub fn try_build_fleet(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> Result<u32, String> {
        let _ = world;
        let l = self.can_build_fleet(snap, pid, lat, lon)?;
        let (pl, po) = {
            let c = self.cities.iter().find(|c| c.id == l.port_id).ok_or("No such coastal city")?;
            (c.lat, c.lon)
        };
        let crew = FLEET_CREW_K * FLEET_LAUNCH_STRENGTH / 100.0;
        let drawn = self.draw_basin_manpower(snap, pid, pl, po, SAILOR_RADIUS_KM, FLEET_CREW_K);
        if drawn < crew {
            return Err(format!("Too few sailors ({drawn:.1}k mustered)"));
        }
        // Sailors beyond the launch crew stay aboard as the refit reserve.
        let strength = (FLEET_LAUNCH_STRENGTH * drawn / crew).min(100.0);
        let eff = self.polity_effects(pid);
        if let Some(c) = self.cities.iter_mut().find(|c| c.id == l.port_id) {
            let drydock_mult = if c.has_building(CityBuilding::Drydock) { 0.65 } else { 1.0 };
            if let Some(h) = &mut c.harbour {
                h.shipyard_cooldown = (eff.shipyard_days * drydock_mult).round();
            }
        }
        self.polities[pid].treasury -= l.cost;
        self.polities[pid].launched += 1;
        let n = self.polities[pid].launched;
        let id = self.next_id();
        let name = format!("{} Squadron", ordinal(n));
        self.fleets.push(Fleet {
            id,
            owner: pid,
            name: name.clone(),
            lat: l.water.0,
            lon: l.water.1,
            strength,
            waypoints: Vec::new(),
            supply: SupplyStatus::Supplied(1.0),
            in_combat: false,
            pursue: None,
            pursue_repath_cd: 0.0,
            order_cooldown: 0.0,
            order_editable_day: default_editable_day(),
            posture: UnitPosture::Engage,
            vel_km_per_day: 0.0,
            vel_bearing: 0.0,
            auto_pursue_origin: None,
        });
        self.push_log(
            Some(pid),
            format!("{} launches the {name} at {} ({} sailors).", self.polity_name(pid), l.port, fmt_men(drawn)),
        );
        Ok(id)
    }

    /// Men that would return home if army `id` disbanded now (`Err` if it can't).
    pub fn disband_army_preview(&self, snap: &FieldSnapshot, id: u32) -> Result<f32, String> {
        let a = self.army(id).ok_or("No such army")?;
        if a.in_combat {
            return Err("Cannot disband while in combat".into());
        }
        if a.embarked {
            return Err("Land the army before disbanding it".into());
        }
        let local = snap.sample_land(a.lat, a.lon)[a.owner.min(MAX_POLITIES - 1)];
        Ok(if local >= STRAINED_LEVEL { DISBAND_RETURN_FRAC * a.men_k } else { 0.0 })
    }

    /// Demobilize an army. On friendly land 80% of its men go home to the local
    /// basin (which absorbs up to its deficit); behind enemy lines they scatter.
    /// Returns the men sent home.
    pub fn disband_army(&mut self, snap: &FieldSnapshot, id: u32) -> Result<f32, String> {
        let going_home = self.disband_army_preview(snap, id)?;
        let idx = self.armies.iter().position(|a| a.id == id).ok_or("No such army")?;
        let a = self.armies.remove(idx);
        self.return_basin_manpower(snap, a.owner, a.lat, a.lon, LEVY_RADIUS_KM, going_home);
        self.polities[a.owner].disbanded += 1;
        let pn = self.polity_name(a.owner).to_string();
        let txt = if going_home > 0.0 {
            format!("{pn} disbands the {}: {} men return home.", a.name, fmt_men(going_home))
        } else {
            format!("{pn} disbands the {} behind enemy lines; its {} men scatter.", a.name, fmt_men(a.men_k))
        };
        self.push_log(Some(a.owner), txt);
        Ok(going_home)
    }

    /// `(port name, sailors returning)` if fleet `id` were decommissioned now.
    pub fn disband_fleet_preview(&self, id: u32) -> Result<(Option<String>, f32), String> {
        let f = self.fleet(id).ok_or("No such fleet")?;
        if f.in_combat {
            return Err("Cannot decommission while engaged".into());
        }
        let home = self
            .cities
            .iter()
            .filter(|c| c.owner == f.owner && !c.is_under_construction())
            .filter_map(|c| c.harbour.as_ref().map(|h| (c, great_circle_km(f.lat, f.lon, h.water_lat, h.water_lon))))
            .filter(|(_, d)| *d <= FLEET_REFIT_KM)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        Ok(match home {
            Some((c, _)) => (Some(c.name.clone()), DISBAND_RETURN_FRAC * f.crew_k()),
            None => (None, 0.0),
        })
    }

    /// Decommission a fleet: upkeep stops at once; within [`FLEET_REFIT_KM`]
    /// of a friendly coastal City 80% of its sailors return to that coastal basin.
    /// Returns the sailors sent home.
    pub fn disband_fleet(&mut self, snap: &FieldSnapshot, id: u32) -> Result<f32, String> {
        let (port, going_home) = self.disband_fleet_preview(id)?;
        let idx = self.fleets.iter().position(|f| f.id == id).ok_or("No such fleet")?;
        let f = self.fleets.remove(idx);
        if let Some(pn) = &port {
            if let Some((pl, po)) = self
                .cities
                .iter()
                .find(|c| &c.name == pn && c.owner == f.owner && c.is_port())
                .map(|c| (c.lat, c.lon))
            {
                self.return_basin_manpower(snap, f.owner, pl, po, SAILOR_RADIUS_KM, going_home);
            }
        }
        self.polities[f.owner].disbanded += 1;
        let owner = self.polity_name(f.owner).to_string();
        let txt = match port {
            Some(pn) => format!("{owner} decommissions the {} at {pn}: {} sailors return home.", f.name, fmt_men(going_home)),
            None => format!("{owner} scuttles the {} far from port.", f.name),
        };
        self.push_log(Some(f.owner), txt);
        Ok(going_home)
    }

    /// Friendly, landed armies within [`MERGE_RADIUS_KM`] that `id` can merge with.
    pub fn merge_candidates(&self, id: u32) -> Vec<u32> {
        let Some(a) = self.army(id) else { return Vec::new() };
        if a.embarked || a.is_mustering() {
            return Vec::new();
        }
        self.armies
            .iter()
            .filter(|b| b.id != id && b.owner == a.owner && !b.embarked && !b.is_mustering())
            .filter(|b| great_circle_km(a.lat, a.lon, b.lat, b.lon) <= MERGE_RADIUS_KM)
            .map(|b| b.id)
            .collect()
    }

    /// Fold army `other` into army `into` (up to [`MAX_CORPS_MEN_K`]; any
    /// excess stays with `other`). Returns the men in `into` afterwards.
    pub fn merge_army(&mut self, into: u32, other: u32) -> Result<f32, String> {
        if into == other {
            return Err("Pick a different army to merge with".into());
        }
        let a = self.army(into).ok_or("No such army")?;
        let b = self.army(other).ok_or("No such army to merge")?;
        if a.owner != b.owner {
            return Err("Only your own armies can merge".into());
        }
        if a.embarked || b.embarked {
            return Err("Armies merge on land, not at sea".into());
        }
        if a.is_mustering() || b.is_mustering() {
            return Err("Finish or deploy mustering armies before merging".into());
        }
        if a.is_routing() || b.is_routing() {
            return Err("Routing armies cannot merge until they rally".into());
        }
        let d = great_circle_km(a.lat, a.lon, b.lat, b.lon);
        if d > MERGE_RADIUS_KM {
            return Err(format!("{} is {d:.0} km away (merge within {MERGE_RADIUS_KM:.0} km)", b.name));
        }
        if a.men_k >= MAX_CORPS_MEN_K - 0.05 {
            return Err(format!("{} is already at full corps strength ({MAX_CORPS_MEN_K:.0}k)", a.name));
        }
        let (owner, a_name, b_name, a_target, b_target, b_men) = (a.owner, a.name.clone(), b.name.clone(), a.target_men_k, b.target_men_k, b.men_k);
        let total = a.men_k + b_men;
        let kept = total.min(MAX_CORPS_MEN_K);
        let moved = (kept - a.men_k).max(0.0);
        let rest = total - kept;
        let move_frac = if b_men > 1e-4 { (moved / b_men).clamp(0.0, 1.0) } else { 1.0 };
        let moved_target = b_target * move_frac;
        let new_a_target = (a_target + moved_target).clamp(kept, MAX_CORPS_MEN_K);
        let new_b_target = (b_target - moved_target).clamp(rest, MAX_CORPS_MEN_K);
        let morale = if kept > 1e-4 { (a.morale * a.men_k + b.morale * moved) / kept } else { a.morale };
        if let Some(x) = self.armies.iter_mut().find(|x| x.id == into) {
            x.men_k = kept;
            x.target_men_k = new_a_target;
            x.morale = morale.clamp(0.0, 1.0);
        }
        if rest > ARMY_DISSOLVE_K {
            if let Some(x) = self.armies.iter_mut().find(|x| x.id == other) {
                x.men_k = rest;
                x.target_men_k = new_b_target;
                x.merge_into = None;
            }
        } else {
            self.armies.retain(|x| x.id != other);
            // Redirect any third army that was rallying to the absorbed `other`.
            for x in &mut self.armies {
                if x.merge_into == Some(other) {
                    x.merge_into = if x.id == into { None } else { Some(into) };
                }
            }
        }
        self.polities[owner].merged += 1;
        let pn = self.polity_name(owner).to_string();
        let txt = if rest > ARMY_DISSOLVE_K {
            format!("{pn} transfers men from the {b_name} into the {a_name} ({}; {} remain).", fmt_men(kept), fmt_men(rest))
        } else {
            format!("{pn} merges the {b_name} into the {a_name} ({}).", fmt_men(kept))
        };
        self.push_log(Some(owner), txt);
        Ok(kept)
    }

    /// Preview splitting `id` by `frac` (default `0.5`). Returns `(kept_men_k, detached_men_k)`.
    pub fn can_split_army(&self, id: u32, frac: f32) -> Result<(f32, f32), String> {
        let a = self.army(id).ok_or("No such army")?;
        if a.embarked {
            return Err("Armies split on land, not at sea".into());
        }
        if a.in_combat {
            return Err("Cannot split an army while in combat".into());
        }
        if a.is_mustering() {
            return Err("Finish or deploy this mustering army before splitting".into());
        }
        if a.is_routing() {
            return Err(format!("{} is routing and cannot be split", a.name));
        }
        if a.men_k < MIN_SPLIT_ARMY_K - 0.05 {
            return Err(format!("Need at least {MIN_SPLIT_ARMY_K:.0}k men to split ({} has {})", a.name, fmt_men(a.men_k)));
        }
        let detach = (a.men_k * frac).clamp(MIN_SPLIT_HALF_K, (a.men_k - MIN_SPLIT_HALF_K).max(MIN_SPLIT_HALF_K));
        let keep = a.men_k - detach;
        Ok((keep, detach))
    }

    /// Split a land army into two detachments, conserving men and establishment
    /// (`target_men_k`). The parent keeps its current march/pursuit; the new
    /// detachment starts holding at the same spot and its id is returned.
    pub fn split_army(&mut self, id: u32, frac: f32) -> Result<u32, String> {
        let (keep, detach) = self.can_split_army(id, frac)?;
        let a = self.army(id).ok_or("No such army")?.clone();
        let detach_ratio = (detach / a.men_k.max(1e-4)).clamp(0.0, 1.0);
        let detach_target = (a.target_men_k * detach_ratio).clamp(detach, MAX_CORPS_MEN_K);
        let keep_target = (a.target_men_k - detach_target).clamp(keep, MAX_CORPS_MEN_K);

        self.polities[a.owner].raised += 1;
        let n = self.polities[a.owner].raised;
        let new_id = self.next_id();
        let new_name = format!("{} Army", ordinal(n));

        if let Some(orig) = self.armies.iter_mut().find(|x| x.id == id) {
            orig.men_k = keep;
            orig.target_men_k = keep_target;
            orig.merge_into = None;
        }
        self.armies.push(Army {
            target_men_k: detach_target,
            supply: a.supply,
            sea_supplied: a.sea_supplied,
            landing_penalty_days: a.landing_penalty_days,
            fording_days: a.fording_days,
            fording_rank: a.fording_rank,
            posture: a.posture,
            entrenchment: a.entrenchment,
            morale: a.morale,
            ..Army::new(new_id, a.owner, new_name.clone(), a.lat, a.lon, detach)
        });
        let pn = self.polity_name(a.owner).to_string();
        self.push_log(
            Some(a.owner),
            format!("{pn} splits {} off the {} into the {new_name} ({} remain).", fmt_men(detach), a.name, fmt_men(keep)),
        );
        Ok(new_id)
    }

    /// Combine a group of friendly land armies:
    /// - Armies already within [`MERGE_RADIUS_KM`] of the lead (largest) corps pack
    ///   greedily into the fewest corps up to [`MAX_CORPS_MEN_K`] (e.g. `25+25+25 -> 45+30`).
    /// - Distant selected armies are ordered to march to the lead corps and auto-merge
    ///   as soon as they arrive within [`MERGE_RADIUS_KM`].
    pub fn combine_armies(&mut self, world: &ContinuumWorld, ids: &[u32]) -> Result<CombineOutcome, String> {
        let mut unique: Vec<u32> = Vec::new();
        for &id in ids {
            if !unique.contains(&id) {
                unique.push(id);
            }
        }
        if unique.len() < 2 {
            return Err("Select at least two armies to combine".into());
        }
        let first = self.army(unique[0]).ok_or("No such army")?;
        let owner = first.owner;
        let mut land_ids: Vec<u32> = Vec::new();
        for &id in &unique {
            let a = self.army(id).ok_or("No such army")?;
            if a.owner != owner {
                return Err("Only your own armies can combine".into());
            }
            if !a.embarked {
                land_ids.push(id);
            }
        }
        if land_ids.len() < 2 {
            return Err("Need at least two armies on land to combine".into());
        }
        // Lead army: largest men_k (tie-break: lowest id).
        land_ids.sort_by(|&x, &y| {
            let mx = self.army(x).map_or(0.0, |a| a.men_k);
            let my = self.army(y).map_or(0.0, |a| a.men_k);
            my.total_cmp(&mx).then_with(|| x.cmp(&y))
        });
        let lead_id = land_ids[0];
        let (lead_lat, lead_lon, lead_name) = {
            let l = self.army(lead_id).unwrap();
            (l.lat, l.lon, l.name.clone())
        };

        let mut nearby: Vec<u32> = vec![lead_id];
        let mut distant: Vec<u32> = Vec::new();
        for &id in &land_ids[1..] {
            let a = self.army(id).unwrap();
            if great_circle_km(lead_lat, lead_lon, a.lat, a.lon) <= MERGE_RADIUS_KM {
                nearby.push(id);
            } else {
                distant.push(id);
            }
        }

        // Pack nearby armies into the fewest corps up to MAX_CORPS_MEN_K:
        // pull men from the smallest corps into the first corps with room.
        let mut merged_count = 0usize;
        let mut dst_i = 0usize;
        while dst_i + 1 < nearby.len() {
            let into = nearby[dst_i];
            let into_men = self.army(into).map_or(MAX_CORPS_MEN_K, |a| a.men_k);
            if into_men >= MAX_CORPS_MEN_K - 0.05 {
                dst_i += 1;
                continue;
            }
            let src = *nearby.last().unwrap();
            if src == into {
                break;
            }
            if self.merge_army(into, src).is_ok() {
                merged_count += 1;
                if self.army(src).is_none() {
                    nearby.pop();
                } else {
                    // `into` is now full; advance destination so any remaining corps pack together.
                    dst_i += 1;
                }
            } else {
                dst_i += 1;
            }
        }

        // Choose which surviving nearby corps has room for rallying armies (prefer lead if room).
        let rally_target = nearby
            .iter()
            .copied()
            .find(|&id| self.army(id).is_some_and(|a| a.men_k < MAX_CORPS_MEN_K - 0.05))
            .unwrap_or(lead_id);
        let (t_lat, t_lon, t_name) = self
            .army(rally_target)
            .map(|a| (a.lat, a.lon, a.name.clone()))
            .unwrap_or((lead_lat, lead_lon, lead_name.clone()));

        let mut rallying_count = 0usize;
        let mut survivors: Vec<u32> = nearby.into_iter().filter(|&id| self.army(id).is_some()).collect();
        for id in distant {
            if self.order_army(world, id, t_lat, t_lon).is_ok() {
                if let Some(a) = self.armies.iter_mut().find(|x| x.id == id) {
                    a.merge_into = Some(rally_target);
                    a.merge_repath_cd = PURSUIT_REPATH_DAYS;
                }
                rallying_count += 1;
            }
            if self.army(id).is_some() {
                survivors.push(id);
            }
        }

        if merged_count == 0 && rallying_count == 0 {
            return Err(format!("{t_name} and selected armies are already at full corps strength or unreachable"));
        }
        let lead_men_k = self.army(rally_target).map_or(0.0, |a| a.men_k);
        Ok(CombineOutcome {
            survivors,
            merged_count,
            rallying_count,
            lead_name: t_name,
            lead_men_k,
        })
    }

    /// Halt a unit in place, clearing its march route, pursuit, and any pending rendezvous merge.
    pub fn halt_unit(&mut self, unit: PursuitTarget) -> bool {
        match unit {
            PursuitTarget::Army(id) => {
                if let Some(a) = self.armies.iter_mut().find(|a| a.id == id && !a.is_routing()) {
                    let had = !a.waypoints.is_empty() || a.pursue.is_some() || a.merge_into.is_some();
                    a.waypoints.clear();
                    a.pursue = None;
                    a.pursue_overland = false;
                    a.auto_pursue_origin = None;
                    a.merge_into = None;
                    return had;
                }
            }
            PursuitTarget::Fleet(id) => {
                if let Some(f) = self.fleets.iter_mut().find(|f| f.id == id) {
                    let had = !f.waypoints.is_empty() || f.pursue.is_some();
                    f.waypoints.clear();
                    f.pursue = None;
                    f.auto_pursue_origin = None;
                    return had;
                }
            }
            PursuitTarget::Scout(id) => {
                if let Some(s) = self.scouts.iter_mut().find(|s| s.id == id) {
                    let had = !s.waypoints.is_empty() || s.pursue.is_some();
                    s.waypoints.clear();
                    s.pursue = None;
                    s.pursue_overland = false;
                    return had;
                }
            }
        }
        false
    }

    /// Standing posture of an Army or Fleet (`None` for Scouts or missing units).
    pub fn unit_posture(&self, unit: PursuitTarget) -> Option<UnitPosture> {
        match unit {
            PursuitTarget::Army(id) => self.army(id).map(|a| a.posture),
            PursuitTarget::Fleet(id) => self.fleet(id).map(|f| f.posture),
            PursuitTarget::Scout(_) => None,
        }
    }

    /// Update standing tactical posture (`Engage` / `Hold`) for an Army or Fleet.
    /// Does not consume `order_cooldown` (standing rules of engagement).
    /// Switching to `Hold` cancels any auto-latched engagement chase.
    pub fn set_unit_posture(&mut self, unit: PursuitTarget, posture: UnitPosture) -> bool {
        match unit {
            PursuitTarget::Army(id) => {
                if let Some(a) = self.armies.iter_mut().find(|a| a.id == id) {
                    let changed = a.posture != posture;
                    a.posture = posture;
                    if posture == UnitPosture::Hold && a.auto_pursue_origin.is_some() {
                        a.pursue = None;
                        a.pursue_overland = false;
                        a.auto_pursue_origin = None;
                        a.waypoints.clear();
                    }
                    return changed;
                }
            }
            PursuitTarget::Fleet(id) => {
                if let Some(f) = self.fleets.iter_mut().find(|f| f.id == id) {
                    let changed = f.posture != posture;
                    f.posture = posture;
                    if posture == UnitPosture::Hold && f.auto_pursue_origin.is_some() {
                        f.pursue = None;
                        f.auto_pursue_origin = None;
                        f.waypoints.clear();
                    }
                    return changed;
                }
            }
            PursuitTarget::Scout(_) => {}
        }
        false
    }

    /// Completed friendly city pixel coordinates acting as permanent bridges for `owner`.
    pub fn friendly_bridge_px(&self, world: &ContinuumWorld, owner: usize) -> Vec<(usize, usize)> {
        self.cities
            .iter()
            .filter(|c| !c.is_under_construction() && self.is_friendly(owner, c.owner))
            .map(|c| world.latlon_to_px(c.lat, c.lon))
            .collect()
    }

    /// True when a river crossing at `(cross_lat, cross_lon)` is bridged for `owner`
    /// by either a physical Stone Highway / Railway pixel or a nearby completed friendly city.
    pub fn is_crossing_bridged(&self, world: &ContinuumWorld, owner: usize, cross_lat: f32, cross_lon: f32) -> bool {
        if !self.roads.is_empty() && self.road_grid.len() == SIM_W * SIM_H {
            let (x, y) = world.latlon_to_px(cross_lat, cross_lon);
            if self.road_grid[y * SIM_W + x] != 0 {
                return true;
            }
            for &(dx, dy) in &crate::continuum::RASTER_NEIGH[..4] {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= SIM_H as i32 {
                    continue;
                }
                let nx = (x as i32 + dx).rem_euclid(SIM_W as i32) as usize;
                if self.road_grid[ny as usize * SIM_W + nx] != 0 {
                    return true;
                }
            }
        }
        self.cities.iter().any(|c| {
            !c.is_under_construction()
                && (cross_lat - c.lat).abs() <= CITY_BRIDGE_RAD
                && self.is_friendly(owner, c.owner)
                && great_circle_km(cross_lat, cross_lon, c.lat, c.lon) <= CITY_BRIDGE_KM
        })
    }

    /// All distinct river crossings along a land/amphibious army route starting at `start`.
    pub fn route_river_crossings(
        &self,
        world: &ContinuumWorld,
        owner: usize,
        start: (f32, f32),
        waypoints: &[(f32, f32, bool)],
    ) -> Vec<RouteRiverCrossing> {
        let mut out: Vec<RouteRiverCrossing> = Vec::new();
        let mut hits: Vec<(f32, u8, f32, f32)> = Vec::new();
        let mut prev = start;
        for &(la, lo, sea) in waypoints {
            if !sea {
                world.river_crossings_along_into(prev, (la, lo), &mut hits);
                for &(_, rank, clat, clon) in &hits {
                    if let Some(last) = out.last_mut() {
                        if great_circle_km(last.lat, last.lon, clat, clon) < 15.0 {
                            if rank > last.rank {
                                last.rank = rank;
                            }
                            continue;
                        }
                    }
                    let bridged = self.is_crossing_bridged(world, owner, clat, clon);
                    out.push(RouteRiverCrossing {
                        rank,
                        lat: clat,
                        lon: clon,
                        bridged,
                    });
                }
            }
            prev = (la, lo);
        }
        out
    }

    /// Additive field-entrenchment defense bonus currently held by `a` (before enemy piercing).
    pub fn army_entrench_bonus(&self, a: &Army) -> f32 {
        a.entrenchment.clamp(0.0, 1.0) * self.polity_effects(a.owner).entrench_cap_def
    }

    /// True when `army` can press or contest a siege on a site at `(site_lat, site_lon)`:
    /// landed, unbroken, finished fording, inside `CAPTURE_KM`, and on the same bank of any river.
    pub fn army_reaches_site(&self, world: &ContinuumWorld, army: &Army, site_lat: f32, site_lon: f32) -> bool {
        if army.embarked || army.is_routing() || army.is_fording() {
            return false;
        }
        const MAX_DLAT: f32 = (CAPTURE_KM / 111.2) * (std::f32::consts::PI / 180.0) + 0.01;
        if (army.lat - site_lat).abs() > MAX_DLAT {
            return false;
        }
        great_circle_km(army.lat, army.lon, site_lat, site_lon) < CAPTURE_KM
            && !world.has_river_crossing_at_least((army.lat, army.lon), (site_lat, site_lon), 1)
    }

    fn snap_army_target(&self, target_lat: f32, target_lon: f32) -> (f32, f32) {
        // Clicking near any City (<= 45 km, or <= 55 km for coastal port cities / 1-px islands
        // like Malta) snaps cleanly onto that site's exact center so marches/assaults never miss.
        self.cities
            .iter()
            .map(|c| {
                let d = great_circle_km(target_lat, target_lon, c.lat, c.lon);
                let lim = if c.is_port() { 55.0 } else { 45.0 };
                ((c.lat, c.lon), d, lim)
            })
            .filter(|&(_, d, lim)| d <= lim)
            .min_by(|x, y| x.1.total_cmp(&y.1))
            .map_or((target_lat, target_lon), |(p, _, _)| p)
    }

    /// March (or ship) an army to `(lat, lon)` by the fastest land or amphibious route.
    pub fn order_army(&mut self, world: &ContinuumWorld, army_id: u32, target_lat: f32, target_lon: f32) -> Result<(), String> {
        self.order_army_inner(world, army_id, target_lat, target_lon, false, true)
    }

    /// Force a strictly overland march for an army (never embarks at a port).
    pub fn order_army_overland(
        &mut self,
        world: &ContinuumWorld,
        army_id: u32,
        target_lat: f32,
        target_lon: f32,
    ) -> Result<(), String> {
        self.order_army_inner(world, army_id, target_lat, target_lon, true, true)
    }

    fn order_army_inner(
        &mut self,
        world: &ContinuumWorld,
        army_id: u32,
        target_lat: f32,
        target_lon: f32,
        overland_only: bool,
        enforce_cooldown: bool,
    ) -> Result<(), String> {
        let a = self.army(army_id).ok_or("No such army")?;
        if a.is_routing() {
            return Err(format!("{} is routing ({:.0} d until it rallies)", a.name, a.routing_days.ceil()));
        }
        if a.is_mustering() && a.men_k <= ARMY_DISSOLVE_K + 0.1 {
            return Err(format!(
                "Wait until at least {:.1}k men have mustered before marching",
                ARMY_DISSOLVE_K + 0.5
            ));
        }
        if overland_only && a.embarked {
            return Err("Already at sea: cannot march overland".into());
        }
        if enforce_cooldown {
            self.check_order_ready(a.order_cooldown, a.order_editable_day)?;
        }
        let owner = a.owner;
        let start = (a.lat, a.lon);
        let (t_lat, t_lon) = self.snap_army_target(target_lat, target_lon);
        let ports = if overland_only { Vec::new() } else { self.friendly_ports(owner) };
        let eff = self.polity_effects(owner);
        let (road_opt, road_profile) = self.road_grid_and_profile_for_corridor(owner, start, (t_lat, t_lon));
        let bridge_px = self.friendly_bridge_px(world, owner);
        let route = find_army_route_with_roads_and_bridges(
            world,
            self.era,
            start,
            (t_lat, t_lon),
            &ports,
            road_opt,
            road_profile,
            &bridge_px,
            eff.army_speed_km_per_day,
            eff.fleet_speed_km_per_day * crate::pathfind::CONVOY_SPEED_FACTOR,
        )
        .ok_or(if overland_only {
            "No overland route"
        } else {
            "No route: unreachable overland and no friendly port to embark"
        })?;
        let mut cd = self.army(army_id).unwrap().order_cooldown;
        let mut ed = self.army(army_id).unwrap().order_editable_day;
        if enforce_cooldown {
            self.mark_order_issued(owner, false, &mut cd, &mut ed);
        }
        let a = self.armies.iter_mut().find(|a| a.id == army_id).unwrap();
        if a.muster.is_some() {
            // Issuing a march order to a mustering army deploys it immediately with its raised troops.
            a.muster = None;
        }
        a.waypoints = route.waypoints;
        a.pursue = None;
        a.pursue_overland = false;
        a.auto_pursue_origin = None;
        a.merge_into = None;
        if enforce_cooldown {
            a.order_cooldown = cd;
            a.order_editable_day = ed;
        }
        Ok(())
    }

    /// Known hostile fleets for AI polity `pid` under fog of war:
    /// live-visible war squadrons plus recent (<= 18d) `ai_intel` fleet ghosts.
    fn ai_known_hostile_fleets_with_cache(
        &self,
        snap: &FieldSnapshot,
        pid: usize,
        sight_cache: Option<&PolitySightCache>,
    ) -> Vec<(f32, f32, f32)> {
        let mut out: Vec<(f32, f32, f32)> = self
            .fleets
            .iter()
            .filter(|f| {
                self.are_at_war(pid, f.owner)
                    && match sight_cache {
                        Some(sc) => self.sight_cache_sees(sc, snap, f.lat, f.lon),
                        None => self.polity_sees_point(snap, pid, f.lat, f.lon),
                    }
            })
            .map(|f| (f.lat, f.lon, f.strength))
            .collect();
        if let Some(intel) = self.intel_by_polity.get(pid) {
            for c in intel {
                if c.kind == ContactKind::Fleet && !c.live_visible && self.are_at_war(pid, c.owner) {
                    let age = (self.sim_days - c.last_seen_day) as f32;
                    if age <= 18.0 {
                        let w = (1.0 - 0.5 * (age / 18.0).clamp(0.0, 1.0)).max(0.4);
                        out.push((c.lat, c.lon, c.size_val * w));
                    }
                }
            }
        }
        out
    }

    fn ai_known_hostile_fleets(&self, snap: &FieldSnapshot, pid: usize) -> Vec<(f32, f32, f32)> {
        self.ai_known_hostile_fleets_with_cache(snap, pid, None)
    }

    fn ai_friendly_fleet_cover(&self, pid: usize, lat: f32, lon: f32, radius_km: f32) -> f32 {
        self.fleets
            .iter()
            .filter(|f| self.is_friendly(pid, f.owner) && great_circle_km(lat, lon, f.lat, f.lon) <= radius_km)
            .map(|f| f.strength)
            .sum()
    }

    /// Unescorted hostile naval threat at sea point `(lat, lon)`: positive when
    /// known hostile squadrons within interception reach outweigh local friendly cover.
    fn ai_sea_fleet_threat(&self, pid: usize, lat: f32, lon: f32, known_hostiles: &[(f32, f32, f32)]) -> f32 {
        let hostile: f32 = known_hostiles
            .iter()
            .filter(|&&(fl, fo, _)| great_circle_km(lat, lon, fl, fo) <= 420.0)
            .map(|x| x.2)
            .sum();
        if hostile <= 15.0 {
            return 0.0;
        }
        let friendly = self.ai_friendly_fleet_cover(pid, lat, lon, 360.0);
        (hostile * 1.35 - friendly).max(0.0)
    }

    fn ai_port_embark_safe(&self, pid: usize, port: &City, known_hostiles: &[(f32, f32, f32)]) -> bool {
        let Some(h) = &port.harbour else { return false };
        if h.blockade >= 0.35 {
            return false;
        }
        self.ai_sea_fleet_threat(pid, h.water_lat, h.water_lon, known_hostiles) <= 0.0
    }

    /// Whether an amphibious sea leg is safe enough for an AI army convoy.
    /// Uses only fog-respecting signals: live vision, recent `ai_intel` fleet ghosts,
    /// port blockades, and the visible sea-control field.
    fn ai_sea_leg_safe(
        &self,
        snap: &FieldSnapshot,
        pid: usize,
        sea_pts: &[(f32, f32)],
        known_hostiles: &[(f32, f32, f32)],
        has_land_alt: bool,
    ) -> bool {
        if sea_pts.is_empty() {
            return true;
        }
        let n_pol = self.polities.len().min(MAX_POLITIES);
        let landing = *sea_pts.last().unwrap();
        let war_has_naval_enemy = !known_hostiles.is_empty()
            || self.cities.iter().any(|c| c.is_port() && self.are_at_war(pid, c.owner));
        let step = (sea_pts.len() / 16).max(1);
        let mut idx = 0usize;
        loop {
            let (la, lo) = sea_pts[idx];
            if self.ai_sea_fleet_threat(pid, la, lo, known_hostiles) > 0.0 {
                return false;
            }
            let s = snap.sample_sea(la, lo);
            let friendly_sea: f32 = (0..n_pol).filter(|&o| self.is_friendly(pid, o)).map(|o| s[o]).sum();
            let hostile_sea: f32 = (0..n_pol).filter(|&o| self.are_at_war(pid, o)).map(|o| s[o]).fold(0.0, f32::max);
            // For true overseas landings, ignore the enemy port's immediate coastal shelf aura
            // when no enemy squadron is present so island powers can still storm undefended beaches.
            let near_landing = great_circle_km(la, lo, landing.0, landing.1) < 160.0;
            let friendly_cover = self.ai_friendly_fleet_cover(pid, la, lo, 360.0);
            if (has_land_alt || !near_landing)
                && hostile_sea >= 0.25
                && hostile_sea > friendly_sea * 1.20
                && friendly_cover < 60.0
            {
                return false;
            }
            // When an overland march already exists during a maritime war, refuse to gamble
            // an unescorted army across waters we do not control.
            if has_land_alt
                && war_has_naval_enemy
                && friendly_sea < 0.12
                && self.ai_friendly_fleet_cover(pid, la, lo, 420.0) < 40.0
            {
                return false;
            }
            if idx + 1 >= sea_pts.len() {
                break;
            }
            idx = (idx + step).min(sea_pts.len() - 1);
        }
        true
    }

    /// Sea-aware army order for AI realms: refuses blockaded embarkation ports and
    /// hostile-fleet-contested sea lanes, falling back to overland marches whenever
    /// possible instead of feeding transports into awaiting squadrons.
    fn ai_order_army(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        army_id: u32,
        target_lat: f32,
        target_lon: f32,
    ) -> Result<(), String> {
        self.ai_order_army_inner(world, snap, army_id, target_lat, target_lon, true, None)
    }

    fn ai_order_army_cached(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        army_id: u32,
        target_lat: f32,
        target_lon: f32,
        known_hostiles: &[(f32, f32, f32)],
    ) -> Result<(), String> {
        self.ai_order_army_inner(world, snap, army_id, target_lat, target_lon, true, Some(known_hostiles))
    }

    #[allow(clippy::too_many_arguments)]
    fn ai_order_army_inner(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        army_id: u32,
        target_lat: f32,
        target_lon: f32,
        enforce_cooldown: bool,
        known_hostiles_opt: Option<&[(f32, f32, f32)]>,
    ) -> Result<(), String> {
        let a = self.army(army_id).ok_or("No such army")?;
        if a.is_routing() {
            return Err(format!("{} is routing ({:.0} d until it rallies)", a.name, a.routing_days.ceil()));
        }
        if a.is_mustering() {
            return Err(format!("{} is still mustering", a.name));
        }
        if enforce_cooldown {
            self.check_order_ready(a.order_cooldown, a.order_editable_day)?;
        }
        let (pid, start) = (a.owner, (a.lat, a.lon));
        let eff = self.polity_effects(pid);
        let (t_lat, t_lon) = self.snap_army_target(target_lat, target_lon);
        let (road_opt, road_profile) = self.road_grid_and_profile_for_corridor(pid, start, (t_lat, t_lon));
        let owned_hostiles;
        let known_hostiles: &[(f32, f32, f32)] = match known_hostiles_opt {
            Some(kh) => kh,
            None => {
                owned_hostiles = self.ai_known_hostile_fleets(snap, pid);
                &owned_hostiles
            }
        };
        let safe_ports: Vec<(f32, f32, f32, f32)> = self
            .cities
            .iter()
            .filter(|c| !c.is_under_construction() && self.is_friendly(pid, c.owner) && self.ai_port_embark_safe(pid, c, known_hostiles))
            .filter_map(|c| c.harbour.as_ref().map(|h| (c.lat, c.lon, h.water_lat, h.water_lon)))
            .collect();

        let bridge_px = self.friendly_bridge_px(world, pid);
        let (best, land_only) = find_army_route_pair_bridged(
            world,
            self.era,
            start,
            (t_lat, t_lon),
            &safe_ports,
            road_opt,
            road_profile,
            &bridge_px,
            eff.army_speed_km_per_day,
            eff.fleet_speed_km_per_day * crate::pathfind::CONVOY_SPEED_FACTOR,
            0.70,
        );

        let chosen = match (best, land_only) {
            (Some(r), Some(lr)) if r.amphibious => {
                let sea_pts: Vec<(f32, f32)> = r.waypoints.iter().filter(|w| w.2).map(|w| (w.0, w.1)).collect();
                let worth_sea = r.est_days < lr.est_days * 0.70;
                if worth_sea && self.ai_sea_leg_safe(snap, pid, &sea_pts, known_hostiles, true) {
                    r
                } else {
                    lr
                }
            }
            (Some(r), None) if r.amphibious => {
                let sea_pts: Vec<(f32, f32)> = r.waypoints.iter().filter(|w| w.2).map(|w| (w.0, w.1)).collect();
                if self.ai_sea_leg_safe(snap, pid, &sea_pts, known_hostiles, false) {
                    r
                } else {
                    return Err("Sea route contested by hostile fleets".into());
                }
            }
            (Some(r), _) => r,
            (None, Some(lr)) => lr,
            (None, None) => return Err("No safe route".into()),
        };

        let mut cd = self.army(army_id).unwrap().order_cooldown;
        let mut ed = self.army(army_id).unwrap().order_editable_day;
        if enforce_cooldown {
            self.mark_order_issued(pid, false, &mut cd, &mut ed);
        }
        let a = self.armies.iter_mut().find(|a| a.id == army_id).unwrap();
        a.waypoints = chosen.waypoints;
        a.pursue = None;
        a.pursue_overland = false;
        a.auto_pursue_origin = None;
        a.merge_into = None;
        if enforce_cooldown {
            a.order_cooldown = cd;
            a.order_editable_day = ed;
        }
        Ok(())
    }

    /// Sea-aware army pursuit for AI realms.
    fn ai_order_army_pursue(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        army_id: u32,
        target: PursuitTarget,
        known_hostiles: Option<&[(f32, f32, f32)]>,
    ) -> Result<String, String> {
        let a = self.army(army_id).ok_or("No such army")?;
        let (owner, aname) = (a.owner, a.name.clone());
        if matches!(target, PursuitTarget::Fleet(_)) {
            return Err("Armies cannot chase fleets: send a squadron".into());
        }
        let (la, lo, tname, emb) = self.pursuit_quarry(owner, target, true)?;
        if emb {
            return Err(format!("{tname} is at sea: send a squadron to intercept"));
        }
        self.ai_order_army_inner(world, snap, army_id, la, lo, true, known_hostiles)?;
        self.set_pursuit(PursuitTarget::Army(army_id), Some(target), false);
        Ok(format!("{aname} pursues {tname}"))
    }

    /// Sail a fleet to the navigable water nearest `(lat, lon)`.
    pub fn order_fleet(&mut self, world: &ContinuumWorld, fleet_id: u32, target_lat: f32, target_lon: f32) -> Result<(), String> {
        self.order_fleet_inner(world, fleet_id, target_lat, target_lon, true)
    }

    fn order_fleet_inner(
        &mut self,
        world: &ContinuumWorld,
        fleet_id: u32,
        target_lat: f32,
        target_lon: f32,
        enforce_cooldown: bool,
    ) -> Result<(), String> {
        let f = self.fleet(fleet_id).ok_or("No such fleet")?;
        if enforce_cooldown {
            self.check_order_ready(f.order_cooldown, f.order_editable_day)?;
        }
        let owner = f.owner;
        let start = (f.lat, f.lon);
        let goal = world
            .nearest_water_near(target_lat, target_lon, self.era, 4)
            .ok_or("Fleets sail on navigable water")?;
        let (pts, _) = find_sea_path(world, self.era, start, goal).ok_or("No sea route to there")?;
        let mut cd = self.fleet(fleet_id).unwrap().order_cooldown;
        let mut ed = self.fleet(fleet_id).unwrap().order_editable_day;
        if enforce_cooldown {
            self.mark_order_issued(owner, false, &mut cd, &mut ed);
        }
        let f = self.fleets.iter_mut().find(|f| f.id == fleet_id).unwrap();
        f.waypoints = pts.into_iter().skip(1).collect();
        f.pursue = None;
        f.auto_pursue_origin = None;
        if enforce_cooldown {
            f.order_cooldown = cd;
            f.order_editable_day = ed;
        }
        Ok(())
    }

    // ---- Scouts --------------------------------------------------------------

    /// Validate raising scouts near `(lat, lon)`: a friendly City or Port within
    /// [`MUSTER_RADIUS_KM`], [`SCOUT_COST`] gold and [`SCOUT_MEN_K`] riders in
    /// the muster site's basin.
    pub fn can_raise_scout(&self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> Result<ScoutMuster, String> {
        let p = self.polities.get(pid).ok_or("No such polity")?;
        if !p.alive {
            return Err("Your realm has fallen".into());
        }
        let (_, at, site) = self
            .muster_site(pid, lat, lon)
            .ok_or_else(|| format!("Raise scouts within {MUSTER_RADIUS_KM:.0} km of your City"))?;
        let at = world.nearest_land_near(at.0, at.1, self.era, 3).ok_or("No land to muster on")?;
        let basin = self.basin_manpower(snap, pid, at.0, at.1, LEVY_RADIUS_KM);
        if basin.available_k < SCOUT_MEN_K {
            return Err(format!("Basin manpower too low at {site} ({:.1}k available; need {SCOUT_MEN_K:.0}k)", basin.available_k));
        }
        if p.treasury < SCOUT_COST {
            return Err(format!("Needs {SCOUT_COST:.0} treasury (have {:.0})", p.treasury));
        }
        Ok(ScoutMuster { site, at, basin, cost: SCOUT_COST })
    }

    /// Raise a scout detachment: [`SCOUT_COST`] gold and [`SCOUT_MEN_K`] riders.
    pub fn try_raise_scout(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize, lat: f32, lon: f32) -> Result<u32, String> {
        let m = self.can_raise_scout(world, snap, pid, lat, lon)?;
        let drawn = self.draw_basin_manpower(snap, pid, m.at.0, m.at.1, LEVY_RADIUS_KM, SCOUT_MEN_K);
        if drawn < SCOUT_MEN_K * 0.95 {
            return Err(format!("Basin manpower too low ({drawn:.2}k riders found)"));
        }
        self.polities[pid].treasury -= m.cost;
        self.polities[pid].scouts_raised += 1;
        let n = self.polities[pid].scouts_raised;
        let id = self.next_id();
        let name = format!("{} Scouts", ordinal(n));
        self.scouts.push(Scout {
            id,
            owner: pid,
            name: name.clone(),
            lat: m.at.0,
            lon: m.at.1,
            embarked: false,
            waypoints: Vec::new(),
            health: 100.0,
            pursue: None,
            pursue_overland: false,
            pursue_repath_cd: 0.0,
            harried: false,
            order_cooldown: 0.0,
            order_editable_day: default_editable_day(),
            vel_km_per_day: 0.0,
            vel_bearing: 0.0,
        });
        self.push_log(Some(pid), format!("{} sends out the {name} from {}.", self.polity_name(pid), m.site));
        self.refresh_vision();
        Ok(id)
    }

    /// Place a scout detachment for `pid` at the land nearest `(lat, lon)`
    /// without cost (scenario setup, screenshots and tests).
    pub fn place_scout(&mut self, world: &ContinuumWorld, pid: usize, lat: f32, lon: f32) -> Option<u32> {
        let (lat, lon) = world.nearest_land_near(lat, lon, self.era, 4)?;
        self.polities.get_mut(pid)?.scouts_raised += 1;
        let n = self.polities[pid].scouts_raised;
        let id = self.next_id();
        self.scouts.push(Scout {
            id,
            owner: pid,
            name: format!("{} Scouts", ordinal(n)),
            lat,
            lon,
            embarked: false,
            waypoints: Vec::new(),
            health: 100.0,
            pursue: None,
            pursue_overland: false,
            pursue_repath_cd: 0.0,
            harried: false,
            order_cooldown: 0.0,
            order_editable_day: default_editable_day(),
            vel_km_per_day: 0.0,
            vel_bearing: 0.0,
        });
        self.refresh_vision();
        Some(id)
    }

    /// Riders that would go home if scout `id` disbanded now.
    pub fn disband_scout_preview(&self, snap: &FieldSnapshot, id: u32) -> Result<f32, String> {
        let s = self.scout(id).ok_or("No such scouts")?;
        if s.embarked {
            return Ok(0.0);
        }
        let local = snap.sample_land(s.lat, s.lon)[s.owner.min(MAX_POLITIES - 1)];
        Ok(if local >= STRAINED_LEVEL { SCOUT_DISBAND_RETURN_K } else { 0.0 })
    }

    /// Recall a scout detachment: upkeep stops; on friendly land 0.8k riders
    /// return to the local basin. Returns the men sent home.
    pub fn disband_scout(&mut self, snap: &FieldSnapshot, id: u32) -> Result<f32, String> {
        let going_home = self.disband_scout_preview(snap, id)?;
        let idx = self.scouts.iter().position(|s| s.id == id).ok_or("No such scouts")?;
        let s = self.scouts.remove(idx);
        self.return_basin_manpower(snap, s.owner, s.lat, s.lon, LEVY_RADIUS_KM, going_home);
        self.polities[s.owner].disbanded += 1;
        let pn = self.polity_name(s.owner).to_string();
        let txt = if going_home > 0.0 {
            format!("{pn} recalls the {}: {} riders return home.", s.name, fmt_men(going_home))
        } else {
            format!("{pn} disbands the {} far from home.", s.name)
        };
        self.push_log(Some(s.owner), txt);
        self.refresh_vision();
        Ok(going_home)
    }

    /// Route for scouts: overland, or amphibious from any coast near them
    /// (dispatch boats need no harbour), or straight out to open water.
    fn scout_route(&self, world: &ContinuumWorld, owner: usize, start: (f32, f32), goal: (f32, f32)) -> Result<Vec<(f32, f32, bool)>, String> {
        let era = self.era;
        let start_at_sea = !world.is_land(start.0, start.1, era) && world.is_navigable_water(start.0, start.1, era);
        // Where the riders would take to the boats: the nearest coast.
        let embark = if start_at_sea {
            None
        } else {
            world.nearest_water_near(start.0, start.1, era, 6).map(|w| {
                let shore = world.nearest_land_near(w.0, w.1, era, 1).unwrap_or(start);
                (shore, w)
            })
        };
        let goal_at_sea = !world.is_land(goal.0, goal.1, era) && world.is_navigable_water(goal.0, goal.1, era);
        if goal_at_sea {
            let mut wps: Vec<(f32, f32, bool)> = Vec::new();
            let water_start = if start_at_sea {
                start
            } else {
                let (shore, w) = embark.ok_or("No coast near the scouts to put to sea from")?;
                if great_circle_km(start.0, start.1, shore.0, shore.1) > 30.0 {
                    let leg = find_land_path(world, era, start, shore).ok_or("No path to the coast")?;
                    wps.extend(leg.into_iter().map(|(a, b)| (a, b, false)));
                }
                w
            };
            let (pts, _) = find_sea_path(world, era, water_start, goal).ok_or("No sea route to there")?;
            let skip = usize::from(start_at_sea);
            wps.extend(pts.into_iter().skip(skip).map(|(a, b)| (a, b, true)));
            return Ok(wps);
        }
        let mut ports = self.friendly_ports(owner);
        if let Some((shore, w)) = embark {
            ports.push((shore.0, shore.1, w.0, w.1));
        }
        let eff = self.polity_effects(owner);
        let (road_opt, road_profile) = self.road_grid_and_profile_for_corridor(owner, start, goal);
        let route = find_army_route_with_roads(
            world,
            era,
            start,
            goal,
            &ports,
            road_opt,
            road_profile,
            eff.army_speed_km_per_day * SCOUT_SPEED_MULT * eff.scout_speed_mult,
            eff.fleet_speed_km_per_day * crate::pathfind::CONVOY_SPEED_FACTOR * SCOUT_SEA_SPEED_MULT,
        )
        .ok_or("No route: unreachable overland or by sea")?;
        Ok(route.waypoints)
    }

    /// Send scouts to `(lat, lon)` (overland, by boat from any coast, or to sea).
    pub fn order_scout(&mut self, world: &ContinuumWorld, scout_id: u32, target_lat: f32, target_lon: f32) -> Result<(), String> {
        self.order_scout_inner(world, scout_id, target_lat, target_lon, false, true)
    }

    /// Force scouts to ride strictly overland (never takes to boats).
    pub fn order_scout_overland(&mut self, world: &ContinuumWorld, scout_id: u32, target_lat: f32, target_lon: f32) -> Result<(), String> {
        self.order_scout_inner(world, scout_id, target_lat, target_lon, true, true)
    }

    fn order_scout_inner(
        &mut self,
        world: &ContinuumWorld,
        scout_id: u32,
        target_lat: f32,
        target_lon: f32,
        overland_only: bool,
        enforce_cooldown: bool,
    ) -> Result<(), String> {
        let s = self.scout(scout_id).ok_or("No such scouts")?;
        if overland_only && s.embarked {
            return Err("Already at sea: cannot ride overland".into());
        }
        if enforce_cooldown {
            self.check_order_ready(s.order_cooldown, s.order_editable_day)?;
        }
        let owner = s.owner;
        let start = (s.lat, s.lon);
        let wps = if overland_only {
            let eff = self.polity_effects(owner);
            let (road_opt, road_profile) = self.road_grid_and_profile_for_corridor(owner, start, (target_lat, target_lon));
            find_army_route_with_roads(
                world,
                self.era,
                start,
                (target_lat, target_lon),
                &[],
                road_opt,
                road_profile,
                eff.army_speed_km_per_day * SCOUT_SPEED_MULT * eff.scout_speed_mult,
                eff.fleet_speed_km_per_day * crate::pathfind::CONVOY_SPEED_FACTOR * SCOUT_SEA_SPEED_MULT,
            )
            .ok_or("No overland route")?
            .waypoints
        } else {
            self.scout_route(world, owner, start, (target_lat, target_lon))?
        };
        let mut cd = self.scout(scout_id).unwrap().order_cooldown;
        let mut ed = self.scout(scout_id).unwrap().order_editable_day;
        if enforce_cooldown {
            self.mark_order_issued(owner, true, &mut cd, &mut ed);
        }
        let s = self.scouts.iter_mut().find(|s| s.id == scout_id).unwrap();
        s.waypoints = wps;
        s.pursue = None;
        s.pursue_overland = false;
        if enforce_cooldown {
            s.order_cooldown = cd;
            s.order_editable_day = ed;
        }
        Ok(())
    }

    fn move_scouts(&mut self, world: &ContinuumWorld, dt: f32) {
        let effects: Vec<PolityTechEffects> = (0..self.polities.len()).map(|i| self.polity_effects(i)).collect();
        let road_grid = if !self.roads.is_empty() && self.road_grid.len() == SIM_W * SIM_H {
            Some(self.road_grid.as_slice())
        } else {
            None
        };
        for s in &mut self.scouts {
            let start_pos = (s.lat, s.lon);
            let eff = effects.get(s.owner).copied().unwrap_or_else(PolityTechEffects::ancient_base);
            let sea_speed = eff.fleet_speed_km_per_day * crate::pathfind::CONVOY_SPEED_FACTOR * SCOUT_SEA_SPEED_MULT;
            let mut budget_days = dt;
            let mut guard = 0;
            while budget_days > 1e-5 && !s.waypoints.is_empty() && guard < 64 {
                guard += 1;
                let (tl, to, sea) = s.waypoints[0];
                let speed = if sea {
                    sea_speed
                } else {
                    let rbyte = road_grid.map_or(0, |g| {
                        let (x, y) = world.latlon_to_px(s.lat, s.lon);
                        g[y * SIM_W + x]
                    });
                    let (rmult, min_cond) = eff.road_profile.for_byte(rbyte);
                    let cond = world.land_cond_at(s.lat, s.lon).max(0.05).max(min_cond);
                    eff.army_speed_km_per_day * SCOUT_SPEED_MULT * eff.scout_speed_mult * (0.35 + 0.65 * cond) * rmult
                };
                let dist = great_circle_km(s.lat, s.lon, tl, to);
                s.embarked = sea;
                let ((la, lo), reached) = step_toward((s.lat, s.lon), (tl, to), speed * budget_days);
                s.lat = la;
                s.lon = lo;
                if !reached {
                    break;
                }
                budget_days -= dist / speed.max(1e-3);
                s.waypoints.remove(0);
                if sea && s.waypoints.first().is_some_and(|w| !w.2) {
                    s.embarked = false;
                }
            }
            let moved_km = great_circle_km(start_pos.0, start_pos.1, s.lat, s.lon);
            if moved_km > 0.5 && dt > 1e-4 {
                s.vel_km_per_day = moved_km / dt;
                s.vel_bearing = bearing(start_pos.0, start_pos.1, s.lat, s.lon);
            } else {
                s.vel_km_per_day = 0.0;
            }
        }
    }

    /// Enemy units on the scouts' heels maul them (they dissolve at 0 health);
    /// unharried scouts recover inside friendly influence.
    fn resolve_scout_contacts(&mut self, snap: &FieldSnapshot, dt: f32) {
        let harried_by: Vec<Option<usize>> = self
            .scouts
            .iter()
            .map(|s| {
                if !s.embarked {
                    if let Some(a) = self.armies.iter().find(|a| {
                        self.are_at_war(s.owner, a.owner) && !a.embarked && great_circle_km(s.lat, s.lon, a.lat, a.lon) < SCOUT_CATCH_ARMY_KM
                    }) {
                        return Some(a.owner);
                    }
                } else if let Some(f) = self.fleets.iter().find(|f| {
                    self.are_at_war(s.owner, f.owner) && great_circle_km(s.lat, s.lon, f.lat, f.lon) < SCOUT_CATCH_FLEET_KM
                }) {
                    return Some(f.owner);
                }
                self.scouts
                    .iter()
                    .find(|o| self.are_at_war(s.owner, o.owner) && great_circle_km(s.lat, s.lon, o.lat, o.lon) < SCOUT_CATCH_SCOUT_KM)
                    .map(|o| o.owner)
            })
            .collect();
        for (s, h_by) in self.scouts.iter_mut().zip(&harried_by) {
            let h = h_by.is_some();
            s.harried = h;
            if h {
                s.health -= SCOUT_INTERCEPT_DMG_PER_DAY * dt;
            } else {
                let o = s.owner.min(MAX_POLITIES - 1);
                let home = if s.embarked { snap.sample_sea(s.lat, s.lon)[o] } else { snap.sample_land(s.lat, s.lon)[o] };
                if home >= SUPPLIED_LEVEL {
                    s.health = (s.health + SCOUT_RECOVER_PER_DAY * dt).min(100.0);
                }
            }
        }
        let lost: Vec<(usize, Option<usize>, String)> = self
            .scouts
            .iter()
            .zip(harried_by)
            .filter(|(s, _)| s.health <= 0.0)
            .map(|(s, killer)| (s.owner, killer, s.name.clone()))
            .collect();
        if lost.is_empty() {
            return;
        }
        self.scouts.retain(|s| s.health > 0.0);
        for (o, killer, name) in lost {
            if let Some(p) = self.polities.get_mut(o) {
                p.casualties_k += SCOUT_MEN_K;
            }
            if let Some(k) = killer {
                if let Some(kp) = self.polities.get_mut(k) {
                    kp.stats.kills_k += SCOUT_MEN_K;
                }
            }
            let txt = if self.polities.get(o).is_some_and(|p| p.is_player) {
                format!("Your {name} were intercepted and lost!")
            } else {
                format!("{}'s {name} were intercepted and lost.", self.polity_name(o))
            };
            self.push_log(Some(o), txt);
        }
    }

    // ---- Pursuit / intercept ------------------------------------------------

    /// Player units may only lock onto rivals they can actually see.
    fn check_pursuit_sight(&self, owner: usize, lat: f32, lon: f32, target_name: &str) -> Result<(), String> {
        if self.live_player() == Some(owner) && !self.is_visible_to_player(lat, lon) {
            return Err(format!("{target_name} is not in sight"));
        }
        Ok(())
    }

    /// Validated quarry of `owner`: `(lat, lon, name, embarked)`.
    /// When `require_war` is true (armies and fleets), blocks pursuing peaceful or allied units.
    fn pursuit_quarry(&self, owner: usize, target: PursuitTarget, require_war: bool) -> Result<(f32, f32, String, bool), String> {
        let (towner, la, lo, name, emb) = self.target_info(target).ok_or("That unit no longer exists")?;
        if towner == owner {
            return Err("Cannot pursue your own units".into());
        }
        if require_war && !self.are_at_war(owner, towner) {
            return Err(format!(
                "At peace with {} — declare war in Diplomacy [D] first",
                self.polity_name(towner)
            ));
        }
        let name = name.to_string();
        self.check_pursuit_sight(owner, la, lo, &name)?;
        Ok((la, lo, name, emb))
    }

    /// Observed `(speed_km_per_day, bearing_rad)` of a unit from its last movement tick.
    fn unit_velocity(&self, target: PursuitTarget) -> (f32, f32) {
        match target {
            PursuitTarget::Army(id) => self.army(id).map_or((0.0, 0.0), |a| (a.vel_km_per_day, a.vel_bearing)),
            PursuitTarget::Fleet(id) => self.fleet(id).map_or((0.0, 0.0), |f| (f.vel_km_per_day, f.vel_bearing)),
            PursuitTarget::Scout(id) => self.scout(id).map_or((0.0, 0.0), |s| (s.vel_km_per_day, s.vel_bearing)),
        }
    }

    /// Effective pursuit speed (km/day) of `unit` using its polity's tech effects, supply, and hull.
    fn pursuer_effective_speed(&self, unit: PursuitTarget) -> f32 {
        match unit {
            PursuitTarget::Fleet(id) => self.fleet(id).map_or(80.0, |f| {
                let eff = self.polity_effects(f.owner);
                let combat_mult = if f.in_combat { FLEET_COMBAT_SPEED_MULT } else { 1.0 };
                (eff.fleet_speed_km_per_day * f.supply.speed_mult() * f.hull_speed_mult() * combat_mult).max(10.0)
            }),
            PursuitTarget::Army(id) => self.army(id).map_or(20.0, |a| {
                let eff = self.polity_effects(a.owner);
                if a.embarked {
                    (eff.fleet_speed_km_per_day * crate::pathfind::CONVOY_SPEED_FACTOR).max(10.0)
                } else {
                    let combat_mult = if a.in_combat && !a.is_routing() { ARMY_COMBAT_SPEED_MULT } else { 1.0 };
                    (eff.army_speed_km_per_day * 0.80 * a.supply.speed_mult() * combat_mult).max(5.0)
                }
            }),
            PursuitTarget::Scout(id) => self.scout(id).map_or(40.0, |s| {
                let eff = self.polity_effects(s.owner);
                if s.embarked {
                    (eff.fleet_speed_km_per_day * crate::pathfind::CONVOY_SPEED_FACTOR * SCOUT_SEA_SPEED_MULT).max(15.0)
                } else {
                    (eff.army_speed_km_per_day * SCOUT_SPEED_MULT * eff.scout_speed_mult * 0.80).max(10.0)
                }
            }),
        }
    }

    fn adaptive_repath_days(&self, unit: PursuitTarget, quarry: PursuitTarget) -> f32 {
        let vp = self.pursuer_effective_speed(unit);
        let vq = self.unit_velocity(quarry).0;
        let ref_speed = vp.max(vq).max(25.0);
        (PURSUIT_TARGET_DRIFT_KM / ref_speed).clamp(PURSUIT_MIN_REPATH_DAYS, PURSUIT_REPATH_DAYS)
    }

    fn set_pursuit_inner(
        &mut self,
        target: PursuitTarget,
        quarry: Option<PursuitTarget>,
        overland: bool,
        auto_origin: Option<(f32, f32)>,
        repath_cd: f32,
    ) {
        let overland = quarry.is_some() && overland;
        let auto_origin = if quarry.is_some() { auto_origin } else { None };
        match target {
            PursuitTarget::Army(id) => {
                if let Some(a) = self.armies.iter_mut().find(|a| a.id == id) {
                    a.pursue = quarry;
                    a.pursue_overland = overland;
                    a.pursue_repath_cd = repath_cd;
                    a.auto_pursue_origin = auto_origin;
                    if quarry.is_some() {
                        a.merge_into = None;
                    }
                }
            }
            PursuitTarget::Fleet(id) => {
                if let Some(f) = self.fleets.iter_mut().find(|f| f.id == id) {
                    f.pursue = quarry;
                    f.pursue_repath_cd = repath_cd;
                    f.auto_pursue_origin = auto_origin;
                }
            }
            PursuitTarget::Scout(id) => {
                if let Some(s) = self.scouts.iter_mut().find(|s| s.id == id) {
                    s.pursue = quarry;
                    s.pursue_overland = overland;
                    s.pursue_repath_cd = repath_cd;
                }
            }
        }
    }

    fn set_pursuit(&mut self, target: PursuitTarget, quarry: Option<PursuitTarget>, overland: bool) {
        let cd = quarry.map_or(PURSUIT_REPATH_DAYS, |q| self.adaptive_repath_days(target, q));
        self.set_pursuit_inner(target, quarry, overland, None, cd);
    }

    /// Lock a fleet onto a rival squadron or an embarked convoy (army or
    /// scouts at sea) and sail to intercept; the route leads and re-plots as it moves.
    pub fn order_fleet_pursue(&mut self, world: &ContinuumWorld, fleet_id: u32, target: PursuitTarget) -> Result<String, String> {
        let f = self.fleet(fleet_id).ok_or("No such fleet")?;
        let (owner, fname, fpos) = (f.owner, f.name.clone(), (f.lat, f.lon));
        let (la, lo, tname, emb) = self.pursuit_quarry(owner, target, true)?;
        if !matches!(target, PursuitTarget::Fleet(_)) && !emb {
            return Err(format!("{tname} is ashore: fleets intercept squadrons and convoys at sea"));
        }
        let vp = self.pursuer_effective_speed(PursuitTarget::Fleet(fleet_id));
        let qv = self.unit_velocity(target);
        let aim = compute_intercept_point(world, self.era, fpos, vp, (la, lo), qv, true);
        if self.order_fleet(world, fleet_id, aim.0, aim.1).is_err() {
            self.order_fleet(world, fleet_id, la, lo)?;
        }
        self.set_pursuit(PursuitTarget::Fleet(fleet_id), Some(target), false);
        Ok(format!("{fname} pursues {tname}"))
    }

    /// Lock an army onto a rival army or scouts on land and march to intercept.
    pub fn order_army_pursue(&mut self, world: &ContinuumWorld, army_id: u32, target: PursuitTarget) -> Result<String, String> {
        self.order_army_pursue_inner(world, army_id, target, false)
    }

    /// Lock an army onto a rival army or scouts on land, marching strictly overland.
    pub fn order_army_pursue_overland(&mut self, world: &ContinuumWorld, army_id: u32, target: PursuitTarget) -> Result<String, String> {
        self.order_army_pursue_inner(world, army_id, target, true)
    }

    fn order_army_pursue_inner(
        &mut self,
        world: &ContinuumWorld,
        army_id: u32,
        target: PursuitTarget,
        overland: bool,
    ) -> Result<String, String> {
        let a = self.army(army_id).ok_or("No such army")?;
        if a.is_routing() {
            return Err(format!("{} is routing ({:.0} d until it rallies)", a.name, a.routing_days.ceil()));
        }
        let (owner, aname, apos, a_emb) = (a.owner, a.name.clone(), (a.lat, a.lon), a.embarked);
        if matches!(target, PursuitTarget::Fleet(_)) {
            return Err("Armies cannot chase fleets: send a squadron".into());
        }
        let (la, lo, tname, emb) = self.pursuit_quarry(owner, target, true)?;
        if emb {
            return Err(format!("{tname} is at sea: send a squadron to intercept"));
        }
        let aim = if !a_emb {
            let vp = self.pursuer_effective_speed(PursuitTarget::Army(army_id));
            let qv = self.unit_velocity(target);
            compute_intercept_point(world, self.era, apos, vp, (la, lo), qv, false)
        } else {
            (la, lo)
        };
        let ordered = if overland {
            self.order_army_overland(world, army_id, aim.0, aim.1)
                .or_else(|_| self.order_army_overland(world, army_id, la, lo))
        } else {
            self.order_army(world, army_id, aim.0, aim.1)
                .or_else(|_| self.order_army(world, army_id, la, lo))
        };
        ordered?;
        self.set_pursuit(PursuitTarget::Army(army_id), Some(target), overland);
        Ok(if overland {
            format!("{aname} pursues {tname} overland")
        } else {
            format!("{aname} pursues {tname}")
        })
    }

    /// Set scouts to shadow a rival army, fleet or scout detachment.
    pub fn order_scout_pursue(&mut self, world: &ContinuumWorld, scout_id: u32, target: PursuitTarget) -> Result<String, String> {
        self.order_scout_pursue_inner(world, scout_id, target, false)
    }

    /// Set scouts to shadow a rival land unit strictly overland.
    pub fn order_scout_pursue_overland(&mut self, world: &ContinuumWorld, scout_id: u32, target: PursuitTarget) -> Result<String, String> {
        self.order_scout_pursue_inner(world, scout_id, target, true)
    }

    fn order_scout_pursue_inner(
        &mut self,
        world: &ContinuumWorld,
        scout_id: u32,
        target: PursuitTarget,
        overland: bool,
    ) -> Result<String, String> {
        let s = self.scout(scout_id).ok_or("No such scouts")?;
        let (owner, sname) = (s.owner, s.name.clone());
        let (la, lo, tname, emb) = self.pursuit_quarry(owner, target, false)?;
        if overland {
            if matches!(target, PursuitTarget::Fleet(_)) || emb {
                return Err(format!("{tname} is at sea: cannot shadow overland"));
            }
            self.order_scout_overland(world, scout_id, la, lo)?;
        } else {
            self.order_scout(world, scout_id, la, lo)?;
        }
        self.set_pursuit(PursuitTarget::Scout(scout_id), Some(target), overland);
        Ok(if overland {
            format!("{sname} shadow {tname} overland")
        } else {
            format!("{sname} shadow {tname}")
        })
    }

    /// The quarry a unit is pursuing, if any.
    pub fn pursuit_of(&self, unit: PursuitTarget) -> Option<PursuitTarget> {
        match unit {
            PursuitTarget::Army(id) => self.army(id).and_then(|a| a.pursue),
            PursuitTarget::Fleet(id) => self.fleet(id).and_then(|f| f.pursue),
            PursuitTarget::Scout(id) => self.scout(id).and_then(|s| s.pursue),
        }
    }

    /// Standing-posture engagement pass:
    /// - Enforces chase leashes on auto-latched pursuits (never clips explicit player chases).
    /// - Units in `UnitPosture::Engage` with no active pursuit automatically lock onto visible
    ///   wartime hostiles entering engagement distance (and slightly wider when idle on station).
    fn update_posture_engagements(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot) {
        let me = self.live_player();
        // 1. Leash check on existing auto-latched pursuits.
        for f in &mut self.fleets {
            if f.pursue.is_some() {
                if let Some((ol, oo)) = f.auto_pursue_origin {
                    let over_leash = !f.in_combat && great_circle_km(f.lat, f.lon, ol, oo) > FLEET_AUTO_LEASH_KM;
                    if f.posture == UnitPosture::Hold || over_leash {
                        f.pursue = None;
                        f.auto_pursue_origin = None;
                        f.waypoints.clear();
                    }
                }
            }
        }
        for a in &mut self.armies {
            if a.pursue.is_some() {
                if let Some((ol, oo)) = a.auto_pursue_origin {
                    let over_leash = !a.in_combat && great_circle_km(a.lat, a.lon, ol, oo) > ARMY_AUTO_LEASH_KM;
                    if a.posture == UnitPosture::Hold || over_leash {
                        a.pursue = None;
                        a.pursue_overland = false;
                        a.auto_pursue_origin = None;
                        a.waypoints.clear();
                    }
                }
            }
        }

        // 2. Auto-latch fleets in `Engage` posture onto visible wartime hostiles within engagement range.
        let n_pol = self.polities.len().min(MAX_POLITIES);
        let mut war_mask = [0u64; MAX_POLITIES];
        let mut any_war = false;
        for a in 0..n_pol {
            let mut wm = 0u64;
            for b in 0..n_pol {
                if self.are_at_war(a, b) {
                    wm |= 1u64 << b;
                }
            }
            war_mask[a] = wm;
            if wm != 0 {
                any_war = true;
            }
        }
        if !any_war {
            return;
        }
        let fleet_u: Vec<Vec3> = self.fleets.iter().map(|f| latlon_to_unit(f.lat, f.lon)).collect();
        let army_u: Vec<Vec3> = self.armies.iter().map(|a| latlon_to_unit(a.lat, a.lon)).collect();
        let city_u: Vec<(usize, Vec3, (f32, f32))> = self
            .cities
            .iter()
            .filter(|c| c.owner < n_pol && war_mask[c.owner] != 0)
            .map(|c| (c.owner, latlon_to_unit(c.lat, c.lon), (c.lat, c.lon)))
            .collect();
        let cos_capture = (CAPTURE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_army_eng = (ARMY_ENGAGE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_fleet_eng = (FLEET_ENGAGE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_fleet_idle = (FLEET_ENGAGE_KM * 1.35 / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_convoy_eng = (CONVOY_INTERCEPT_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_convoy_idle = (CONVOY_INTERCEPT_KM * 1.40 / crate::continuum::EARTH_RADIUS_KM).cos();

        let fleet_cands: Vec<(u32, usize, (f32, f32), Vec3, bool)> = self
            .fleets
            .iter()
            .enumerate()
            .filter(|(_, f)| f.posture == UnitPosture::Engage && f.pursue.is_none() && f.owner < n_pol && war_mask[f.owner] != 0)
            .map(|(i, f)| (f.id, f.owner, (f.lat, f.lon), fleet_u[i], f.waypoints.is_empty()))
            .collect();
        let mut fleet_latches: Vec<(u32, PursuitTarget, (f32, f32))> = Vec::new();
        for (fid, owner, pos, pos_u, idle) in fleet_cands {
            let wm = war_mask[owner];
            let mine = me == Some(owner);
            let cos_f = if idle { cos_fleet_idle } else { cos_fleet_eng };
            let cos_c = if idle { cos_convoy_idle } else { cos_convoy_eng };
            let mut best: Option<(PursuitTarget, f32)> = None;
            for (ei, ef) in self.fleets.iter().enumerate() {
                if ef.owner >= n_pol || (wm & (1u64 << ef.owner)) == 0 {
                    continue;
                }
                let dot = pos_u.dot(fleet_u[ei]);
                if dot < cos_f {
                    continue;
                }
                let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                let seen = if mine {
                    self.is_visible_to_player(ef.lat, ef.lon)
                } else {
                    self.polity_sees_point(snap, owner, ef.lat, ef.lon)
                };
                if seen && best.map_or(true, |b| d < b.1) {
                    best = Some((PursuitTarget::Fleet(ef.id), d));
                }
            }
            for (ei, ea) in self.armies.iter().enumerate() {
                if !ea.embarked || ea.owner >= n_pol || (wm & (1u64 << ea.owner)) == 0 {
                    continue;
                }
                let dot = pos_u.dot(army_u[ei]);
                if dot < cos_c {
                    continue;
                }
                let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                let seen = if mine {
                    self.is_visible_to_player(ea.lat, ea.lon)
                } else {
                    self.polity_sees_point(snap, owner, ea.lat, ea.lon)
                };
                let score = d - 25.0;
                if seen && best.map_or(true, |b| score < b.1) {
                    best = Some((PursuitTarget::Army(ea.id), score));
                }
            }
            if let Some((quarry, _)) = best {
                fleet_latches.push((fid, quarry, pos));
            }
        }
        for (fid, quarry, origin) in fleet_latches {
            self.set_pursuit_inner(PursuitTarget::Fleet(fid), Some(quarry), false, Some(origin), 0.0);
        }

        // 3. Auto-latch land armies in `Engage` posture onto visible wartime enemy armies inside engagement distance
        // (never pull an army off an active city/port siege or a pending rally-merge).
        let army_cands: Vec<(u32, usize, (f32, f32), Vec3, bool)> = self
            .armies
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                a.posture == UnitPosture::Engage
                    && a.pursue.is_none()
                    && !a.is_routing()
                    && !a.is_mustering()
                    && !a.embarked
                    && a.landing_penalty_days <= 0.0
                    && a.merge_into.is_none()
                    && a.owner < n_pol
                    && war_mask[a.owner] != 0
            })
            .map(|(i, a)| (a.id, a.owner, (a.lat, a.lon), army_u[i], a.is_fording()))
            .collect();
        let war_land_targets: Vec<usize> = (0..self.armies.len())
            .filter(|&i| !self.armies[i].embarked && self.armies[i].owner < n_pol && war_mask[self.armies[i].owner] != 0)
            .collect();
        let mut army_latches: Vec<(u32, PursuitTarget, (f32, f32))> = Vec::new();
        for (aid, owner, pos, pos_u, fording) in army_cands {
            let wm = war_mask[owner];
            let besieging = !fording
                && city_u.iter().any(|&(co, cu, cll)| {
                    (wm & (1u64 << co)) != 0
                        && pos_u.dot(cu) > cos_capture
                        && !world.has_river_crossing_at_least(pos, cll, 1)
                });
            if besieging {
                continue;
            }
            let mine = me == Some(owner);
            let mut best: Option<(PursuitTarget, f32)> = None;
            for &ei in &war_land_targets {
                let ea = &self.armies[ei];
                if (wm & (1u64 << ea.owner)) == 0 {
                    continue;
                }
                let dot = pos_u.dot(army_u[ei]);
                if dot < cos_army_eng {
                    continue;
                }
                let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                let seen = if mine {
                    self.is_visible_to_player(ea.lat, ea.lon)
                } else {
                    self.polity_sees_point(snap, owner, ea.lat, ea.lon)
                };
                if seen && best.map_or(true, |b| d < b.1) {
                    best = Some((PursuitTarget::Army(ea.id), d));
                }
            }
            if let Some((quarry, _)) = best {
                army_latches.push((aid, quarry, pos));
            }
        }
        for (aid, quarry, origin) in army_latches {
            self.set_pursuit_inner(PursuitTarget::Army(aid), Some(quarry), true, Some(origin), 0.0);
        }
    }

    /// Steer every pursuer toward a fog-honest lead-intercept of its quarry:
    /// - Inside close-range clear-water / clear-land arcs, updates steering every tick without A* lag.
    /// - At longer range or around coastlines/mountains, adapts A* repath cadence to unit speed.
    /// - Drops the chase cleanly when the quarry is gone, changes element, or slips out of
    ///   live vision (symmetric for both player and AI!), heading on to its last known position.
    fn update_pursuits(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, dt: f32) {
        // (pursuer, owner, name, quarry, overland, auto_origin, embarked, cooldown, route end, position)
        type Job = (
            PursuitTarget,
            usize,
            String,
            PursuitTarget,
            bool,
            Option<(f32, f32)>,
            bool,
            f32,
            Option<(f32, f32)>,
            (f32, f32),
        );
        let mut jobs: Vec<Job> = Vec::new();
        for a in self.armies.iter_mut() {
            if let Some(t) = a.pursue {
                a.pursue_repath_cd -= dt;
                let end = a.waypoints.last().map(|w| (w.0, w.1));
                jobs.push((
                    PursuitTarget::Army(a.id),
                    a.owner,
                    a.name.clone(),
                    t,
                    a.pursue_overland,
                    a.auto_pursue_origin,
                    a.embarked,
                    a.pursue_repath_cd,
                    end,
                    (a.lat, a.lon),
                ));
            }
        }
        for f in self.fleets.iter_mut() {
            if let Some(t) = f.pursue {
                f.pursue_repath_cd -= dt;
                let end = f.waypoints.last().copied();
                jobs.push((
                    PursuitTarget::Fleet(f.id),
                    f.owner,
                    f.name.clone(),
                    t,
                    false,
                    f.auto_pursue_origin,
                    true,
                    f.pursue_repath_cd,
                    end,
                    (f.lat, f.lon),
                ));
            }
        }
        for s in self.scouts.iter_mut() {
            if let Some(t) = s.pursue {
                s.pursue_repath_cd -= dt;
                let end = s.waypoints.last().map(|w| (w.0, w.1));
                jobs.push((
                    PursuitTarget::Scout(s.id),
                    s.owner,
                    s.name.clone(),
                    t,
                    s.pursue_overland,
                    None,
                    s.embarked,
                    s.pursue_repath_cd,
                    end,
                    (s.lat, s.lon),
                ));
            }
        }
        if jobs.is_empty() {
            return;
        }
        let me = self.live_player();
        for (unit, owner, name, quarry, overland, auto_origin, unit_emb, cd, end, pos) in jobs {
            let info = self.target_info(quarry).map(|(_, la, lo, n, emb)| (la, lo, n.to_string(), emb));
            let mine = me == Some(owner);
            let Some((la, lo, tname, emb)) = info else {
                self.set_pursuit(unit, None, false);
                continue;
            };
            let element_ok = match (unit, quarry) {
                (PursuitTarget::Fleet(_), PursuitTarget::Fleet(_)) => true,
                (PursuitTarget::Fleet(_), _) => emb,
                (PursuitTarget::Army(_), _) => !emb,
                (PursuitTarget::Scout(_), _) => !overland || !emb,
            };
            if !element_ok {
                self.set_pursuit(unit, None, false);
                if mine && auto_origin.is_none() {
                    let why = if emb { "put to sea" } else { "reached shore" };
                    self.push_log(Some(owner), format!("{tname} {why}; {name} breaks off the pursuit."));
                }
                continue;
            }
            if mine && !self.is_visible_to_player(la, lo) {
                // Head for where the quarry was last seen (the live contact
                // still holds the previous tick's sighting), not where it is.
                let (gl, go) = self
                    .intel
                    .iter()
                    .find(|c| c.live_visible && c.entity_id == quarry_id(quarry))
                    .map_or((la, lo), |c| (c.lat, c.lon));
                let _ = self.order_unit(world, snap, unit, gl, go, overland);
                self.set_pursuit(unit, None, false);
                self.push_log(Some(owner), format!("{name} lost sight of {tname}; heading to last known position."));
                continue;
            }
            if !mine && !self.polity_sees_point(snap, owner, la, lo) {
                // Symmetric fog: AI pursuers also lose lock when their quarry escapes into the mist.
                self.set_pursuit(unit, None, false);
                continue;
            }

            let dist = great_circle_km(pos.0, pos.1, la, lo);
            let vp = self.pursuer_effective_speed(unit);
            let qv = self.unit_velocity(quarry);
            let is_sea_chase = matches!(unit, PursuitTarget::Fleet(_)) || (matches!(unit, PursuitTarget::Scout(_)) && unit_emb && emb);
            let aim = compute_intercept_point(world, self.era, pos, vp, (la, lo), qv, is_sea_chase);
            let on_top_stationary = dist < 20.0 && qv.0 < 5.0;

            // Close-range direct clear-arc steering: track smoothly every tick without A* lag.
            match unit {
                PursuitTarget::Fleet(fid) => {
                    let direct_range = FLEET_DIRECT_STEER_KM.max(vp * 1.1);
                    if dist <= direct_range && !on_top_stationary {
                        let direct = if sea_arc_clear(world, self.era, pos, aim) {
                            Some(aim)
                        } else if sea_arc_clear(world, self.era, pos, (la, lo)) {
                            Some((la, lo))
                        } else {
                            None
                        };
                        if let Some(pt) = direct {
                            let next_cd = self.adaptive_repath_days(unit, quarry);
                            if let Some(f) = self.fleets.iter_mut().find(|f| f.id == fid) {
                                f.waypoints.clear();
                                f.waypoints.push(pt);
                                f.pursue_repath_cd = next_cd;
                            }
                            continue;
                        }
                    }
                }
                PursuitTarget::Army(aid) if !unit_emb => {
                    if dist <= ARMY_DIRECT_STEER_KM && !on_top_stationary {
                        let direct = if land_arc_clear(world, self.era, pos, aim) {
                            Some(aim)
                        } else if land_arc_clear(world, self.era, pos, (la, lo)) {
                            Some((la, lo))
                        } else {
                            None
                        };
                        if let Some(pt) = direct {
                            let next_cd = self.adaptive_repath_days(unit, quarry);
                            if let Some(a) = self.armies.iter_mut().find(|a| a.id == aid) {
                                a.waypoints.clear();
                                a.waypoints.push((pt.0, pt.1, false));
                                a.pursue_repath_cd = next_cd;
                            }
                            continue;
                        }
                    }
                }
                _ => {}
            }

            if cd > 0.0 {
                continue;
            }
            let drift_thresh = PURSUIT_REPATH_KM.min((dist * 0.25).max(30.0));
            let drifted = end.map_or(true, |(el, eo)| great_circle_km(el, eo, aim.0, aim.1) > drift_thresh);
            if drifted && !on_top_stationary {
                let res = self
                    .order_unit(world, snap, unit, aim.0, aim.1, overland)
                    .or_else(|_| self.order_unit(world, snap, unit, la, lo, overland));
                if res.is_err() && !mine {
                    self.set_pursuit(unit, None, false);
                    continue;
                }
            }
            let next_cd = self.adaptive_repath_days(unit, quarry);
            self.set_pursuit_inner(unit, Some(quarry), overland, auto_origin, next_cd);
        }
    }

    /// Internal pursuit / merge auto-repathing: updates waypoints without
    /// checking or resetting the unit's command cooldown.
    fn order_unit(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        unit: PursuitTarget,
        lat: f32,
        lon: f32,
        overland: bool,
    ) -> Result<(), String> {
        match unit {
            PursuitTarget::Army(id) => {
                let is_ai = self
                    .army(id)
                    .and_then(|a| self.polities.get(a.owner))
                    .is_some_and(|p| !p.is_player);
                if is_ai {
                    self.ai_order_army_inner(world, snap, id, lat, lon, false, None)
                } else {
                    self.order_army_inner(world, id, lat, lon, overland, false)
                }
            }
            PursuitTarget::Fleet(id) => self.order_fleet_inner(world, id, lat, lon, false),
            PursuitTarget::Scout(id) => self.order_scout_inner(world, id, lat, lon, overland, false),
        }
    }

    /// AI reconnaissance: a solvent realm keeps one scout detachment probing
    /// the nearest rival cities.
    fn ai_scouting(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        pid: usize,
        sight_cache_opt: Option<&PolitySightCache>,
    ) {
        if self.sim_days < AI_CALM_DAYS as f64 {
            return;
        }
        let mine: Vec<(u32, f32, f32, bool)> = self
            .scouts
            .iter()
            .filter(|s| s.owner == pid)
            .map(|s| (s.id, s.lat, s.lon, s.waypoints.is_empty() && s.pursue.is_none()))
            .collect();
        if mine.is_empty() {
            let (treasury, net) = (self.polities[pid].treasury, self.polities[pid].net_income);
            // At most one fresh detachment per ~90 days (lost scouts are not rebought at once).
            let quota = 1 + (self.sim_days / 90.0) as u32;
            if self.polities[pid].scouts_raised < quota && treasury > SCOUT_COST + 30.0 && net > 0.30 && self.rand() < 0.3 {
                if let Some((cl, co)) = self.cities.iter().find(|c| c.owner == pid && c.is_capital).map(|c| (c.lat, c.lon)) {
                    let _ = self.try_raise_scout(world, snap, pid, cl, co);
                }
            }
            return;
        }
        if !mine.iter().any(|m| m.3) {
            return;
        }
        let owned_sc;
        let sight_cache = match sight_cache_opt {
            Some(sc) => sc,
            None => {
                owned_sc = self.build_sight_cache(pid);
                &owned_sc
            }
        };
        let cos_140 = (140.0 / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_1600 = (1600.0 / crate::continuum::EARTH_RADIUS_KM).cos();
        let my_port_comps: Vec<u32> = self
            .cities
            .iter()
            .filter(|c| c.owner == pid && !c.is_under_construction() && c.is_port())
            .map(|c| {
                let (px, py) = world.latlon_to_px(c.lat, c.lon);
                world.land_component(px, py, self.era)
            })
            .collect();
        for (id, sl, so, idle) in mine {
            if !idle {
                continue;
            }
            if self.scout(id).is_some_and(|s| s.order_cooldown > 0.0) {
                continue;
            }
            let su = latlon_to_unit(sl, so);
            let (sx, sy) = world.latlon_to_px(sl, so);
            let scomp = world.land_component(sx, sy, self.era);
            let can_embark = my_port_comps.contains(&scomp);
            // Prioritize scouting enemy cities we are at war with (and unscouted ones first!),
            // falling back to high-friction neighbors when at peace.
            let mut cands: Vec<(f32, f32, f32)> = self
                .cities
                .iter()
                .filter(|c| !self.is_friendly(pid, c.owner))
                .filter_map(|c| {
                    let cu = latlon_to_unit(c.lat, c.lon);
                    let dot = su.dot(cu);
                    if dot <= cos_1600 || dot >= cos_140 {
                        return None;
                    }
                    if !can_embark {
                        let (cx, cy) = world.latlon_to_px(c.lat, c.lon);
                        if world.land_component(cx, cy, self.era) != scomp {
                            return None;
                        }
                    }
                    let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                    let war_bonus = if self.are_at_war(pid, c.owner) { -450.0 } else { 0.0 };
                    let fog_bonus = if !self.sight_cache_sees(&sight_cache, snap, c.lat, c.lon) {
                        -220.0
                    } else {
                        0.0
                    };
                    let fr_bonus = -self.border_friction(pid, c.owner) * 4.0;
                    Some((c.lat, c.lon, d + war_bonus + fog_bonus + fr_bonus))
                })
                .collect();
            if cands.is_empty() {
                continue;
            }
            cands.sort_by(|a, b| a.2.total_cmp(&b.2));
            let k = ((self.rand() * cands.len().min(3) as f32) as usize).min(cands.len() - 1);
            let (cl, co, _) = cands[k];
            // Watch from a 195 km standoff (inside 320 km scout sight, clear of 95 km army catch radius).
            let (la, lo) = destination(cl, co, bearing(cl, co, sl, so), 195.0);
            let (la, lo) = world.nearest_land_near(la, lo, self.era, 2).unwrap_or((cl, co));
            let (tx, ty) = world.latlon_to_px(la, lo);
            let same_land = world.land_component(tx, ty, self.era) == scomp;
            let ordered = if same_land {
                self.order_scout_overland(world, id, la, lo)
                    .or_else(|_| self.order_scout(world, id, la, lo))
            } else {
                self.order_scout(world, id, la, lo)
            };
            if ordered.is_err() {
                if let Some(s) = self.scouts.iter_mut().find(|s| s.id == id) {
                    s.order_cooldown = s.order_cooldown.max(8.0);
                }
            }
        }
    }

    // ---- Simulation -------------------------------------------------------

    /// Advance the campaign by `sim_days` using the latest GPU snapshot.
    pub fn tick(&mut self, sim_days: f32, world: &ContinuumWorld, snapshot: &FieldSnapshot) {
        if sim_days <= 0.0 || self.awaiting_capital {
            return;
        }
        let dt = sim_days.min(2.0);
        let day_before = self.sim_days;
        self.sim_days += dt as f64;
        if self.lanes_dirty {
            self.rebuild_lanes(world);
        }
        self.move_units(world, snapshot, dt);
        self.move_scouts(world, dt);
        self.update_supply(world, snapshot, dt);
        let pulse_now = day_before.floor() != self.sim_days.floor();
        self.resolve_combat(world, snapshot, dt, pulse_now);
        self.update_entrenchment(dt);
        self.resolve_scout_contacts(snapshot, dt);
        self.resolve_captures(world, snapshot, dt);
        self.step_unrest(dt);
        self.step_morale(dt);
        self.step_construction(dt, world);
        self.step_army_musters(dt, snapshot);
        self.scan_player_threats(snapshot);
        self.economy(dt);
        self.step_research(dt);
        self.regrow_manpower(dt);
        for a in &mut self.armies {
            a.order_cooldown = (a.order_cooldown - dt).max(0.0);
        }
        for f in &mut self.fleets {
            f.order_cooldown = (f.order_cooldown - dt).max(0.0);
        }
        for s in &mut self.scouts {
            s.order_cooldown = (s.order_cooldown - dt).max(0.0);
        }
        for c in &mut self.cities {
            if !c.is_under_construction() && !c.shipyard_halted() {
                if let Some(h) = &mut c.harbour {
                    h.shipyard_cooldown = (h.shipyard_cooldown - dt).max(0.0);
                }
            }
        }
        self.run_ai(world, snapshot, dt);
        for p in &mut self.pulses {
            p.age += dt;
        }
        self.pulses.retain(|p| p.age < PULSE_DAYS);
        self.refresh_vision();
        self.update_pending_merges(world, snapshot, dt);
        self.update_posture_engagements(world, snapshot);
        self.update_pursuits(world, snapshot, dt);
        self.update_intel();
        let extra_humans: Vec<usize> = self
            .polities
            .iter()
            .enumerate()
            .filter(|&(i, p)| p.is_player && p.alive && self.live_player() != Some(i))
            .map(|(i, _)| i)
            .collect();
        for pid in extra_humans {
            self.refresh_polity_intel(snapshot, pid);
        }
        self.sync_peak_stats();
        let whole_days = (self.sim_days.floor() - day_before.floor()) as f32;
        if whole_days > 0.0 {
            self.step_supremacy(whole_days);
        }
        if self.sim_days as f32 >= self.history.next_sample_day {
            self.record_history_sample();
            let step = self.history.sample_interval_days.max(1.0);
            while self.history.next_sample_day <= self.sim_days as f32 {
                self.history.next_sample_day += step;
            }
        }
    }

    /// Advance armies marching under a `merge_into` rendezvous order: re-plot if
    /// the target army moves, and auto-merge as soon as both are on land within
    /// [`MERGE_RADIUS_KM`].
    fn update_pending_merges(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, dt: f32) {
        let pending: Vec<(u32, u32)> = self
            .armies
            .iter()
            .filter_map(|a| a.merge_into.map(|t| (a.id, t)))
            .collect();
        for (aid, tid) in pending {
            let Some(a) = self.army(aid).cloned() else { continue };
            let Some(t) = self.army(tid).cloned() else {
                if let Some(x) = self.armies.iter_mut().find(|x| x.id == aid) {
                    x.merge_into = None;
                }
                continue;
            };
            if a.owner != t.owner || aid == tid {
                if let Some(x) = self.armies.iter_mut().find(|x| x.id == aid) {
                    x.merge_into = None;
                }
                continue;
            }
            if !a.embarked && !t.embarked && great_circle_km(a.lat, a.lon, t.lat, t.lon) <= MERGE_RADIUS_KM {
                if t.men_k >= MAX_CORPS_MEN_K - 0.05 {
                    if let Some(x) = self.armies.iter_mut().find(|x| x.id == aid) {
                        x.merge_into = None;
                        x.waypoints.clear();
                    }
                    self.push_log(
                        Some(a.owner),
                        format!("{} reached {} (already at full {MAX_CORPS_MEN_K:.0}k cap).", a.name, t.name),
                    );
                } else {
                    let _ = self.merge_army(tid, aid);
                    if let Some(x) = self.armies.iter_mut().find(|x| x.id == aid) {
                        x.merge_into = None;
                        x.waypoints.clear();
                    }
                }
                continue;
            }
            let cd = a.merge_repath_cd - dt;
            if let Some(x) = self.armies.iter_mut().find(|x| x.id == aid) {
                x.merge_repath_cd = cd.max(0.0);
            }
            if cd <= 0.0 {
                let end = a.waypoints.last().map(|w| (w.0, w.1));
                let drifted = end.map_or(true, |(el, eo)| great_circle_km(el, eo, t.lat, t.lon) > PURSUIT_REPATH_KM);
                if drifted {
                    let is_ai = self.polities.get(a.owner).is_some_and(|p| !p.is_player);
                    let ok = if is_ai {
                        self.ai_order_army_inner(world, snap, aid, t.lat, t.lon, false, None).is_ok()
                    } else {
                        self.order_army_inner(world, aid, t.lat, t.lon, false, false).is_ok()
                    };
                    if ok {
                        if let Some(x) = self.armies.iter_mut().find(|x| x.id == aid) {
                            x.merge_into = Some(tid);
                            x.merge_repath_cd = PURSUIT_REPATH_DAYS;
                        }
                    } else if let Some(x) = self.armies.iter_mut().find(|x| x.id == aid) {
                        x.merge_into = None;
                    }
                } else if let Some(x) = self.armies.iter_mut().find(|x| x.id == aid) {
                    x.merge_repath_cd = PURSUIT_REPATH_DAYS;
                }
            }
        }
    }

    fn move_units(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, dt: f32) {
        let effects: Vec<PolityTechEffects> = (0..self.polities.len()).map(|i| self.polity_effects(i)).collect();
        let road_grid = if !self.roads.is_empty() && self.road_grid.len() == SIM_W * SIM_H {
            Some(self.road_grid.as_slice())
        } else {
            None
        };
        let port_sites: Vec<(usize, f32, f32)> = self
            .cities
            .iter()
            .filter(|c| !c.is_under_construction() && c.is_port())
            .map(|c| (c.owner, c.lat, c.lon))
            .collect();
        let n_pol = self.polities.len();
        // Pier-side embarkation gate for AI armies: precompute threat tables ONLY for AI
        // polities that currently have a land army within a few waypoints of embarking.
        let is_player: Vec<bool> = self.polities.iter().map(|p| p.is_player).collect();
        let mut embark_hostiles: Vec<Option<Vec<(f32, f32, f32)>>> = vec![None; n_pol];
        let mut embark_friends: Vec<Vec<(f32, f32, f32)>> = vec![Vec::new(); n_pol];
        let mut embark_blockaded: Vec<Vec<(f32, f32)>> = vec![Vec::new(); n_pol];
        for a in &self.armies {
            if a.owner < n_pol
                && !is_player[a.owner]
                && !a.embarked
                && embark_hostiles[a.owner].is_none()
                && a.waypoints.iter().take(4).any(|w| w.2)
            {
                let pid = a.owner;
                embark_hostiles[pid] = Some(self.ai_known_hostile_fleets(snap, pid));
                embark_friends[pid] = self
                    .fleets
                    .iter()
                    .filter(|f| self.is_friendly(pid, f.owner))
                    .map(|f| (f.lat, f.lon, f.strength))
                    .collect();
                embark_blockaded[pid] = self
                    .cities
                    .iter()
                    .filter(|c| self.is_friendly(pid, c.owner) && c.harbour.as_ref().is_some_and(|h| h.blockade >= 0.35))
                    .map(|c| (c.lat, c.lon))
                    .collect();
            }
        }
        // Split-borrow `cities` and `relations` directly so we avoid per-tick bridge /
        // diplomacy allocations; bridge checks only run on the rare steps that cross a river.
        let cities = &self.cities;
        let relations = &self.relations;
        let is_bridged_step = |owner: usize, clat: f32, clon: f32| -> bool {
            if let Some(g) = road_grid {
                let (x, y) = world.latlon_to_px(clat, clon);
                if g[y * SIM_W + x] != 0 {
                    return true;
                }
                for &(dx, dy) in &crate::continuum::RASTER_NEIGH[..4] {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= SIM_H as i32 {
                        continue;
                    }
                    let nx = (x as i32 + dx).rem_euclid(SIM_W as i32) as usize;
                    if g[ny as usize * SIM_W + nx] != 0 {
                        return true;
                    }
                }
            }
            cities.iter().any(|c| {
                !c.is_under_construction()
                    && (clat - c.lat).abs() <= CITY_BRIDGE_RAD
                    && (c.owner == owner
                        || relations
                            .get(owner)
                            .and_then(|row| row.get(c.owner))
                            .is_some_and(|r| r.state == DipState::Alliance))
                    && great_circle_km(clat, clon, c.lat, c.lon) <= CITY_BRIDGE_KM
            })
        };
        let mut landings: Vec<(usize, String, bool)> = Vec::new();
        for a in &mut self.armies {
            let start_pos = (a.lat, a.lon);
            if a.is_mustering() {
                a.waypoints.clear();
                a.pursue = None;
                a.auto_pursue_origin = None;
                a.merge_into = None;
                a.vel_km_per_day = 0.0;
                a.fording_days = 0.0;
                a.fording_rank = 0;
                continue;
            }
            if a.fording_days > 0.0 {
                a.fording_days = (a.fording_days - dt).max(0.0);
                if a.fording_days <= 0.0 {
                    a.fording_rank = 0;
                }
                a.entrenchment = 0.0;
            }
            if a.waypoints.is_empty() {
                a.vel_km_per_day = 0.0;
                if a.embarked || a.landing_penalty_days > 0.0 || a.fording_days > 0.0 {
                    a.entrenchment = 0.0;
                }
                continue;
            }
            if a.landing_penalty_days > 0.0 {
                a.landing_penalty_days = (a.landing_penalty_days - dt).max(0.0);
                a.vel_km_per_day = 0.0;
                a.entrenchment = 0.0;
                continue;
            }
            let mut budget_days = dt;
            let mut guard = 0;
            while budget_days > 1e-5 && !a.waypoints.is_empty() && guard < 64 {
                guard += 1;
                let (tl, to, sea) = a.waypoints[0];
                // Never step off a pier straight into a blockaded harbor or visible awaiting fleet.
                if !a.embarked && sea && a.owner < n_pol && !is_player[a.owner] {
                    let blockaded = embark_blockaded[a.owner]
                        .iter()
                        .any(|&(pl, po)| great_circle_km(a.lat, a.lon, pl, po) <= 95.0);
                    let fleet_danger = embark_hostiles[a.owner].as_ref().is_some_and(|hs| {
                        let hostile: f32 = hs
                            .iter()
                            .filter(|&&(fl, fo, _)| great_circle_km(tl, to, fl, fo) <= 420.0)
                            .map(|x| x.2)
                            .sum();
                        if hostile <= 15.0 {
                            return false;
                        }
                        let friendly: f32 = embark_friends[a.owner]
                            .iter()
                            .filter(|&&(fl, fo, _)| great_circle_km(tl, to, fl, fo) <= 360.0)
                            .map(|x| x.2)
                            .sum();
                        friendly < hostile * 1.35
                    });
                    if blockaded || fleet_danger {
                        a.waypoints.clear();
                        a.pursue = None;
                        a.auto_pursue_origin = None;
                        a.merge_into = None;
                        break;
                    }
                }
                let eff = effects.get(a.owner).copied().unwrap_or_else(PolityTechEffects::ancient_base);
                let speed = if sea {
                    let combat_mult = if a.in_combat { FLEET_COMBAT_SPEED_MULT } else { 1.0 };
                    eff.fleet_speed_km_per_day * crate::pathfind::CONVOY_SPEED_FACTOR * combat_mult
                } else {
                    let rbyte = road_grid.map_or(0, |g| {
                        let (x, y) = world.latlon_to_px(a.lat, a.lon);
                        g[y * SIM_W + x]
                    });
                    let (rmult, min_cond) = eff.road_profile.for_byte(rbyte);
                    let cond = world.land_cond_at(a.lat, a.lon).max(0.05).max(min_cond);
                    let combat_mult = if a.in_combat && !a.is_routing() { ARMY_COMBAT_SPEED_MULT } else { 1.0 };
                    let ford_mult = if a.fording_days > 0.0 { FORDING_SPEED_MULT } else { 1.0 };
                    eff.army_speed_km_per_day
                        * (0.35 + 0.65 * cond)
                        * a.supply.speed_mult()
                        * rmult
                        * combat_mult
                        * ford_mult
                };
                let km = speed * budget_days;
                let dist = great_circle_km(a.lat, a.lon, tl, to);
                let prev_pos = (a.lat, a.lon);
                a.embarked = sea;
                let ((la, lo), reached) = step_toward(prev_pos, (tl, to), km);
                a.lat = la;
                a.lon = lo;
                let mut hit_ford = false;
                if !sea {
                    if let Some((rank, clat, clon)) = world.river_crossing(prev_pos, (la, lo)) {
                        if !is_bridged_step(a.owner, clat, clon) {
                            let dur = crate::continuum::base_fording_days(rank) * eff.fording_time_mult;
                            if dur > 0.0 {
                                a.fording_days = a.fording_days.max(dur);
                                a.fording_rank = a.fording_rank.max(rank);
                                a.entrenchment = 0.0;
                                hit_ford = true;
                            }
                        }
                    }
                } else if a.fording_days > 0.0 {
                    a.fording_days = 0.0;
                    a.fording_rank = 0;
                }
                if !reached {
                    break;
                }
                budget_days -= dist / speed.max(1e-3);
                a.waypoints.remove(0);
                if hit_ford {
                    break;
                }
                let next_sea = a.waypoints.first().map(|w| w.2);
                if sea && next_sea != Some(true) {
                    // Disembark.
                    a.embarked = false;
                    let at_port = port_sites
                        .iter()
                        .any(|&(o, pl, po)| o == a.owner && great_circle_km(a.lat, a.lon, pl, po) < 60.0);
                    if !at_port {
                        a.landing_penalty_days = crate::pathfind::BEACH_LANDING_DAYS;
                    } else {
                        a.landing_penalty_days = crate::pathfind::PORT_LANDING_DAYS;
                    }
                    landings.push((a.owner, a.name.clone(), at_port));
                    break;
                }
            }
            let moved_km = great_circle_km(start_pos.0, start_pos.1, a.lat, a.lon);
            if moved_km > 0.5 && dt > 1e-4 {
                a.vel_km_per_day = moved_km / dt;
                a.vel_bearing = bearing(start_pos.0, start_pos.1, a.lat, a.lon);
            } else {
                a.vel_km_per_day = 0.0;
            }
            if moved_km > 1.0 || a.embarked || a.landing_penalty_days > 0.0 || a.fording_days > 0.0 {
                a.entrenchment = 0.0;
            }
        }
        for (owner, name, at_port) in landings {
            let txt = if at_port {
                format!("{} disembarks at a friendly port.", name)
            } else {
                format!("{} storms ashore on an open beach!", name)
            };
            self.push_log(Some(owner), txt);
        }
        for f in &mut self.fleets {
            let start_pos = (f.lat, f.lon);
            let eff = effects.get(f.owner).copied().unwrap_or_else(PolityTechEffects::ancient_base);
            let combat_mult = if f.in_combat { FLEET_COMBAT_SPEED_MULT } else { 1.0 };
            let mut budget_km = eff.fleet_speed_km_per_day * f.supply.speed_mult() * f.hull_speed_mult() * combat_mult * dt;
            while budget_km > 1e-3 && !f.waypoints.is_empty() {
                let (tl, to) = f.waypoints[0];
                let dist = great_circle_km(f.lat, f.lon, tl, to);
                let ((la, lo), reached) = step_toward((f.lat, f.lon), (tl, to), budget_km);
                f.lat = la;
                f.lon = lo;
                if !reached {
                    break;
                }
                budget_km -= dist;
                f.waypoints.remove(0);
            }
            let moved_km = great_circle_km(start_pos.0, start_pos.1, f.lat, f.lon);
            if moved_km > 0.5 && dt > 1e-4 {
                f.vel_km_per_day = moved_km / dt;
                f.vel_bearing = bearing(start_pos.0, start_pos.1, f.lat, f.lon);
            } else {
                f.vel_km_per_day = 0.0;
            }
        }
    }

    /// Territory-backed land supply for `owner` at `(lat, lon)`.
    ///
    /// Armies project their own local influence bubble onto the GPU field; reading
    /// only `snap.sample_land(lat, lon)` would let an isolated army self-supply
    /// indefinitely even after losing every city. Beyond `220 km` from any friendly
    /// City or Port we therefore bound supply by a `200 km` ring outside the army's
    /// own peak and by distance to the nearest friendly City or Port.
    pub fn land_supply_at(&self, snap: &FieldSnapshot, owner: usize, lat: f32, lon: f32) -> f32 {
        let n = self.polities.len().min(MAX_POLITIES);
        let mut fmask = 0u64;
        for p in 0..n {
            if self.is_friendly(owner, p) {
                fmask |= 1u64 << p;
            }
        }
        let friendly_land = |la: f32, lo: f32| -> f32 {
            let f = snap.sample_land(la, lo);
            let mut sum = 0.0f32;
            for (p, v) in f.iter() {
                if p < n && (fmask & (1u64 << p)) != 0 {
                    sum += v;
                }
            }
            sum
        };
        let local = friendly_land(lat, lon);
        let pos_u = latlon_to_unit(lat, lon);
        let cos_220 = (220.0 / crate::continuum::EARTH_RADIUS_KM).cos();
        let mut max_dot = -2.0f32;
        for c in &self.cities {
            if c.owner < n && (fmask & (1u64 << c.owner)) != 0 {
                let d = pos_u.dot(latlon_to_unit(c.lat, c.lon));
                if d >= cos_220 {
                    return local;
                }
                if d > max_dot {
                    max_dot = d;
                }
            }
        }
        if max_dot < -1.5 {
            return 0.0;
        }
        let d_anchor = max_dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
        if d_anchor <= 220.0 {
            return local;
        }
        // Sample 6 points on a 200 km ring (outside army_source's ~70 km core)
        // so supply must flow from friendly/allied territory behind the army.
        let r_rad = 200.0 / crate::continuum::EARTH_RADIUS_KM;
        let cos_lat = lat.cos().max(0.15);
        let mut ring_max = 0.0f32;
        for k in 0..6 {
            let ang = k as f32 * std::f32::consts::TAU / 6.0;
            let rlat = (lat + r_rad * ang.sin()).clamp(-1.55, 1.55);
            let rlon = lon + r_rad * ang.cos() / cos_lat;
            ring_max = ring_max.max(friendly_land(rlat, rlon));
        }
        let anchor_cap = (1.0 - ((d_anchor - 450.0) / 550.0).clamp(0.0, 1.0)).max(0.0);
        local.min(ring_max * 1.15) * anchor_cap
    }

    fn update_supply(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, dt: f32) {
        let n = self.polities.len().min(MAX_POLITIES);
        let mut friend_mask = [0u64; MAX_POLITIES];
        let mut war_mask = [0u64; MAX_POLITIES];
        for a in 0..n {
            let mut fm = 0u64;
            let mut wm = 0u64;
            for b in 0..n {
                if self.is_friendly(a, b) {
                    fm |= 1u64 << b;
                }
                if self.are_at_war(a, b) {
                    wm |= 1u64 << b;
                }
            }
            friend_mask[a] = fm;
            war_mask[a] = wm;
        }

        // Bucket cities, operational ports, and depots by owner into flat slices so
        // every army/fleet checks only its own (and allied) sites via unit-vector dot products.
        let mut city_cnt = [0usize; MAX_POLITIES];
        let mut port_cnt = [0usize; MAX_POLITIES];
        let mut depot_cnt = [0usize; MAX_POLITIES];
        for c in &self.cities {
            if c.owner < n {
                city_cnt[c.owner] += 1;
                if !c.is_under_construction() {
                    if c.harbour.is_some() {
                        port_cnt[c.owner] += 1;
                    }
                    if c.has_building(CityBuilding::Depot) {
                        depot_cnt[c.owner] += 1;
                    }
                }
            }
        }
        let make_offsets = |cnt: &[usize; MAX_POLITIES]| -> [usize; MAX_POLITIES + 1] {
            let mut off = [0usize; MAX_POLITIES + 1];
            for i in 0..n {
                off[i + 1] = off[i] + cnt[i];
            }
            off
        };
        let city_off = make_offsets(&city_cnt);
        let port_off = make_offsets(&port_cnt);
        let depot_off = make_offsets(&depot_cnt);

        let mut city_u = vec![Vec3::ZERO; city_off[n]];
        // (water_u, city_lat, city_lon, has_drydock, blockade, sea_component)
        let mut port_u: Vec<(Vec3, f32, f32, bool, f32, u32)> = vec![(Vec3::ZERO, 0.0, 0.0, false, 0.0, 0); port_off[n]];
        let mut depot_u = vec![Vec3::ZERO; depot_off[n]];
        let mut cw = city_off;
        let mut pw = port_off;
        let mut dw = depot_off;
        for c in &self.cities {
            let o = c.owner;
            if o >= n {
                continue;
            }
            let u = latlon_to_unit(c.lat, c.lon);
            city_u[cw[o]] = u;
            cw[o] += 1;
            if !c.is_under_construction() {
                if let Some(h) = &c.harbour {
                    let (wx, wy) = world.latlon_to_px(h.water_lat, h.water_lon);
                    let scomp = world.sea_component(wx, wy, self.era);
                    port_u[pw[o]] = (
                        latlon_to_unit(h.water_lat, h.water_lon),
                        c.lat,
                        c.lon,
                        c.has_building(CityBuilding::Drydock),
                        h.blockade.clamp(0.0, 1.0),
                        scomp,
                    );
                    pw[o] += 1;
                }
                if c.has_building(CityBuilding::Depot) {
                    depot_u[dw[o]] = u;
                    dw[o] += 1;
                }
            }
        }

        let cos_220 = (220.0 / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_1500 = (1500.0 / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_fleet_cover = (BEACHHEAD_FLEET_COVER_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_depot = (DEPOT_REINFORCE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_refit = (FLEET_REFIT_KM / crate::continuum::EARTH_RADIUS_KM).cos();

        let friendly_land = |fmask: u64, la: f32, lo: f32| -> f32 {
            let f = snap.sample_land(la, lo);
            let mut sum = 0.0f32;
            for (p, v) in f.iter() {
                if p < n && (fmask & (1u64 << p)) != 0 {
                    sum += v;
                }
            }
            sum
        };
        let sea_for_mask = |mask: u64, la: f32, lo: f32| -> f32 {
            let s = snap.sample_sea(la, lo);
            let mut sum = 0.0f32;
            for (p, v) in s.iter() {
                if p < n && (mask & (1u64 << p)) != 0 {
                    sum += v;
                }
            }
            sum
        };
        let port_reach = |fmask: u64, pos_u: Vec3| -> f32 {
            let mut max_dot = cos_1500;
            let mut found = false;
            let mut m = fmask;
            while m != 0 {
                let p = m.trailing_zeros() as usize;
                m &= m - 1;
                for &(wu, ..) in &port_u[port_off[p]..port_off[p + 1]] {
                    let dot = pos_u.dot(wu);
                    if dot >= max_dot {
                        max_dot = dot;
                        found = true;
                    }
                }
            }
            if !found {
                return 0.0;
            }
            let d = max_dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
            (1.0 - d / 1500.0).clamp(0.0, 1.0) * 0.5
        };

        let mut effects = [PolityTechEffects::ancient_base(); MAX_POLITIES];
        for (i, eff) in effects.iter_mut().enumerate().take(n) {
            *eff = self.polities[i].tech.effects();
        }
        let mut treasury = [0.0f32; MAX_POLITIES];
        for (i, tr) in treasury.iter_mut().enumerate().take(n) {
            *tr = self.polities[i].treasury;
        }

        let mut dead = [0.0f32; MAX_POLITIES];

        // Update fleets first so disembarked coastal armies see each squadron's
        // current supply state when checking offshore beachhead cover.
        let mut fleet_drafts: Vec<(usize, usize, f32, f32, f32)> = Vec::new();
        // (owner, unit_vec, strength_0_1, is_supplied_or_strained, sea_component)
        let mut fleet_cover_list: Vec<(usize, Vec3, f32, bool, u32)> = Vec::with_capacity(self.fleets.len());
        for (k, f) in self.fleets.iter_mut().enumerate() {
            let o = f.owner.min(n.saturating_sub(1));
            let fmask = if n > 0 { friend_mask[o] } else { 0 };
            let fu = latlon_to_unit(f.lat, f.lon);
            let level = sea_for_mask(fmask, f.lat, f.lon) + port_reach(fmask, fu);
            f.supply = SupplyStatus::from_level(level);
            let paid = f.owner < n && treasury[f.owner] > 0.0;
            let lost = match f.supply {
                SupplyStatus::Supplied(_) => {
                    if paid && !f.in_combat && f.strength < 100.0 && f.owner < n {
                        let mut best_dot = cos_refit;
                        let mut best_dock: Option<(f32, f32, bool)> = None;
                        for &(wu, cl, co, drydock, ..) in &port_u[port_off[f.owner]..port_off[f.owner + 1]] {
                            let dot = fu.dot(wu);
                            if dot >= best_dot {
                                best_dot = dot;
                                best_dock = Some((cl, co, drydock));
                            }
                        }
                        if let Some((pl, po, drydock)) = best_dock {
                            let refit_rate = if drydock { 1.2 * 1.60 } else { 1.2 };
                            fleet_drafts.push((k, f.owner, pl, po, (refit_rate * dt).min(100.0 - f.strength)));
                        }
                    }
                    0.0
                }
                SupplyStatus::Strained(_) => 0.2 * dt,
                SupplyStatus::CutOff => 1.5 * dt,
            };
            let lost = lost.min(f.strength.max(0.0));
            f.strength -= lost;
            if f.owner < n {
                dead[f.owner] += FLEET_CREW_K * lost / 100.0;
            }
            if f.owner < n && f.strength > 5.0 {
                let (fx, fy) = world.latlon_to_px(f.lat, f.lon);
                let fcomp = world.sea_component(fx, fy, self.era);
                fleet_cover_list.push((
                    f.owner,
                    fu,
                    (f.strength / 100.0).clamp(0.0, 1.0),
                    !matches!(f.supply, SupplyStatus::CutOff),
                    fcomp,
                ));
            }
        }

        let mut army_drafts: Vec<(usize, usize, f32, f32, f32)> = Vec::new();
        for (k, a) in self.armies.iter_mut().enumerate() {
            let o = a.owner.min(n.saturating_sub(1));
            let fmask = if n > 0 { friend_mask[o] } else { 0 };
            let wmask = if n > 0 { war_mask[o] } else { 0 };
            let eff = if a.owner < n { effects[a.owner] } else { PolityTechEffects::ancient_base() };
            let au = latlon_to_unit(a.lat, a.lon);
            let (level, sea_supplied) = if a.embarked {
                (sea_for_mask(fmask, a.lat, a.lon).max(port_reach(fmask, au)), false)
            } else {
                let local = friendly_land(fmask, a.lat, a.lon);
                let mut max_dot = -2.0f32;
                let mut close = false;
                // Check own cities first so 90%+ of armies exit within a few dot products.
                for &cu in &city_u[city_off[o]..city_off[o + 1]] {
                    let d = au.dot(cu);
                    if d >= cos_220 {
                        close = true;
                        break;
                    }
                    if d > max_dot {
                        max_dot = d;
                    }
                }
                if !close {
                    let mut m = fmask & !(1u64 << o);
                    'allies: while m != 0 {
                        let p = m.trailing_zeros() as usize;
                        m &= m - 1;
                        for &cu in &city_u[city_off[p]..city_off[p + 1]] {
                            let d = au.dot(cu);
                            if d >= cos_220 {
                                close = true;
                                break 'allies;
                            }
                            if d > max_dot {
                                max_dot = d;
                            }
                        }
                    }
                }
                let land_level = if close {
                    local
                } else if max_dot < -1.5 {
                    0.0
                } else {
                    let d_anchor = max_dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                    if d_anchor <= 220.0 {
                        local
                    } else {
                        let r_rad = 200.0 / crate::continuum::EARTH_RADIUS_KM;
                        let cos_lat = a.lat.cos().max(0.15);
                        let mut ring_max = 0.0f32;
                        for step in 0..6 {
                            let ang = step as f32 * std::f32::consts::TAU / 6.0;
                            let rlat = (a.lat + r_rad * ang.sin()).clamp(-1.55, 1.55);
                            let rlon = a.lon + r_rad * ang.cos() / cos_lat;
                            ring_max = ring_max.max(friendly_land(fmask, rlat, rlon));
                        }
                        let anchor_cap = (1.0 - ((d_anchor - 450.0) / 550.0).clamp(0.0, 1.0)).max(0.0);
                        local.min(ring_max * 1.15) * anchor_cap
                    }
                };

                // Over-the-beach naval supply: when land supply is weak, a coastal army
                // can draw supply from friendly sea control backed by an operational
                // friendly/allied port in the same ocean within era sea reach.
                let mut naval_level = 0.0f32;
                if land_level < BEACHHEAD_SUPPLY_CAP && a.owner < n {
                    // Quick check that we or an ally own at least one operational port.
                    let mut has_port = false;
                    let mut pm = fmask;
                    while pm != 0 {
                        let p = pm.trailing_zeros() as usize;
                        pm &= pm - 1;
                        if port_off[p + 1] > port_off[p] {
                            has_port = true;
                            break;
                        }
                    }
                    if has_port {
                        if let Some((wl, wo)) = world.nearest_water_near(a.lat, a.lon, self.era, 5) {
                            let d_coast = great_circle_km(a.lat, a.lon, wl, wo);
                            if d_coast < BEACHHEAD_COAST_KM {
                                let coast_factor =
                                    (1.0 - ((d_coast - 80.0) / (BEACHHEAD_COAST_KM - 80.0)).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                                let wu = latlon_to_unit(wl, wo);
                                let (wx, wy) = world.latlon_to_px(wl, wo);
                                let beach_comp = world.sea_component(wx, wy, self.era);
                                let max_reach = eff.shipping_max_km.max(1200.0);
                                let reach_start = 0.75 * max_reach;
                                let reach_end = 1.25 * max_reach;
                                let mut port_factor = 0.0f32;
                                let mut pm = fmask;
                                while pm != 0 {
                                    let p = pm.trailing_zeros() as usize;
                                    pm &= pm - 1;
                                    for &(pwu, _, _, _, blockade, pcomp) in &port_u[port_off[p]..port_off[p + 1]] {
                                        if beach_comp != 0 && pcomp != beach_comp {
                                            continue;
                                        }
                                        let d_port = wu.dot(pwu).clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                                        if d_port < reach_end {
                                            let dist_f = 1.0 - ((d_port - reach_start) / (reach_end - reach_start)).clamp(0.0, 1.0);
                                            let cand = (dist_f * (1.0 - 0.75 * blockade)).clamp(0.0, 1.0);
                                            port_factor = port_factor.max(cand);
                                        }
                                    }
                                }
                                if port_factor > 0.0 {
                                    let f_sea = sea_for_mask(fmask, wl, wo);
                                    let h_sea = sea_for_mask(wmask, wl, wo);
                                    let mut friendly_fleet_str = 0.0f32;
                                    let mut hostile_fleet_str = 0.0f32;
                                    for &(fo, fu, fstr, fsup, fcomp) in &fleet_cover_list {
                                        if beach_comp != 0 && fcomp != 0 && fcomp != beach_comp {
                                            continue;
                                        }
                                        let dot = wu.dot(fu);
                                        if dot < cos_fleet_cover {
                                            continue;
                                        }
                                        let d_fl = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                                        let prox = (1.0 - ((d_fl - 180.0) / (BEACHHEAD_FLEET_COVER_KM - 180.0)).clamp(0.0, 1.0))
                                            .clamp(0.0, 1.0);
                                        let bit = 1u64 << fo;
                                        if (fmask & bit) != 0 && fsup {
                                            friendly_fleet_str += fstr * prox;
                                        } else if (wmask & bit) != 0 {
                                            hostile_fleet_str += fstr * prox;
                                        }
                                    }
                                    let sea_presence = f_sea.min(1.0);
                                    let contested_denom = (f_sea + h_sea).max(0.25);
                                    let field_control = (f_sea / contested_denom).clamp(0.0, 1.0);
                                    let net_fleet = friendly_fleet_str - 1.5 * hostile_fleet_str;
                                    let fleet_term = if net_fleet >= 0.0 {
                                        // Direct offshore fleet cover reinforces sea influence (e.g. against
                                        // an enemy port's passive harbour aura), gated on actual sea influence
                                        // reaching the beach so fleets behind peninsulas cannot project through land.
                                        0.45 * net_fleet * (f_sea / 0.25).clamp(0.0, 1.0)
                                    } else {
                                        0.65 * net_fleet
                                    };
                                    let control = (field_control * sea_presence.sqrt() + fleet_term).clamp(0.0, 1.0);
                                    naval_level = (BEACHHEAD_SUPPLY_CAP * port_factor * coast_factor * control).min(BEACHHEAD_SUPPLY_CAP);
                                }
                            }
                        }
                    }
                }
                let best = land_level.max(naval_level);
                (best, naval_level > land_level && naval_level >= STRAINED_LEVEL)
            };
            a.supply = SupplyStatus::from_level(level);
            a.sea_supplied = sea_supplied;
            a.reinforce_k_per_day = 0.0;
            let paid = a.owner < n && treasury[a.owner] > 0.0;
            let lost = match a.supply {
                SupplyStatus::Supplied(_) => {
                    let cap = a.target_men_k.clamp(ARMY_DISSOLVE_K, MAX_CORPS_MEN_K);
                    if paid && !a.in_combat && !a.embarked && !a.sea_supplied && !a.is_mustering() && a.men_k < cap {
                        let mut near_depot = false;
                        let mut m = fmask;
                        'depots: while m != 0 {
                            let p = m.trailing_zeros() as usize;
                            m &= m - 1;
                            for &du in &depot_u[depot_off[p]..depot_off[p + 1]] {
                                if au.dot(du) >= cos_depot {
                                    near_depot = true;
                                    break 'depots;
                                }
                            }
                        }
                        let depot_mult = if near_depot { 1.50 } else { 1.0 };
                        let want = (REINFORCE_K_PER_DAY * eff.reinforce_mult * depot_mult * dt).min(cap - a.men_k);
                        army_drafts.push((k, a.owner, a.lat, a.lon, want));
                    }
                    0.0
                }
                SupplyStatus::Strained(_) => 0.003 * a.men_k * dt,
                SupplyStatus::CutOff => (0.025 * a.men_k + 0.2) * dt,
            } * eff.attrition_mult;
            let lost = lost.min(a.men_k);
            a.men_k -= lost;
            if a.owner < n {
                dead[a.owner] += lost;
            }
            if !paid {
                a.men_k -= 0.005 * a.men_k * dt;
            }
        }

        if !army_drafts.is_empty() || !fleet_drafts.is_empty() {
            self.refresh_urban_levy_cache();
        }
        // Replacements are real levies drawn from the basin around the army: a
        // strained basin yields recruits slowly and a bled-dry one stalls
        // reinforcement until the army pulls back or the population recovers.
        let mut cells_buf: Vec<(usize, f32, f32)> = Vec::with_capacity(64);
        let mut rooms_buf: Vec<(usize, f32, f32)> = Vec::with_capacity(64);
        for (k, owner, lat, lon, want) in army_drafts {
            self.basin_cells_into(
                snap,
                owner,
                lat,
                lon,
                LEVY_RADIUS_KM,
                Some(&self.urban_levy_cache.0.grid),
                &[],
                &mut cells_buf,
            );
            let (mut avail, mut max_k) = (0.0f32, 0.0f32);
            for &(i, cap, share) in &cells_buf {
                let h = self.manpower_health.get(i).copied().unwrap_or(1.0);
                avail += cap * share * h;
                max_k += cap * share;
            }
            let health = if max_k > 1e-4 { (avail / max_k).clamp(0.0, 1.0) } else { 1.0 };
            let got = self.basin_flow_with_buf(&cells_buf, want * health, true, &mut rooms_buf);
            if let Some(a) = self.armies.get_mut(k) {
                a.men_k += got;
                a.reinforce_k_per_day = got / dt.max(1e-4);
            }
        }
        for (k, owner, pl, po, pts) in fleet_drafts {
            let want = FLEET_CREW_K * pts / 100.0;
            self.basin_cells_into(
                snap,
                owner,
                pl,
                po,
                SAILOR_RADIUS_KM,
                Some(&self.urban_levy_cache.0.grid),
                &[],
                &mut cells_buf,
            );
            let got = self.basin_flow_with_buf(&cells_buf, want, true, &mut rooms_buf);
            if let Some(f) = self.fleets.get_mut(k) {
                f.strength = (f.strength + 100.0 * got / FLEET_CREW_K).min(100.0);
            }
        }
        for (p, &d) in self.polities.iter_mut().zip(dead.iter()) {
            p.casualties_k += d;
        }
    }

    /// Advance field entrenchment for stationary land armies: supplied corps dig
    /// in over [`ENTRENCH_DAYS`], strained corps dig at half pace, combat wears
    /// earthworks slowly, and cut-off corps erode until resupplied.
    fn update_entrenchment(&mut self, dt: f32) {
        for a in &mut self.armies {
            if a.embarked
                || a.landing_penalty_days > 0.0
                || a.fording_days > 0.0
                || !a.waypoints.is_empty()
                || a.vel_km_per_day > 1.0
            {
                a.entrenchment = 0.0;
                continue;
            }
            if matches!(a.supply, SupplyStatus::CutOff) {
                a.entrenchment = (a.entrenchment - ENTRENCH_CUTOFF_DECAY_PER_DAY * dt).max(0.0);
            } else if a.in_combat {
                a.entrenchment = (a.entrenchment - ENTRENCH_COMBAT_DECAY_PER_DAY * dt).max(0.0);
            } else {
                let pace = match a.supply {
                    SupplyStatus::Supplied(_) => 1.0 / ENTRENCH_DAYS,
                    SupplyStatus::Strained(_) => 0.5 / ENTRENCH_DAYS,
                    SupplyStatus::CutOff => 0.0,
                };
                a.entrenchment = (a.entrenchment + pace * dt).min(1.0);
            }
        }
    }

    /// `(terrain_d, fort_bonus, home_mult)` at `(lat, lon)` for `owner`.
    fn defense_at_parts(&self, world: &ContinuumWorld, snap: &FieldSnapshot, owner: usize, lat: f32, lon: f32) -> (f32, f32, f32) {
        let mut terrain = 1.0 + 0.9 * world.ruggedness_at(lat, lon);
        if world.elev_at(lat, lon) > 1000.0 {
            terrain += 0.25;
        }
        // Size-, capital-, and Fortress/Bastion-scaled city fortification bonus within 115 km.
        let city_bonus = self
            .cities
            .iter()
            .filter(|c| c.owner == owner && !c.is_under_construction())
            .map(|c| {
                let dist = great_circle_km(lat, lon, c.lat, c.lon);
                if dist < 115.0 {
                    let prox = (1.0 - (dist / 115.0).powi(2)).clamp(0.4, 1.0);
                    let fort = match c.fort_level() {
                        2 => 1.15,
                        1 => 0.55,
                        _ => 0.0,
                    } + if c.has_building(CityBuilding::HarbourFort) { 0.30 } else { 0.0 };
                    (0.45 + 0.22 * c.size + if c.is_capital { 0.30 } else { 0.0 } + fort) * prox
                } else {
                    0.0
                }
            })
            .fold(0.0f32, f32::max);
        let fort_bonus = city_bonus;
        let home = self.land_supply_at(snap, owner, lat, lon).min(1.0);
        (terrain, fort_bonus, 1.0 + 0.35 * home)
    }

    #[allow(dead_code)]
    fn defense_at(&self, world: &ContinuumWorld, snap: &FieldSnapshot, owner: usize, lat: f32, lon: f32) -> f32 {
        let (terrain, fort, home_mult) = self.defense_at_parts(world, snap, owner, lat, lon);
        (terrain + fort) * home_mult
    }

    fn resolve_combat(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, dt: f32, pulse_now: bool) {
        let na = self.armies.len();
        let nf = self.fleets.len();
        let n_pol = self.polities.len().min(MAX_POLITIES);
        let mut war_mask = [0u64; MAX_POLITIES];
        let mut any_war = false;
        for a in 0..n_pol {
            let mut wm = 0u64;
            for b in 0..n_pol {
                if self.are_at_war(a, b) {
                    wm |= 1u64 << b;
                }
            }
            war_mask[a] = wm;
            if wm != 0 {
                any_war = true;
            }
        }
        if !any_war {
            for a in &mut self.armies {
                a.in_combat = false;
                a.combat_river_rank = 0;
            }
            for f in &mut self.fleets {
                f.in_combat = false;
            }
            return;
        }
        let at_war = |a: usize, b: usize| a < n_pol && b < n_pol && (war_mask[a] & (1u64 << b)) != 0;

        let mut army_dmg = vec![0.0f32; na];
        let mut fleet_dmg = vec![0.0f32; nf];
        // Sparse `(unit_idx, attacker_polity, dmg)` lists avoid allocating `na * 64` floats every tick.
        let mut army_dmg_by: Vec<(usize, usize, f32)> = Vec::new();
        let mut fleet_dmg_by: Vec<(usize, usize, f32)> = Vec::new();
        let add_dmg_by = |list: &mut Vec<(usize, usize, f32)>, idx: usize, att: usize, amt: f32| {
            if amt <= 0.0 || att >= n_pol {
                return;
            }
            if let Some(entry) = list.iter_mut().find(|e| e.0 == idx && e.1 == att) {
                entry.2 += amt;
            } else {
                list.push((idx, att, amt));
            }
        };
        let mut army_fight = vec![false; na];
        let mut army_combat_river = vec![0u8; na];
        let mut fleet_fight = vec![false; nf];
        let mut pulses = Vec::new();

        let mut effects = [PolityTechEffects::ancient_base(); MAX_POLITIES];
        for (i, eff) in effects.iter_mut().enumerate().take(n_pol) {
            if war_mask[i] != 0 {
                *eff = self.polities[i].tech.effects();
            }
        }
        let army_u: Vec<Vec3> = self.armies.iter().map(|a| latlon_to_unit(a.lat, a.lon)).collect();
        let fleet_u: Vec<Vec3> = self.fleets.iter().map(|f| latlon_to_unit(f.lat, f.lon)).collect();
        let cos_army_eng = (ARMY_ENGAGE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_fleet_eng = (FLEET_ENGAGE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_convoy = (CONVOY_INTERCEPT_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_capture = (CAPTURE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_battery = (HARBOUR_BATTERY_KM / crate::continuum::EARTH_RADIUS_KM).cos();

        // Bucket warring units by owner into compact L1-friendly slices so every combat/siege
        // loop touches ONLY owners linked by `war_mask` (~30x fewer pairs on 64-polity maps).
        let mut la_cnt = [0usize; MAX_POLITIES];
        let mut fl_cnt = [0usize; MAX_POLITIES];
        let mut emb_war_armies: Vec<(usize, usize, Vec3)> = Vec::new();
        for (i, a) in self.armies.iter().enumerate() {
            if a.owner < n_pol && war_mask[a.owner] != 0 {
                if a.embarked {
                    emb_war_armies.push((i, a.owner, army_u[i]));
                } else {
                    la_cnt[a.owner] += 1;
                }
            }
        }
        for f in &self.fleets {
            if f.owner < n_pol && war_mask[f.owner] != 0 {
                fl_cnt[f.owner] += 1;
            }
        }
        let make_off = |cnt: &[usize; MAX_POLITIES]| -> [usize; MAX_POLITIES + 1] {
            let mut off = [0usize; MAX_POLITIES + 1];
            for i in 0..n_pol {
                off[i + 1] = off[i] + cnt[i];
            }
            off
        };
        let la_off = make_off(&la_cnt);
        let fl_off = make_off(&fl_cnt);
        // (army_idx, unit_vec, is_routing)
        let mut la_buf = vec![(0usize, Vec3::ZERO, false); la_off[n_pol]];
        let mut fl_buf = vec![(0usize, Vec3::ZERO); fl_off[n_pol]];
        let mut lw = la_off;
        let mut fw = fl_off;
        for (i, a) in self.armies.iter().enumerate() {
            if !a.embarked && a.owner < n_pol && war_mask[a.owner] != 0 {
                la_buf[lw[a.owner]] = (i, army_u[i], a.is_routing());
                lw[a.owner] += 1;
            }
        }
        for (i, f) in self.fleets.iter().enumerate() {
            if f.owner < n_pol && war_mask[f.owner] != 0 {
                fl_buf[fw[f.owner]] = (i, fleet_u[i]);
                fw[f.owner] += 1;
            }
        }

        // Army vs army (on land): each corps splits its firepower across engaged
        // enemies in proportion to target manpower so splitting/merging corps
        // neither multiplies enemy DPS nor lets tiny remnants soak fire.
        let mut army_pairs: Vec<(usize, usize)> = Vec::new();
        let mut army_target_men = vec![0.0f32; na];
        for pa in 0..n_pol {
            let sa = &la_buf[la_off[pa]..la_off[pa + 1]];
            if sa.is_empty() {
                continue;
            }
            let mut wm = war_mask[pa] & (!0u64 << (pa + 1));
            while wm != 0 {
                let pb = wm.trailing_zeros() as usize;
                wm &= wm - 1;
                let sb = &la_buf[la_off[pb]..la_off[pb + 1]];
                if sb.is_empty() {
                    continue;
                }
                for &(i, ua, _) in sa {
                    for &(j, ub, _) in sb {
                        if ua.dot(ub) < cos_army_eng {
                            continue;
                        }
                        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                        army_pairs.push((lo, hi));
                        army_target_men[lo] += self.armies[hi].men_k.max(0.0);
                        army_target_men[hi] += self.armies[lo].men_k.max(0.0);
                    }
                }
            }
        }
        // Compute defense_at_parts lazily ONLY for armies actually in land combat.
        let mut defense_parts: Vec<Option<(f32, f32, f32)>> = if army_pairs.is_empty() {
            Vec::new()
        } else {
            vec![None; na]
        };
        for &(i, j) in &army_pairs {
            if defense_parts[i].is_none() {
                let a = &self.armies[i];
                defense_parts[i] = Some(self.defense_at_parts(world, snap, a.owner, a.lat, a.lon));
            }
            if defense_parts[j].is_none() {
                let b = &self.armies[j];
                defense_parts[j] = Some(self.defense_at_parts(world, snap, b.owner, b.lat, b.lon));
            }
        }
        let flanked = self.flanked_armies(&army_pairs);
        for (i, j) in army_pairs {
            let (a, b) = (&self.armies[i], &self.armies[j]);
            army_fight[i] = true;
            army_fight[j] = true;
            let ea = effects[a.owner];
            let eb = effects[b.owner];
            let ent_j = b.entrenchment.clamp(0.0, 1.0) * eb.entrench_cap_def * (1.0 - ea.entrench_pierce);
            let ent_i = a.entrenchment.clamp(0.0, 1.0) * ea.entrench_cap_def * (1.0 - eb.entrench_pierce);
            let (tj, fj, hj) = defense_parts[j].unwrap();
            let (ti, fi, hi) = defense_parts[i].unwrap();
            let river_rank = world.river_crossing_rank((a.lat, a.lon), (b.lat, b.lon));
            let (riv_j, riv_i) = if river_rank > 0 {
                army_combat_river[i] = army_combat_river[i].max(river_rank);
                army_combat_river[j] = army_combat_river[j].max(river_rank);
                let base_rdef = crate::continuum::river_defense_bonus(river_rank);
                let bank_def = |u: &Army| -> f32 {
                    if u.is_fording() || u.is_routing() || u.is_beach_exposed() {
                        0.0
                    } else if u.vel_km_per_day <= 1.0 {
                        base_rdef
                    } else {
                        base_rdef * 0.5
                    }
                };
                (bank_def(b), bank_def(a))
            } else {
                (0.0, 0.0)
            };
            let def_j = (tj + riv_j + fj.max(ent_j)) * hj;
            let def_i = (ti + riv_i + fi.max(ent_i)) * hi;
            let share_ij = if army_target_men[i] > 1e-4 {
                (b.men_k.max(0.0) / army_target_men[i]).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let share_ji = if army_target_men[j] > 1e-4 {
                (a.men_k.max(0.0) / army_target_men[j]).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let fire_a = 0.09
                * a.men_k
                * ea.army_combat_mult
                * a.supply.combat_mult()
                * a.morale_mult()
                * a.crossing_fire_mult();
            let fire_b = 0.09
                * b.men_k
                * eb.army_combat_mult
                * b.supply.combat_mult()
                * b.morale_mult()
                * b.crossing_fire_mult();
            let dj = fire_a * share_ij / def_j * Self::vulnerability(b, flanked[j], ea.flank_mult) * dt;
            let di = fire_b * share_ji / def_i * Self::vulnerability(a, flanked[i], eb.flank_mult) * dt;
            army_dmg[j] += dj;
            army_dmg[i] += di;
            add_dmg_by(&mut army_dmg_by, j, a.owner, dj);
            add_dmg_by(&mut army_dmg_by, i, b.owner, di);
            if pulse_now {
                pulses.push(mid(a.lat, a.lon, b.lat, b.lon, false));
            }
        }
        // Fleet vs fleet (strength-weighted firepower split across engaged squadrons).
        let mut fleet_pairs: Vec<(usize, usize)> = Vec::new();
        let mut fleet_target_str = vec![0.0f32; nf];
        for pa in 0..n_pol {
            let sa = &fl_buf[fl_off[pa]..fl_off[pa + 1]];
            if sa.is_empty() {
                continue;
            }
            let mut wm = war_mask[pa] & (!0u64 << (pa + 1));
            while wm != 0 {
                let pb = wm.trailing_zeros() as usize;
                wm &= wm - 1;
                let sb = &fl_buf[fl_off[pb]..fl_off[pb + 1]];
                if sb.is_empty() {
                    continue;
                }
                for &(i, ua) in sa {
                    for &(j, ub) in sb {
                        if ua.dot(ub) < cos_fleet_eng {
                            continue;
                        }
                        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                        fleet_pairs.push((lo, hi));
                        fleet_target_str[lo] += self.fleets[hi].strength.max(0.0);
                        fleet_target_str[hi] += self.fleets[lo].strength.max(0.0);
                    }
                }
            }
        }
        for (i, j) in fleet_pairs {
            let (a, b) = (&self.fleets[i], &self.fleets[j]);
            fleet_fight[i] = true;
            fleet_fight[j] = true;
            let fa = effects[a.owner].fleet_combat_mult;
            let fb = effects[b.owner].fleet_combat_mult;
            let sb = snap.sample_sea(b.lat, b.lon)[b.owner].min(1.0);
            let sa = snap.sample_sea(a.lat, a.lon)[a.owner].min(1.0);
            let share_ij = if fleet_target_str[i] > 1e-4 {
                (b.strength.max(0.0) / fleet_target_str[i]).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let share_ji = if fleet_target_str[j] > 1e-4 {
                (a.strength.max(0.0) / fleet_target_str[j]).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let dj = 0.10 * a.strength * fa * a.supply.combat_mult() * share_ij / (1.0 + 0.25 * sb) * dt;
            let di = 0.10 * b.strength * fb * b.supply.combat_mult() * share_ji / (1.0 + 0.25 * sa) * dt;
            fleet_dmg[j] += dj;
            fleet_dmg[i] += di;
            add_dmg_by(&mut fleet_dmg_by, j, a.owner, dj);
            add_dmg_by(&mut fleet_dmg_by, i, b.owner, di);
            if pulse_now {
                pulses.push(mid(a.lat, a.lon, b.lat, b.lon, true));
            }
        }
        // Fleets intercept embarked convoys (split fire across multiple convoys / escorts).
        if fl_off[n_pol] > 0 && !emb_war_armies.is_empty() {
            let mut convoy_pairs: Vec<(usize, usize)> = Vec::new();
            let mut fleet_convoy_men = vec![0.0f32; nf];
            let mut convoy_fleet_str = vec![0.0f32; na];
            for &(ai, ao, ua) in &emb_war_armies {
                let mut wm = war_mask[ao];
                while wm != 0 {
                    let pb = wm.trailing_zeros() as usize;
                    wm &= wm - 1;
                    for &(fi, uf) in &fl_buf[fl_off[pb]..fl_off[pb + 1]] {
                        if ua.dot(uf) < cos_convoy {
                            continue;
                        }
                        convoy_pairs.push((fi, ai));
                        fleet_convoy_men[fi] += self.armies[ai].men_k.max(0.0);
                        convoy_fleet_str[ai] += self.fleets[fi].strength.max(0.0);
                    }
                }
            }
            for (fi, ai) in convoy_pairs {
                let f = &self.fleets[fi];
                let a = &self.armies[ai];
                fleet_fight[fi] = true;
                army_fight[ai] = true;
                let share_f = if fleet_convoy_men[fi] > 1e-4 {
                    (a.men_k.max(0.0) / fleet_convoy_men[fi]).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let share_a = if convoy_fleet_str[ai] > 1e-4 {
                    (f.strength.max(0.0) / convoy_fleet_str[ai]).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let da = 0.35 * TARGET_ARMY_LEVY_K / 100.0 * f.strength * f.supply.combat_mult() * share_f * dt;
                let df = 0.08 * a.men_k * share_a * dt;
                army_dmg[ai] += da;
                fleet_dmg[fi] += df;
                add_dmg_by(&mut army_dmg_by, ai, f.owner, da);
                add_dmg_by(&mut fleet_dmg_by, fi, a.owner, df);
                if pulse_now {
                    pulses.push(mid(a.lat, a.lon, f.lat, f.lon, true));
                }
            }
        }

        // City militia / fortress attrition against armies actively besieging a city.
        let mut besiegers: Vec<usize> = Vec::new();
        if la_off[n_pol] > 0 {
            for c in self.cities.iter().filter(|c| !c.is_under_construction() && c.owner < n_pol && war_mask[c.owner] != 0) {
                let cu = latlon_to_unit(c.lat, c.lon);
                let mut wm = war_mask[c.owner];
                besiegers.clear();
                while wm != 0 {
                    let att = wm.trailing_zeros() as usize;
                    wm &= wm - 1;
                    for &(idx, au, routing) in &la_buf[la_off[att]..la_off[att + 1]] {
                        if !routing && cu.dot(au) > cos_capture {
                            let a = &self.armies[idx];
                            if !a.is_fording() && !world.has_river_crossing_at_least((a.lat, a.lon), (c.lat, c.lon), 1) {
                                besiegers.push(idx);
                            }
                        }
                    }
                }
                if besiegers.is_empty() {
                    continue;
                }
                let fort_dps = match c.fort_level() {
                    2 => 0.95,
                    1 => 0.45,
                    _ => 0.0,
                };
                let gmult = effects[c.owner].garrison_mult;
                let garrison_dps = (0.25 + 0.20 * c.size + if c.is_capital { 0.30 } else { 0.0 } + fort_dps) * gmult;
                let share = garrison_dps * dt / besiegers.len() as f32;
                for &idx in &besiegers {
                    army_dmg[idx] += share;
                    add_dmg_by(&mut army_dmg_by, idx, c.owner, share);
                    army_fight[idx] = true;
                }
            }
        }
        // Coastal Battery shore fire against hostile fleets blockading a fortified coastal city.
        if fl_off[n_pol] > 0 {
            let mut targets: Vec<usize> = Vec::new();
            for c in self.cities.iter().filter(|c| {
                !c.is_under_construction()
                    && c.owner < n_pol
                    && war_mask[c.owner] != 0
                    && c.has_building(CityBuilding::HarbourFort)
            }) {
                let Some(h) = &c.harbour else { continue };
                let pu = latlon_to_unit(h.water_lat, h.water_lon);
                let mut wm = war_mask[c.owner];
                targets.clear();
                while wm != 0 {
                    let att = wm.trailing_zeros() as usize;
                    wm &= wm - 1;
                    for &(idx, fu) in &fl_buf[fl_off[att]..fl_off[att + 1]] {
                        if pu.dot(fu) >= cos_battery {
                            targets.push(idx);
                        }
                    }
                }
                if targets.is_empty() {
                    continue;
                }
                let gmult = effects[c.owner].garrison_mult;
                let dmg = 0.50 * gmult * dt / targets.len() as f32;
                for &idx in &targets {
                    fleet_dmg[idx] += dmg;
                    add_dmg_by(&mut fleet_dmg_by, idx, c.owner, dmg);
                    fleet_fight[idx] = true;
                }
            }
        }

        let _ = at_war;
        let mut dead = [0.0f32; MAX_POLITIES];
        let mut kills = [0.0f32; MAX_POLITIES];
        let mut kill_points: Vec<(usize, usize, f32)> = Vec::new();
        let mut army_inv = vec![0.0f32; na];
        for (i, a) in self.armies.iter_mut().enumerate() {
            a.in_combat = army_fight[i];
            a.combat_river_rank = army_combat_river[i];
            let dmg = army_dmg[i];
            if dmg <= 0.0 && (a.is_mustering() || a.men_k > ARMY_DISSOLVE_K) {
                continue;
            }
            let lost = dmg.min(a.men_k.max(0.0));
            a.men_k -= dmg;
            let protected_muster = a.is_mustering() && !a.in_combat;
            let dissolve_lost = if !protected_muster && a.men_k <= ARMY_DISSOLVE_K { a.men_k.max(0.0) } else { 0.0 };
            let total_lost = lost + dissolve_lost;
            if a.owner < n_pol {
                dead[a.owner] += total_lost;
            }
            if dmg > 1e-6 && total_lost > 0.0 {
                army_inv[i] = total_lost / dmg;
            }
        }
        for &(i, att, d) in &army_dmg_by {
            let inv = army_inv[i];
            if inv > 0.0 && d > 0.0 {
                let k = d * inv;
                kills[att] += k;
                kill_points.push((att, self.armies[i].owner, k));
            }
        }
        let mut fleet_inv = vec![0.0f32; nf];
        for (i, f) in self.fleets.iter_mut().enumerate() {
            f.in_combat = fleet_fight[i];
            let dmg = fleet_dmg[i];
            if dmg <= 0.0 && f.strength > 1.0 {
                continue;
            }
            let lost = dmg.min(f.strength.max(0.0));
            f.strength -= dmg;
            let sink_lost = if f.strength <= 1.0 { f.strength.max(0.0) } else { 0.0 };
            let total_crew_lost = FLEET_CREW_K * (lost + sink_lost) / 100.0;
            if f.owner < n_pol {
                dead[f.owner] += total_crew_lost;
            }
            if dmg > 1e-6 && total_crew_lost > 0.0 {
                fleet_inv[i] = total_crew_lost / dmg;
            }
        }
        for &(i, att, d) in &fleet_dmg_by {
            let inv = fleet_inv[i];
            if inv > 0.0 && d > 0.0 {
                kills[att] += d * inv;
            }
        }
        for (pid, p) in self.polities.iter_mut().enumerate().take(n_pol) {
            p.casualties_k += dead[pid];
            p.stats.kills_k += kills[pid];
        }
        self.pulses.extend(pulses);
        for (att, victim, k) in kill_points {
            self.add_kill_points(att, victim, k);
        }
        self.resolve_morale(world, &army_dmg, &army_dmg_by, &flanked);

        // Casualties (preserve unengaged armies actively mustering from 0k up to target).
        let dead_armies: Vec<(usize, String, bool, (f32, f32))> = self
            .armies
            .iter()
            .filter(|a| !(a.is_mustering() && !a.in_combat) && a.men_k <= ARMY_DISSOLVE_K)
            .map(|a| (a.owner, a.name.clone(), a.embarked, (a.lat, a.lon)))
            .collect();
        let dead_fleets: Vec<(usize, String, (f32, f32))> = self
            .fleets
            .iter()
            .filter(|f| f.strength <= 1.0)
            .map(|f| (f.owner, f.name.clone(), (f.lat, f.lon)))
            .collect();
        self.armies
            .retain(|a| (a.is_mustering() && !a.in_combat) || a.men_k > ARMY_DISSOLVE_K);
        self.fleets.retain(|f| f.strength > 1.0);
        let me = self.live_player();
        for (o, n, at_sea, at) in dead_armies {
            if me == Some(o) {
                let txt = if at_sea { format!("{n} lost at sea with all hands!") } else { format!("{n} has been destroyed!") };
                self.push_alert(AlertKind::UnitDestroyed, txt, None, Some(at), None);
            }
            if let Some(p) = self.polities.get_mut(o) {
                p.stats.armies_lost += 1;
            }
            let pn = self.polity_name(o).to_string();
            let txt = if at_sea {
                format!("{pn}'s {n} is sunk at sea with all hands!")
            } else {
                format!("{pn}'s {n} has been destroyed.")
            };
            self.push_log(Some(o), txt);
        }
        for (o, n, at) in dead_fleets {
            if me == Some(o) {
                self.push_alert(AlertKind::UnitDestroyed, format!("{n} has been sunk!"), None, Some(at), None);
            }
            if let Some(p) = self.polities.get_mut(o) {
                p.stats.fleets_lost += 1;
            }
            let pn = self.polity_name(o).to_string();
            self.push_log(Some(o), format!("{pn}'s {n} goes down."));
        }
    }

    fn resolve_captures(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, dt: f32) {
        // (kind 0 = city, 1 = port, index, new owner)
        let mut flips: Vec<(u8, usize, usize)> = Vec::new();
        let n = self.polities.len().min(MAX_POLITIES);
        let mut war_mask = [0u64; MAX_POLITIES];
        let mut friend_mask = [0u64; MAX_POLITIES];
        for a in 0..n {
            let mut wm = 0u64;
            let mut fm = 0u64;
            for b in 0..n {
                if self.are_at_war(a, b) {
                    wm |= 1u64 << b;
                }
                if self.is_friendly(a, b) {
                    fm |= 1u64 << b;
                }
            }
            war_mask[a] = wm;
            friend_mask[a] = fm;
        }
        let mut siege_speed = [1.0f32; MAX_POLITIES];
        for (i, sp) in siege_speed.iter_mut().enumerate().take(n) {
            if war_mask[i] != 0 {
                *sp = self.polities[i].tech.effects().siege_speed_mult;
            }
        }
        let mut any_war = false;
        let mut active_army_owners = 0u64;
        for a in 0..n {
            if war_mask[a] != 0 {
                any_war = true;
                active_army_owners |= friend_mask[a] | war_mask[a];
            }
        }
        // Bucket non-routing, non-fording land armies by owner so every warring city scans ONLY its enemies and friends.
        let mut army_cnt = [0usize; MAX_POLITIES];
        if any_war {
            for a in &self.armies {
                if !a.embarked && !a.is_routing() && !a.is_fording() && a.owner < n && (active_army_owners & (1u64 << a.owner)) != 0 {
                    army_cnt[a.owner] += 1;
                }
            }
        }
        let mut army_off = [0usize; MAX_POLITIES + 1];
        for i in 0..n {
            army_off[i + 1] = army_off[i] + army_cnt[i];
        }
        let mut land_armies = vec![(Vec3::ZERO, 0.0f32, 0.0f32, 0.0f32); army_off[n]];
        if army_off[n] > 0 {
            let mut aw = army_off;
            for a in &self.armies {
                if !a.embarked && !a.is_routing() && !a.is_fording() && a.owner < n && (active_army_owners & (1u64 << a.owner)) != 0 {
                    land_armies[aw[a.owner]] = (latlon_to_unit(a.lat, a.lon), a.lat, a.lon, a.men_k);
                    aw[a.owner] += 1;
                }
            }
        }
        let cos_capture = (CAPTURE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let mut attackers: Vec<(usize, f32)> = Vec::new();
        let mut besiege = |owner: usize, siege: &mut f32, siege_by: &mut Option<usize>, lat: f32, lon: f32, capture_days: f32| -> Option<usize> {
            let wm = if owner < n { war_mask[owner] } else { 0 };
            if wm == 0 {
                if *siege > 0.0 {
                    *siege = (*siege - 2.0 * dt).max(0.0);
                    if *siege == 0.0 {
                        *siege_by = None;
                    }
                }
                return None;
            }
            attackers.clear();
            let su = latlon_to_unit(lat, lon);
            let mut m = wm;
            while m != 0 {
                let ao = m.trailing_zeros() as usize;
                m &= m - 1;
                for &(au, alat, alon, men) in &land_armies[army_off[ao]..army_off[ao + 1]] {
                    if su.dot(au) > cos_capture && !world.has_river_crossing_at_least((alat, alon), (lat, lon), 1) {
                        attackers.push((ao, men));
                    }
                }
            }
            // Only scan friendly garrisons when at least one enemy army is actually besieging.
            if !attackers.is_empty() {
                let mut defenders_mask = 0u64;
                let mut fm = friend_mask[owner];
                while fm != 0 {
                    let fo = fm.trailing_zeros() as usize;
                    fm &= fm - 1;
                    for &(au, alat, alon, _) in &land_armies[army_off[fo]..army_off[fo + 1]] {
                        if su.dot(au) > cos_capture && !world.has_river_crossing_at_least((alat, alon), (lat, lon), 1) {
                            defenders_mask |= 1u64 << fo;
                            break;
                        }
                    }
                }
                // A friendly/allied garrison only contests besiegers it is actually at war with;
                // truced or peaceful allies cannot act as an untouchable shield blocking a siege.
                if defenders_mask != 0 {
                    attackers.retain(|&(ao, _)| (war_mask[ao] & defenders_mask) == 0);
                }
            }
            if attackers.is_empty() {
                *siege = (*siege - 2.0 * dt).max(0.0);
                if *siege == 0.0 {
                    *siege_by = None;
                }
                return None;
            }
            let att = attackers
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0;
            if *siege_by != Some(att) {
                *siege_by = Some(att);
                *siege = 0.0;
            }
            let field = snap.sample_land(lat, lon);
            let rate = if field[att.min(MAX_POLITIES - 1)] > field[owner.min(MAX_POLITIES - 1)] { 3.0 } else { 1.0 };
            let smult = siege_speed.get(att).copied().unwrap_or(1.0);
            *siege += rate * smult * dt;
            (*siege >= capture_days).then_some(att)
        };
        for (i, c) in self.cities.iter_mut().enumerate() {
            let need = c.capture_days();
            if let Some(att) = besiege(c.owner, &mut c.siege, &mut c.siege_by, c.lat, c.lon, need) {
                flips.push((0, i, att));
            }
        }
        let mut razed_city_ids: Vec<u32> = Vec::new();
        for (_kind, i, att) in flips {
            if self.cities[i].is_under_construction() {
                let old = self.cities[i].owner;
                let name = self.cities[i].name.clone();
                let (cid, at) = (self.cities[i].id, (self.cities[i].lat, self.cities[i].lon));
                let (on, an) = (self.polity_name(old).to_string(), self.polity_name(att).to_string());
                razed_city_ids.push(cid);
                self.push_log(Some(att), format!("{an} razes {on}'s unfinished settlement {name}!"));
                if self.live_player() == Some(old) {
                    self.push_alert(
                        AlertKind::SiteLost,
                        format!("{an} has razed your unfinished settlement {name}!"),
                        Some(att),
                        Some(at),
                        None,
                    );
                }
                continue;
            }
            let old = self.cities[i].owner;
            let was_capital = self.cities[i].is_capital;
            let was_port = self.cities[i].is_port();
            let points = 10.0 * self.cities[i].size + if was_capital { 15.0 } else { 0.0 };
            self.add_war_points(att, old, points);
            {
                let c = &mut self.cities[i];
                c.occupy(att);
                c.size = (c.size * 0.85).max(CITY_SIZE_MIN);
                // Breaching walls on capture: Bastion downgrades to Fortress, Fortress & Coastal Battery demolished.
                if c.has_building(CityBuilding::Bastion) {
                    c.buildings.retain(|&b| b != CityBuilding::Bastion && b != CityBuilding::HarbourFort);
                } else {
                    c.buildings.retain(|&b| b != CityBuilding::Fortress && b != CityBuilding::HarbourFort);
                }
            }
            if was_port {
                self.lanes_dirty = true;
                self.polities[att].stats.ports_captured += 1;
                self.polities[old].stats.ports_lost += 1;
            }
            let name = self.cities[i].name.clone();
            let (on, an) = (self.polity_name(old).to_string(), self.polity_name(att).to_string());
            self.polities[att].stats.cities_captured += 1;
            self.polities[old].stats.cities_lost += 1;
            self.push_log(Some(att), format!("{an} captures {name} from {on}!"));
            let (cid, at) = (self.cities[i].id, (self.cities[i].lat, self.cities[i].lon));
            if self.live_player() == Some(old) {
                let (kind, txt) = if was_capital {
                    (AlertKind::CapitalLost, format!("{an} has taken your capital {name}!"))
                } else {
                    (AlertKind::SiteLost, format!("{an} has captured {name}!"))
                };
                self.push_alert(kind, txt, Some(att), Some(at), Some(AlertSite::City(cid)));
            } else if self.live_player() == Some(att) {
                self.push_alert(
                    AlertKind::SiteCaptured,
                    format!("Your armies take {name} from {on}."),
                    Some(old),
                    Some(at),
                    Some(AlertSite::City(cid)),
                );
            }
            if was_capital {
                self.history.push_milestone(
                    self.sim_days as f32,
                    att,
                    MilestoneKind::CapitalFall,
                    format!("{an} seized {on}'s capital {name}"),
                );
                let next = self
                    .cities
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.owner == old && !c.is_under_construction())
                    .max_by(|a, b| a.1.size.total_cmp(&b.1.size))
                    .map(|(k, _)| k);
                if let Some(k) = next {
                    self.cities[k].is_capital = true;
                    let nn = self.cities[k].name.clone();
                    self.push_log(Some(old), format!("{on} moves its capital to {nn}."));
                }
            }
        }
        if !razed_city_ids.is_empty() {
            self.cities.retain(|c| !razed_city_ids.contains(&c.id));
        }
        // Eliminations.
        let multiplayer = self.is_multiplayer();
        let mut just_ended = false;
        for pid in 0..self.polities.len() {
            if !self.polities[pid].alive {
                continue;
            }
            let has = self.cities.iter().any(|c| c.owner == pid);
            if !has {
                self.polities[pid].alive = false;
                self.polities[pid].stats.eliminated_day = Some(self.sim_days as f32);
                self.armies.retain(|a| a.owner != pid);
                self.fleets.retain(|f| f.owner != pid);
                self.scouts.retain(|s| s.owner != pid);
                let n = self.polities[pid].name.clone();
                self.history.push_milestone(
                    self.sim_days as f32,
                    pid,
                    MilestoneKind::Elimination,
                    format!("{n} has fallen"),
                );
                self.push_log(Some(pid), format!("{n} has fallen."));
                if self.polities[pid].is_player && !multiplayer {
                    self.outcome = Some(CampaignOutcome::Defeat);
                    self.game_over = Some(format!("{n} has fallen."));
                    just_ended = true;
                }
            }
        }
        if self.game_over.is_none() {
            if self.observer || multiplayer {
                let living: Vec<usize> = self
                    .polities
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.alive)
                    .map(|(i, _)| i)
                    .collect();
                let living_humans = self.polities.iter().filter(|p| p.is_player && p.alive).count();
                if living.len() == 1 && self.polities.len() > 1 {
                    let wid = living[0];
                    let wname = self.polities[wid].name.clone();
                    self.outcome = Some(CampaignOutcome::Victory);
                    self.game_over = Some(format!("{wname} stands alone as supreme power!"));
                    self.push_log(Some(wid), format!("{wname} conquers the theater and stands alone!"));
                    just_ended = true;
                } else if multiplayer && living_humans == 0 {
                    self.outcome = Some(CampaignOutcome::Defeat);
                    self.game_over = Some("Every human realm has fallen.".into());
                    just_ended = true;
                }
            } else {
                let rivals_alive = self.polities.iter().any(|p| !p.is_player && p.alive);
                if !rivals_alive && self.polities.len() > 1 {
                    self.outcome = Some(CampaignOutcome::Victory);
                    self.game_over = Some("Every rival has fallen: your realm stands alone. Victory!".into());
                    just_ended = true;
                }
            }
        }
        if just_ended {
            self.record_history_sample();
        }
    }

    /// Recompute each realm's daily upkeep, net income, and active military manpower
    /// without advancing treasuries (used both during `economy` ticks and on snapshots
    /// so paused Day-0 budgets display accurately).
    fn refresh_budgets(&mut self) {
        self.update_budgets(0.0);
    }

    fn update_budgets(&mut self, dt: f32) {
        let n = self.polities.len();
        let mut upkeep = vec![0.0f32; n];
        let mut soldiers = vec![0.0f32; n];
        let mut sailors = vec![0.0f32; n];
        let mut market_tax = vec![0.0f32; n];

        for a in &self.armies {
            if a.owner < n {
                upkeep[a.owner] += a.upkeep() + REINFORCE_GOLD_PER_K * a.reinforce_k_per_day;
                soldiers[a.owner] += a.men_k;
            }
        }
        for f in &self.fleets {
            if f.owner < n {
                upkeep[f.owner] += f.upkeep();
                sailors[f.owner] += f.crew_k();
            }
        }
        for s in &self.scouts {
            if s.owner < n {
                upkeep[s.owner] += SCOUT_UPKEEP;
            }
        }
        for c in &self.cities {
            if c.owner < n && !c.is_under_construction() {
                upkeep[c.owner] += CITY_BASE_UPKEEP + 0.02 * c.size + c.building_upkeep();
                market_tax[c.owner] += c.market_tax();
            }
        }
        for r in &self.roads {
            if r.owner < n {
                upkeep[r.owner] += r.active_upkeep();
            }
        }

        for (pid, p) in self.polities.iter_mut().enumerate() {
            if !p.alive {
                p.net_income = 0.0;
                continue;
            }
            let eff = p.tech.effects();
            let mut u = upkeep[pid];
            if p.treasury > 0.0 {
                u += p.tech.funding.gold_per_day();
            }
            let mtax = market_tax[pid] * eff.market_mult;
            let ai_mult = if p.is_player { 1.0 } else { self.difficulty.ai_income_mult() };
            p.soldiers_in_arms_k = soldiers[pid];
            p.sailors_at_sea_k = sailors[pid];
            p.upkeep = u;
            p.gross_income = (p.harvest_income + p.trade_income + mtax + stakes::CROWN_REVENUE) * ai_mult;
            p.admin_cost = stakes::administration_cost(p.gross_income, eff.admin_mult);
            p.graft = stakes::GRAFT_RATE * (p.treasury - stakes::hoard_cap(p.gross_income)).max(0.0);
            p.net_income = p.gross_income - u - p.admin_cost - p.graft;
            if dt > 0.0 {
                p.treasury += p.net_income * dt;
                let sea_trade = (p.trade_income - p.overland_trade_income).max(0.0);
                p.stats.total_harvest_gold += p.harvest_income.max(0.0) * dt;
                p.stats.total_sea_trade_gold += sea_trade * dt;
                p.stats.total_land_trade_gold += p.overland_trade_income.max(0.0) * dt;
                p.stats.total_market_gold += mtax.max(0.0) * dt;
                p.stats.total_upkeep_gold += (u + p.admin_cost + p.graft).max(0.0) * dt;
                p.stats.peak_net_income = p.stats.peak_net_income.max(p.net_income);
                p.stats.peak_treasury = p.stats.peak_treasury.max(p.treasury);
            }
        }
    }

    fn economy(&mut self, dt: f32) {
        self.update_budgets(dt);
        for c in &mut self.cities {
            if c.is_under_construction() || c.siege > 0.0 {
                continue;
            }
            let target = if c.target_size >= CITY_SIZE_MIN {
                c.target_size
            } else {
                city_target_size(
                    c.estimate_initial_basin(),
                    c.local_influence.max(0.45),
                    c.is_capital,
                    c.has_building(CityBuilding::Granary),
                    c.has_building(CityBuilding::Market),
                )
            };
            let diff = target - c.size;
            let rate = if diff >= 0.0 { CITY_GROWTH_RATE } else { CITY_DECLINE_RATE };
            c.size = (c.size + diff * rate * dt).clamp(CITY_SIZE_MIN, CITY_SIZE_MAX);
        }
    }

    // ---- Regional AI ------------------------------------------------------

    /// Build (or fade) each realm's grievance against peacetime foreign armies
    /// parked beside its Cities / Ports or inside its territory. Allies and
    /// realms already at war are exempt; the resulting `trespass` feeds opinion.
    fn update_trespass(&mut self, snap: &FieldSnapshot, dt: f32) {
        let n = self.polities.len().min(MAX_POLITIES);
        if n == 0 || self.relations.len() != self.polities.len() {
            return;
        }
        let mut friend_mask = [0u64; MAX_POLITIES];
        let mut peace_mask = [0u64; MAX_POLITIES];
        for a in 0..n {
            let mut fm = 0u64;
            let mut pm = 0u64;
            for b in 0..n {
                if a == b || self.dip_state(a, b) == DipState::Alliance {
                    fm |= 1u64 << b;
                } else if self.dip_state(a, b) == DipState::Peace {
                    pm |= 1u64 << b;
                }
            }
            friend_mask[a] = fm;
            peace_mask[a] = pm;
        }
        // Bucket city unit vectors by owner so armies check own/allied sites first and early-exit `at_home`.
        let mut cnt = [0usize; MAX_POLITIES];
        for c in &self.cities {
            if c.owner < n {
                cnt[c.owner] += 1;
            }
        }
        let mut off = [0usize; MAX_POLITIES + 1];
        for i in 0..n {
            off[i + 1] = off[i] + cnt[i];
        }
        let mut site_u = vec![Vec3::ZERO; off[n]];
        let mut sites_by_y: Vec<(f32, usize, Vec3)> = Vec::with_capacity(off[n]);
        let mut wr = off;
        for c in &self.cities {
            if c.owner < n {
                let u = latlon_to_unit(c.lat, c.lon);
                site_u[wr[c.owner]] = u;
                wr[c.owner] += 1;
                sites_by_y.push((u.y, c.owner, u));
            }
        }
        sites_by_y.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let mut pressure = vec![0.0f32; n * n];
        let cos_trespass = (TRESPASS_SITE_KM / crate::continuum::EARTH_RADIUS_KM).cos();
        let dy_trespass = 2.0 * (0.5 * TRESPASS_SITE_KM / crate::continuum::EARTH_RADIUS_KM).sin() + 1e-4;
        for a in self.armies.iter().filter(|a| !a.embarked && a.men_k > 0.2 && a.owner < n) {
            let o = a.owner;
            let au = latlon_to_unit(a.lat, a.lon);
            // Fast path: check own sites first, then allied sites.
            let mut at_home = false;
            for &su in &site_u[off[o]..off[o + 1]] {
                if au.dot(su) > cos_trespass {
                    at_home = true;
                    break;
                }
            }
            if !at_home {
                let mut fm = friend_mask[o] & !(1u64 << o);
                'allies: while fm != 0 {
                    let p = fm.trailing_zeros() as usize;
                    fm &= fm - 1;
                    for &su in &site_u[off[p]..off[p + 1]] {
                        if au.dot(su) > cos_trespass {
                            at_home = true;
                            break 'allies;
                        }
                    }
                }
            }
            // A garrison standing at its own (or an ally's) frontier site is not trespassing.
            if at_home {
                continue;
            }
            let pm = peace_mask[o];
            if pm == 0 {
                continue;
            }
            let mut hit = [0.0f32; MAX_POLITIES];
            let mut hit_mask = 0u64;
            let lo_y = au.y - dy_trespass;
            let hi_y = au.y + dy_trespass;
            let start_idx = sites_by_y.partition_point(|x| x.0 < lo_y);
            for &(sy, v, su) in &sites_by_y[start_idx..] {
                if sy > hi_y {
                    break;
                }
                let bit = 1u64 << v;
                if (pm & bit) != 0 && (hit_mask & bit) == 0 && au.dot(su) > cos_trespass {
                    hit[v] = 1.0;
                    hit_mask |= bit;
                }
            }
            let field = snap.sample_land(a.lat, a.lon);
            let theirs = field[o];
            for (v, ours) in field.iter() {
                if v < n && (pm & (1u64 << v)) != 0 && (hit_mask & (1u64 << v)) == 0 && ours >= SUPPLIED_LEVEL && ours > theirs {
                    hit[v] = TRESPASS_TERRITORY_MULT;
                    hit_mask |= 1u64 << v;
                }
            }
            if hit_mask == 0 {
                continue;
            }
            let transit = if a.waypoints.is_empty() { 1.0 } else { TRESPASS_TRANSIT_MULT };
            let power = army_power(a);
            let mut hm = hit_mask;
            while hm != 0 {
                let v = hm.trailing_zeros() as usize;
                hm &= hm - 1;
                pressure[v * n + o] += hit[v] * transit * power;
            }
        }
        let player = self.live_player();
        let mut protests: Vec<(usize, usize)> = Vec::new();
        for v in 0..n {
            let row = v * n;
            for o in 0..n {
                if v == o {
                    continue;
                }
                let rel = &mut self.relations[v][o];
                let before = rel.trespass;
                let p = pressure[row + o];
                if before == 0.0 && p == 0.0 {
                    continue;
                }
                rel.trespass = if p > 0.0 {
                    (before + TRESPASS_GAIN_PER_DAY * p * dt).min(TRESPASS_MAX)
                } else {
                    (before - TRESPASS_DECAY_PER_DAY * dt).max(0.0)
                };
                if before < TRESPASS_PROTEST_LEVEL && rel.trespass >= TRESPASS_PROTEST_LEVEL && player == Some(o) {
                    protests.push((v, o));
                }
            }
        }
        for (v, o) in protests {
            let vn = self.polity_name(v).to_string();
            self.push_log(
                Some(o),
                format!("{vn} protests your troops on its soil (opinion falling while they stay)."),
            );
        }
    }

    fn run_ai(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, dt: f32) {
        let n = self.polities.len();
        if n == 0 {
            return;
        }
        for p in &mut self.polities {
            p.ai_cooldown -= dt;
        }
        // Gently decay diplomatic goodwill/mistrust back toward neutral
        // (paused while the Tutorial peace guard holds Britain's welcome steady).
        if !self.tutorial_peace_guard {
            for row in &mut self.relations {
                for rel in row {
                    if rel.goodwill > 0.0 {
                        rel.goodwill = (rel.goodwill - GOODWILL_DECAY_PER_DAY * dt).max(0.0);
                    } else if rel.goodwill < 0.0 {
                        rel.goodwill = (rel.goodwill + GOODWILL_DECAY_PER_DAY * dt).min(0.0);
                    }
                }
            }
        }
        self.update_trespass(snap, dt);
        // Expire stale diplomatic proposals (unanswered subsidy demands break the alliance).
        let now = self.sim_days;
        let mut expired_demands: Vec<(usize, usize, u32)> = Vec::new();
        self.proposals.retain(|p| {
            let alive = self.polities.get(p.from).is_some_and(|x| x.alive)
                && self.polities.get(p.to).is_some_and(|x| x.alive);
            if alive && p.expires_day <= now {
                if let ProposalKind::SubsidyDemand(gold) = p.kind {
                    expired_demands.push((p.from, p.to, gold));
                }
            }
            p.expires_day > now && alive
        });
        for (from, to, gold) in expired_demands {
            if self.are_allied(from, to) {
                let (fnm, tnm) = (self.polity_name(from).to_string(), self.polity_name(to).to_string());
                let _ = self.break_alliance_with_reason(
                    from,
                    to,
                    format!(
                        "{fnm} dissolves its alliance with {tnm} after its {gold}g subsidy demand went unanswered ({BREAK_ALLIANCE_TRUCE_DAYS:.0}d truce)."
                    ),
                );
            }
        }
        self.war_targets.retain(|w| self.polities.get(w.owner).is_some_and(|p| p.alive));
        self.ai_dip_cd -= dt;
        if self.ai_dip_cd <= 0.0 && self.sim_days >= AI_CALM_DAYS as f64 {
            self.ai_dip_cd = 12.0 + 6.0 * self.rand();
            self.ai_diplomacy();
        }
        // Scale AI thinking slots with polity count (1/tick for <=8 realms, up to 8/tick for 64 realms)
        // so large global campaigns keep AIs responsive without stalling the frame budget.
        self.refresh_urban_levy_cache();
        let ai_slots = n.div_ceil(8).clamp(1, 8);
        let mut acted = 0usize;
        for k in 0..n {
            let pid = (self.ai_turn_rr + k) % n;
            let p = &self.polities[pid];
            if p.is_player || !p.alive || p.ai_cooldown > 0.0 {
                continue;
            }
            self.polities[pid].ai_cooldown = (2.5 + 1.5 * self.rand()) * self.difficulty.ai_cooldown_mult();
            self.ai_turn_rr = (pid + 1) % n;
            let sight_cache = self.ai_act_with_ctx(world, snap, pid);
            self.ai_scouting(world, snap, pid, sight_cache.as_ref());
            acted += 1;
            if acted >= ai_slots {
                break;
            }
        }
    }

    /// Detect a runaway hegemon holding a dominant holistic share of living world
    /// strength (urban/civic base, income, military & reserve firepower, territory,
    /// and tech lead) after day 120. Surviving rivals naturally pivot pressure toward
    /// the hegemon instead of bleeding each other.
    fn ai_hegemon(&self) -> Option<usize> {
        if let Some(claim) = self.supremacy {
            return Some(claim.polity);
        }
        if self.sim_days < 120.0 {
            return None;
        }
        let (alive_realms, total_cities, _) = self.living_realm_city_stats();
        if alive_realms < 3 || total_cities < 6 {
            return None;
        }
        let shares = self.polity_power_shares();
        let mut ranked: Vec<(usize, f32)> = shares
            .into_iter()
            .enumerate()
            .filter(|&(pid, s)| self.polities[pid].alive && s > 0.0)
            .collect();
        if ranked.len() < 3 {
            return None;
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (top_id, top_s) = ranked[0];
        let second_s = ranked[1].1;
        if top_s >= HEGEMON_POWER_SHARE
            && top_s >= second_s * HEGEMON_POWER_RATIO
            && (top_s - second_s) >= HEGEMON_POWER_MARGIN
        {
            Some(top_id)
        } else {
            None
        }
    }

    /// Organic AI diplomacy:
    /// 0. Alliance strain: endgame balance-of-power breaks & graduated subsidy demands.
    /// 1. Coalitions & alliances when a runaway hegemon looms or two peaceful realms share high solidarity.
    /// 2. Organic war declarations driven by border friction, ambition, or hegemon pushback.
    /// 3. War-exhaustion peace treaties (sending dispatches to the player for player-facing offers).
    fn ai_diplomacy(&mut self) {
        let n = self.polities.len();
        if n < 2 || self.relations.len() != n || self.tutorial_peace_guard {
            return;
        }
        let (alive_realms, total_cities, _) = if self.sim_days >= 120.0 {
            self.living_realm_city_stats()
        } else {
            (n, 0, Vec::new())
        };
        let shares = if self.sim_days >= 120.0 && total_cities >= 6 {
            self.polity_power_shares()
        } else {
            Vec::new()
        };
        let heg = self.hegemon_from_ctx(alive_realms, total_cities, &shares);
        let two_power_endgame = self.sim_days >= 120.0 && alive_realms <= 2;
        let war_masks = self.war_bitmasks();

        // Helper: whether a pending proposal from `from` to `to` already exists.
        let has_prop = |props: &[DipProposal], from: usize, to: usize| props.iter().any(|p| p.from == from && p.to == to);
        let prop_count_for = |props: &[DipProposal], to: usize| props.iter().filter(|p| p.to == to).count();
        const MAX_PLAYER_PROPOSALS: usize = 5;

        // Precompute each polity's city coordinates and capital for fast O(1) proximity checks.
        let mut pol_cities: Vec<Vec<(f32, f32)>> = vec![Vec::new(); n];
        let mut pol_cap: Vec<Option<(f32, f32)>> = vec![None; n];
        for c in &self.cities {
            if c.owner < n {
                pol_cities[c.owner].push((c.lat, c.lon));
                if c.is_capital || pol_cap[c.owner].is_none() {
                    pol_cap[c.owner] = Some((c.lat, c.lon));
                }
            }
        }
        let min_city_km = |a: usize, b: usize| -> f32 {
            // Quick capital-distance reject for huge global maps.
            if n > 12 {
                if let (Some((ca_la, ca_lo)), Some((cb_la, cb_lo))) = (pol_cap[a], pol_cap[b]) {
                    if great_circle_km(ca_la, ca_lo, cb_la, cb_lo) > 5500.0 {
                        return f32::INFINITY;
                    }
                }
            }
            let mut best = f32::INFINITY;
            for &(la1, lo1) in &pol_cities[a] {
                for &(la2, lo2) in &pol_cities[b] {
                    let d = great_circle_km(la1, lo1, la2, lo2);
                    if d < best {
                        best = d;
                    }
                }
            }
            best
        };
        let cap_km = |a: usize, b: usize| -> f32 {
            match (pol_cap[a], pol_cap[b]) {
                (Some((la1, lo1)), Some((la2, lo2))) => great_circle_km(la1, lo1, la2, lo2),
                _ => f32::INFINITY,
            }
        };

        // 0. Alliance strain: endgame balance-of-power breaks & graduated subsidy demands.
        for a in 0..n {
            if self.polities[a].is_player || !self.polities[a].alive {
                continue;
            }
            for b in 0..n {
                if a == b || !self.polities[b].alive || !self.are_allied(a, b) {
                    continue;
                }
                let pact_age = (self.sim_days - self.relations[a][b].changed_day).max(0.0);
                // Endgame balance-of-power break: fear outgrows any subsidy or goodwill.
                if let Some(reason) = self.endgame_break_with_ctx(a, b, alive_realms, total_cities, &shares) {
                    if pact_age >= 25.0 && self.rand() < 0.65 {
                        let (anm, bnm) = (self.polity_name(a).to_string(), self.polity_name(b).to_string());
                        let _ = self.break_alliance_with_reason(
                            a,
                            b,
                            format!(
                                "{anm} dissolves its alliance with {bnm}: {reason} ({BREAK_ALLIANCE_TRUCE_DAYS:.0}d truce)."
                            ),
                        );
                    }
                    continue;
                }
                // Graduated subsidy / concession demands when an alliance feels strained.
                if self.tutorial_ally_protected(b)
                    || pact_age < ALLIANCE_MIN_STRAIN_AGE_DAYS
                    || self.sim_days < self.relations[a][b].loyalty_until
                    || has_prop(&self.proposals, a, b)
                {
                    continue;
                }
                if let Some(reason) = self.alliance_strain_reason(a, b) {
                    if self.rand() < 0.45 {
                        let gold = self.alliance_subsidy_demand_gold(a, b);
                        let (anm, bnm) = (self.polity_name(a).to_string(), self.polity_name(b).to_string());
                        if self.polities[b].is_player {
                            let id = self.next_id();
                            self.proposals.push(DipProposal {
                                id,
                                from: a,
                                to: b,
                                kind: ProposalKind::SubsidyDemand(gold),
                                created_day: self.sim_days,
                                expires_day: self.sim_days + PROPOSAL_EXPIRY_DAYS,
                                reason: reason.clone(),
                                terms: PeaceTerms::default(),
                            });
                            self.push_log(
                                Some(a),
                                format!(
                                    "{anm} demands {gold}g in alliance subsidies ({reason})! Respond in Diplomacy [D] within {PROPOSAL_EXPIRY_DAYS:.0}d."
                                ),
                            );
                        } else {
                            let b_can_pay = self.polities[b].treasury >= gold as f32 + 35.0;
                            let b_wants_pact = !self.enemies_of(b).is_empty() || self.opinion(b, a) > -35.0;
                            if b_can_pay && b_wants_pact && self.rand() < 0.60 {
                                self.polities[b].treasury -= gold as f32;
                                self.polities[a].treasury += gold as f32;
                                self.polities[b].stats.subsidies_sent += gold as f32;
                                self.polities[a].stats.subsidies_received += gold as f32;
                                self.adjust_goodwill(a, b, SUBSIDY_DEMAND_GOODWILL);
                                let loy_until = self.sim_days + SUBSIDY_LOYALTY_DAYS;
                                for (i, j) in [(a, b), (b, a)] {
                                    self.relations[i][j].loyalty_until = self.relations[i][j].loyalty_until.max(loy_until);
                                }
                                self.refresh_opinions();
                                self.push_log(
                                    Some(b),
                                    format!("{bnm} pays {gold}g in alliance subsidies to keep {anm} in the pact."),
                                );
                            } else {
                                let _ = self.break_alliance_with_reason(
                                    a,
                                    b,
                                    format!(
                                        "{anm} dissolves its alliance with {bnm} after {bnm} declined to subsidize the pact ({BREAK_ALLIANCE_TRUCE_DAYS:.0}d truce)."
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }

        // 1. Anti-hegemon Grand Coalitions & bilateral alliances.
        if let Some(h) = heg {
            // Active allies of the hegemon must dissolve their pact before joining a coalition against it.
            let candidates: Vec<usize> = (0..n)
                .filter(|&p| p != h && self.polities[p].alive && !self.are_allied(p, h))
                .collect();
            for &a in &candidates {
                if self.polities[a].is_player {
                    continue;
                }
                for &b in &candidates {
                    if a >= b {
                        continue;
                    }
                    if self.dip_state(a, b) != DipState::Peace {
                        continue;
                    }
                    if n > 12 && (self.allies_of(a).len() >= 3 || self.allies_of(b).len() >= 3 || cap_km(a, b) > 4500.0) {
                        continue;
                    }
                    let op = self.opinion_breakdown_with_ctx(a, b, &war_masks, heg, two_power_endgame).total;
                    if op < -15.0 {
                        continue;
                    }
                    if self.polities[b].is_player {
                        if !has_prop(&self.proposals, a, b)
                            && prop_count_for(&self.proposals, b) < MAX_PLAYER_PROPOSALS
                            && self.rand() < 0.65
                        {
                            let id = self.next_id();
                            let hnm = self.polity_name(h).to_string();
                            self.proposals.push(DipProposal {
                                id,
                                from: a,
                                to: b,
                                kind: ProposalKind::Coalition(h),
                                created_day: self.sim_days,
                                expires_day: self.sim_days + PROPOSAL_EXPIRY_DAYS,
                                reason: format!("Unite in a Grand Coalition to halt {hnm}'s expansion"),
                                terms: PeaceTerms::default(),
                            });
                            let anm = self.polity_name(a).to_string();
                            self.push_log(Some(a), format!("{anm} sends a dispatch proposing a Grand Coalition against {hnm}!"));
                        }
                    } else if self.rand() < 0.55 {
                        let _ = self.propose_alliance(a, b);
                    }
                }
                // Non-hegemon AI joins war against hegemon if it has an ally or feels strong enough.
                if self.dip_state(a, h) == DipState::Peace
                    && self.truce_remaining(a, h) <= 0.0
                    && (!self.allies_of(a).is_empty() || self.border_friction(a, h) > 6.0)
                    && self.enemies_of(a).len() < 2
                    && self.rand() < 0.45
                {
                    let _ = self.declare_war(a, h);
                }
            }
            // Also check if `a` is after a human polity in indices (so lower-indexed humans receive coalition invites).
            let living_humans: Vec<usize> = (0..n)
                .filter(|&p| p != h && self.polities[p].is_player && self.polities[p].alive)
                .collect();
            for pl in living_humans {
                for &a in &candidates {
                    if a == pl || self.polities[a].is_player || self.dip_state(a, pl) != DipState::Peace {
                        continue;
                    }
                    if !has_prop(&self.proposals, a, pl)
                        && prop_count_for(&self.proposals, pl) < MAX_PLAYER_PROPOSALS
                        && (n <= 12 || cap_km(a, pl) < 4500.0)
                        && self.opinion_breakdown_with_ctx(a, pl, &war_masks, heg, two_power_endgame).total >= -15.0
                        && self.rand() < 0.55
                    {
                        let id = self.next_id();
                        let hnm = self.polity_name(h).to_string();
                        self.proposals.push(DipProposal {
                            id,
                            from: a,
                            to: pl,
                            kind: ProposalKind::Coalition(h),
                            created_day: self.sim_days,
                            expires_day: self.sim_days + PROPOSAL_EXPIRY_DAYS,
                            reason: format!("Unite in a Grand Coalition to halt {hnm}'s expansion"),
                            terms: PeaceTerms::default(),
                        });
                        let anm = self.polity_name(a).to_string();
                        self.push_log(Some(a), format!("{anm} sends a dispatch proposing a Grand Coalition against {hnm}!"));
                        break;
                    }
                }
            }
        } else {
            // Normal bilateral alliances: peaceful realms with low friction / shared enemies bond.
            for a in 0..n {
                if self.polities[a].is_player || !self.polities[a].alive || !self.allies_of(a).is_empty() {
                    continue;
                }
                for b in 0..n {
                    if a == b || !self.polities[b].alive || self.dip_state(a, b) != DipState::Peace {
                        continue;
                    }
                    if self.allies_of(b).len() >= 2
                        || self.truce_remaining(a, b) > 0.0
                        || self.endgame_break_with_ctx(a, b, alive_realms, total_cities, &shares).is_some()
                        || self.endgame_break_with_ctx(b, a, alive_realms, total_cities, &shares).is_some()
                    {
                        continue;
                    }
                    let op = self.opinion_breakdown_with_ctx(a, b, &war_masks, heg, two_power_endgame).total;
                    if op < 12.0 || self.border_friction(a, b) > 12.0 {
                        continue;
                    }
                    // On global maps, only forge bilateral pacts with regional peers or realms sharing an enemy.
                    if n > 12 && cap_km(a, b) > 3600.0 && self.border_friction(a, b) <= 0.0 {
                        let shared_enemy = (0..n).any(|e| self.polities[e].alive && self.are_at_war(a, e) && self.are_at_war(b, e));
                        if !shared_enemy {
                            continue;
                        }
                    }
                    if self.polities[b].is_player {
                        if !has_prop(&self.proposals, a, b)
                            && prop_count_for(&self.proposals, b) < MAX_PLAYER_PROPOSALS
                            && self.rand() < 0.14
                        {
                            let id = self.next_id();
                            let anm = self.polity_name(a).to_string();
                            self.proposals.push(DipProposal {
                                id,
                                from: a,
                                to: b,
                                kind: ProposalKind::Alliance,
                                created_day: self.sim_days,
                                expires_day: self.sim_days + PROPOSAL_EXPIRY_DAYS,
                                reason: format!("Mutual defense, shared vision, and allied maritime trade (opinion {op:+.0})"),
                                terms: PeaceTerms::default(),
                            });
                            self.push_log(Some(a), format!("{anm} offers an Alliance! Open Diplomacy [D] to respond."));
                            break;
                        }
                    } else if a < b && self.rand() < 0.18 {
                        let _ = self.propose_alliance(a, b);
                        break;
                    }
                }
            }
        }

        // 2. Organic war declarations driven by border friction & frontier ambition.
        for a in 0..n {
            if self.polities[a].is_player || !self.polities[a].alive {
                continue;
            }
            let cur_wars = self.enemies_of(a).len();
            let my_armies: f32 = self.armies.iter().filter(|x| x.owner == a).map(|x| x.men_k).sum();
            let my_corps = self.armies.iter().filter(|x| x.owner == a).count();
            let min_corps = if n > 12 { 1 } else { 2 };
            let min_men = if n > 12 { 20.0 } else { 32.0 };
            if cur_wars >= 2 || my_corps < min_corps || my_armies < min_men || self.polities[a].treasury < 25.0 {
                continue;
            }
            // Pick the highest-tension peaceful neighbor we can attack.
            // Scale neighbor reach to the theater's own geography so continental maps
            // (Eurasia, Americas) still develop regional rivalries without altering Europe.
            let mut best: Option<(usize, f32)> = None;
            let base_reach: f32 = if n > 12 { 950.0 } else { 750.0 };
            let mut nearest_rival = f32::INFINITY;
            for b in 0..n {
                if a == b || !self.polities[b].alive || self.can_declare_war(a, b).is_err() {
                    continue;
                }
                nearest_rival = nearest_rival.min(min_city_km(a, b));
            }
            let reach_km = if nearest_rival.is_finite() {
                base_reach.max((nearest_rival * 1.75).min(2600.0))
            } else {
                base_reach
            };
            let prox_div = (reach_km / 34.0).max(25.0);
            for b in 0..n {
                if a == b || !self.polities[b].alive || self.can_declare_war(a, b).is_err() {
                    continue;
                }
                let fr = self.border_friction(a, b);
                let is_heg = heg == Some(b) || self.endgame_break_with_ctx(a, b, alive_realms, total_cities, &shares).is_some();
                // Check nearest city-to-city distance so maritime and continental neighbors also clash.
                let min_d = min_city_km(a, b);
                if fr < 5.0 && min_d > reach_km && !is_heg {
                    continue;
                }
                let their_men: f32 = self.armies.iter().filter(|x| x.owner == b).map(|x| x.men_k).sum();
                let op = self.opinion_breakdown_with_ctx(a, b, &war_masks, heg, two_power_endgame).total;
                if op > 15.0 && !is_heg {
                    continue;
                }
                // Don't start a war if massively outmatched unless backed by allies against a hegemon.
                let ally_men: f32 = self
                    .allies_of(a)
                    .into_iter()
                    .map(|al| self.armies.iter().filter(|x| x.owner == al).map(|x| x.men_k).sum::<f32>())
                    .sum();
                if (my_armies + 0.5 * ally_men) < their_men * 0.70 && !is_heg {
                    continue;
                }
                let frontier_ambition = if self.sim_days >= 60.0 && min_d <= nearest_rival * 1.25 + 150.0 {
                    9.0
                } else {
                    0.0
                };
                let score = fr * 1.4
                    + ((reach_km + 50.0) - min_d).max(0.0) / prox_div
                    + frontier_ambition
                    - op * 0.6
                    + self.difficulty.ai_war_score_bonus()
                    + if is_heg { 40.0 } else { 0.0 };
                if best.map_or(true, |x| score > x.1) {
                    best = Some((b, score));
                }
            }
            if let Some((b, score)) = best {
                let chance = if cur_wars == 0 {
                    (0.22 + (score / 180.0).min(0.45)).min(0.70)
                } else {
                    0.10
                };
                if score > 14.0 && self.rand() < chance {
                    let _ = self.declare_war(a, b);
                }
            }
        }

        // 3. Peace treaties: exhausted realms sue for peace, clear winners dictate terms.
        for a in 0..n {
            if self.polities[a].is_player || !self.polities[a].alive {
                continue;
            }
            let exhausted = self.polities[a].manpower_health() < 0.42
                || (self.polities[a].treasury < 8.0 && self.polities[a].net_income < 0.0)
                || self.enemies_of(a).len() >= 2;
            for b in 0..n {
                if a == b || !self.polities[b].alive || !self.are_at_war(a, b) || self.war_age(a, b) < 80.0 {
                    continue;
                }
                // Nobody lets a realm on the brink of supremacy off the hook lightly.
                if self.is_supremacy_claimant(b) && self.polities[a].manpower_health() > 0.25 {
                    continue;
                }
                let winning = self.war_score(a, b) >= 30.0;
                if !exhausted && !winning && self.war_age(a, b) < 400.0 {
                    continue;
                }
                if self.polities[b].is_player {
                    if has_prop(&self.proposals, a, b)
                        || prop_count_for(&self.proposals, b) >= MAX_PLAYER_PROPOSALS
                        || self.rand() >= 0.30
                    {
                        continue;
                    }
                    let terms = self.suggest_peace_terms(a, b);
                    if self.propose_peace(a, b, terms).is_ok() {
                        let anm = self.polity_name(a).to_string();
                        self.push_log(Some(a), format!("{anm} sends a peace envoy! Open Diplomacy [D] to respond."));
                        break;
                    }
                } else if self.rand() < 0.15 {
                    let terms = self.suggest_peace_terms(a, b);
                    if self.propose_peace(a, b, terms).is_ok() {
                        break;
                    }
                }
            }
        }
    }

    /// Steer AI technology selection and research patronage funding.
    /// Runs before spending so patronage adjusts `net_income` cleanly and never
    /// triggers unnecessary unit disbands or deficit oscillation.
    fn ai_manage_research(&mut self, pid: usize, under_threat: bool) {
        let Some(p) = self.polities.get(pid) else { return };
        if !p.alive {
            return;
        }
        let treasury = p.treasury;
        let cur_funding = p.tech.funding;
        let cur_cost = if treasury > 0.0 { cur_funding.gold_per_day() } else { 0.0 };
        let base_net = p.net_income + cur_cost;
        let at_war = !self.enemies_of(pid).is_empty();
        let my_ports = self.cities.iter().filter(|c| c.owner == pid && c.is_port()).count();
        let sea_trade = (p.trade_income - p.overland_trade_income).max(0.0);
        let maritime = my_ports >= 3 || (my_ports >= 1 && sea_trade >= p.harvest_income * 0.40);

        // 1. Actively steer tech choice at start of a new tech (or pivot to military tech early in war).
        let can_steer = p.tech.active.is_none()
            || p.tech.progress_rp < 15.0
            || ((at_war || under_threat)
                && p.tech.progress_rp < 40.0
                && !p.tech.active.is_some_and(|t| t.branch() == crate::tech::TechBranch::Warfare));
        if can_steer {
            use crate::tech::TechBranch::*;
            let warring = at_war || under_threat;
            let weight = |t: TechId| -> f32 {
                match (t.branch(), warring, maritime) {
                    (Warfare, true, _) => 3.2,
                    (Maritime, true, true) => 1.7,
                    (Maritime, true, false) => 0.8,
                    (Logistics, true, _) => 1.7,
                    (Signaling, true, _) => 1.2,
                    (Optics, true, _) => 1.0,
                    (Administration, true, _) => 1.0,
                    (Maritime, false, true) => 2.4,
                    (Maritime, false, false) => 1.4,
                    (Logistics, false, true) => 1.6,
                    (Logistics, false, false) => 2.4,
                    (Administration, false, _) => 1.7,
                    (Signaling, false, _) => 1.1,
                    (Warfare, false, _) => 1.2,
                    (Optics, false, _) => 0.9,
                }
            };
            // Cheapest reachable tech for what it is worth to this realm right now.
            let pick = self.polities[pid]
                .tech
                .available()
                .into_iter()
                .min_by(|&a, &b| (a.cost_rp() / weight(a)).total_cmp(&(b.cost_rp() / weight(b))));
            self.polities[pid].tech.active = pick;
        }

        // 2. Research patronage evaluated against pre-funding net income (including Crash for rich realms).
        let has_uni = self
            .cities
            .iter()
            .any(|c| c.owner == pid && c.has_or_building(CityBuilding::University));
        let extra_slots = self.polity_effects(pid).extra_slots;
        let can_build_first_uni = !has_uni
            && self.cities.iter().any(|c| {
                c.owner == pid
                    && !c.is_under_construction()
                    && c.building_in_progress.is_none()
                    && c.siege <= 0.0
                    && c.has_free_slot(extra_slots)
                    && c.size + 1e-4 >= CityBuilding::University.min_city_size()
            });
        let want_funding = if self.polities[pid].tech.active.is_none() {
            ResearchFunding::None
        } else if under_threat && treasury < 150.0 {
            ResearchFunding::None
        } else if can_build_first_uni && treasury < 130.0 {
            // Save for the first University before spending 1.5g/d on patronage: better RP/gold.
            ResearchFunding::None
        } else if base_net >= 14.0 && treasury >= 350.0 {
            ResearchFunding::National
        } else if (base_net >= 6.8 && treasury >= 220.0) || (base_net >= 5.2 && treasury >= 420.0) {
            ResearchFunding::Crash
        } else if (base_net >= 3.5 && treasury >= 145.0) || (base_net >= 2.5 && treasury >= 280.0) {
            ResearchFunding::Generous
        } else if (base_net >= 1.8 && treasury >= 95.0) || (base_net >= 1.2 && treasury >= 185.0) {
            ResearchFunding::Modest
        } else if treasury >= 65.0 && cur_funding != ResearchFunding::None && base_net >= cur_cost - 0.10 {
            // Small hysteresis band so patronage does not flap turn-to-turn.
            cur_funding
        } else if treasury >= 75.0 && base_net >= ResearchFunding::Modest.gold_per_day() + 0.15 {
            ResearchFunding::Modest
        } else {
            ResearchFunding::None
        };

        if want_funding != cur_funding {
            let new_cost = if treasury > 0.0 { want_funding.gold_per_day() } else { 0.0 };
            let delta = new_cost - cur_cost;
            let pol = &mut self.polities[pid];
            pol.tech.funding = want_funding;
            pol.upkeep = (pol.upkeep + delta).max(0.0);
            pol.net_income -= delta;
        }
    }

    /// Unified AI economic & tall investment planner: competes Universities,
    /// Grand Markets, Custom Houses, Stone Highways/Railways, Granaries,
    /// frontline fortifications, and territorial expansion (new Cities/Ports)
    /// on a common ROI-per-gold scale. Returns `true` when holding cash for a
    /// high-ROI investment so peacetime unit spam does not snipe the savings.
    fn ai_invest_development(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        pid: usize,
        under_threat: bool,
        at_war: bool,
        my_cities: &[(u32, f32, f32)],
        allow_expand: bool,
    ) -> bool {
        use std::collections::HashSet;

        #[derive(Clone, Copy)]
        enum AiInvestment {
            CityUpgrade(u32, CityBuilding),
            Road { from: SiteRef, to: SiteRef, tier: RoadTier },
            FoundCity(f32, f32),
        }

        #[derive(Clone, Copy)]
        struct Cand {
            roi: f32,
            cost: f32,
            can_save: bool,
            kind: AiInvestment,
        }

        let Some(p) = self.polities.get(pid) else { return false };
        if !p.alive {
            return false;
        }

        let max_actions = if p.treasury > 240.0 { 2 } else { 1 };
        let cash_buffer = if under_threat {
            55.0
        } else if at_war {
            22.0
        } else {
            18.0
        };

        // Precompute non-allied rival site unit vectors for fast dot-product fortification scoring.
        let rival_sites_u: Vec<Vec3> = self
            .cities
            .iter()
            .filter(|c| c.owner != pid && !self.is_friendly(pid, c.owner))
            .map(|c| latlon_to_unit(c.lat, c.lon))
            .collect();
        let cos_350 = (350.0 / crate::continuum::EARTH_RADIUS_KM).cos();
        let cos_600 = (600.0 / crate::continuum::EARTH_RADIUS_KM).cos();

        let mut holding_cash = false;
        let mut expanded_this_turn = false;

        for _ in 0..max_actions {
            let p = &self.polities[pid];
            let treasury = p.treasury;
            let cur_fund_cost = if treasury > 0.0 { p.tech.funding.gold_per_day() } else { 0.0 };
            let base_net = p.net_income + cur_fund_cost;
            let health = p.manpower_health();
            let eff = self.polity_effects(pid);
            let price = self.price_mult(pid);
            let roomy = |c: &City| c.has_free_slot(eff.extra_slots) && !c.is_restless();
            let has_carto = p.tech.has(TechId::Cartography);
            let has_artillery = p.tech.has(TechId::Artillery);
            let techs_remaining = TechId::ALL.len().saturating_sub(p.tech.unlocked.len());
            let my_port_count = self.cities.iter().filter(|c| c.owner == pid && c.is_port()).count();
            let my_city_count = self.cities.iter().filter(|c| c.owner == pid).count();

            let mut cands: Vec<Cand> = Vec::new();

            // A. Universities: pick highest civic_scale eligible city, scaled by diminishing returns.
            if techs_remaining > 0 && (base_net >= 0.20 || treasury > 140.0) {
                let unis = self
                    .cities
                    .iter()
                    .filter(|c| c.owner == pid && c.has_or_building(CityBuilding::University))
                    .count();
                if unis < 4 {
                    if let Some((cid, scale)) = self
                        .cities
                        .iter()
                        .filter(|c| {
                            c.owner == pid
                                && !c.is_under_construction()
                                && c.building_in_progress.is_none()
                        && roomy(c)
                                && c.siege <= 0.0
                                && !c.has_building(CityBuilding::University)
                                && c.size + 1e-4 >= CityBuilding::University.min_city_size()
                        })
                        .map(|c| (c.id, c.civic_scale()))
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                    {
                        let marginal_rp =
                            eff.university_rp * scale * UNIVERSITY_DIMINISHING_FACTOR.powi(unis as i32);
                        let val = marginal_rp * 2.6 - CityBuilding::University.upkeep();
                        if val > 0.10 {
                            let cost = CityBuilding::University.cost() * price;
                            cands.push(Cand {
                                roi: val / cost,
                                cost,
                                can_save: true,
                                kind: AiInvestment::CityUpgrade(cid, CityBuilding::University),
                            });
                        }
                    }
                }
            }

            // B. Grand Markets: huge compounding tax + exports + overland wealth + basin pull.
            if has_carto {
                let mut best_mkt: Option<(u32, f32)> = None;
                for c in self.cities.iter().filter(|c| {
                    c.owner == pid
                        && !c.is_under_construction()
                        && c.building_in_progress.is_none()
                        && roomy(c)
                        && c.siege <= 0.0
                        && !c.has_building(CityBuilding::Market)
                        && c.size + 1e-4 >= CityBuilding::Market.min_city_size()
                }) {
                    let scale = c.civic_scale();
                    let val = MARKET_TAX_PER_DAY * scale + 0.14 * scale + 0.25 * c.road_trade
                        - CityBuilding::Market.upkeep();
                    if val > 0.12 && best_mkt.map_or(true, |b| val > b.1) {
                        best_mkt = Some((c.id, val));
                    }
                }
                if let Some((cid, val)) = best_mkt {
                    let cost = CityBuilding::Market.cost() * price;
                    cands.push(Cand {
                        roi: val / cost,
                        cost,
                        can_save: true,
                        kind: AiInvestment::CityUpgrade(cid, CityBuilding::Market),
                    });
                }
            }

            // C. Custom Houses: target highest-trade / export coastal cities, skip barren outposts.
            if has_carto {
                let mut best_ch: Option<(u32, f32)> = None;
                for c in self.cities.iter().filter(|c| {
                    c.owner == pid
                        && !c.is_under_construction()
                        && c.is_port()
                        && c.building_in_progress.is_none()
                        && roomy(c)
                        && c.siege <= 0.0
                        && !c.has_building(CityBuilding::CustomHouse)
                }) {
                    let Some(h) = &c.harbour else { continue };
                    let val = 0.30 * h.own_trade + 0.20 * h.export_wealth + 0.20 * c.road_trade
                        - CityBuilding::CustomHouse.upkeep();
                    if val >= 0.10 && best_ch.map_or(true, |b| val > b.1) {
                        best_ch = Some((c.id, val));
                    }
                }
                if let Some((cid, val)) = best_ch {
                    let cost = CityBuilding::CustomHouse.cost() * price;
                    cands.push(Cand {
                        roi: val / cost,
                        cost,
                        can_save: true,
                        kind: AiInvestment::CityUpgrade(cid, CityBuilding::CustomHouse),
                    });
                }
            }

            // D. Stone Highways & Railways: ROI-scored across top cities (domestic + peaceful links).
            if let Some(tier) = eff.max_road_tier {
                if base_net >= 0.12 || treasury > 150.0 {
                    let owned_tier_roads = self.roads.iter().filter(|r| r.owner == pid && r.tier >= tier).count();
                    let road_cap = (my_city_count + 2).min(24);
                    if owned_tier_roads < road_cap {
                        let mut connected: HashSet<SiteRef> = HashSet::new();
                        let mut degree: HashMap<SiteRef, usize> = HashMap::new();
                        for r in &self.roads {
                            connected.insert(r.from);
                            connected.insert(r.to);
                            *degree.entry(r.from).or_insert(0) += 1;
                            *degree.entry(r.to).or_insert(0) += 1;
                        }
                        let from_sites: Vec<SiteRef> = {
                            let mut cs: Vec<(u32, f32)> = self
                                .cities
                                .iter()
                                .filter(|c| c.owner == pid && !c.is_under_construction() && c.siege <= 0.0)
                                .map(|c| {
                                    let bw = if c.basin_wealth > 0.0 {
                                        c.basin_wealth
                                    } else {
                                        c.estimate_initial_basin()
                                    };
                                    let hb = c.harbour.as_ref().map_or(0.0, |h| h.export_wealth + h.own_trade);
                                    (c.id, bw + c.size + hb)
                                })
                                .collect();
                            cs.sort_by(|a, b| b.1.total_cmp(&a.1));
                            cs.into_iter().take(16).map(|(id, _)| SiteRef::City(id)).collect()
                        };

                        let mut seen_pairs: HashSet<(SiteRef, SiteRef)> = HashSet::new();
                        let max_road_cost = if base_net >= 1.5 {
                            230.0
                        } else {
                            (treasury.max(115.0) * 1.45).min(200.0)
                        };
                        let mut best_road: Option<(f32, f32, bool, SiteRef, SiteRef)> = None;

                        // Precompute site coordinates, unit vectors, and overland wealth once to avoid
                        // O(from * all_sites) linear city scans, trig, and String clones.
                        let max_km = tier.max_length_km();
                        let cos_max_km = (max_km / crate::continuum::EARTH_RADIUS_KM).cos();
                        let cos_55 = (55.0 / crate::continuum::EARTH_RADIUS_KM).cos();
                        let cos_90 = (90.0 / crate::continuum::EARTH_RADIUS_KM).cos();
                        let all_sites: Vec<(SiteRef, usize, f32, f32, Vec3, bool, f32)> = self
                            .cities
                            .iter()
                            .filter(|c| !c.is_under_construction() && !self.are_at_war(pid, c.owner))
                            .map(|c| {
                                (
                                    SiteRef::City(c.id),
                                    c.owner,
                                    c.lat,
                                    c.lon,
                                    latlon_to_unit(c.lat, c.lon),
                                    c.is_port(),
                                    Self::city_overland_wealth_fast(c, None),
                                )
                            })
                            .collect();
                        let site_pos_u: HashMap<SiteRef, (usize, f32, f32, Vec3, bool, f32)> = all_sites
                            .iter()
                            .map(|&(sr, o, la, lo, u, is_p, w)| (sr, (o, la, lo, u, is_p, w)))
                            .collect();
                        let mut existing_roads: HashMap<(SiteRef, SiteRef), (RoadTier, f32, bool)> =
                            HashMap::with_capacity(self.roads.len());
                        let mut tier_road_u: Vec<(SiteRef, SiteRef, Vec3, Vec3)> = Vec::new();
                        let city_u_by_ref: HashMap<SiteRef, Vec3> = self
                            .cities
                            .iter()
                            .filter(|c| !c.is_under_construction())
                            .map(|c| (SiteRef::City(c.id), latlon_to_unit(c.lat, c.lon)))
                            .collect();
                        for r in &self.roads {
                            let key = if r.from <= r.to { (r.from, r.to) } else { (r.to, r.from) };
                            existing_roads.insert(key, (r.tier, r.length_km, r.is_complete()));
                            if r.tier >= tier {
                                if let (Some(&ru1), Some(&ru2)) = (city_u_by_ref.get(&r.from), city_u_by_ref.get(&r.to)) {
                                    tier_road_u.push((r.from, r.to, ru1, ru2));
                                }
                            }
                        }

                        let mut near_tier_roads: Vec<(SiteRef, SiteRef, Vec3, Vec3)> = Vec::new();
                        for from in from_sites {
                            let Some(&(o1, la1, lo1, u1, p1, wa)) = site_pos_u.get(&from) else { continue };
                            let deg_from = degree.get(&from).copied().unwrap_or(0);
                            let (sx, sy) = world.latlon_to_px(la1, lo1);
                            let c1 = world.land_component(sx, sy, self.era);
                            near_tier_roads.clear();
                            for &tr in &tier_road_u {
                                if u1.dot(tr.2) > cos_90 || u1.dot(tr.3) > cos_90 {
                                    near_tier_roads.push(tr);
                                }
                            }

                            for &(to, o2, la2, lo2, u2, p2, wb) in &all_sites {
                                if to == from || (o1 != pid && o2 != pid) {
                                    continue;
                                }
                                let dot = u1.dot(u2);
                                if dot < cos_max_km || dot > cos_55 {
                                    continue;
                                }
                                let pair = if from <= to { (from, to) } else { (to, from) };
                                if !seen_pairs.insert(pair) {
                                    continue;
                                }
                                let d = dot.clamp(-1.0, 1.0).acos() * crate::continuum::EARTH_RADIUS_KM;
                                let (cost, km, is_upgrade) = if let Some(&(ex_tier, ex_km, ex_done)) = existing_roads.get(&pair) {
                                    if !ex_done || ex_tier >= tier {
                                        continue;
                                    }
                                    let upg = (tier.build_cost(ex_km) - ex_tier.build_cost(ex_km) * 0.65).max(25.0).round();
                                    (upg, ex_km, true)
                                } else {
                                    if deg_from >= 4 || degree.get(&to).copied().unwrap_or(0) >= 4 {
                                        continue;
                                    }
                                    if d < 55.0 || d > max_km {
                                        continue;
                                    }
                                    let est_km = d * 1.12;
                                    (tier.build_cost(est_km), d, false)
                                };
                                if cost > max_road_cost {
                                    continue;
                                }
                                let (gx, gy) = world.latlon_to_px(la2, lo2);
                                if world.land_component(gx, gy, self.era) != c1 {
                                    continue;
                                }
                                let dup_corridor = near_tier_roads.iter().any(|&(rf, rt, ru1, ru2)| {
                                    if (rf == from && rt == to) || (rf == to && rt == from) {
                                        return false;
                                    }
                                    (u1.dot(ru1) > cos_90 && u2.dot(ru2) > cos_90)
                                        || (u1.dot(ru2) > cos_90 && u2.dot(ru1) > cos_90)
                                });
                                if dup_corridor {
                                    continue;
                                }
                                let est_km_for_trade = if is_upgrade { km } else { km * 1.12 };
                                let est_trade = self.estimate_road_trade_delta_fast(
                                    pid,
                                    o1,
                                    la1,
                                    wa,
                                    o2,
                                    la2,
                                    wb,
                                    d,
                                    tier,
                                    est_km_for_trade,
                                    is_upgrade,
                                );
                                let domestic = o2 == pid;
                                let allied = !domestic && self.is_friendly(pid, o2);
                                let connects_new_domestic =
                                    !connected.contains(&from) || (domestic && !connected.contains(&to));
                                if est_trade < 0.04
                                    && !(domestic && connects_new_domestic && km >= OVERLAND_MIN_SPAN_KM)
                                {
                                    continue;
                                }
                                let pref = if domestic {
                                    1.10
                                } else if allied {
                                    1.05
                                } else {
                                    0.90
                                };
                                let mut strat_bonus = 0.0f32;
                                if domestic && connects_new_domestic && km >= OVERLAND_MIN_SPAN_KM {
                                    strat_bonus += 0.12;
                                }
                                if tier == RoadTier::Rail {
                                    if domestic {
                                        strat_bonus += 0.16;
                                    } else if allied {
                                        strat_bonus += 0.08;
                                    }
                                }
                                if (p1 || p2) && (domestic || allied) {
                                    strat_bonus += 0.06;
                                }
                                let upkeep_delta = if is_upgrade {
                                    tier.upkeep() - RoadTier::Road.upkeep()
                                } else {
                                    tier.upkeep()
                                };
                                let val = est_trade * 1.35 * pref + strat_bonus - upkeep_delta;
                                if val <= 0.06 {
                                    continue;
                                }
                                let roi = val / cost.max(25.0);
                                let can_save = is_upgrade || km <= tier.max_length_km() * 0.85;
                                if best_road.map_or(true, |b| roi > b.0) {
                                    best_road = Some((roi, cost, can_save, from, to));
                                }
                            }
                        }
                        if let Some((roi, cost, can_save, from, to)) = best_road {
                            cands.push(Cand {
                                roi,
                                cost,
                                can_save,
                                kind: AiInvestment::Road { from, to, tier },
                            });
                        }
                    }
                }
            }

            // E. Granaries: urban levy recovery + exports + size growth; higher urgency when manpower strained.
            {
                let strain = (1.0 - health).clamp(0.0, 1.0);
                let mut best_grn: Option<(u32, f32)> = None;
                for c in self.cities.iter().filter(|c| {
                    c.owner == pid
                        && !c.is_under_construction()
                        && c.building_in_progress.is_none()
                        && roomy(c)
                        && c.siege <= 0.0
                        && !c.has_building(CityBuilding::Granary)
                        && c.size + 1e-4 >= CityBuilding::Granary.min_city_size()
                }) {
                    let scale = c.civic_scale();
                    let val = (0.14 + 0.34 * strain) * scale - CityBuilding::Granary.upkeep();
                    if val > 0.08 && best_grn.map_or(true, |b| val > b.1) {
                        best_grn = Some((c.id, val));
                    }
                }
                if let Some((cid, val)) = best_grn {
                    let cost = CityBuilding::Granary.cost() * price;
                    cands.push(Cand {
                        roi: val / cost,
                        cost,
                        can_save: strain > 0.35,
                        kind: AiInvestment::CityUpgrade(cid, CityBuilding::Granary),
                    });
                }
            }

            // F. Frontline fortifications & military infrastructure (never spam forts in deep-rear villages).
            if base_net >= 0.15 || treasury > 160.0 {
                let war_mult = if under_threat {
                    1.65
                } else if at_war {
                    1.35
                } else {
                    0.80
                };
                let mut best_fort: Option<(u32, CityBuilding, f32)> = None;
                let mut best_depot: Option<(u32, f32)> = None;
                for c in self.cities.iter().filter(|c| {
                    c.owner == pid && !c.is_under_construction() && c.building_in_progress.is_none() && c.siege <= 0.0 && !c.is_restless()
                }) {
                    let cu = latlon_to_unit(c.lat, c.lon);
                    let max_dot = rival_sites_u
                        .iter()
                        .map(|&ru| cu.dot(ru))
                        .fold(-1.0f32, f32::max);
                    let exposed = max_dot > cos_600 || (c.is_capital && (at_war || under_threat || treasury > 190.0));
                    if !exposed {
                        continue;
                    }
                    let border_urg = if max_dot > cos_350 {
                        1.0
                    } else if max_dot > cos_600 {
                        0.6
                    } else {
                        0.35
                    };
                    if !c.has_building(CityBuilding::Fortress) && roomy(c) {
                        let val = (0.24 + 0.20 * border_urg) * war_mult - CityBuilding::Fortress.upkeep();
                        let roi = val / (CityBuilding::Fortress.cost() * price);
                        if val > 0.08 && best_fort.map_or(true, |b| roi > b.2) {
                            best_fort = Some((c.id, CityBuilding::Fortress, roi));
                        }
                    } else if has_artillery && c.has_building(CityBuilding::Fortress) && !c.has_building(CityBuilding::Bastion) {
                        let val = (0.34 + 0.24 * border_urg) * war_mult - CityBuilding::Bastion.upkeep();
                        let roi = val / (CityBuilding::Bastion.cost() * price);
                        if val > 0.08 && best_fort.map_or(true, |b| roi > b.2) {
                            best_fort = Some((c.id, CityBuilding::Bastion, roi));
                        }
                    }
                    if (at_war || health < 0.78) && !c.has_building(CityBuilding::Depot) && roomy(c) {
                        let strain = (1.0 - health).clamp(0.0, 1.0);
                        let val = (0.14 + 0.18 * strain + 0.08 * border_urg) * war_mult
                            - CityBuilding::Depot.upkeep();
                        let roi = val / (CityBuilding::Depot.cost() * price);
                        if val > 0.08 && best_depot.map_or(true, |b| roi > b.1) {
                            best_depot = Some((c.id, roi));
                        }
                    }
                }
                if let Some((cid, b, roi)) = best_fort {
                    cands.push(Cand {
                        roi,
                        cost: b.cost() * price,
                        can_save: under_threat || at_war,
                        kind: AiInvestment::CityUpgrade(cid, b),
                    });
                }
                if let Some((cid, roi)) = best_depot {
                    cands.push(Cand {
                        roi,
                        cost: CityBuilding::Depot.cost() * price,
                        can_save: false,
                        kind: AiInvestment::CityUpgrade(cid, CityBuilding::Depot),
                    });
                }

                // Naval Drydock (cap 1-2 in top coastal cities) and Coastal Battery (high-trade or exposed ports).
                let drydocks = self
                    .cities
                    .iter()
                    .filter(|c| c.owner == pid && c.is_port() && c.has_or_building(CityBuilding::Drydock))
                    .count();
                let drydock_cap = if my_port_count >= 4 { 2 } else { 1 };
                if drydocks < drydock_cap {
                    if let Some((cid, w)) = self
                        .cities
                        .iter()
                        .filter(|c| {
                            c.owner == pid
                                && !c.is_under_construction()
                                && c.is_port()
                                && c.building_in_progress.is_none()
                        && roomy(c)
                                && c.siege <= 0.0
                                && !c.has_building(CityBuilding::Drydock)
                        })
                        .filter_map(|c| c.harbour.as_ref().map(|h| (c.id, h.export_wealth + h.own_trade)))
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                    {
                        if w > 0.25 || my_port_count == 1 {
                            let val = (0.18 + 0.10 * w.min(1.5)) * if at_war { 1.25 } else { 0.90 }
                                - CityBuilding::Drydock.upkeep();
                            if val > 0.08 {
                                cands.push(Cand {
                                    roi: val / (CityBuilding::Drydock.cost() * price),
                                    cost: CityBuilding::Drydock.cost() * price,
                                    can_save: false,
                                    kind: AiInvestment::CityUpgrade(cid, CityBuilding::Drydock),
                                });
                            }
                        }
                    }
                }
                let mut best_hfort: Option<(u32, f32)> = None;
                for c in self.cities.iter().filter(|c| {
                    c.owner == pid
                        && !c.is_under_construction()
                        && c.is_port()
                        && c.building_in_progress.is_none()
                        && roomy(c)
                        && c.siege <= 0.0
                        && !c.has_building(CityBuilding::HarbourFort)
                }) {
                    let Some(h) = &c.harbour else { continue };
                    let trade_v = h.own_trade + h.transit_cargo;
                    if trade_v < 0.25 && h.blockade < 0.05 {
                        let pu = latlon_to_unit(c.lat, c.lon);
                        let near_exposed = rival_sites_u.iter().any(|&ru| pu.dot(ru) >= cos_600);
                        if !near_exposed {
                            continue;
                        }
                    }
                    let val = (0.14 + 0.22 * trade_v.min(1.2) + 0.25 * h.blockade) * war_mult
                        - CityBuilding::HarbourFort.upkeep();
                    let roi = val / (CityBuilding::HarbourFort.cost() * price);
                    if val > 0.08 && best_hfort.map_or(true, |b| roi > b.1) {
                        best_hfort = Some((c.id, roi));
                    }
                }
                if let Some((cid, roi)) = best_hfort {
                    cands.push(Cand {
                        roi,
                        cost: CityBuilding::HarbourFort.cost() * price,
                        can_save: false,
                        kind: AiInvestment::CityUpgrade(cid, CityBuilding::HarbourFort),
                    });
                }
            }

            // G. Territorial expansion (new inland & coastal Cities) competing cleanly on ROI.
            if allow_expand && !under_threat && !expanded_this_turn {
                if treasury >= CITY_COST * price && my_city_count < 28 {
                    if let Some((la, lo, daily_val)) = self.ai_city_site(world, snap, pid, my_cities) {
                        if daily_val > 0.08 {
                            cands.push(Cand {
                                roi: daily_val / (CITY_COST * price),
                                cost: CITY_COST * price,
                                can_save: false,
                                kind: AiInvestment::FoundCity(la, lo),
                            });
                        }
                    }
                }
                if treasury >= CITY_COST * price && my_port_count < 10 && my_city_count < 28 {
                    if let Some((la, lo, daily_val)) = self.ai_port_site(world, snap, pid, my_cities) {
                        if daily_val > 0.08 {
                            cands.push(Cand {
                                roi: daily_val / (CITY_COST * price),
                                cost: CITY_COST * price,
                                can_save: false,
                                kind: AiInvestment::FoundCity(la, lo),
                            });
                        }
                    }
                }
            }

            cands.retain(|c| c.roi >= 0.0018);
            cands.sort_by(|a, b| b.roi.total_cmp(&a.roi));

            if cands.is_empty() {
                break;
            }

            // Decide whether to buy the best candidate now, hold cash for a high-ROI target,
            // or fall through to the best immediately affordable option.
            let mut acted = false;
            for (idx, cand) in cands.iter().enumerate() {
                let need = cand.cost + cash_buffer;
                if self.polities[pid].treasury >= need {
                    let ok = match cand.kind {
                        AiInvestment::CityUpgrade(cid, b) => self.build_city_upgrade(pid, cid, b).is_ok(),
                        AiInvestment::Road { from, to, tier } => self.build_road(world, pid, from, to, tier).is_ok(),
                        AiInvestment::FoundCity(la, lo) => {
                            let ok = self.found_city(world, snap, pid, la, lo).is_ok();
                            if ok {
                                expanded_this_turn = true;
                                self.outlook_cache.0.fingerprint = 0;
                            }
                            ok
                        }
                    };
                    if ok {
                        acted = true;
                        break;
                    }
                    // Execution failed (e.g. road A* detour exceeded max_length): try next candidate.
                    continue;
                }
                // Not enough cash yet: hold cash if this top candidate has strong ROI and is
                // reachable within ~120 days at current pre-funding net income.
                if idx == 0
                    && cand.can_save
                    && cand.roi >= 0.0040
                    && cand.cost <= 230.0
                    && base_net > 0.15
                    && (need - self.polities[pid].treasury) / base_net <= 120.0
                {
                    holding_cash = true;
                    break;
                }
            }

            if !acted || holding_cash {
                break;
            }
        }

        holding_cash
    }

    #[cfg(test)]
    fn ai_act(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize) {
        let _ = self.ai_act_with_ctx(world, snap, pid);
    }

    fn ai_act_with_ctx(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        pid: usize,
    ) -> Option<PolitySightCache> {
        const AI_ROUTE_BUDGET: usize = 6;
        let my_cities: Vec<(u32, f32, f32)> =
            self.cities.iter().filter(|c| c.owner == pid).map(|c| (c.id, c.lat, c.lon)).collect();
        let my_ports_full: Vec<(u32, f32, f32, f32)> = self
            .cities
            .iter()
            .filter(|c| c.owner == pid && c.is_port())
            .map(|c| (c.id, c.lat, c.lon, c.siege))
            .collect();
        if my_cities.is_empty() {
            return None;
        }
        let cities_len_before = self.cities.len();
        // Refresh this realm's own fog-of-war intel (no AI omniscience).
        let sight_cache = self.build_sight_cache(pid);
        self.update_ai_intel_with_cache(snap, pid, &sight_cache);
        // Hostile land armies currently inside this realm's (or its allies') live vision.
        let visible_enemies: Vec<(u32, usize, f32, f32, f32)> = self
            .armies
            .iter()
            .filter(|a| self.are_at_war(pid, a.owner) && !a.embarked && self.sight_cache_sees(&sight_cache, snap, a.lat, a.lon))
            .map(|a| (a.id, a.owner, a.lat, a.lon, a.men_k))
            .collect();

        // Threatened sites (both cities and ports): visible enemy armies within 500 km or actively besieging.
        struct SiteThreat {
            lat: f32,
            lon: f32,
            siege: f32,
            score: f32,
            enemy_men: f32,
            enemy_id: Option<u32>,
            enemy_pos: Option<(f32, f32)>,
        }
        let mut threats: Vec<SiteThreat> = Vec::new();
        let all_my_sites: Vec<(f32, f32, f32)> = self
            .cities
            .iter()
            .filter(|c| c.owner == pid)
            .map(|c| (c.lat, c.lon, c.siege))
            .collect();
        for &(sl, so, siege) in &all_my_sites {
            let mut score = if siege > 0.0 { 3.0 + siege } else { 0.0 };
            let mut enemy_men = 0.0_f32;
            let mut closest_enemy: Option<(u32, f32, f32, f32)> = None;
            for &(aid, _, al, ao, men) in &visible_enemies {
                let d = great_circle_km(sl, so, al, ao);
                if d < 500.0 {
                    score += (men / TARGET_ARMY_LEVY_K) * (1.0 - d / 500.0);
                    enemy_men += men;
                    if closest_enemy.map_or(true, |c| d < c.3) {
                        closest_enemy = Some((aid, al, ao, d));
                    }
                }
            }
            if siege > 0.0 && enemy_men < 1.0 {
                enemy_men = 18.0;
            }
            if score > 0.05 {
                threats.push(SiteThreat {
                    lat: sl,
                    lon: so,
                    siege,
                    score,
                    enemy_men,
                    enemy_id: closest_enemy.map(|c| c.0),
                    enemy_pos: closest_enemy.map(|c| (c.1, c.2)),
                });
            }
        }
        // Help relieve nearby besieged allied cities when our own heartland is safe
        // and we are actually at war with the besieger (truced allies cannot fight them).
        for ac in self.cities.iter().filter(|c| {
            self.are_allied(pid, c.owner)
                && c.siege > 0.0
                && c.siege_by.is_some_and(|att| self.are_at_war(pid, att))
        }) {
            let near_us = all_my_sites.iter().any(|&(sl, so, _)| great_circle_km(sl, so, ac.lat, ac.lon) < 550.0);
            if !near_us {
                continue;
            }
            let enemy_men: f32 = visible_enemies
                .iter()
                .filter(|&&(_, _, al, ao, _)| great_circle_km(ac.lat, ac.lon, al, ao) < 220.0)
                .map(|x| x.4)
                .sum::<f32>()
                .max(15.0);
            threats.push(SiteThreat {
                lat: ac.lat,
                lon: ac.lon,
                siege: ac.siege,
                score: 1.8 + 0.5 * ac.siege,
                enemy_men,
                enemy_id: None,
                enemy_pos: None,
            });
        }
        threats.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Peacetime foreign armies parked near our sites: not enemies (never sallied
        // against), but worth garrisoning the threatened site at reduced weight.
        let mut watch: Vec<SiteThreat> = Vec::new();
        {
            // Only realms we already hold a real grievance against (not passing columns
            // or frontier garrisons standing at their own sites).
            let intruders: Vec<(f32, f32, f32)> = self
                .armies
                .iter()
                .filter(|a| {
                    a.owner != pid
                        && !a.embarked
                        && self.dip_state(pid, a.owner) == DipState::Peace
                        && self.trespass_grievance(pid, a.owner) >= TRESPASS_WATCH_GRIEVANCE
                        && self.sight_cache_sees(&sight_cache, snap, a.lat, a.lon)
                })
                .map(|a| (a.lat, a.lon, a.men_k))
                .collect();
            for &(sl, so, _) in &all_my_sites {
                let mut score = 0.0_f32;
                let mut men = 0.0_f32;
                for &(al, ao, m) in &intruders {
                    let d = great_circle_km(sl, so, al, ao);
                    if d < TRESPASS_WATCH_KM {
                        score += TRESPASS_WATCH_WEIGHT * (m / TARGET_ARMY_LEVY_K) * (1.0 - d / TRESPASS_WATCH_KM);
                        men += m;
                    }
                }
                if score > 0.05 && !threats.iter().any(|t| great_circle_km(t.lat, t.lon, sl, so) < 100.0) {
                    watch.push(SiteThreat {
                        lat: sl,
                        lon: so,
                        siege: 0.0,
                        score,
                        // Cover most of their strength: enough to hold the walls, not to start a war.
                        enemy_men: men * 0.75,
                        enemy_id: None,
                        enemy_pos: None,
                    });
                }
            }
            watch.sort_by(|a, b| b.score.total_cmp(&a.score));
        }
        let watch_men: f32 = watch.iter().map(|t| t.enemy_men).fold(0.0, f32::max);

        // ---- 0. Housekeeping: research patronage, consolidate remnants, shed units when broke ----
        self.ai_manage_research(pid, !threats.is_empty());
        for _ in 0..2 {
            if !self.ai_merge_remnants(pid) {
                break;
            }
        }
        let my_armies = self.armies.iter().filter(|a| a.owner == pid).count();
        let my_total_men: f32 = self.armies.iter().filter(|a| a.owner == pid).map(|a| a.men_k).sum();
        let my_fleets = self.fleets.iter().filter(|f| f.owner == pid).count();
        let my_ports: Vec<(f32, f32)> = my_ports_full.iter().map(|&(_, la, lo, _)| (la, lo)).collect();
        let at_war = !self.enemies_of(pid).is_empty();
        let under_threat = !threats.is_empty();
        let treasury = self.polities[pid].treasury;
        let net = self.polities[pid].net_income;
        let reserve = if threats.is_empty() { 25.0 } else { 5.0 };
        let under_siege = all_my_sites.iter().any(|s| s.2 > 0.0);
        let can_shed = my_armies > 2 || (my_armies == 2 && !under_siege) || my_fleets > 0;
        let bleeding = (treasury < 10.0 && net < -0.35) || (treasury <= 0.0 && net < 0.0);
        if bleeding && can_shed {
            let _ = self.ai_disband_one(world, snap, pid, my_armies == 2 && under_siege);
        }

        // ---- 1. Mobilization & Economic Growth ----
        // Measure active homeland invasion (visible enemy armies inside our territory or within 220 km of our sites).
        let invader_men: f32 = visible_enemies
            .iter()
            .filter(|&&(_, eowner, al, ao, _)| {
                let near_site = all_my_sites.iter().any(|&(sl, so, _)| great_circle_km(sl, so, al, ao) < 220.0);
                let f = snap.sample_land(al, ao);
                let ours = f[pid.min(MAX_POLITIES - 1)];
                let theirs = f[eowner.min(MAX_POLITIES - 1)];
                near_site || (ours >= SUPPLIED_LEVEL && ours > theirs)
            })
            .map(|x| x.4)
            .sum();

        let roll = self.rand();
        let existential = under_threat && my_armies == 0;
        let war_emergency = under_siege
            || (invader_men > my_total_men * 0.95 && invader_men >= 12.0 && treasury > ARMY_COST + 65.0 && net >= -0.45);
        let lane_trouble = self.lanes.iter().any(|l| l.owner == pid && l.throughput < 0.75);
        let sea_trade = (self.polities[pid].trade_income - self.polities[pid].overland_trade_income).max(0.0);
        let escort = !my_ports.is_empty()
            && ((my_fleets == 0 && sea_trade > 0.4) || (lane_trouble && my_fleets < my_ports.len().max(1)));

        // When not actively under homeland threat (and holding an adequate field garrison),
        // let the unified economic/tall investment planner run FIRST so prolonged wars and
        // peacetime unit spam do not starve Universities, Markets, Custom Houses, and Roads/Rails.
        let mut holding_for_econ = false;
        let min_garrison = if at_war { 2.min(my_cities.len().max(1)) } else { 1 };
        let econ_first = !under_threat && !existential && !war_emergency && my_armies >= min_garrison && !escort;
        if econ_first {
            holding_for_econ = self.ai_invest_development(world, snap, pid, false, at_war, &my_cities, !at_war || treasury > CITY_COST + 95.0);
        }

        let treasury = self.polities[pid].treasury;
        let net = self.polities[pid].net_income;
        let health = self.polities[pid].manpower_health();
        let peace_army_cap = (1 + (my_cities.len() + 1) / 2).clamp(2, 6)
            + usize::from(treasury > 340.0)
            // Realms with gold to burn keep larger standing armies.
            + ((treasury - 700.0) / 500.0).clamp(0.0, 4.0) as usize;
        let war_army_cap = (my_cities.len() + 2).clamp(3, 10);
        let peace_fleet_cap = (1 + my_ports.len() / 2).clamp(1, 4);
        let war_fleet_cap = (my_ports.len() + 2).clamp(2, 8);
        let allow_more_armies = existential
            || war_emergency
            || (under_threat && my_armies < war_army_cap && (my_armies < 2 || health >= 0.22))
            || (at_war && !holding_for_econ && my_armies < war_army_cap && (my_armies < 2 || health >= 0.24))
            || (!at_war && !holding_for_econ && my_armies < peace_army_cap)
            || (watch_men > 0.0 && watch_men > my_total_men && my_armies < peace_army_cap);
        let army_headroom = net >= AI_ARMY_MIN_NET;
        let want_army = allow_more_armies
            && treasury > ARMY_COST + reserve
            && (army_headroom || existential || war_emergency)
            && (war_emergency || under_threat || at_war || watch_men > my_total_men || roll < 0.55);
        let fleet_funds = treasury > self.fleet_price(pid) + 0.4 * reserve;
        let allow_more_fleets = (escort && my_fleets < war_fleet_cap)
            || (at_war && !holding_for_econ && my_fleets < war_fleet_cap)
            || (!at_war && !holding_for_econ && my_fleets < peace_fleet_cap);
        let want_fleet = !my_ports.is_empty()
            && allow_more_fleets
            && (net >= AI_FLEET_MIN_NET || (escort && net >= AI_ESCORT_MIN_NET))
            && roll < 0.70;
        let mut built = false;
        let fleet_first = escort && want_fleet && !existential && !war_emergency && (my_armies > 0 || !under_threat);
        if fleet_first && fleet_funds {
            if let Some((la, lo)) = self.ai_launch_port(snap, pid, Some(&sight_cache)) {
                built = self.try_build_fleet(world, snap, pid, la, lo).is_ok();
            }
        }
        let want_army = want_army && !(fleet_first && !built && self.ai_launch_port(snap, pid, Some(&sight_cache)).is_some());
        if !built && want_army {
            let max_raise = if (war_emergency || net >= 2.0 * AI_ARMY_MIN_NET) && treasury > 2.0 * ARMY_COST + 100.0 {
                2
            } else {
                1
            };
            for _ in 0..max_raise {
                if self.polities[pid].treasury <= ARMY_COST + reserve {
                    break;
                }
                if let Some((la, lo)) = self.ai_muster_site(world, snap, pid, threats.first().map(|t| (t.lat, t.lon))) {
                    if self.try_raise_army(world, snap, pid, la, lo).is_ok() {
                        built = true;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        if !built && want_fleet && fleet_funds && !fleet_first {
            if let Some((la, lo)) = self.ai_launch_port(snap, pid, Some(&sight_cache)) {
                built = self.try_build_fleet(world, snap, pid, la, lo).is_ok();
            }
        }
        // Threatened / escort / rebuilding turns run the unified economic & expansion planner after mobilization.
        if !econ_first {
            let allow_expand = (!built && (!fleet_first || fleet_funds))
                || self.polities[pid].treasury > CITY_COST + 110.0;
            let _ = self.ai_invest_development(world, snap, pid, under_threat, at_war, &my_cities, allow_expand);
        }

        // ---- 2. Coordinated Theater Army Orders (multi-order per turn!) ----
        let mut assigned: Vec<u32> = self.ai_garrison_cities(world, snap, pid);
        let mut routes_used: usize = 0;

        // 2a-0. Abort unsafe pre-embarkation marches & evade enemy fleets with embarked convoys.
        let known_hostile_fleets = self.ai_known_hostile_fleets_with_cache(snap, pid, Some(&sight_cache));
        let pre_embark_checks: Vec<(u32, (f32, f32), (f32, f32), Vec<(f32, f32)>)> = self
            .armies
            .iter()
            .filter(|a| {
                a.owner == pid
                    && !a.embarked
                    && !a.in_combat
                    && a.landing_penalty_days <= 0.0
                    && a.waypoints.iter().any(|w| w.2)
            })
            .filter_map(|a| {
                let dest = a.waypoints.last().map(|w| (w.0, w.1))?;
                let sea_pts: Vec<(f32, f32)> = a.waypoints.iter().filter(|w| w.2).map(|w| (w.0, w.1)).collect();
                Some((a.id, (a.lat, a.lon), dest, sea_pts))
            })
            .collect();
        for (aid, start, dest, sea_pts) in pre_embark_checks {
            let (sx, sy) = world.latlon_to_px(start.0, start.1);
            let (gx, gy) = world.latlon_to_px(dest.0, dest.1);
            let has_land_alt = world.is_land_px(sx, sy, self.era)
                && world.is_land_px(gx, gy, self.era)
                && world.land_component(sx, sy, self.era) == world.land_component(gx, gy, self.era);
            let port_bad = sea_pts.first().is_some_and(|&(sl, so)| {
                self.cities
                    .iter()
                    .filter(|c| self.is_friendly(pid, c.owner) && c.is_port())
                    .min_by(|a, b| {
                        let wa = a.water_pos().unwrap();
                        let wb = b.water_pos().unwrap();
                        great_circle_km(sl, so, wa.0, wa.1).total_cmp(&great_circle_km(sl, so, wb.0, wb.1))
                    })
                    .is_some_and(|c| {
                        let w = c.water_pos().unwrap();
                        great_circle_km(sl, so, w.0, w.1) < 120.0
                            && !self.ai_port_embark_safe(pid, c, &known_hostile_fleets)
                    })
            });
            let leg_safe = !port_bad
                && self.ai_sea_leg_safe(snap, pid, &sea_pts, &known_hostile_fleets, has_land_alt);
            if !leg_safe {
                if has_land_alt
                    && routes_used < AI_ROUTE_BUDGET
                    && self.order_army_overland(world, aid, dest.0, dest.1).is_ok()
                {
                    assigned.push(aid);
                    routes_used += 1;
                } else if let Some(a) = self.armies.iter_mut().find(|a| a.id == aid) {
                    a.waypoints.clear();
                    a.pursue = None;
                    a.auto_pursue_origin = None;
                    a.merge_into = None;
                }
            }
        }

        if !known_hostile_fleets.is_empty() {
            let embarked_checks: Vec<(u32, (f32, f32), Vec<(f32, f32)>)> = self
                .armies
                .iter()
                .filter(|a| a.owner == pid && a.embarked && !a.in_combat && !a.waypoints.is_empty())
                .map(|a| {
                    let mut rem = vec![(a.lat, a.lon)];
                    for &(wl, wo, sea) in &a.waypoints {
                        rem.push((wl, wo));
                        if !sea {
                            break;
                        }
                    }
                    (a.id, (a.lat, a.lon), rem)
                })
                .collect();
            let all_friendly_ports = self.friendly_ports(pid);
            for (aid, pos, rem_sea) in embarked_checks {
                if routes_used >= AI_ROUTE_BUDGET {
                    break;
                }
                let rem_km = crate::pathfind::polyline_km(&rem_sea);
                if rem_km <= 90.0 {
                    continue;
                }
                let cur_threat = rem_sea
                    .iter()
                    .map(|&(la, lo)| self.ai_sea_fleet_threat(pid, la, lo, &known_hostile_fleets))
                    .fold(0.0_f32, f32::max);
                if cur_threat <= 0.0 {
                    continue;
                }
                let mut havens: Vec<(f32, f32, f32)> = self
                    .cities
                    .iter()
                    .filter(|c| self.is_friendly(pid, c.owner) && c.is_port())
                    .map(|c| (c.lat, c.lon, great_circle_km(pos.0, pos.1, c.lat, c.lon)))
                    .collect();
                havens.sort_by(|a, b| a.2.total_cmp(&b.2));
                havens.truncate(3);
                let mut city_havens: Vec<(f32, f32, f32)> = my_cities
                    .iter()
                    .map(|&(_, cl, co)| (cl, co, great_circle_km(pos.0, pos.1, cl, co)))
                    .collect();
                city_havens.sort_by(|a, b| a.2.total_cmp(&b.2));
                havens.extend(city_havens.into_iter().take(2));
                let mut best_escape: Option<(Vec<(f32, f32, bool)>, f32, f32)> = None;
                for (hl, ho, _) in havens {
                    let Some(r) = find_army_route(world, self.era, pos, (hl, ho), &all_friendly_ports) else {
                        continue;
                    };
                    let mut c_sea = vec![pos];
                    for &(wl, wo, sea) in &r.waypoints {
                        c_sea.push((wl, wo));
                        if !sea {
                            break;
                        }
                    }
                    let c_km = crate::pathfind::polyline_km(&c_sea);
                    let c_threat = c_sea
                        .iter()
                        .map(|&(la, lo)| self.ai_sea_fleet_threat(pid, la, lo, &known_hostile_fleets))
                        .fold(0.0_f32, f32::max);
                    let better_than_cur =
                        (c_threat + 5.0 < cur_threat) || (c_threat <= cur_threat && c_km < rem_km * 0.70);
                    if !better_than_cur {
                        continue;
                    }
                    let better_than_best = best_escape.as_ref().map_or(true, |b| {
                        (c_threat + 5.0 < b.1) || ((c_threat - b.1).abs() <= 5.0 && c_km < b.2)
                    });
                    if better_than_best {
                        best_escape = Some((r.waypoints, c_threat, c_km));
                    }
                }
                if let Some((wps, _, _)) = best_escape {
                    if let Some(a) = self.armies.iter_mut().find(|a| a.id == aid) {
                        a.waypoints = wps;
                        a.pursue = None;
                        a.auto_pursue_origin = None;
                        a.merge_into = None;
                        assigned.push(aid);
                        routes_used += 1;
                    }
                }
            }
        }

        // 2a. Live tactical retreat & aborting doomed solo marches.
        struct RetreatCand {
            id: u32,
            lat: f32,
            lon: f32,
            men: f32,
            supply: SupplyStatus,
            dest: Option<(f32, f32)>,
        }
        let retreat_checks: Vec<RetreatCand> = self
            .armies
            .iter()
            .filter(|a| {
                a.owner == pid
                    && !a.embarked
                    && !a.in_combat
                    && !a.is_mustering()
                    && a.landing_penalty_days <= 0.0
                    && a.fording_days <= 0.0
                    && !assigned.contains(&a.id)
            })
            .map(|a| RetreatCand {
                id: a.id,
                lat: a.lat,
                lon: a.lon,
                men: a.men_k,
                supply: a.supply,
                dest: a.waypoints.last().map(|w| (w.0, w.1)),
            })
            .collect();
        for RetreatCand {
            id: aid,
            lat: al,
            lon: ao,
            men,
            supply,
            dest,
        } in retreat_checks
        {
            if routes_used >= AI_ROUTE_BUDGET {
                break;
            }
            let near_enemy: f32 = visible_enemies
                .iter()
                .filter(|&&(_, _, el, eo, _)| great_circle_km(al, ao, el, eo) < 260.0)
                .map(|x| x.4)
                .sum();
            let near_friend: f32 = self
                .armies
                .iter()
                .filter(|f| self.is_friendly(pid, f.owner) && !f.embarked && great_circle_km(al, ao, f.lat, f.lon) < 260.0)
                .map(|f| f.men_k)
                .sum();
            let in_own_city = all_my_sites.iter().any(|&(sl, so, _)| great_circle_km(al, ao, sl, so) < 110.0);
            let cut_off_weak = matches!(supply, SupplyStatus::CutOff) && men < 16.0 && !in_own_city;
            let battered_outnumbered = men < 11.0 && !in_own_city && near_enemy > near_friend * 1.15;
            let doomed_march = if let Some((dl, do_)) = dest {
                let defending_own = all_my_sites.iter().any(|&(sl, so, _)| great_circle_km(dl, do_, sl, so) < 130.0);
                if defending_own {
                    false
                } else {
                    let enemy_at_dest: f32 = visible_enemies
                        .iter()
                        .filter(|&&(_, _, el, eo, _)| great_circle_km(dl, do_, el, eo) < 210.0)
                        .map(|x| x.4)
                        .sum();
                    let friend_at_dest: f32 = self
                        .armies
                        .iter()
                        .filter(|f| {
                            self.is_friendly(pid, f.owner)
                                && !f.embarked
                                && (great_circle_km(dl, do_, f.lat, f.lon) < 240.0
                                    || f.waypoints.last().is_some_and(|w| great_circle_km(dl, do_, w.0, w.1) < 210.0))
                        })
                        .map(|f| f.men_k)
                        .sum();
                    enemy_at_dest > 8.0 && enemy_at_dest * 1.25 > friend_at_dest && great_circle_km(al, ao, dl, do_) < 420.0
                }
            } else {
                false
            };
            if !(cut_off_weak || battered_outnumbered || doomed_march) {
                continue;
            }
            // Pull back to the safest reachable friendly city/port.
            let safe_site = all_my_sites
                .iter()
                .filter(|&&(sl, so, _)| great_circle_km(al, ao, sl, so) > 90.0)
                .map(|&(sl, so, sg)| {
                    let e_there: f32 = self
                        .armies
                        .iter()
                        .filter(|e| e.owner != pid && !e.embarked && great_circle_km(sl, so, e.lat, e.lon) < 220.0)
                        .map(|e| e.men_k)
                        .sum();
                    let d = great_circle_km(al, ao, sl, so);
                    (sl, so, d + e_there * 14.0 + sg * 120.0)
                })
                .min_by(|a, b| a.2.total_cmp(&b.2));
            if let Some((sl, so, _)) = safe_site {
                if self.ai_order_army_cached(world, snap, aid, sl, so, &known_hostile_fleets).is_ok() {
                    self.set_unit_posture(PursuitTarget::Army(aid), UnitPosture::Hold);
                    assigned.push(aid);
                    routes_used += 1;
                }
            }
        }
        // AI armies stay in `Hold` posture by default so garrisons keep city walls and trenches;
        // 2b/2c issue explicit pursuit orders whenever the AI decides to sally or intercept.

        // 2b. Coordinated multi-corps defense of EVERY under-covered threatened site
        // (wartime threats first, then peacetime foreign armies on our doorstep).
        for t in threats.iter().chain(watch.iter()) {
            if routes_used >= AI_ROUTE_BUDGET {
                break;
            }
            let (tl, to, enemy_men, enemy_id, enemy_pos) = (t.lat, t.lon, t.enemy_men, t.enemy_id, t.enemy_pos);
            let mut covered_men: f32 = self
                .armies
                .iter()
                .filter(|a| {
                    if a.owner != pid {
                        return false;
                    }
                    let near_now = great_circle_km(a.lat, a.lon, tl, to) < 135.0;
                    let heading_here = a
                        .waypoints
                        .last()
                        .is_some_and(|w| great_circle_km(w.0, w.1, tl, to) < 160.0);
                    near_now || heading_here
                })
                .map(|a| a.men_k)
                .sum();
            let need_men = (enemy_men * 1.05).max(16.0);
            while covered_men < need_men && routes_used < AI_ROUTE_BUDGET {
                // Prefer idle armies; when actively under siege, also divert armies marching on offensives.
                let allow_divert = t.siege > 0.0;
                let candidate = self
                    .armies
                    .iter()
                    .filter(|a| {
                        if a.owner != pid
                            || a.embarked
                            || a.in_combat
                            || a.is_mustering()
                            || a.is_routing()
                            || a.landing_penalty_days > 0.0
                            || a.fording_days > 0.0
                            || assigned.contains(&a.id)
                        {
                            return false;
                        }
                        if great_circle_km(a.lat, a.lon, tl, to) < 135.0 {
                            return false;
                        }
                        if !a.waypoints.is_empty() {
                            if !allow_divert {
                                return false;
                            }
                            let d_to_siege = great_circle_km(a.lat, a.lon, tl, to);
                            if d_to_siege > 650.0 {
                                return false;
                            }
                            // Never pull an army already defending another threatened friendly site.
                            let defending_other = a.waypoints.last().is_some_and(|w| {
                                threats.iter().any(|ot| great_circle_km(w.0, w.1, ot.lat, ot.lon) < 170.0)
                            });
                            if defending_other {
                                return false;
                            }
                        }
                        let pinned_elsewhere = threats.iter().any(|ot| {
                            great_circle_km(ot.lat, ot.lon, tl, to) > 100.0
                                && great_circle_km(a.lat, a.lon, ot.lat, ot.lon) < 135.0
                                && self
                                    .armies
                                    .iter()
                                    .filter(|x| x.owner == pid && x.id != a.id && great_circle_km(x.lat, x.lon, ot.lat, ot.lon) < 135.0)
                                    .map(|x| x.men_k)
                                    .sum::<f32>()
                                    < ot.enemy_men * 0.75
                        });
                        !pinned_elsewhere
                    })
                    .map(|a| (a.id, a.men_k, great_circle_km(a.lat, a.lon, tl, to), !a.waypoints.is_empty()))
                    .min_by(|a, b| a.3.cmp(&b.3).then_with(|| a.2.total_cmp(&b.2)));
                let Some((cid, cmen, _, _)) = candidate else { break };
                // Hold the city walls unless we clearly outnumber the invader on open ground nearby.
                let sally = enemy_id.filter(|_| {
                    enemy_pos.is_some_and(|(el, eo)| {
                        if great_circle_km(el, eo, tl, to) >= 200.0 {
                            return false;
                        }
                        let ratio = if world.has_river_crossing_at_least((tl, to), (el, eo), 4) { 1.55 } else { 1.25 };
                        covered_men + cmen > enemy_men * ratio
                    })
                });
                let ok = if let Some(eid) = sally {
                    self.ai_order_army_pursue(world, snap, cid, PursuitTarget::Army(eid), Some(&known_hostile_fleets)).is_ok()
                } else {
                    self.ai_order_army_cached(world, snap, cid, tl, to, &known_hostile_fleets).is_ok()
                };
                if ok {
                    covered_men += cmen;
                    assigned.push(cid);
                    routes_used += 1;
                } else {
                    assigned.push(cid);
                }
            }
        }

        // 2c. Coordinated interception of visible invaders deep inside our territory (using live pursuit).
        if routes_used < AI_ROUTE_BUDGET {
            if let Some((eid, el, eo, emen)) = visible_enemies
                .iter()
                .copied()
                .filter(|&(_, eowner, al, ao, _)| {
                    let f = snap.sample_land(al, ao);
                    let ours = f[pid.min(MAX_POLITIES - 1)];
                    let theirs = f[eowner.min(MAX_POLITIES - 1)];
                    let in_own_city = self
                        .cities
                        .iter()
                        .any(|c| c.owner == eowner && great_circle_km(al, ao, c.lat, c.lon) < 115.0);
                    ours >= SUPPLIED_LEVEL && ours > theirs && !in_own_city
                })
                .map(|(id, _, al, ao, men)| (id, al, ao, men))
                .max_by(|a, b| a.3.total_cmp(&b.3))
            {
                let mut engaged_men: f32 = self
                    .armies
                    .iter()
                    .filter(|a| {
                        a.owner == pid
                            && (a.pursue == Some(PursuitTarget::Army(eid))
                                || great_circle_km(a.lat, a.lon, el, eo) < 140.0
                                || a.waypoints.last().is_some_and(|w| great_circle_km(w.0, w.1, el, eo) < 160.0))
                    })
                    .map(|a| a.men_k)
                    .sum();
                if engaged_men < emen * 1.05 {
                    let mut cands: Vec<(u32, f32, f32)> = self
                        .armies
                        .iter()
                        .filter(|a| {
                            a.owner == pid
                                && a.waypoints.is_empty()
                                && !a.embarked
                                && !a.in_combat
                                && !a.is_mustering()
                                && a.landing_penalty_days <= 0.0
                                && a.fording_days <= 0.0
                                && !assigned.contains(&a.id)
                                && great_circle_km(a.lat, a.lon, el, eo) < 650.0
                        })
                        .map(|a| (a.id, a.men_k, great_circle_km(a.lat, a.lon, el, eo)))
                        .collect();
                    cands.sort_by(|a, b| a.2.total_cmp(&b.2));
                    let avail_total: f32 = engaged_men + cands.iter().take(3).map(|c| c.1).sum::<f32>();
                    let cross_need = cands
                        .first()
                        .and_then(|&(cid, _, _)| self.army(cid))
                        .map_or(0.90, |a| {
                            if world.has_river_crossing_at_least((a.lat, a.lon), (el, eo), 4) {
                                1.25
                            } else {
                                0.90
                            }
                        });
                    if avail_total >= emen * cross_need {
                        for (cid, cmen, _) in cands.into_iter().take(3) {
                            if routes_used >= AI_ROUTE_BUDGET || engaged_men >= emen * 1.25 {
                                break;
                            }
                            if self.ai_order_army_pursue(world, snap, cid, PursuitTarget::Army(eid), Some(&known_hostile_fleets)).is_ok() {
                                engaged_men += cmen;
                                assigned.push(cid);
                                routes_used += 1;
                            }
                        }
                    }
                }
            }
        }

        // 2d. Hegemon coalition targeting, Allied War Targets, concentrated offensives & staging.
        let hegemon = self.ai_hegemon().filter(|&h| h != pid);
        let allied_targets = self.allied_war_targets(pid);
        let idle: Vec<(u32, f32, f32, f32)> = self
            .armies
            .iter()
            .filter(|a| {
                a.owner == pid
                    && a.waypoints.is_empty()
                    && !a.embarked
                    && !a.in_combat
                    && !a.is_mustering()
                    && a.landing_penalty_days <= 0.0
                    && a.fording_days <= 0.0
                    && !assigned.contains(&a.id)
            })
            .map(|a| (a.id, a.lat, a.lon, a.men_k))
            .collect();

        if let Some(&(id, al, ao, st)) = idle.iter().max_by(|a, b| a.3.total_cmp(&b.3)) {
            if st >= 0.55 * TARGET_ARMY_LEVY_K && self.sim_days >= AI_CALM_DAYS as f64 && routes_used < AI_ROUTE_BUDGET {
                // Count unassigned idle friendly mass near this army so stacked corps push together.
                let local_friendly: f32 = idle
                    .iter()
                    .filter(|&&(_, xl, xo, _)| great_circle_km(al, ao, xl, xo) < 320.0)
                    .map(|x| x.3)
                    .sum();
                let mut candidates: Vec<(f32, f32, f32, f32)> = Vec::new(); // (lat, lon, score, effective_guard_men)
                let mut best_blocked: Option<(f32, f32, f32)> = None; // (lat, lon, dist) if too guarded for local mass
                let sites = self
                    .cities
                    .iter()
                    .filter(|c| self.are_at_war(pid, c.owner))
                    .map(|c| (c.lat, c.lon, c.owner, if c.is_capital { 0.50 } else { 0.0 }, 5.0 * c.size))
                    .collect::<Vec<_>>();
                for (sl, so, owner, cap, militia_eq) in sites {
                    let is_heg = hegemon == Some(owner);
                    let is_allied_target = allied_targets.iter().any(|wt| great_circle_km(wt.lat, wt.lon, sl, so) < 260.0);
                    let max_d = if is_allied_target {
                        1800.0
                    } else if is_heg {
                        1400.0
                    } else {
                        950.0
                    };
                    let d = great_circle_km(al, ao, sl, so);
                    if d > max_d {
                        continue;
                    }
                    let field = snap.sample_land(sl, so);
                    let hold = field[owner.min(MAX_POLITIES - 1)];
                    let mine = field[pid.min(MAX_POLITIES - 1)];
                    let mid = snap.sample_land(0.5 * (al + sl), 0.5 * (ao + so));
                    let frontier_neighbor = mid[pid.min(MAX_POLITIES - 1)] >= 0.14 || d < 540.0 || is_heg || is_allied_target;
                    let marchland = mine > 0.05 && mine >= 0.35 * hold;
                    let weak = hold < 0.55;
                    if !(marchland || weak || frontier_neighbor) {
                        continue;
                    }
                    // Fog-respecting garrison estimate: the AI only knows real garrison strength
                    // if it has live sight or recent (< 20d) scout intel of the site! Unscouted
                    // sites in the fog carry a cautious unknown-garrison assumption so AI never
                    // telepathically snipes undefended rear cities or coastal ports.
                    let site_seen = self.sight_cache_sees(&sight_cache, snap, sl, so);
                    let guard_men: f32 = if site_seen {
                        self.armies
                            .iter()
                            .filter(|a| {
                                self.is_friendly(owner, a.owner)
                                    && self.are_at_war(pid, a.owner)
                                    && !a.embarked
                                    && great_circle_km(a.lat, a.lon, sl, so) < 220.0
                            })
                            .map(|a| a.men_k)
                            .sum()
                    } else {
                        let recent_intel: f32 = self
                            .intel_by_polity
                            .get(pid)
                            .map(|v| {
                                v.iter()
                                    .filter(|c| {
                                        c.kind == ContactKind::Army
                                            && self.is_friendly(owner, c.owner)
                                            && self.are_at_war(pid, c.owner)
                                            && self.sim_days - c.last_seen_day <= 20.0
                                            && great_circle_km(c.lat, c.lon, sl, so) < 220.0
                                    })
                                    .map(|c| c.size_val)
                                    .sum()
                            })
                            .unwrap_or(0.0);
                        if recent_intel > 0.5 {
                            recent_intel
                        } else if cap > 0.1 {
                            20.0
                        } else if militia_eq >= 4.0 {
                            14.0
                        } else {
                            10.0
                        }
                    };
                    let mut def_mult = self.defense_at(world, snap, owner, sl, so);
                    if let Some((rank, clat, clon)) = world.river_crossing_at_least((al, ao), (sl, so), 3) {
                        if !self.is_crossing_bridged(world, pid, clat, clon) {
                            def_mult += crate::continuum::river_defense_bonus(rank) * 0.70;
                        }
                    }
                    let def_mult = def_mult.clamp(1.0, 3.2);
                    let eff_guard = guard_men * def_mult + militia_eq;
                    if (guard_men > 1.0 && (local_friendly < guard_men * 1.45 || local_friendly < eff_guard * 0.85))
                        || local_friendly < militia_eq * 1.35
                    {
                        let b_score = d - if is_allied_target { 500.0 } else if is_heg { 300.0 } else { 0.0 };
                        if best_blocked.map_or(true, |b| b_score < b.2) {
                            best_blocked = Some((sl, so, b_score));
                        }
                        continue;
                    }
                    let guard_pen = eff_guard / TARGET_ARMY_LEVY_K;
                    let coalition_mod = if is_allied_target {
                        -1.45
                    } else {
                        match hegemon {
                            Some(h) if h == owner => -0.85,
                            Some(_) => 0.55,
                            None => 0.0,
                        }
                    };
                    let score = d / 650.0 + 1.25 * guard_pen + 0.65 * hold + cap + coalition_mod - 0.35 * self.rand();
                    if score < 3.2 {
                        candidates.push((sl, so, score, eff_guard));
                    }
                }
                candidates.sort_by(|a, b| a.2.total_cmp(&b.2));
                let mut launched_offensive = false;
                for (sl, so, _, eff_guard) in candidates.into_iter().take(5) {
                    if routes_used >= AI_ROUTE_BUDGET {
                        break;
                    }
                    if self.ai_order_army_cached(world, snap, id, sl, so, &known_hostile_fleets).is_ok() {
                        launched_offensive = true;
                        assigned.push(id);
                        routes_used += 1;
                        // Commit up to 3 additional nearby idle corps together as a synchronized strike force.
                        let mut committed = st;
                        if eff_guard > committed * 0.65 {
                            let mut helpers: Vec<(u32, f32)> = idle
                                .iter()
                                .filter(|&&(oid, xl, xo, men)| {
                                    oid != id
                                        && !assigned.contains(&oid)
                                        && men >= 10.0
                                        && great_circle_km(al, ao, xl, xo) < 320.0
                                })
                                .map(|&(oid, _, _, men)| (oid, men))
                                .collect();
                            helpers.sort_by(|a, b| b.1.total_cmp(&a.1));
                            for (hid, hmen) in helpers.into_iter().take(3) {
                                if routes_used >= AI_ROUTE_BUDGET || committed >= eff_guard * 1.20 {
                                    break;
                                }
                                if self.ai_order_army_cached(world, snap, hid, sl, so, &known_hostile_fleets).is_ok() {
                                    committed += hmen;
                                    assigned.push(hid);
                                    routes_used += 1;
                                }
                            }
                        }
                        break;
                    }
                }
                if !launched_offensive {
                    if let Some((bl, bo, _)) = best_blocked {
                        // Frontier target is too well-guarded for scattered corps: stage idle armies at
                        // the closest friendly frontier city so they mass into a combined strike force!
                        if let Some((st_l, st_o)) = my_cities
                            .iter()
                            .map(|&(_, cl, co)| (cl, co, great_circle_km(cl, co, bl, bo)))
                            .min_by(|a, b| a.2.total_cmp(&b.2))
                            .map(|(cl, co, _)| (cl, co))
                        {
                            let mut staging_cands: Vec<(u32, f32)> = idle
                                .iter()
                                .filter(|&&(oid, xl, xo, men)| {
                                    !assigned.contains(&oid)
                                        && men >= 10.0
                                        && great_circle_km(xl, xo, st_l, st_o) > 180.0
                                        && great_circle_km(xl, xo, st_l, st_o) < 1200.0
                                })
                                .map(|&(oid, xl, xo, _)| (oid, great_circle_km(xl, xo, st_l, st_o)))
                                .collect();
                            staging_cands.sort_by(|a, b| a.1.total_cmp(&b.1));
                            for (sid, _) in staging_cands.into_iter().take(2) {
                                if routes_used >= AI_ROUTE_BUDGET {
                                    break;
                                }
                                if self.ai_order_army_cached(world, snap, sid, st_l, st_o, &known_hostile_fleets).is_ok() {
                                    assigned.push(sid);
                                    routes_used += 1;
                                }
                            }
                        }
                    } else if let Some((rl, ro)) = self
                        .cities
                        .iter()
                        .filter(|c| self.are_at_war(pid, c.owner) && hegemon.map_or(true, |h| c.owner == h || !self.are_at_war(pid, h)))
                        .map(|c| (c.lat, c.lon, great_circle_km(al, ao, c.lat, c.lon)))
                        .min_by(|a, b| a.2.total_cmp(&b.2))
                        .map(|(la, lo, _)| (la, lo))
                    {
                        // Rear-echelon idle army far from any active front: redeploy to the frontier city
                        // closest to our primary rival so interior armies never rot idle!
                        if let Some((fl, fo)) = my_cities
                            .iter()
                            .map(|&(_, cl, co)| (cl, co, great_circle_km(cl, co, rl, ro)))
                            .min_by(|a, b| a.2.total_cmp(&b.2))
                            .map(|(cl, co, _)| (cl, co))
                        {
                            if great_circle_km(al, ao, fl, fo) > 260.0
                                && self.ai_order_army_cached(world, snap, id, fl, fo, &known_hostile_fleets).is_ok()
                            {
                                routes_used += 1;
                            }
                        }
                    }
                }
            } else if st < 0.55 * TARGET_ARMY_LEVY_K && routes_used < AI_ROUTE_BUDGET {
                // Weak remnant: rally-merge into a nearby larger friendly army or pull back to capital to refit.
                let partner = self
                    .armies
                    .iter()
                    .filter(|a| a.owner == pid && a.id != id && !a.embarked && !a.is_mustering() && a.men_k < MAX_CORPS_MEN_K - 6.0)
                    .map(|a| (a.id, a.lat, a.lon, great_circle_km(al, ao, a.lat, a.lon)))
                    .filter(|x| x.3 > MERGE_RADIUS_KM && x.3 < 650.0)
                    .min_by(|a, b| a.3.total_cmp(&b.3));
                if let Some((pid_army, pl, po, _)) = partner {
                    if self.ai_order_army_cached(world, snap, id, pl, po, &known_hostile_fleets).is_ok() {
                        if let Some(x) = self.armies.iter_mut().find(|x| x.id == id) {
                            x.merge_into = Some(pid_army);
                            x.merge_repath_cd = PURSUIT_REPATH_DAYS;
                        }
                        routes_used += 1;
                    }
                } else if let Some(cap) = self.cities.iter().find(|c| c.owner == pid && c.is_capital) {
                    if great_circle_km(al, ao, cap.lat, cap.lon) > 150.0 {
                        let (cl, co) = (cap.lat, cap.lon);
                        if self.ai_order_army_cached(world, snap, id, cl, co, &known_hostile_fleets).is_ok() {
                            routes_used += 1;
                        }
                    }
                }
            }
        }
        let fleet_budget = AI_ROUTE_BUDGET.saturating_sub(routes_used).max(2);
        self.ai_fleet_order_with_cache(world, snap, pid, hegemon, fleet_budget, Some(&sight_cache));
        if self.cities.len() == cities_len_before {
            Some(sight_cache)
        } else {
            None
        }
    }

    /// Merge one battered (< 10k) remnant or pair of undersized (<= 18k) corps
    /// into a nearby friendly army within [`MERGE_RADIUS_KM`].
    fn ai_merge_remnants(&mut self, pid: usize) -> bool {
        let pair = self
            .armies
            .iter()
            .filter(|a| a.owner == pid && !a.embarked && !a.in_combat && !a.is_mustering() && a.men_k < 18.0)
            .filter(|a| !self.is_garrison(a))
            .map(|a| (a.id, a.men_k))
            .find_map(|(id, men)| {
                let partner = self
                    .merge_candidates(id)
                    .into_iter()
                    .filter_map(|o| self.army(o).filter(|b| !b.is_routing() && !self.is_garrison(b)).map(|b| (o, b.men_k)))
                    .filter(|&(_, m)| {
                        m < MAX_CORPS_MEN_K - 0.5 && (men < 10.0 || (m <= 18.0 && men + m <= MAX_CORPS_MEN_K))
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))?;
                Some((partner.0, id))
            });
        match pair {
            Some((into, other)) => self.merge_army(into, other).is_ok(),
            None => false,
        }
    }

    /// Broke: demobilize the weakest idle army on friendly land (keeping at
    /// least one, and both of the last two when `keep_armies`), else
    /// decommission the weakest docked fleet, else send the weakest idle
    /// squadron home to be paid off (or, with no harbour left, decommission it
    /// at sea). Returns `true` if it acted.
    fn ai_disband_one(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize, keep_armies: bool) -> bool {
        let armies = self.armies.iter().filter(|a| a.owner == pid).count();
        if armies > 1 && !keep_armies {
            let weakest = self
                .armies
                .iter()
                .filter(|a| a.owner == pid && a.waypoints.is_empty() && !a.is_mustering())
                .filter(|a| self.disband_army_preview(snap, a.id).is_ok_and(|k| k > 0.0))
                .min_by(|a, b| a.men_k.total_cmp(&b.men_k))
                .map(|a| a.id);
            if let Some(id) = weakest {
                return self.disband_army(snap, id).is_ok();
            }
        }
        let fleet = self
            .fleets
            .iter()
            .filter(|f| f.owner == pid)
            .filter(|f| self.disband_fleet_preview(f.id).is_ok_and(|(port, _)| port.is_some()))
            .min_by(|a, b| a.strength.total_cmp(&b.strength))
            .map(|f| f.id);
        if let Some(id) = fleet {
            return self.disband_fleet(snap, id).is_ok();
        }
        let homeward = self
            .fleets
            .iter()
            .filter(|f| f.owner == pid && f.waypoints.is_empty() && !f.in_combat)
            .min_by(|a, b| a.strength.total_cmp(&b.strength))
            .and_then(|f| {
                self.cities
                    .iter()
                    .filter(|c| c.owner == pid && !c.is_under_construction())
                    .filter_map(|c| c.harbour.as_ref().map(|h| (h.water_lat, h.water_lon, great_circle_km(f.lat, f.lon, h.water_lat, h.water_lon))))
                    .min_by(|a, b| a.2.total_cmp(&b.2))
                    .map(|(la, lo, _)| (f.id, la, lo))
            });
        if let Some((id, la, lo)) = homeward {
            return self.order_fleet(world, id, la, lo).is_ok();
        }
        // No harbour left to come home to: pay the crews off at sea.
        if !self.cities.iter().any(|c| c.owner == pid && c.is_port()) {
            let adrift = self
                .fleets
                .iter()
                .filter(|f| f.owner == pid && self.disband_fleet_preview(f.id).is_ok())
                .min_by(|a, b| a.strength.total_cmp(&b.strength))
                .map(|f| f.id);
            if let Some(id) = adrift {
                return self.disband_fleet(snap, id).is_ok();
            }
        }
        false
    }

    /// Friendly City with the deepest recruitment basin (>= 14k men, or
    /// >= 9k when answering a threat, where nearness to the threat also counts).
    fn ai_muster_site(&self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize, threat: Option<(f32, f32)>) -> Option<(f32, f32)> {
        let need = if threat.is_some() { 9.0 } else { 14.0 };
        let mut best: Option<(f32, (f32, f32))> = None;
        for c in self.cities.iter().filter(|c| c.owner == pid && !c.is_under_construction() && c.siege <= 0.0) {
            if self.city_active_muster(c.id).is_some() {
                continue;
            }
            let Some(at) = world.nearest_land_near(c.lat, c.lon, self.era, 3) else { continue };
            let b = self.basin_manpower(snap, pid, at.0, at.1, LEVY_RADIUS_KM);
            let avail = (b.available_k - self.committed_muster_men_k(pid, at.0, at.1)).max(0.0);
            if avail < need {
                continue;
            }
            let near = threat.map_or(0.0, |(tl, to)| great_circle_km(c.lat, c.lon, tl, to) / 40.0);
            let score = avail.min(60.0) - near;
            if best.map_or(true, |x| score > x.0) {
                best = Some((score, (c.lat, c.lon)));
            }
        }
        best.map(|b| b.1)
    }

    /// A coastal City that can safely launch a squadron now: idle shipyard, lightly
    /// blockaded, >= 4k coastal sailors, and no superior enemy squadron
    /// waiting off the harbour mouth. Prefers ports whose lanes need escorts.
    fn ai_launch_port(&self, snap: &FieldSnapshot, pid: usize, sight_cache: Option<&PolitySightCache>) -> Option<(f32, f32)> {
        let mut best: Option<(f32, (f32, f32))> = None;
        for c in self.cities.iter().filter(|c| c.owner == pid && !c.is_under_construction()) {
            let Some(h) = &c.harbour else { continue };
            if h.shipyard_cooldown > 0.0 || h.blockade >= 0.40 {
                continue;
            }
            let hostile: f32 = self
                .fleets
                .iter()
                .filter(|f| {
                    self.are_at_war(pid, f.owner)
                        && great_circle_km(f.lat, f.lon, h.water_lat, h.water_lon) < 220.0
                        && match sight_cache {
                            Some(sc) => self.sight_cache_sees(sc, snap, f.lat, f.lon),
                            None => self.polity_sees_point(snap, pid, f.lat, f.lon),
                        }
                })
                .map(|f| f.strength)
                .sum();
            if hostile > 1.2 * FLEET_LAUNCH_STRENGTH {
                continue;
            }
            let sailors = self.basin_manpower(snap, pid, c.lat, c.lon, SAILOR_RADIUS_KM);
            if sailors.available_k < FLEET_CREW_K {
                continue;
            }
            let lane_need: f32 = self
                .lanes
                .iter()
                .filter(|l| l.owner == pid && (l.from_port_id == c.id || l.to_port_id == c.id))
                .map(|l| 1.0 - l.throughput)
                .fold(0.0, f32::max);
            let score = lane_need + h.blockade + 0.005 * sailors.available_k.min(40.0) - hostile / 400.0;
            if best.map_or(true, |b| score > b.0) {
                best = Some((score, (c.lat, c.lon)));
            }
        }
        best.map(|b| b.1)
    }

    /// Multi-fleet naval brain: refits battered squadrons, pursues VISIBLE amphibious convoys,
    /// teams up into 2-fleet wolfpacks against VISIBLE enemy squadrons, escorts
    /// threatened lanes, and blockades rival arteries (prioritizing any hegemon).
    #[cfg(test)]
    fn ai_fleet_order(&mut self, world: &ContinuumWorld, snap: &FieldSnapshot, pid: usize, hegemon: Option<usize>, budget: usize) {
        self.ai_fleet_order_with_cache(world, snap, pid, hegemon, budget, None);
    }

    fn ai_fleet_order_with_cache(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        pid: usize,
        hegemon: Option<usize>,
        budget: usize,
        sight_cache: Option<&PolitySightCache>,
    ) {
        let mut used = 0usize;
        let mut assigned: Vec<u32> = Vec::new();
        let my_ports: Vec<(f32, f32)> = self
            .cities
            .iter()
            .filter(|c| c.owner == pid && !c.is_under_construction())
            .filter_map(|c| c.water_pos())
            .collect();

        // 0. Pull damaged squadrons (< 48% strength) back to the nearest friendly port to refit.
        if !my_ports.is_empty() {
            let damaged: Vec<(u32, f32, f32)> = self
                .fleets
                .iter()
                .filter(|f| f.owner == pid && !f.in_combat && f.strength < 48.0)
                .map(|f| (f.id, f.lat, f.lon))
                .collect();
            for (fid, fl, fo) in damaged {
                if used >= budget {
                    break;
                }
                if let Some(&(pl, po)) = my_ports
                    .iter()
                    .min_by(|a, b| great_circle_km(fl, fo, a.0, a.1).total_cmp(&great_circle_km(fl, fo, b.0, b.1)))
                {
                    if great_circle_km(fl, fo, pl, po) > FLEET_REFIT_KM * 0.7 {
                        if self.order_fleet(world, fid, pl, po).is_ok() {
                            self.set_unit_posture(PursuitTarget::Fleet(fid), UnitPosture::Hold);
                            assigned.push(fid);
                            used += 1;
                        }
                    } else {
                        // Already inside refit radius: hold station until repaired.
                        self.set_unit_posture(PursuitTarget::Fleet(fid), UnitPosture::Hold);
                        assigned.push(fid);
                    }
                }
            }
        }

        // Healthy refitted squadrons return to `Engage` posture for active duty.
        for f in &mut self.fleets {
            if f.owner == pid && f.posture == UnitPosture::Hold && f.strength >= 65.0 && f.waypoints.is_empty() {
                f.posture = UnitPosture::Engage;
            }
        }

        // Gather healthy idle squadrons available for missions.
        let mut idle: Vec<(u32, f32, f32, f32)> = self
            .fleets
            .iter()
            .filter(|f| f.owner == pid && f.waypoints.is_empty() && !f.in_combat && !assigned.contains(&f.id))
            .map(|f| (f.id, f.lat, f.lon, f.strength))
            .collect();
        if idle.is_empty() || used >= budget {
            return;
        }

        // a) Intercept VISIBLE enemy amphibious convoys with live pursuit!
        let convoys: Vec<(u32, f32, f32)> = self
            .armies
            .iter()
            .filter(|a| {
                self.are_at_war(pid, a.owner)
                    && a.embarked
                    && match sight_cache {
                        Some(sc) => self.sight_cache_sees(sc, snap, a.lat, a.lon),
                        None => self.polity_sees_point(snap, pid, a.lat, a.lon),
                    }
            })
            .map(|a| (a.id, a.lat, a.lon))
            .collect();
        for (cid, cl, co) in convoys {
            if idle.is_empty() || used >= budget {
                break;
            }
            let already = self
                .fleets
                .iter()
                .any(|f| f.owner == pid && f.pursue == Some(PursuitTarget::Army(cid)));
            if already {
                continue;
            }
            if let Some(pos) = idle
                .iter()
                .enumerate()
                .filter(|(_, &(_, fl, fo, _))| great_circle_km(fl, fo, cl, co) < 1100.0)
                .min_by(|(_, a), (_, b)| great_circle_km(a.1, a.2, cl, co).total_cmp(&great_circle_km(b.1, b.2, cl, co)))
                .map(|(i, _)| i)
            {
                let (fid, ..) = idle[pos];
                if self.order_fleet_pursue(world, fid, PursuitTarget::Army(cid)).is_ok() {
                    idle.remove(pos);
                    used += 1;
                }
            }
        }

        // a2) Cover friendly amphibious invasions and overseas coastal beachheads
        // so landed armies retain naval supply lines against rival coasts.
        let at_war = (0..self.polities.len()).any(|o| self.are_at_war(pid, o));
        if at_war && !idle.is_empty() && used < budget {
            let max_cover_range = self.polity_effects(pid).shipping_max_km.min(3500.0);
            let mut beach_targets: Vec<(f32, f32)> = Vec::new();
            for a in &self.armies {
                if a.owner != pid || a.is_mustering() || a.is_routing() || a.men_k < 5.0 {
                    continue;
                }
                let target_water = if let Some(&(wl, wo, _)) = a.waypoints.iter().rev().find(|w| w.2) {
                    Some((wl, wo))
                } else if a.embarked {
                    Some((a.lat, a.lon))
                } else if a.sea_supplied || !matches!(a.supply, SupplyStatus::Supplied(_)) {
                    let near_friendly_city = self.cities.iter().any(|c| {
                        !c.is_under_construction()
                            && self.is_friendly(pid, c.owner)
                            && great_circle_km(a.lat, a.lon, c.lat, c.lon) <= 400.0
                    });
                    if near_friendly_city {
                        None
                    } else {
                        world
                            .nearest_water_near(a.lat, a.lon, self.era, 5)
                            .filter(|&(wl, wo)| great_circle_km(a.lat, a.lon, wl, wo) < BEACHHEAD_COAST_KM)
                    }
                } else {
                    None
                };
                if let Some((wl, wo)) = target_water {
                    if !beach_targets.iter().any(|&(bl, bo)| great_circle_km(bl, bo, wl, wo) < 250.0) {
                        beach_targets.push((wl, wo));
                    }
                }
            }
            for (wl, wo) in beach_targets {
                if idle.is_empty() || used >= budget {
                    break;
                }
                let already = self.fleets.iter().any(|f| {
                    f.owner == pid
                        && (great_circle_km(f.lat, f.lon, wl, wo) < 300.0
                            || f.waypoints.last().is_some_and(|&(tl, to)| great_circle_km(tl, to, wl, wo) < 300.0))
                });
                if already {
                    continue;
                }
                if let Some(pos) = idle
                    .iter()
                    .enumerate()
                    .filter(|(_, &(_, fl, fo, _))| great_circle_km(fl, fo, wl, wo) < max_cover_range)
                    .min_by(|(_, a), (_, b)| great_circle_km(a.1, a.2, wl, wo).total_cmp(&great_circle_km(b.1, b.2, wl, wo)))
                    .map(|(i, _)| i)
                {
                    let (fid, fl, fo, _) = idle[pos];
                    if great_circle_km(fl, fo, wl, wo) > 60.0 && self.order_fleet(world, fid, wl, wo).is_ok() {
                        idle.remove(pos);
                        used += 1;
                    }
                }
            }
        }

        // b) Protect threatened shipping lanes (own and allied).
        let weak_lanes: Vec<((f32, f32), f32)> = self
            .lanes
            .iter()
            .filter(|l| (l.owner == pid || l.partner_owner == Some(pid)) && l.throughput < 0.75)
            .filter_map(|l| l.min_security_pos.map(|p| (p, l.throughput)))
            .collect();
        for ((la, lo), _) in weak_lanes {
            if idle.is_empty() || used >= budget {
                break;
            }
            let already = self.fleets.iter().any(|f| {
                f.owner == pid
                    && (great_circle_km(f.lat, f.lon, la, lo) < 220.0
                        || f.waypoints.last().is_some_and(|&(wl, wo)| great_circle_km(wl, wo, la, lo) < 220.0))
            });
            if already {
                continue;
            }
            // Check if a VISIBLE rival raider is sitting on the choke; commit a wolfpack if needed.
            let raider = self
                .fleets
                .iter()
                .filter(|f| {
                    self.are_at_war(pid, f.owner)
                        && great_circle_km(f.lat, f.lon, la, lo) < 320.0
                        && match sight_cache {
                            Some(sc) => self.sight_cache_sees(sc, snap, f.lat, f.lon),
                            None => self.polity_sees_point(snap, pid, f.lat, f.lon),
                        }
                })
                .map(|f| (f.id, f.strength))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((rid, rstr)) = raider {
                let mut order: Vec<usize> = (0..idle.len()).collect();
                order.sort_by(|&i, &j| {
                    great_circle_km(idle[i].1, idle[i].2, la, lo).total_cmp(&great_circle_km(idle[j].1, idle[j].2, la, lo))
                });
                let pack_str: f32 = order.iter().take(2).map(|&i| idle[i].3).sum();
                if pack_str >= rstr * 0.90 {
                    let mut chosen: Vec<u32> = Vec::new();
                    let mut acc = 0.0f32;
                    for &i in order.iter().take(2) {
                        if used >= budget || acc >= rstr * 1.15 {
                            break;
                        }
                        let fid = idle[i].0;
                        if self.order_fleet_pursue(world, fid, PursuitTarget::Fleet(rid)).is_ok() {
                            chosen.push(fid);
                            acc += idle[i].3;
                            used += 1;
                        }
                    }
                    idle.retain(|x| !chosen.contains(&x.0));
                }
            } else if let Some(pos) = idle
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| great_circle_km(a.1, a.2, la, lo).total_cmp(&great_circle_km(b.1, b.2, la, lo)))
                .map(|(i, _)| i)
            {
                let (fid, fl, fo, _) = idle[pos];
                if great_circle_km(fl, fo, la, lo) > 60.0 && self.order_fleet(world, fid, la, lo).is_ok() {
                    idle.remove(pos);
                    used += 1;
                }
            }
        }

        // c) Wolfpack hunt of VISIBLE nearby enemy squadrons (team 1-2 fleets together via live pursuit).
        if !idle.is_empty() && used < budget {
            let enemies: Vec<(u32, f32, f32, f32)> = self
                .fleets
                .iter()
                .filter(|f| {
                    self.are_at_war(pid, f.owner)
                        && match sight_cache {
                            Some(sc) => self.sight_cache_sees(sc, snap, f.lat, f.lon),
                            None => self.polity_sees_point(snap, pid, f.lat, f.lon),
                        }
                })
                .map(|f| (f.id, f.lat, f.lon, f.strength))
                .collect();
            for (eid, el, eo, estr) in enemies {
                if idle.is_empty() || used >= budget {
                    break;
                }
                let mut near: Vec<(usize, f32)> = idle
                    .iter()
                    .enumerate()
                    .map(|(i, f)| (i, great_circle_km(f.1, f.2, el, eo)))
                    .filter(|&(_, d)| d < 950.0)
                    .collect();
                if near.is_empty() {
                    continue;
                }
                near.sort_by(|a, b| a.1.total_cmp(&b.1));
                let pack_str: f32 = near.iter().take(2).map(|&(i, _)| idle[i].3).sum();
                if pack_str >= estr * 1.10 {
                    let mut chosen: Vec<u32> = Vec::new();
                    let mut acc = 0.0f32;
                    for &(i, _) in near.iter().take(2) {
                        if used >= budget || acc >= estr * 1.15 {
                            break;
                        }
                        let fid = idle[i].0;
                        if self.order_fleet_pursue(world, fid, PursuitTarget::Fleet(eid)).is_ok() {
                            chosen.push(fid);
                            acc += idle[i].3;
                            used += 1;
                        }
                    }
                    idle.retain(|x| !chosen.contains(&x.0));
                }
            }
        }

        // d) Blockade rival shipping lanes (prioritizing any hegemon's richest arteries first).
        for (fid, fl, fo, _) in idle {
            if used >= budget {
                break;
            }
            let mut best: Option<(f32, f32, f32)> = None;
            for l in self.lanes.iter().filter(|l| {
                self.are_at_war(pid, l.owner) || l.partner_owner.is_some_and(|p| self.are_at_war(pid, p))
            }) {
                let is_heg = hegemon == Some(l.owner);
                let cargo_bonus = l.cargo_value.min(3.0) * 180.0 + if is_heg { 350.0 } else { 0.0 };
                for &(la, lo) in l.samples.iter().step_by(3) {
                    let d = great_circle_km(fl, fo, la, lo);
                    if d < 1800.0 {
                        let score = d - cargo_bonus;
                        if best.map_or(true, |b| score < b.2) {
                            best = Some((la, lo, score));
                        }
                    }
                }
            }
            if let Some((la, lo, _)) = best {
                if great_circle_km(fl, fo, la, lo) > 80.0 && self.order_fleet(world, fid, la, lo).is_ok() {
                    used += 1;
                }
            }
        }
    }

    fn ai_city_site(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        pid: usize,
        mine: &[(u32, f32, f32)],
    ) -> Option<(f32, f32, f32)> {
        if mine.is_empty() {
            return None;
        }
        let mut best: Option<(f32, f32, f32, f32)> = None;
        for _ in 0..24 {
            let k = (self.rand() * mine.len() as f32) as usize % mine.len();
            let (_, cl, co) = mine[k];
            let b = self.rand() * std::f32::consts::TAU;
            let d = 220.0 + 420.0 * self.rand();
            let (la, lo) = destination(cl, co, b, d);
            if !world.is_land(la, lo, self.era) {
                continue;
            }
            let field = snap.sample_land(la, lo);
            let f = field[pid.min(MAX_POLITIES - 1)];
            if f < FOUND_CITY_MIN_INFLUENCE {
                continue;
            }
            let rival = field.iter().filter(|&(i, _)| i != pid).map(|(_, v)| v).fold(0.0, f32::max);
            if rival > f {
                continue;
            }
            let ar = world.arability_at(la, lo);
            if ar < 0.30 || !self.can_found_city_fast(world, snap, pid, la, lo) {
                continue;
            }
            self.refresh_city_outlook_cache();
            let ctx = self.outlook_cache.0.ctx.as_ref().unwrap();
            let outlook = self.found_city_outlook_with_ctx(snap, pid, la, lo, ctx, false);
            // Skip heavily overshadowed basins where a new settlement would stay a tiny village.
            if outlook.target_size < 1.05 || outlook.local_share < 0.38 {
                continue;
            }
            let river = (world.river_rank_at(la, lo) as f32 / 255.0).min(1.0);
            let frontier = if f < 0.45 { 1.25 } else { 0.90 };
            let daily_val = (0.20 * outlook.basin_wealth.min(2.4) * (0.45 + 0.55 * outlook.local_share) * frontier
                + 0.04 * river
                - (CITY_BASE_UPKEEP + 0.02))
                .max(0.0);
            let score = daily_val + 0.04 * self.rand();
            if best.map_or(true, |b| score > b.3) {
                best = Some((la, lo, daily_val, score));
            }
        }
        best.map(|b| (b.0, b.1, b.2))
    }

    fn ai_port_site(
        &mut self,
        world: &ContinuumWorld,
        snap: &FieldSnapshot,
        pid: usize,
        mine: &[(u32, f32, f32)],
    ) -> Option<(f32, f32, f32)> {
        if mine.is_empty() {
            return None;
        }
        let my_port_count = self.cities.iter().filter(|c| c.owner == pid && c.is_port()).count();
        let mut best: Option<(f32, f32, f32, f32)> = None;
        for _ in 0..28 {
            let k = (self.rand() * mine.len() as f32) as usize % mine.len();
            let (_, cl, co) = mine[k];
            let b = self.rand() * std::f32::consts::TAU;
            let d = 380.0 * self.rand();
            let (la, lo) = destination(cl, co, b, d);
            let Some((wl, wo)) = world.nearest_water_near(la, lo, self.era, 3) else { continue };
            let Some((sl, so)) = world.nearest_land_near(wl, wo, self.era, 1) else { continue };
            if snap.sample_land(sl, so)[pid.min(MAX_POLITIES - 1)] < FOUND_CITY_MIN_INFLUENCE {
                continue;
            }
            if !self.can_found_city_fast(world, snap, pid, sl, so) || self.coastal_water_for(world, sl, so).is_none() {
                continue;
            }
            // Prefer coasts far from existing friendly ports (a new hinterland basin).
            let spread = self.nearest_friendly_port_km(pid, wl, wo).min(2500.0);
            if spread < 180.0 {
                continue;
            }
            let ar = world.arability_at(sl, so);
            let nearby_city_w: f32 = self
                .cities
                .iter()
                .filter(|c| c.owner == pid)
                .filter_map(|c| {
                    let d_km = great_circle_km(sl, so, c.lat, c.lon);
                    (d_km < PORT_HINTERLAND_KM).then(|| {
                        let prox = 1.0 / (1.0 + (d_km / HINTERLAND_FALLOFF_KM).powi(2));
                        let bw = if c.basin_wealth > 0.0 {
                            c.basin_wealth
                        } else {
                            c.estimate_initial_basin()
                        };
                        bw * prox * 0.45
                    })
                })
                .sum();
            let est_w = (0.55 * ar + nearby_city_w).min(2.2);
            if est_w < 0.22 && my_port_count > 0 {
                continue;
            }
            let spread_fac = ((spread - 120.0) / 360.0).clamp(0.35, 1.15);
            let first_bonus = if my_port_count == 0 { 0.28 } else { 0.0 };
            let daily_val = (0.30 * est_w * spread_fac + first_bonus - 0.05).max(0.0);
            let score = daily_val + 0.04 * self.rand();
            if best.map_or(true, |b| score > b.3) {
                best = Some((sl, so, daily_val, score));
            }
        }
        best.map(|b| (b.0, b.1, b.2))
    }
}

/// Entity id behind a pursuit target (ids are unique across unit kinds).
pub fn quarry_id(t: PursuitTarget) -> u32 {
    match t {
        PursuitTarget::Army(id) | PursuitTarget::Fleet(id) | PursuitTarget::Scout(id) => id,
    }
}

fn mid(la: f32, lo: f32, lb: f32, ob: f32, naval: bool) -> BattlePulse {
    let p = (latlon_to_unit(la, lo) + latlon_to_unit(lb, ob)) * 0.5;
    let (lat, lon) = unit_to_latlon(p);
    BattlePulse {
        lat,
        lon,
        age: 0.0,
        is_naval: naval,
    }
}

fn bearing(lat1: f32, lon1: f32, lat2: f32, lon2: f32) -> f32 {
    let dlon = lon2 - lon1;
    let y = dlon.sin() * lat2.cos();
    let x = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos();
    y.atan2(x)
}

/// Compact troop count: `25k`, `8.5k`, `850`.
pub fn fmt_men(k: f32) -> String {
    let k = k.max(0.0);
    if k >= 9.95 {
        format!("{k:.0}k")
    } else if k >= 0.995 {
        format!("{k:.1}k")
    } else {
        format!("{:.0}", k * 1000.0)
    }
}

fn ordinal(n: u32) -> String {
    let suffix = match (n % 10, n % 100) {
        (1, 11) | (2, 12) | (3, 13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    };
    format!("{n}{suffix}")
}

fn build_elev_grid(world: &ContinuumWorld) -> Vec<u16> {
    world.elev_m.iter().map(|&e| e.clamp(0.0, 9000.0).round() as u16).collect()
}

fn destination_ll(lat: f32, lon: f32, bearing: f32, km: f32) -> (f32, f32) {
    let ang = km / crate::continuum::EARTH_RADIUS_KM;
    let (sl, cl) = lat.sin_cos();
    let (sa, ca) = ang.sin_cos();
    let la = (sl * ca + cl * sa * bearing.cos()).clamp(-1.0, 1.0).asin();
    let lo = lon + (bearing.sin() * sa * cl).atan2(ca - sl * la.sin());
    (la, lo)
}

fn build_snap_cells(world: &ContinuumWorld) -> Vec<SnapCell> {
    let bx = world.width / SNAP_W;
    let by = world.height / SNAP_H;
    let mut out = vec![SnapCell::default(); SNAP_W * SNAP_H];
    for cy in 0..SNAP_H {
        let lat = std::f32::consts::FRAC_PI_2 - (cy as f32 + 0.5) / SNAP_H as f32 * std::f32::consts::PI;
        for cx in 0..SNAP_W {
            let (mut land, mut sea, mut ar) = (0usize, 0usize, 0.0f32);
            for y in cy * by..(cy + 1) * by {
                for x in cx * bx..(cx + 1) * bx {
                    let i = world.idx(x, y);
                    match world.water_class[i] {
                        crate::continuum::WATER_LAND => {
                            land += 1;
                            ar += world.arability[i] as f32 / 255.0;
                        }
                        crate::continuum::WATER_COASTAL | crate::continuum::WATER_OPEN_OCEAN => sea += 1,
                        _ => {}
                    }
                }
            }
            let n = (bx * by) as f32;
            let area = lat.cos().max(0.0);
            let land_frac = land as f32 / n;
            let arability = if land > 0 { ar / land as f32 } else { 0.0 };
            out[cy * SNAP_W + cx] = SnapCell {
                area,
                land_frac,
                sea_frac: sea as f32 / n,
                arability,
                levy_k: area * land_frac * arability * LEVY_DENSITY,
                center: latlon_to_unit(lat, snap_cell_center(cy * SNAP_W + cx).1),
            };
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::OnceLock;

    pub(crate) fn world() -> &'static ContinuumWorld {
        static W: OnceLock<ContinuumWorld> = OnceLock::new();
        W.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
            ContinuumWorld::load_dir(&dir).expect("load continuum + overlays")
        })
    }

    /// Synthetic fluid: each polity radiates from its cities / ports / units.
    fn fake_snapshot(c: &Campaign) -> FieldSnapshot {
        let mut s = FieldSnapshot::new();
        for y in 0..SNAP_H {
            for x in 0..SNAP_W {
                let (lat, lon) = crate::continuum::uv_to_latlon((x as f32 + 0.5) / SNAP_W as f32, (y as f32 + 0.5) / SNAP_H as f32);
                let i = y * SNAP_W + x;
                for city in &c.cities {
                    let d = great_circle_km(lat, lon, city.lat, city.lon);
                    let v = 1.2 * (-d / 350.0).exp();
                    let cur = s.land[i].get(city.owner);
                    if v > cur {
                        s.land[i].set(city.owner, v);
                    }
                }
                for city in &c.cities {
                    if let Some(h) = &city.harbour {
                        let d = great_circle_km(lat, lon, h.water_lat, h.water_lon);
                        let v = 1.1 * (-d / 300.0).exp();
                        let cur = s.sea[i].get(city.owner);
                        if v > cur {
                            s.sea[i].set(city.owner, v);
                        }
                    }
                }
                for f in &c.fleets {
                    let d = great_circle_km(lat, lon, f.lat, f.lon);
                    let v = 1.3 * (-d / 250.0).exp();
                    let cur = s.sea[i].get(f.owner);
                    if v > cur {
                        s.sea[i].set(f.owner, v);
                    }
                }
            }
        }
        s
    }

    #[test]
    fn warmup_scales_with_era_bloom() {
        assert_eq!(warmup_substeps(Era::Napoleonic), 600);
        assert!(warmup_substeps(Era::Ancient) < warmup_substeps(Era::Napoleonic));
        assert!(warmup_substeps(Era::Rail) > warmup_substeps(Era::Napoleonic));
        assert!(warmup_substeps(Era::Modern) <= 1200);
        assert!(Era::ALL.iter().all(|&e| warmup_substeps(e) > WARMUP_SUBSTEPS));
    }

    #[test]
    fn europe_preset_is_geographically_valid() {
        let w = world();
        let c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        assert_eq!(c.polities.len(), 7);
        assert!(c.polities[0].is_player && c.polities[0].name == "France");
        for city in &c.cities {
            assert!(w.is_land(city.lat, city.lon, c.era), "{} not on land", city.name);
        }
        for city in c.port_cities() {
            let h = city.harbour.as_ref().unwrap();
            assert!(w.is_navigable_water(h.water_lat, h.water_lon, c.era), "{} water anchor dry", city.name);
            assert!(great_circle_km(city.lat, city.lon, h.water_lat, h.water_lon) < 180.0, "{}", city.name);
        }
        for f in &c.fleets {
            assert!(w.is_navigable_water(f.lat, f.lon, c.era), "{} not at sea", f.name);
        }
        assert!(c.armies.iter().all(|a| w.is_land(a.lat, a.lon, c.era)));
        for pid in 0..7 {
            assert_eq!(c.cities.iter().filter(|x| x.owner == pid && x.is_capital).count(), 1);
        }
        let (land, sea) = c.build_gpu_sources();
        assert!(land.len() <= crate::gpu_sim::MAX_SOURCES && sea.len() <= crate::gpu_sim::MAX_SOURCES);
        assert!(land.iter().chain(sea.iter()).all(|s| s.strength > 0.0 && s.radius_rad > 0.0));
    }

    #[test]
    fn every_theater_seeds() {
        let w = world();
        let catalog = scenarios();
        assert_eq!(catalog.len(), THEATERS.len());
        for info in &catalog {
            if info.is_custom {
                continue;
            }
            let mut c = Campaign::new(w, Era::Napoleonic, info.id);
            assert_eq!(c.polities.len(), info.nations.len(), "{}", info.id);
            if info.is_tutorial {
                assert_eq!(c.polities.len(), 3, "{}", info.id);
                assert!(c.cities.len() >= 12 && c.port_cities().count() >= 6 && c.fleets.len() >= 3, "{}", info.id);
            } else {
                assert!(c.polities.len() >= 6 && c.polities.len() <= MAX_POLITIES, "{}", info.id);
                assert!(c.cities.len() >= 20 && c.port_cities().count() >= 10 && c.fleets.len() >= 5, "{}", info.id);
            }
            for city in &c.cities {
                assert!(w.is_land(city.lat, city.lon, c.era), "{}: {} not on land", info.id, city.name);
            }
            for city in c.port_cities() {
                let h = city.harbour.as_ref().unwrap();
                assert!(w.is_navigable_water(h.water_lat, h.water_lon, c.era), "{}: {} water anchor dry", info.id, city.name);
                assert!(
                    great_circle_km(city.lat, city.lon, h.water_lat, h.water_lon) < 180.0,
                    "{}: {}",
                    info.id,
                    city.name
                );
            }
            for f in &c.fleets {
                assert!(w.is_navigable_water(f.lat, f.lon, c.era), "{}: {} not at sea", info.id, f.name);
            }
            for a in &c.armies {
                assert!(w.is_land(a.lat, a.lon, c.era), "{}: {} not on land", info.id, a.name);
            }
            for pid in 0..c.polities.len() {
                assert_eq!(
                    c.cities.iter().filter(|x| x.owner == pid && x.is_capital).count(),
                    1,
                    "{}: polity {} capital count",
                    info.id,
                    c.polities[pid].name
                );
            }
            let (land, sea) = c.build_gpu_sources();
            assert!(land.len() <= crate::gpu_sim::MAX_SOURCES && sea.len() <= crate::gpu_sim::MAX_SOURCES);
            c.rebuild_lanes(w);
            let min_lanes = if info.is_tutorial { 2 } else { 4 };
            assert!(c.lanes.len() >= min_lanes, "{}: {} lanes", info.id, c.lanes.len());
        }
        let mut c = Campaign::new(w, Era::Napoleonic, "Custom Start");
        assert!(c.awaiting_capital && c.polities.is_empty());
        assert!(c.found_custom_capital(w, 0.0, (-30.0_f32).to_radians()).is_err(), "mid-Atlantic is water");
        c.found_custom_capital(w, 50.45_f32.to_radians(), 30.52_f32.to_radians()).unwrap();
        assert!(!c.awaiting_capital);
        assert!(c.polities.len() >= 4, "{} polities", c.polities.len());
        assert!(c.polities[0].is_player);
    }

    #[test]
    fn tutorial_scenario_setup_and_peace_guard() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, TUTORIAL_THEATER);
        assert!(c.is_tutorial());
        assert!(c.tutorial_peace_guard);
        assert_eq!(c.polities.len(), 3);
        assert_eq!(c.polities[0].name, "France");
        assert_eq!(c.polities[1].name, "Britain");
        assert_eq!(c.polities[2].name, "Spain");
        assert!(c.polities[0].treasury > START_TREASURY + 100.0);
        // Britain welcomes an alliance from France even after long peaceful study.
        c.sim_days = 200.0;
        let (ok, why) = c.will_accept_alliance(0, 1);
        assert!(ok, "Britain should accept Tutorial alliance: {why}");
        // Peace guard suppresses AI war declarations.
        c.ai_diplomacy();
        assert_eq!(c.dip_state(0, 2), DipState::Peace);
        assert_eq!(c.dip_state(1, 2), DipState::Peace);
        // Player declaring war on Spain automatically lifts the peace guard.
        c.propose_alliance(0, 1).expect("Britain accepts alliance");
        assert!(c.are_allied(0, 1));
        c.declare_war(0, 2).expect("France declares war on Spain");
        assert!(!c.tutorial_peace_guard);
        assert!(c.are_at_war(0, 2));
        assert!(c.are_at_war(1, 2), "Allied Britain joins France against Spain");
        // Even after France grows strong on Day 240+, Britain must stay allied while Spain stands
        // so the player can practice Allied War Targets without sudden pact collapse.
        c.sim_days = 240.0;
        c.polities[0].land_mass = 800.0;
        for _ in 0..10 {
            c.ai_diplomacy();
        }
        assert!(c.are_allied(0, 1), "Britain must stay allied during Tutorial war against Spain");
        // Stipend tops up a spent treasury cleanly.
        c.polities[0].treasury = 40.0;
        assert!(c.grant_tutorial_stipend(0, 120.0, 160.0));
        assert!((c.polities[0].treasury - 160.0).abs() < 0.01);
    }

    #[test]
    fn scenario_player_selection_sets_player_and_vision() {
        let w = world();
        let c = Campaign::new_for_player(w, Era::Ancient, "Europe & Med", 3);
        assert_eq!(c.player_id(), 3);
        assert_eq!(c.player().unwrap().name, "Ottomans");
        assert!(!c.polities[0].is_player);
        assert!(c.polities[3].is_player);
        let istanbul = c.cities.iter().find(|x| x.name == "Istanbul").unwrap();
        let paris = c.cities.iter().find(|x| x.name == "Paris").unwrap();
        assert!(c.is_visible_to_player(istanbul.lat, istanbul.lon), "chosen capital must be visible");
        assert!(!c.is_visible_to_player(paris.lat, paris.lon), "distant rival capital must sit in fog");
        assert!(
            c.log.iter().any(|e| e.text.contains("you lead Ottomans")),
            "opening log should name the chosen nation"
        );

        // Out-of-range player index falls back cleanly to 0.
        let fallback = Campaign::new_for_player(w, Era::Ancient, "Ancient Med", 99);
        assert_eq!(fallback.player_id(), 0);
        assert_eq!(fallback.player().unwrap().name, "Rome");
    }

    #[test]
    fn shipping_lanes_form_and_feel_blockades() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        c.rebuild_lanes(w);
        let id = |n: &str| c.port_cities().find(|p| p.name == n).unwrap().id;
        let (marseille, brest) = (id("Marseille"), id("Brest"));
        let lane = c
            .lanes
            .iter()
            .find(|l| (l.from_port_id == marseille && l.to_port_id == brest) || (l.from_port_id == brest && l.to_port_id == marseille))
            .expect("Marseille <-> Brest lane");
        assert!(lane.sea_km > 2500.0, "around Iberia: {} km", lane.sea_km);
        for &(la, lo) in &lane.waypoints {
            assert!(w.nearest_water_near(la, lo, c.era, 1).is_some());
        }
        // Unopposed lanes run at full throughput and feed Marseille's lifeline.
        let mut snap = FieldSnapshot::new();
        c.on_snapshot(&snap);
        assert!(c.lanes.iter().all(|l| l.throughput > 0.95));
        let open_feed = c.port_cities().find(|p| p.name == "Marseille").unwrap().harbour.as_ref().unwrap().incoming_lane_feed;
        assert!(open_feed >= FEED_LIFELINE * 0.9, "open feed {open_feed}");
        // A British squadron parked at Gibraltar strangles the French lane and
        // cuts Marseille's feed, without blockading Marseille's uncontested harbour.
        for (i, cell) in snap.sea.iter_mut().enumerate() {
            let (x, y) = (i % SNAP_W, i / SNAP_W);
            let (lat, lon) = crate::continuum::uv_to_latlon((x as f32 + 0.5) / SNAP_W as f32, (y as f32 + 0.5) / SNAP_H as f32);
            if great_circle_km(lat, lon, 35.95_f32.to_radians(), (-5.6_f32).to_radians()) < 300.0 {
                cell.set(1, 1.2);
            }
        }
        c.sim_days += 10.0;
        c.on_snapshot(&snap);
        let lane = c
            .lanes
            .iter()
            .find(|l| (l.from_port_id == marseille && l.to_port_id == brest) || (l.from_port_id == brest && l.to_port_id == marseille))
            .unwrap();
        assert!(lane.throughput < 0.1, "blockaded throughput {}", lane.throughput);
        let choke = lane.min_security_pos.expect("choke point recorded");
        assert!(great_circle_km(choke.0, choke.1, 35.95_f32.to_radians(), (-5.6_f32).to_radians()) < 350.0);
        let m = c.port_cities().find(|p| p.name == "Marseille").unwrap();
        let mh = m.harbour.as_ref().unwrap();
        assert!(mh.incoming_lane_feed < 0.05, "choked Marseille feed {}", mh.incoming_lane_feed);
        assert!(mh.blockade < 0.05, "distant Gibraltar choke must not blockade Marseille ({})", mh.blockade);
        let (m_wlat, m_wlon) = (mh.water_lat, mh.water_lon);
        // Hostile sea control directly off Marseille's harbour mouth DOES blockade it.
        for (i, cell) in snap.sea.iter_mut().enumerate() {
            let (x, y) = (i % SNAP_W, i / SNAP_W);
            let (lat, lon) = crate::continuum::uv_to_latlon((x as f32 + 0.5) / SNAP_W as f32, (y as f32 + 0.5) / SNAP_H as f32);
            if great_circle_km(lat, lon, m_wlat, m_wlon) < 250.0 {
                cell.set(1, 1.2);
            }
        }
        c.sim_days += 1.0;
        c.on_snapshot(&snap);
        let m = c.port_cities().find(|p| p.name == "Marseille").unwrap();
        assert!(m.harbour.as_ref().unwrap().blockade > 0.8, "close blockade at Marseille harbour mouth ({})", m.harbour.as_ref().unwrap().blockade);
        let (land, _) = c.build_gpu_sources();
        assert!(!land.is_empty());
    }

    #[test]
    fn economy_integrates_fertile_land() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.rebuild_lanes(w);
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);
        let fr = &c.polities[0];
        let eg = &c.polities[6];
        assert!(fr.harvest_income > 0.5, "France harvest {}", fr.harvest_income);
        assert!(fr.land_mass > eg.land_mass * 0.5);
        assert!(fr.trade_income > 0.0);
        let before = fr.treasury;
        c.tick(1.0, w, &snap);
        assert!((c.polities[0].treasury - before - c.polities[0].net_income).abs() < 1.0);
    }

    #[test]
    fn supply_follows_influence() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        // Teleport a French army deep into the Sahara.
        let a = c.armies.iter_mut().find(|a| a.owner == 0).unwrap();
        let id = a.id;
        a.lat = 24.0_f32.to_radians();
        a.lon = 12.0_f32.to_radians();
        let before = a.men_k;
        c.tick(1.0, w, &snap);
        let a = c.army(id).unwrap();
        assert_eq!(a.supply, SupplyStatus::CutOff);
        assert!(a.men_k < before - 0.25, "{} -> {}", before, a.men_k);
        assert!(c.polities[0].casualties_k > 0.25);
        // Armies at home are supplied.
        let home = c.armies.iter().find(|a| a.owner == 0 && a.id != id).unwrap();
        assert!(matches!(home.supply, SupplyStatus::Supplied(_)), "{:?}", home.supply);
    }

    #[test]
    fn undefended_city_falls_and_capital_moves() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let snap = fake_snapshot(&c);
        // Clear Austrian armies, park a French army on Vienna.
        c.armies.retain(|a| a.owner != 2);
        let vienna = c.cities.iter().find(|x| x.name == "Vienna").unwrap().clone();
        let a = c.armies.iter_mut().find(|a| a.owner == 0).unwrap();
        a.lat = vienna.lat;
        a.lon = vienna.lon + 0.002;
        a.waypoints.clear();
        for _ in 0..12 {
            c.tick(0.5, w, &snap);
        }
        let v = c.cities.iter().find(|x| x.id == vienna.id).unwrap();
        assert_eq!(v.owner, 0, "Vienna should fall after ~4 days");
        assert!(!v.is_capital);
        assert_eq!(c.cities.iter().filter(|x| x.owner == 2 && x.is_capital).count(), 1);
    }

    #[test]
    fn armies_fight_and_fleets_sink_convoys() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let snap = fake_snapshot(&c);
        let fr = c.armies.iter().position(|a| a.owner == 0).unwrap();
        let at = c.armies.iter().position(|a| a.owner == 2).unwrap();
        let (la, lo) = (48.3_f32.to_radians(), 11.0_f32.to_radians());
        for (i, d) in [(fr, 0.0f32), (at, 0.4f32)] {
            c.armies[i].lat = la;
            c.armies[i].lon = lo + d.to_radians();
            c.armies[i].waypoints.clear();
        }
        let (fid, aid) = (c.armies[fr].id, c.armies[at].id);
        c.tick(1.0, w, &snap);
        assert!(c.army(fid).unwrap().in_combat && c.army(aid).unwrap().in_combat);
        assert!(c.army(fid).unwrap().men_k < TARGET_ARMY_LEVY_K && c.army(aid).unwrap().men_k < TARGET_ARMY_LEVY_K);
        assert!(c.polities[0].casualties_k > 0.5 && c.polities[2].casualties_k > 0.5);

        // An embarked convoy next to an enemy fleet is mauled.
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let fleet = c.fleets.iter().find(|f| f.owner == 1).unwrap().clone();
        let a = c.armies.iter_mut().find(|a| a.owner == 0).unwrap();
        a.lat = fleet.lat;
        a.lon = fleet.lon + 0.01;
        a.embarked = true; // a convoy riding at anchor
        a.waypoints.clear();
        let id = a.id;
        c.tick(1.0, w, &snap);
        let hit = c.army(id).map_or(0.0, |a| a.men_k);
        assert!(hit < 0.75 * TARGET_ARMY_LEVY_K, "convoy men {hit}k");
    }

    #[test]
    fn placement_rules() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        let p = |a: f32, b: f32| (a.to_radians(), b.to_radians());
        // Water, too close, too little influence, fine.
        let (la, lo) = p(45.0, -10.0);
        assert!(c.can_found_city(w, &snap, 0, la, lo).is_err());
        let (la, lo) = p(48.9, 2.6);
        assert!(c.can_found_city(w, &snap, 0, la, lo).unwrap_err().contains("close"));
        let (la, lo) = p(55.0, 60.0);
        assert!(c.can_found_city(w, &snap, 0, la, lo).unwrap_err().contains("influence"));
        let (la, lo) = p(47.3, 0.7); // Tours (inland)
        assert_eq!(c.can_found_city(w, &snap, 0, la, lo), Ok(CITY_COST));
        let id = c.found_city(w, &snap, 0, la, lo).unwrap();
        assert!(c.cities.iter().any(|x| x.id == id && x.owner == 0 && !x.is_port()));
        // Cities placed near coastline automatically gain a harbour.
        let (la, lo) = p(47.22, -2.1); // Saint-Nazaire area
        let land = w.nearest_land_near(la, lo, c.era, 2).unwrap();
        assert!(c.coastal_water_for(w, land.0, land.1).is_some());
        c.polities[0].treasury = 500.0;
        let coast_id = c.found_city(w, &snap, 0, land.0, land.1).unwrap();
        assert!(c.city(coast_id).unwrap().is_port(), "Coastal city should automatically count as a port");
        // Armies muster at cities; fleets at coastal cities.
        let paris = c.cities.iter().find(|x| x.name == "Paris").unwrap().clone();
        assert!(c.try_raise_army(w, &snap, 0, paris.lat, paris.lon).is_ok());
        let (la, lo) = p(46.0, 2.0);
        assert!(c.try_raise_army(w, &snap, 0, la, lo).is_err());
        let marseille = c.port_cities().find(|x| x.name == "Marseille").unwrap().clone();
        c.polities[0].treasury = 500.0;
        let fid = c.try_build_fleet(w, &snap, 0, marseille.lat, marseille.lon).unwrap();
        let f = c.fleet(fid).unwrap();
        assert!(w.is_navigable_water(f.lat, f.lon, c.era));
    }

    #[test]
    fn founding_picks_real_local_place_names() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        // A blank slate: the player's first city needs no prior influence.
        c.cities.clear();
        c.polities[0].treasury = 10_000.0;
        let snap = FieldSnapshot::new();
        let found = |c: &mut Campaign, lat: f32, lon: f32| {
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            let (la, lo) = w.nearest_land_near(la, lo, c.era, 2).unwrap_or((la, lo));
            let id = c.found_city(w, &snap, 0, la, lo).expect("found city");
            // Later foundings are not "fresh": waive the influence check.
            c.cities.iter_mut().for_each(|x| x.owner = 1);
            c.cities.iter().find(|x| x.id == id).unwrap().name.clone()
        };
        assert_eq!(found(&mut c, 52.37, 4.90), "Amsterdam");
        assert_eq!(found(&mut c, 45.44, 12.33), "Venice");
        assert_eq!(found(&mut c, 64.18, -51.72), "Nuuk");
        assert_eq!(found(&mut c, 64.15, -21.94), "Reykjavík");
        assert_eq!(found(&mut c, 47.56, -52.71), "St. John's");
        // With Hamburg taken by a (far-away) city, a neighbouring real town wins.
        c.cities[0].name = "Hamburg".into();
        let n = found(&mut c, 53.55, 10.0);
        assert_ne!(n, "Hamburg");
        assert!(w.places.iter().any(|p| p.name == n), "{n} is not a real place");
        for x in &c.cities {
            assert!(!x.name.starts_with("Gate ") && !x.name.contains('°'), "{}", x.name);
        }

        // Coastal cities pick real local coastal town names and gain harbours automatically.
        c.cities.iter_mut().for_each(|x| x.owner = 0);
        let snap_own = fake_snapshot(&c);
        let (la, lo) = w.nearest_land_near(51.95_f32.to_radians(), 4.10_f32.to_radians(), c.era, 2).unwrap();
        let rot_id = c.found_city(w, &snap_own, 0, la, lo).expect("coastal city");
        let rot = c.city(rot_id).unwrap();
        assert!(rot.is_port());
        assert!(w.places.iter().any(|p| p.name == rot.name), "coastal city {} is not a real place", rot.name);
    }

    #[test]
    fn orders_move_units_and_ai_lives() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.rebuild_lanes(w);
        let snap = fake_snapshot(&c);
        let a = c.armies.iter().find(|a| a.owner == 0).unwrap().clone();
        c.order_army(w, a.id, 47.3_f32.to_radians(), 0.7_f32.to_radians()).unwrap();
        assert!(!c.army(a.id).unwrap().waypoints.is_empty());
        let f = c.fleets.iter().find(|f| f.owner == 0).unwrap().clone();
        c.order_fleet(w, f.id, 41.0_f32.to_radians(), 9.0_f32.to_radians()).unwrap();
        for _ in 0..240 {
            c.tick(0.5, w, &snap);
        }
        let a2 = c.army(a.id).map(|x| (x.lat, x.lon));
        if let Some((la, lo)) = a2 {
            assert!(great_circle_km(la, lo, a.lat, a.lon) > 50.0, "army did not move");
        }
        for f in &c.fleets {
            assert!(w.nearest_water_near(f.lat, f.lon, c.era, 1).is_some(), "{} beached", f.name);
        }
        // The AI spent money on something (cities, armies or fleets).
        let ai_built = c.cities.len() > 40 || c.armies.len() > 11 || c.fleets.len() > 9;
        let moved = c.armies.iter().any(|x| x.owner != 0 && !x.waypoints.is_empty()) || c.log.len() > 3;
        assert!(ai_built || moved, "AI idle");
    }

    #[test]
    fn malta_can_be_invaded_and_captured() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let malta = c.port_cities().find(|p| p.name == "Malta").unwrap().clone();
        assert!(w.is_land(malta.lat, malta.lon, c.era), "Malta must sit on a real land pixel");

        // Order a French army (near Marseille) to invade Malta even if clicked slightly offshore.
        let aid = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        let offshore_lat = malta.lat - 0.15_f32.to_radians();
        let offshore_lon = malta.lon + 0.15_f32.to_radians();
        c.order_army(w, aid, offshore_lat, offshore_lon)
            .expect("French army should find an amphibious route to Malta");
        assert!(c.army(aid).unwrap().waypoints.iter().any(|w| w.2), "Route to Malta should include a sea leg");

        // Place the landed army on Malta with clear seas and tick until Malta flips to France.
        c.fleets.clear();
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            a.lat = malta.lat;
            a.lon = malta.lon;
            a.embarked = false;
            a.waypoints.clear();
        }
        let snap = fake_snapshot(&c);
        for _ in 0..30 {
            c.tick(0.25, w, &snap);
        }
        let malta_after = c.cities.iter().find(|p| p.name == "Malta").unwrap();
        assert_eq!(malta_after.owner, 0, "France should capture Malta");

        // Once Malta belongs to France, the army can embark right back off Malta to Marseille!
        let marseille = c.port_cities().find(|p| p.name == "Marseille").unwrap().clone();
        c.order_army(w, aid, marseille.lat, marseille.lon)
            .expect("Army on captured Malta should embark back to mainland");
    }


    /// A snapshot where polity `pid` holds every land and sea cell outright.
    fn sole_owner_snapshot(pid: usize) -> FieldSnapshot {
        let mut s = FieldSnapshot::new();
        for cell in s.land.iter_mut().chain(s.sea.iter_mut()) {
            cell.set(pid, 1.2);
        }
        s
    }

    fn city(c: &Campaign, name: &str) -> City {
        c.cities.iter().find(|x| x.name == name).unwrap().clone()
    }

    #[test]
    fn levy_basins_follow_fertility_and_cities() {
        let w = world();
        let c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let fake = fake_snapshot(&c);
        for name in ["Paris", "Vienna", "Madrid"] {
            let ci = city(&c, name);
            let b = c.basin_manpower(&fake, ci.owner, ci.lat, ci.lon, LEVY_RADIUS_KM);
            println!("{name}: {:.1}k / {:.1}k", b.available_k, b.max_k);
            assert!((30.0..=95.0).contains(&b.available_k), "{name} basin {:.1}k", b.available_k);
            assert_eq!(b.available_k, b.max_k, "fresh basin is fully healthy");
            assert!((b.avg_health - 1.0).abs() < 1e-6);
        }
        // Even holding every cell outright, a desert-coast outpost musters little.
        let full = sole_owner_snapshot(0);
        let r = |d: f32| d.to_radians();
        let libya = c.basin_manpower(&full, 0, r(31.0), r(18.0), LEVY_RADIUS_KM);
        let paris = c.basin_manpower(&full, 0, r(48.86), r(2.35), LEVY_RADIUS_KM);
        println!("full-share: Libya {:.1}k  Paris {:.1}k", libya.max_k, paris.max_k);
        assert!(libya.max_k < 10.0, "Libyan coast {:.1}k", libya.max_k);
        assert!(paris.max_k > 5.0 * libya.max_k);
        // Rivals' land counts for little (uncompeted fake_snapshot leaves a small Strasbourg tail;
        // top-4 FieldCell omits ranks 5..7 from total, shifting the tail from ~2.9k to ~3.1k).
        let rival = c.basin_manpower(&fake, 0, city(&c, "Vienna").lat, city(&c, "Vienna").lon, 150.0);
        assert!(rival.max_k < 3.5, "France around Vienna: {:.1}k", rival.max_k);
    }

    #[test]
    fn raising_an_army_drains_the_basin_and_the_harvest() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);
        let harvest_before = c.polities[0].harvest_income;
        let levies_before = c.polities[0].manpower_avail_k;
        let paris = city(&c, "Paris");
        assert_eq!(c.manpower_health_at(paris.lat, paris.lon), 1.0);
        let plan = c.can_raise_army(w, &snap, 0, paris.lat, paris.lon).unwrap();
        assert_eq!(plan.site, "Paris");
        let basin_before = c.basin_manpower(&snap, 0, plan.at.0, plan.at.1, LEVY_RADIUS_KM);
        assert_eq!(plan.basin, basin_before);
        assert!((plan.men_k - TARGET_ARMY_LEVY_K).abs() < 1e-3, "rich basin musters a full corps");
        let id = c.try_raise_army(w, &snap, 0, paris.lat, paris.lon).unwrap();
        assert!(c.army(id).unwrap().is_mustering());
        // Let continuous mustering finish drawing men from Paris's basin.
        for _ in 0..40 {
            c.step_army_musters(1.0, &snap);
        }
        assert!(!c.army(id).unwrap().is_mustering());
        let men = c.army(id).unwrap().men_k;
        assert!((men - TARGET_ARMY_LEVY_K).abs() < 0.05, "{men}k");
        let basin_after = c.basin_manpower(&snap, 0, plan.at.0, plan.at.1, LEVY_RADIUS_KM);
        assert!((basin_before.available_k - basin_after.available_k - men).abs() < 0.05);
        assert!(c.manpower_health_at(paris.lat, paris.lon) < 0.8, "Paris cell drained");
        c.on_snapshot(&snap);
        let p = &c.polities[0];
        assert!(p.harvest_income < 0.98 * harvest_before, "harvest {harvest_before:.3} -> {:.3}", p.harvest_income);
        assert!((levies_before - p.manpower_avail_k - men).abs() < 0.5);
        // The corps' pay scales with its men.
        let a = c.army(id).unwrap();
        assert!((a.upkeep() - ARMY_UPKEEP_PER_K * men).abs() < 1e-4);
        c.tick(0.5, w, &snap);
        assert!(c.polities[0].soldiers_in_arms_k >= men + 2.0 * TARGET_ARMY_LEVY_K - 1.0);
    }

    #[test]
    fn depleted_basins_refuse_while_core_basins_have_no_cap() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        c.polities[0].treasury = 10_000.0;
        let paris = city(&c, "Paris");
        let mut at_paris = 0;
        let err = loop {
            match c.try_raise_army(w, &snap, 0, paris.lat, paris.lon) {
                Ok(_) => {
                    at_paris += 1;
                    for _ in 0..40 {
                        c.step_army_musters(1.0, &snap);
                    }
                }
                Err(e) => break e,
            }
            assert!(at_paris < 20);
        };
        assert!(at_paris >= 2, "a core basin raises several corps ({at_paris})");
        assert!(err.contains("Basin manpower too low") && err.contains("need 8k"), "{err}");
        let left = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        assert!(left < MIN_ARMY_LEVY_K, "{left:.1}k left");
        // Other basins of the realm still muster: no hard army cap.
        let sites: Vec<(f32, f32)> = c
            .cities
            .iter()
            .filter(|x| x.owner == 0)
            .map(|x| (x.lat, x.lon))
            .collect();
        for (la, lo) in sites {
            while c.try_raise_army(w, &snap, 0, la, lo).is_ok() {
                for _ in 0..40 {
                    c.step_army_musters(1.0, &snap);
                }
            }
        }
        let total = c.armies.iter().filter(|a| a.owner == 0).count();
        assert!(total > 6, "France fields {total} armies (old cap was 6)");
        assert!(c.armies.iter().filter(|a| a.owner == 0).all(|a| a.men_k >= MIN_ARMY_LEVY_K * 0.95 && a.men_k <= TARGET_ARMY_LEVY_K + 1e-3));
        // ~800 days of peace refill the basin.
        c.regrow_manpower(MANPOWER_RECOVERY_DAYS);
        assert!(c.manpower_grid().iter().all(|&h| (h - 1.0).abs() < 1e-6));
        assert!(c.can_raise_army(w, &snap, 0, paris.lat, paris.lon).is_ok());
    }

    #[test]
    fn reinforcement_draws_real_levies() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        let paris = city(&c, "Paris");
        let id = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        {
            let a = c.armies.iter_mut().find(|a| a.id == id).unwrap();
            a.lat = paris.lat;
            a.lon = paris.lon;
            a.waypoints.clear();
            a.men_k = 12.0;
        }
        let before = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        for _ in 0..10 {
            c.tick(1.0, w, &snap);
        }
        let gained = c.army(id).unwrap().men_k - 12.0;
        let after = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        assert!(gained > 2.0, "reinforced by {gained:.2}k");
        // Drafts came out of the basin (regrowth adds back a sliver).
        assert!(before - after > 0.8 * gained, "basin {before:.1} -> {after:.1}, gained {gained:.2}");
        // A bled-dry basin stalls replacements.
        for h in c.manpower_health.iter_mut() {
            *h = 0.0;
        }
        let m = c.army(id).unwrap().men_k;
        c.tick(1.0, w, &snap);
        assert!(c.army(id).unwrap().men_k - m < 0.01);
    }

    #[test]
    fn disbanding_returns_men_home() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        let paris = city(&c, "Paris");
        let id = c.try_raise_army(w, &snap, 0, paris.lat, paris.lon).unwrap();
        for _ in 0..40 {
            c.step_army_musters(1.0, &snap);
        }
        let (men, al, ao) = c.army(id).map(|a| (a.men_k, a.lat, a.lon)).unwrap();
        let drained = c.basin_manpower(&snap, 0, al, ao, LEVY_RADIUS_KM).available_k;
        assert!((c.disband_army_preview(&snap, id).unwrap() - 0.8 * men).abs() < 1e-3);
        let home = c.disband_army(&snap, id).unwrap();
        assert!((home - DISBAND_RETURN_FRAC * men).abs() < 1e-3);
        assert!(c.army(id).is_none());
        let back = c.basin_manpower(&snap, 0, al, ao, LEVY_RADIUS_KM).available_k;
        assert!((back - drained - 0.8 * men).abs() < 0.05, "basin {drained:.1} -> {back:.1} (+{:.1} expected)", 0.8 * men);
        assert_eq!(c.polities[0].units_disbanded(), 1);
        assert!(c.log.last().unwrap().text.contains("return home"));
        // Behind enemy lines the men scatter; in combat or at sea it is refused.
        let other = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        {
            let a = c.armies.iter_mut().find(|a| a.id == other).unwrap();
            a.lat = 24.0_f32.to_radians();
            a.lon = 12.0_f32.to_radians();
        }
        assert_eq!(c.disband_army_preview(&snap, other), Ok(0.0));
        c.armies.iter_mut().find(|a| a.id == other).unwrap().in_combat = true;
        assert!(c.disband_army(&snap, other).unwrap_err().contains("combat"));
        c.armies.iter_mut().find(|a| a.id == other).unwrap().in_combat = false;
        assert_eq!(c.disband_army(&snap, other), Ok(0.0));
    }

    #[test]
    fn merging_respects_the_corps_cap() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let ids: Vec<u32> = c.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).take(2).collect();
        let (a, b) = (ids[0], ids[1]);
        let paris = city(&c, "Paris");
        for (k, &id) in ids.iter().enumerate() {
            let x = c.armies.iter_mut().find(|x| x.id == id).unwrap();
            x.lat = paris.lat;
            x.lon = paris.lon + (0.4 * k as f32).to_radians();
            x.men_k = 25.0;
        }
        assert_eq!(c.merge_candidates(a), vec![b]);
        // 25k + 25k: the first fills to 45k, 5k stay behind.
        assert_eq!(c.merge_army(a, b), Ok(MAX_CORPS_MEN_K));
        assert!((c.army(b).unwrap().men_k - 5.0).abs() < 1e-3);
        assert!(c.merge_army(a, b).unwrap_err().contains("full corps"));
        // A combined force under the cap folds cleanly into one army.
        c.armies.iter_mut().find(|x| x.id == a).unwrap().men_k = 30.0;
        assert_eq!(c.merge_army(a, b), Ok(35.0));
        assert!(c.army(b).is_none());
        assert_eq!(c.polities[0].armies_merged(), 2);
        // Too far, foreign, or at sea: refused.
        let far = c.armies.iter().find(|x| x.owner == 0 && x.id != a).map(|x| x.id);
        if let Some(f) = far {
            c.armies.iter_mut().find(|x| x.id == f).unwrap().lon = paris.lon + 5.0_f32.to_radians();
            assert!(c.merge_army(a, f).unwrap_err().contains("km away"));
        }
        let foreign = c.armies.iter().find(|x| x.owner != 0).unwrap().id;
        assert!(c.merge_army(a, foreign).is_err());
        c.armies.iter_mut().find(|x| x.id == a).unwrap().embarked = true;
        assert!(c.merge_candidates(a).is_empty());
    }

    #[test]
    fn fleets_need_sailors_and_a_free_unblockaded_shipyard() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.fleets.retain(|f| f.owner == 0);
        let snap = fake_snapshot(&c);
        c.polities[0].treasury = 1_000.0;
        let m = c.port_cities().find(|p| p.name == "Marseille").unwrap().clone();
        c.on_snapshot(&snap);
        c.economy(0.0);
        let sailors_before = c.basin_manpower(&snap, 0, m.lat, m.lon, SAILOR_RADIUS_KM).available_k;
        assert!(sailors_before >= FLEET_CREW_K);
        let plan = c.can_build_fleet(&snap, 0, m.lat, m.lon).unwrap();
        assert_eq!(plan.port, "Marseille");
        let upkeep_before = c.polities[0].upkeep;
        let fid = c.try_build_fleet(w, &snap, 0, m.lat, m.lon).unwrap();
        let f = c.fleet(fid).unwrap().clone();
        assert!(w.is_navigable_water(f.lat, f.lon, c.era));
        assert!((f.crew_k() - FLEET_CREW_K).abs() < 0.01, "crew {:.2}k", f.crew_k());
        let sailors_after = c.basin_manpower(&snap, 0, m.lat, m.lon, SAILOR_RADIUS_KM).available_k;
        assert!((sailors_before - sailors_after - FLEET_CREW_K).abs() < 0.05);
        let port = c.city(m.id).unwrap();
        assert_eq!(port.harbour.as_ref().unwrap().shipyard_cooldown, shipyard_days(Era::Napoleonic));
        // Heavier naval upkeep (~0.95/day per full squadron).
        c.economy(0.0);
        let added = c.polities[0].upkeep - upkeep_before;
        assert!((added - f.upkeep()).abs() < 1e-3 && f.upkeep() > 0.9, "naval upkeep +{added:.3}");
        // Slipways busy: no second squadron until the cooldown runs out.
        let e = c.can_build_fleet(&snap, 0, m.lat, m.lon).unwrap_err();
        assert!(e.contains("busy"), "{e}");
        for _ in 0..30 {
            c.tick(2.0, w, &snap);
        }
        assert_eq!(c.city(m.id).unwrap().harbour.as_ref().unwrap().shipyard_cooldown, 0.0);
        // (Refits after skirmishes also draw on Marseille's sailors; let them regrow.)
        c.regrow_manpower(MANPOWER_RECOVERY_DAYS);
        let r = c.can_build_fleet(&snap, 0, m.lat, m.lon);
        assert!(r.is_ok(), "{r:?}");
        // A heavy blockade refuses launches and freezes the shipyard.
        {
            let h = c.cities.iter_mut().find(|p| p.id == m.id).unwrap().harbour.as_mut().unwrap();
            h.blockade = 0.7;
            h.shipyard_cooldown = 10.0;
        }
        c.tick(2.0, w, &snap);
        let p = c.city(m.id).unwrap();
        assert_eq!(p.harbour.as_ref().unwrap().shipyard_cooldown, 10.0, "blockade halts the shipyard");
        assert!(p.shipyard_halted());
        c.cities.iter_mut().find(|p| p.id == m.id).unwrap().harbour.as_mut().unwrap().shipyard_cooldown = 0.0;
        let e = c.can_build_fleet(&snap, 0, m.lat, m.lon).unwrap_err();
        assert!(e.contains("blockaded"), "{e}");
        // Decommissioning near the port sends 80% of the crew home (clear any rival raiders built during the 60d tick).
        c.fleets.retain(|f| f.owner == 0);
        if let Some(f) = c.fleets.iter_mut().find(|f| f.id == fid) {
            f.in_combat = false;
        }
        let (home_port, k) = c.disband_fleet_preview(fid).unwrap();
        assert_eq!(home_port.as_deref(), Some("Marseille"));
        assert!((k - 0.8 * c.fleet(fid).unwrap().crew_k()).abs() < 1e-3);
        assert!(c.draw_basin_manpower(&snap, 0, m.lat, m.lon, SAILOR_RADIUS_KM, 6.0) > 5.99);
        let before = c.basin_manpower(&snap, 0, m.lat, m.lon, SAILOR_RADIUS_KM).available_k;
        assert!((c.disband_fleet(&snap, fid).unwrap() - k).abs() < 1e-4);
        assert!(c.fleet(fid).is_none());
        let after = c.basin_manpower(&snap, 0, m.lat, m.lon, SAILOR_RADIUS_KM).available_k;
        assert!((after - before - k).abs() < 0.05, "sailors {before:.2} -> {after:.2} (+{k:.2})");
    }

    #[test]
    fn manpower_grid_saves_sparsely() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        let paris = city(&c, "Paris");
        c.try_raise_army(w, &snap, 0, paris.lat, paris.lon).unwrap();
        for _ in 0..40 {
            c.step_army_musters(1.0, &snap);
        }
        let v = serde_json::to_value(&c).unwrap();
        let sparse = v["manpower_health"].as_array().unwrap();
        let depleted = c.manpower_grid().iter().filter(|&&h| h < 0.995).count();
        assert!(!sparse.is_empty() && sparse.len() == depleted && depleted < 200, "{} saved cells", sparse.len());
        let mut back: Campaign = serde_json::from_value(v).unwrap();
        back.restore_after_load(w);
        for (a, b) in c.manpower_grid().iter().zip(back.manpower_grid()) {
            assert!((a - b).abs() <= 0.5 / 255.0 + 0.005);
        }
    }

    // ---- Phase 2a: sea lanes & maritime trade ------------------------------

    /// A one-realm (plus an empty rival) Napoleonic test world with French
    /// ports at `sites` (`(name, lat_deg, lon_deg)`).
    fn maritime_campaign(sites: &[(&str, f32, f32)]) -> Campaign {
        let w = world();
        let mut c = Campaign::empty(w, Era::Napoleonic, "Test");
        c.add_polity("France", C_BLUE, true);
        c.add_polity("Britain", C_RED, false);
        for &(name, la, lo) in sites {
            c.seed_port(w, 0, name, ll(la, lo));
        }
        assert_eq!(c.port_cities().count(), sites.len(), "every test port must seed");
        c.rebuild_lanes(w);
        c
    }

    /// France holds every land cell; the seas are empty (no lane risk).
    fn france_land_snapshot() -> FieldSnapshot {
        let mut s = FieldSnapshot::new();
        for cell in s.land.iter_mut() {
            cell.set(0, 1.2);
        }
        s
    }

    fn port<'a>(c: &'a Campaign, name: &str) -> &'a Harbour {
        c.port_cities().find(|p| p.name == name).unwrap().harbour.as_ref().unwrap()
    }

    fn port_id(c: &Campaign, name: &str) -> u32 {
        c.port_cities().find(|p| p.name == name).unwrap().id
    }

    const BREST: (&str, f32, f32) = ("Brest", 48.39, -4.49);
    const MARSEILLE: (&str, f32, f32) = ("Marseille", 43.30, 5.37);
    const CADIZ: (&str, f32, f32) = ("Cadiz", 36.53, -6.29);
    const GIBRALTAR: (&str, f32, f32) = ("Gibraltar", 36.14, -5.35);
    const GREENLAND: (&str, f32, f32) = ("Qaqortoq", 60.72, -46.03);
    const NEWFOUNDLAND: (&str, f32, f32) = ("St. John's", 47.56, -52.71);

    #[test]
    fn sister_ports_split_their_hinterland() {
        // Andalusia with one harbour (Cadiz) vs. two (Cadiz + Gibraltar, 95 km apart).
        let snap = france_land_snapshot();
        let mut one = maritime_campaign(&[CADIZ, MARSEILLE]);
        one.on_snapshot(&snap);
        let w_cadiz = port(&one, "Cadiz").export_wealth;
        let trade_one = one.polities[0].trade_income;
        assert!(w_cadiz > 0.5 && trade_one > 0.3, "Cadiz W {w_cadiz:.2}, trade {trade_one:.2}");

        let mut two = maritime_campaign(&[CADIZ, MARSEILLE, GIBRALTAR]);
        two.on_snapshot(&snap);
        let (wc, wg) = (port(&two, "Cadiz").export_wealth, port(&two, "Gibraltar").export_wealth);
        let trade_two = two.polities[0].trade_income;
        assert!(wc < 0.8 * w_cadiz, "Cadiz gives up part of Andalusia: {w_cadiz:.2} -> {wc:.2}");
        assert!(wc + wg < 1.3 * w_cadiz, "basin split, not doubled: {w_cadiz:.2} -> {wc:.2} + {wg:.2}");
        assert!(trade_two < 1.3 * trade_one, "trade {trade_one:.2} -> {trade_two:.2}, not ~2x");
        // Sister ports in one basin never trade with each other.
        let (c, g) = (port_id(&two, "Cadiz"), port_id(&two, "Gibraltar"));
        assert!(!two.trunks.iter().any(|t| [t.from_port_id, t.to_port_id].contains(&c) && [t.from_port_id, t.to_port_id].contains(&g)));
        // ...and only one of them sails the long haul to Marseille.
        let m = port_id(&two, "Marseille");
        let long_hauls = two
            .lanes
            .iter()
            .filter(|x| (x.from_port_id == m || x.to_port_id == m) && x.sea_km > LANE_LONG_HAUL_KM)
            .count();
        assert_eq!(long_hauls, 1, "no parallel Cadiz/Gibraltar -> Marseille lanes");
    }

    #[test]
    fn barren_outpost_trades_nothing_but_relays_trunks() {
        let snap = france_land_snapshot();
        // Brest + a lonely Greenland outpost: a lane, but no trade.
        let mut c = maritime_campaign(&[BREST, GREENLAND]);
        c.on_snapshot(&snap);
        let g = port(&c, "Qaqortoq");
        assert!(g.export_wealth < TRUNK_MIN_WEALTH, "Greenland W {:.3}", g.export_wealth);
        assert!(port(&c, "Brest").export_wealth > 1.0);
        assert_eq!(c.lanes.len(), 1, "Brest - Greenland leg ({} lanes)", c.lanes.len());
        assert!(c.polities[0].trade_income < 0.02, "outpost trade {:.3}", c.polities[0].trade_income);

        // Add Newfoundland: Brest -> St. John's is beyond one Napoleonic leg
        // (3,495 km > 3,200 km), so the trunk must relay through Greenland.
        let mut c = maritime_campaign(&[BREST, GREENLAND, NEWFOUNDLAND]);
        let (b, g, n) = (port_id(&c, "Brest"), port_id(&c, "Qaqortoq"), port_id(&c, "St. John's"));
        let linked = |x: u32, y: u32| c.lanes.iter().any(|l| (l.from_port_id, l.to_port_id) == (x.min(y), x.max(y)) || (l.from_port_id, l.to_port_id) == (x.max(y), x.min(y)));
        assert!(linked(b, g) && linked(g, n) && !linked(b, n), "relay chain survives the graph build");
        c.on_snapshot(&snap);
        assert!(port(&c, "St. John's").export_wealth >= TRUNK_MIN_WEALTH);
        let t = c.trunks.iter().find(|t| t.via_port_ids == vec![g]).expect("Brest -> Greenland -> Newfoundland trunk");
        assert!(t.total_km > 4000.0 && t.throughput > 0.95);
        assert!(t.value > 0.15 && c.polities[0].trade_income > 0.15, "trunk +{:.2}/d", t.value);
        let gp = port(&c, "Qaqortoq");
        assert!((gp.transit_cargo - t.value).abs() < 1e-4 && gp.own_trade == 0.0);
        assert!(c.city(g).unwrap().is_entrepot() || gp.transit_cargo > 0.1);
        assert!(gp.incoming_lane_feed > FEED_LIFELINE + 0.1, "relay lights up: feed {:.2}", gp.incoming_lane_feed);
        assert!(c.lanes.iter().all(|l| l.trunk_count == 1 && (l.cargo_value - t.value).abs() < 1e-4));
    }

    #[test]
    fn trans_mediterranean_trade_is_lucrative() {
        let snap = france_land_snapshot();
        let mut c = maritime_campaign(&[("Marseille", 43.30, 5.37), ("Alexandria", 31.20, 29.92)]);
        c.on_snapshot(&snap);
        let t = c.trunks.first().expect("Marseille <-> Alexandria trunk");
        assert!(t.via_port_ids.is_empty() && t.total_km > 2000.0);
        assert!(t.value > 0.5, "+{:.2}/d", t.value);
        // Bounded by the endpoints' export budgets.
        let budget: f32 = c.port_cities().map(|p| TRADE_SHARE * p.harbour.as_ref().unwrap().export_wealth).sum();
        assert!(c.polities[0].trade_income <= budget + 1e-4);
    }

    #[test]
    fn blockading_one_leg_chokes_the_whole_trunk() {
        let mut c = maritime_campaign(&[BREST, GREENLAND, NEWFOUNDLAND]);
        let mut snap = france_land_snapshot();
        c.on_snapshot(&snap);
        let open_value = c.polities[0].trade_income;
        assert!(open_value > 0.15);
        // A British squadron sits on the Greenland - Newfoundland leg.
        let choke = (54.0_f32.to_radians(), (-50.0_f32).to_radians());
        for (i, cell) in snap.sea.iter_mut().enumerate() {
            let (la, lo) = snap_cell_center(i);
            if great_circle_km(la, lo, choke.0, choke.1) < 450.0 {
                cell.set(1, 1.2);
            }
        }
        c.sim_days += 10.0;
        c.on_snapshot(&snap);
        let (b, g) = (port_id(&c, "Brest"), port_id(&c, "Qaqortoq"));
        let first_leg = c.lanes.iter().find(|l| [l.from_port_id, l.to_port_id].contains(&b)).unwrap();
        let second_leg = c.lanes.iter().find(|l| ![l.from_port_id, l.to_port_id].contains(&b)).unwrap();
        assert!(first_leg.throughput > 0.95, "Brest - Greenland itself is open");
        assert!(second_leg.throughput < 0.1, "blockaded leg {:.2}", second_leg.throughput);
        let t = c.trunks.iter().find(|t| t.via_port_ids == vec![g]).unwrap();
        assert!(t.throughput < 0.1, "end-to-end trunk throughput {:.2}", t.throughput);
        assert!(c.polities[0].trade_income < 0.12 * open_value, "{open_value:.2} -> {:.2}", c.polities[0].trade_income);
        assert!(first_leg.cargo_value < 0.12 * open_value, "the open leg loses its cargo too");
        assert!(port(&c, "Qaqortoq").transit_cargo < 0.12 * open_value);
    }

    #[test]
    fn trade_grows_with_empire_but_stays_bounded() {
        let snap = france_land_snapshot();
        let sites = [
            BREST,
            ("Marseille", 43.30, 5.37),
            ("Alexandria", 31.20, 29.92),
            ("Istanbul", 41.00, 28.97),
            ("Cadiz", 36.53, -6.29),
            ("Barcelona", 41.39, 2.17),
            ("Naples", 40.84, 14.25),
            ("Lisbon", 38.72, -9.14),
            ("Amsterdam", 52.37, 4.90),
            ("Copenhagen", 55.68, 12.57),
        ];
        let mut small = maritime_campaign(&sites[..2]);
        small.on_snapshot(&snap);
        let mut big = maritime_campaign(&sites);
        big.on_snapshot(&snap);
        let (ts, tb) = (small.polities[0].trade_income, big.polities[0].trade_income);
        let budget: f32 = big
            .port_cities()
            .map(|p| TRADE_SHARE * p.harbour.as_ref().unwrap().export_wealth)
            .sum::<f32>()
            * (1.0 + ENTREPOT_BONUS * 2.0);
        assert!(tb > 2.0 * ts, "a real overseas network pays: {ts:.2} -> {tb:.2}");
        assert!(tb <= budget, "bounded by export wealth: {tb:.2} <= {budget:.2}");
        let n_ports = big.port_cities().count();
        for p in big.port_cities() {
            let trunks = big.trunks.iter().filter(|t| t.from_port_id == p.id || t.to_port_id == p.id).count();
            assert!(trunks <= 3 * n_ports, "{}", p.name);
        }
        assert!(big.trunks.len() < 10 * 9 / 2, "{} trunks: not every pair", big.trunks.len());
    }

    #[test]
    fn ai_needs_fiscal_headroom_for_new_armies() {
        let w = world();
        let base = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let aus = base.polities.iter().position(|p| p.name == "Austria").unwrap();
        let snap = fake_snapshot(&base);
        let raised = |net: f32| {
            let mut c = base.clone();
            let before = c.polities[aus].armies_raised();
            for k in 0..24 {
                c.rng ^= 0x9E37_79B9 * (k + 1);
                c.polities[aus].treasury = 600.0;
                c.polities[aus].net_income = net;
                c.ai_act(w, &snap, aus);
            }
            c.polities[aus].armies_raised() - before
        };
        assert_eq!(raised(0.40), 0, "no new corps on +0.40/day");
        assert!(raised(AI_ARMY_MIN_NET + 0.3) > 0, "control: a healthy surplus does raise armies");

        // Broke and bleeding with two armies and no siege: shed one.
        let mut c = base.clone();
        let mine = c.armies.iter().filter(|a| a.owner == aus).count();
        assert_eq!(mine, 2);
        c.polities[aus].treasury = 4.0;
        c.polities[aus].net_income = -0.6;
        c.ai_act(w, &sole_owner_snapshot(aus), aus);
        assert_eq!(c.armies.iter().filter(|a| a.owner == aus).count(), 1, "deficit spiral -> disband");
    }

    #[test]
    fn europe_start_trade_is_healthy_for_maritime_powers() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.rebuild_lanes(w);
        // Each realm holds its own basins outright (no rival fleets on the lanes).
        let mut snap = FieldSnapshot::new();
        for (i, cell) in snap.land.iter_mut().enumerate() {
            let (la, lo) = snap_cell_center(i);
            let near = c
                .cities
                .iter()
                .map(|x| {
                    let mult = if x.size < 0.85 { 1.6 } else { 1.0 };
                    (x.owner, great_circle_km(la, lo, x.lat, x.lon) * mult)
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((o, d)) = near.filter(|n| n.1 < 450.0) {
                cell.set(o, 1.2 * (1.0 - d / 600.0));
            }
        }
        c.on_snapshot(&snap);
        for name in ["France", "Britain", "Ottomans", "Spain"] {
            let p = c.polities.iter().find(|p| p.name == name).unwrap();
            assert!((0.6..=4.5).contains(&p.trade_income), "{name} trade {:.2}", p.trade_income);
        }
        for name in ["Gibraltar", "Malta"] {
            assert!(port(&c, name).export_wealth < 0.35, "{name} W {:.2}", port(&c, name).export_wealth);
        }
    }

    #[test]
    fn ai_defends_secondary_threat_and_intercepts_invader() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        let vienna = city(&c, "Vienna");
        let lemberg = city(&c, "Lemberg");

        // Clear all armies and reproduce Matt's Day 689 scenario:
        // 3 big Russian armies threaten Lemberg (threat #1), covered by 3 Austrian armies;
        // 1 French army invades near Vienna (threat #2), with an extra Austrian army sitting idle at Prague.
        c.armies.clear();
        for k in 0..3 {
            c.seed_army(w, rus, &format!("Rus {k}"), (lemberg.lat + 0.02, lemberg.lon + 0.05));
            c.seed_army(w, aus, &format!("Aus Lemberg {k}"), (lemberg.lat, lemberg.lon));
        }
        let prague = city(&c, "Prague");
        c.seed_army(w, aus, "Aus Prague", (prague.lat, prague.lon));
        c.seed_army(w, 0, "French Invader", (vienna.lat - 0.015, vienna.lon + 0.025));

        let snap = fake_snapshot(&c);
        c.polities[aus].ai_cooldown = 0.0;
        c.ai_act(w, &snap, aus);

        let responding = c
            .armies
            .iter()
            .any(|a| a.owner == aus && !a.waypoints.is_empty());
        assert!(responding, "Austria must react to French army threatening Vienna even while Lemberg faces a larger threat");
    }

    // ---- Phase 3a: military fog of war, scouts & pursuit ----------------------

    fn deg(lat: f32, lon: f32) -> (f32, f32) {
        (lat.to_radians(), lon.to_radians())
    }

    fn test_scout(c: &mut Campaign, owner: usize, at: (f32, f32)) -> u32 {
        let id = c.next_id();
        c.scouts.push(Scout {
            id,
            owner,
            name: format!("Test Scouts {id}"),
            lat: at.0,
            lon: at.1,
            embarked: false,
            waypoints: Vec::new(),
            health: 100.0,
            pursue: None,
            pursue_overland: false,
            pursue_repath_cd: 0.0,
            harried: false,
            order_cooldown: 0.0,
            order_editable_day: default_editable_day(),
            vel_km_per_day: 0.0,
            vel_bearing: 0.0,
        });
        id
    }

    #[test]
    fn live_vision_follows_sites_and_units() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);
        assert!(c.fog_enabled && c.fog_active());
        let paris = city(&c, "Paris");
        assert!(c.is_visible_to_player(paris.lat, paris.lon));
        assert!(c.vision_at(paris.lat, paris.lon) > 0.95);
        for far in ["Moscow", "Cairo", "Istanbul"] {
            let x = city(&c, far);
            assert!(!c.is_visible_to_player(x.lat, x.lon), "{far} must sit in the fog (vision {})", c.vision_at(x.lat, x.lon));
        }
        // A scout on the flat Russian plain sees ~320 km around it, no further.
        let moscow = city(&c, "Moscow");
        test_scout(&mut c, 0, (moscow.lat, moscow.lon));
        c.refresh_vision();
        assert!(c.is_visible_to_player(moscow.lat, moscow.lon));
        let near = destination(moscow.lat, moscow.lon, std::f32::consts::FRAC_PI_2, 240.0);
        let beyond = destination(moscow.lat, moscow.lon, std::f32::consts::FRAC_PI_2, 430.0);
        assert!(c.is_visible_to_player(near.0, near.1), "240 km from the scout: {}", c.vision_at(near.0, near.1));
        assert!(!c.is_visible_to_player(beyond.0, beyond.1), "430 km from the scout: {}", c.vision_at(beyond.0, beyond.1));
        // An army sees ~240 km on flat ground.
        let kiev = city(&c, "Kiev");
        let aid = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        c.armies.iter_mut().find(|a| a.id == aid).unwrap().lat = kiev.lat;
        c.armies.iter_mut().find(|a| a.id == aid).unwrap().lon = kiev.lon;
        c.refresh_vision();
        let a_near = destination(kiev.lat, kiev.lon, std::f32::consts::PI, 165.0);
        let a_far = destination(kiev.lat, kiev.lon, std::f32::consts::PI, 350.0);
        assert!(c.is_visible_to_player(a_near.0, a_near.1));
        assert!(!c.is_visible_to_player(a_far.0, a_far.1), "{}", c.vision_at(a_far.0, a_far.1));
        // A fleet sees ~380 km of open sea.
        let (fl, fo) = deg(35.0, 19.0);
        let fid = c.fleets.iter().find(|f| f.owner == 0).unwrap().id;
        let f = c.fleets.iter_mut().find(|f| f.id == fid).unwrap();
        f.lat = fl;
        f.lon = fo;
        c.refresh_vision();
        let f_near = destination(fl, fo, std::f32::consts::PI, 290.0);
        let f_far = destination(fl, fo, std::f32::consts::PI, 500.0);
        assert!(c.is_visible_to_player(f_near.0, f_near.1));
        assert!(!c.is_visible_to_player(f_far.0, f_far.1));
        // Fog off: omniscient again.
        c.fog_enabled = false;
        assert!(c.is_visible_to_player(moscow.lat - 0.3, moscow.lon + 0.6) && c.vision_at(0.0, 0.0) == 1.0);
    }

    #[test]
    fn ghost_contacts_fade_and_clear_when_scouted_empty() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let aus = c.armies.iter().find(|a| a.owner == 2).unwrap().id;
        let place = |c: &mut Campaign, id: u32, at: (f32, f32)| {
            let a = c.armies.iter_mut().find(|a| a.id == id).unwrap();
            a.lat = at.0;
            a.lon = at.1;
            a.waypoints.clear();
        };
        // Not yet spotted: Austria's army sits deep in the fog, no intel.
        c.refresh_vision();
        c.update_intel();
        assert!(!c.intel.iter().any(|x| x.entity_id == aus));
        // A French scout near Vienna spots it.
        let watch = deg(48.4, 15.6);
        let sid = test_scout(&mut c, 0, watch);
        place(&mut c, aus, deg(48.6, 16.6));
        c.refresh_vision();
        c.update_intel();
        let ct = c.intel.iter().find(|x| x.entity_id == aus).expect("spotted");
        assert!(ct.live_visible && ct.kind == ContactKind::Army && ct.owner == 2);
        assert!((ct.size_val - TARGET_ARMY_LEVY_K).abs() < 0.01);
        let seen_at = (ct.lat, ct.lon);
        assert_eq!(c.ghost_contacts().count(), 0, "live contacts are no ghosts");
        // The scout rides home and the army marches on: a last-seen ghost stays behind.
        let s = c.scouts.iter_mut().find(|s| s.id == sid).unwrap();
        (s.lat, s.lon) = deg(46.0, 3.0);
        place(&mut c, aus, deg(47.5, 19.0));
        c.sim_days += 12.0;
        c.refresh_vision();
        c.update_intel();
        let g = c.ghost_contacts().find(|x| x.entity_id == aus).expect("ghost left behind");
        assert!(great_circle_km(g.lat, g.lon, seen_at.0, seen_at.1) < 1.0, "ghost marks the last-seen spot, not the live one");
        assert!((g.age_days(c.sim_days) - 12.0).abs() < 1e-3 && g.freshness(c.sim_days) < 1.0);
        // Still remembered at 40 days...
        c.sim_days += 28.0;
        c.update_intel();
        assert!(c.ghost_contacts().any(|x| x.entity_id == aus));
        // ...faded after 45.
        c.sim_days += 6.0;
        c.update_intel();
        assert!(!c.intel.iter().any(|x| x.entity_id == aus), "ghost fades after 45 days");

        // Spot it again, lose it again, then sweep the last-known spot with the scout: cleared early.
        let s = c.scouts.iter_mut().find(|s| s.id == sid).unwrap();
        (s.lat, s.lon) = watch;
        place(&mut c, aus, deg(48.6, 16.6));
        c.refresh_vision();
        c.update_intel();
        assert!(c.intel.iter().any(|x| x.entity_id == aus && x.live_visible));
        let s = c.scouts.iter_mut().find(|s| s.id == sid).unwrap();
        (s.lat, s.lon) = deg(46.0, 3.0);
        place(&mut c, aus, deg(42.7, 23.3));
        c.sim_days += 3.0;
        c.refresh_vision();
        c.update_intel();
        assert!(c.ghost_contacts().any(|x| x.entity_id == aus));
        let s = c.scouts.iter_mut().find(|s| s.id == sid).unwrap();
        (s.lat, s.lon) = watch;
        c.refresh_vision();
        c.update_intel();
        assert!(!c.intel.iter().any(|x| x.entity_id == aus), "scouted the last-known spot and found it empty");
        // Fog off: everything is live, so no ghosts.
        c.fog_enabled = false;
        c.update_intel();
        assert_eq!(c.ghost_contacts().count(), 0);
        assert!(c.intel.iter().all(|x| x.live_visible));
    }

    #[test]
    fn scouts_muster_ride_fast_cross_water_and_get_intercepted() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);
        let paris = city(&c, "Paris");
        // Raising: 20 gold and 1k riders from the Paris basin.
        let gold = c.polities[0].treasury;
        let basin = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        let m = c.can_raise_scout(w, &snap, 0, paris.lat, paris.lon).unwrap();
        assert_eq!(m.site, "Paris");
        let sid = c.try_raise_scout(w, &snap, 0, paris.lat, paris.lon).unwrap();
        assert!((c.polities[0].treasury - (gold - SCOUT_COST)).abs() < 1e-3);
        let after = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        assert!((basin - after - SCOUT_MEN_K).abs() < 0.05, "drew {:.3}k", basin - after);
        assert_eq!(c.scout(sid).unwrap().name, "1st Scouts");
        assert!(c.can_raise_scout(w, &snap, 0, 46.0_f32.to_radians(), 2.0_f32.to_radians()).is_err(), "needs a city or port");
        // No influence, no captures: scouts are not GPU sources.
        let (land, _) = c.build_gpu_sources();
        assert!(land.iter().all(|s| great_circle_km(s.lat_rad, s.lon_rad, paris.lat, paris.lon) > 1.0 || s.strength > 0.5));
        // Upkeep includes the scouts.
        c.economy(1.0);
        let with = c.polities[0].upkeep;
        c.scouts.retain(|s| s.id != sid);
        c.economy(1.0);
        // (cities grow a hair between the two calls)
        assert!((with - c.polities[0].upkeep - SCOUT_UPKEEP).abs() < 2e-3);

        // 1.85x the speed of an army on the same ground.
        let start = deg(47.5, 1.0);
        let goal = deg(47.5, 6.0);
        let sid = test_scout(&mut c, 0, start);
        let aid = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            (a.lat, a.lon) = start;
            a.waypoints = vec![(goal.0, goal.1, false)];
            a.supply = SupplyStatus::Supplied(1.0);
            a.landing_penalty_days = 0.0;
        }
        c.scouts.iter_mut().find(|s| s.id == sid).unwrap().waypoints = vec![(goal.0, goal.1, false)];
        c.move_units(w, &snap, 1.0);
        c.move_scouts(w, 1.0);
        let a = c.army(aid).unwrap();
        let s = c.scout(sid).unwrap();
        let (da, ds) = (great_circle_km(start.0, start.1, a.lat, a.lon), great_circle_km(start.0, start.1, s.lat, s.lon));
        assert!(da > 5.0 && (ds / da - SCOUT_SPEED_MULT).abs() < 0.02, "army {da:.1} km, scouts {ds:.1} km");

        // Amphibious from any coast: Marseille to Algiers by dispatch boat.
        let marseille = c.port_cities().find(|p| p.name == "Marseille").unwrap().clone();
        let s = c.scouts.iter_mut().find(|s| s.id == sid).unwrap();
        (s.lat, s.lon) = (marseille.lat, marseille.lon);
        let algiers = deg(36.7, 3.1);
        c.order_scout(w, sid, algiers.0, algiers.1).unwrap();
        let wps = &c.scout(sid).unwrap().waypoints;
        assert!(wps.iter().any(|w| w.2) && wps.last().is_some_and(|w| !w.2), "boat then land: {wps:?}");
        for _ in 0..60 {
            c.move_scouts(w, 0.5);
        }
        let s = c.scout(sid).unwrap();
        assert!(s.waypoints.is_empty() && !s.embarked, "landed");
        assert!(great_circle_km(s.lat, s.lon, algiers.0, algiers.1) < 120.0);
        assert!(w.is_land(s.lat, s.lon, c.era));
        // Straight out to open water.
        let gulf = deg(40.0, 5.0);
        c.order_scout(w, sid, gulf.0, gulf.1).unwrap();
        assert!(c.scout(sid).unwrap().waypoints.iter().all(|w| w.2));
        for _ in 0..40 {
            c.move_scouts(w, 0.5);
        }
        assert!(c.scout(sid).unwrap().embarked, "riding at sea");

        // Caught by an enemy army: intercepted within a few days, men lost.
        let vienna = city(&c, "Vienna");
        let s = c.scouts.iter_mut().find(|s| s.id == sid).unwrap();
        (s.lat, s.lon) = (vienna.lat, vienna.lon + 0.2_f32.to_radians());
        s.embarked = false;
        s.waypoints.clear();
        let aus = c.armies.iter().find(|a| a.owner == 2).unwrap().id;
        let a = c.armies.iter_mut().find(|a| a.id == aus).unwrap();
        (a.lat, a.lon) = (vienna.lat, vienna.lon);
        let dead = c.polities[0].casualties_k;
        c.resolve_scout_contacts(&snap, 0.5);
        assert!(c.scout(sid).unwrap().harried && c.scout(sid).unwrap().health < 100.0);
        for _ in 0..8 {
            c.resolve_scout_contacts(&snap, 0.5);
        }
        assert!(c.scout(sid).is_none(), "intercepted");
        assert!((c.polities[0].casualties_k - dead - SCOUT_MEN_K).abs() < 1e-4);
        assert!(c.log.iter().any(|e| e.text.contains("Test Scouts") && e.text.contains("were intercepted and lost")));
        // Recall on friendly land: 0.8k riders go home.
        let sid = c.try_raise_scout(w, &snap, 0, paris.lat, paris.lon).unwrap();
        let before = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        assert!((c.disband_scout(&snap, sid).unwrap() - SCOUT_DISBAND_RETURN_K).abs() < 1e-4);
        let back = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        assert!(back > before + 0.5, "{before:.2} -> {back:.2}");
        assert!(c.scout(sid).is_none());
    }

    #[test]
    fn fleets_and_armies_pursue_then_lose_quarry_in_the_fog() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        c.rebuild_lanes(w);
        // No fluid base: vision comes from sight discs alone.
        let snap = FieldSnapshot::new();
        let fr = c.fleets.iter().find(|f| f.owner == 0 && f.name.contains("Toulon")).unwrap().id;
        let gb = c.fleets.iter().find(|f| f.owner == 1 && f.name.contains("Mediterranean")).unwrap().id;
        let put_fleet = |c: &mut Campaign, id: u32, at: (f32, f32)| {
            let f = c.fleets.iter_mut().find(|f| f.id == id).unwrap();
            (f.lat, f.lon) = at;
            f.waypoints.clear();
        };
        put_fleet(&mut c, fr, deg(42.6, 5.8));
        put_fleet(&mut c, gb, deg(39.9, 7.0));
        c.refresh_vision();
        // Fleets cannot chase armies ashore; nor rivals they cannot see.
        let aus_army = c.armies.iter().find(|a| a.owner == 2).unwrap().id;
        assert!(c.order_fleet_pursue(w, fr, PursuitTarget::Army(aus_army)).is_err());
        // (Cadiz is in sight: France's Marseille-Brest lane carries merchant eyes past Iberia.)
        let cadiz = c.fleets.iter().find(|f| f.owner == 4).unwrap().clone();
        assert!(c.is_visible_to_player(cadiz.lat, cadiz.lon), "lane vision");
        let black_sea = c.fleets.iter().find(|f| f.owner == 5).unwrap().id;
        assert!(c.order_fleet_pursue(w, fr, PursuitTarget::Fleet(black_sea)).unwrap_err().contains("not in sight"));
        let msg = c.order_fleet_pursue(w, fr, PursuitTarget::Fleet(gb)).unwrap();
        assert!(msg.contains("pursues"), "{msg}");
        assert_eq!(c.fleet(fr).unwrap().pursue, Some(PursuitTarget::Fleet(gb)));
        assert!(!c.fleet(fr).unwrap().waypoints.is_empty());
        // The quarry runs south-west; the pursuer re-plots after it.
        c.order_fleet(w, gb, 37.6_f32.to_radians(), 2.0_f32.to_radians()).unwrap();
        for _ in 0..10 {
            c.tick(0.5, w, &snap);
        }
        let f = c.fleet(fr).unwrap();
        assert_eq!(f.pursue, Some(PursuitTarget::Fleet(gb)), "still in pursuit");
        let q = c.fleet(gb).unwrap();
        let end = f.waypoints.last().copied().unwrap_or((f.lat, f.lon));
        assert!(great_circle_km(end.0, end.1, q.lat, q.lon) < 200.0, "route re-plotted toward the quarry");
        assert!(great_circle_km(f.lat, f.lon, 42.6_f32.to_radians(), 5.8_f32.to_radians()) > 100.0, "pursuer moved");
        // The quarry escapes into the fog: pursuit drops to the last known position.
        let last = (q.lat, q.lon);
        put_fleet(&mut c, gb, deg(38.6, 13.2));
        c.tick(0.5, w, &snap);
        let f = c.fleet(fr).unwrap();
        assert_eq!(f.pursue, None);
        let end = f.waypoints.last().copied().unwrap_or((f.lat, f.lon));
        assert!(great_circle_km(end.0, end.1, last.0, last.1) < 150.0, "heads for the last known spot");
        assert!(great_circle_km(end.0, end.1, 38.6_f32.to_radians(), 13.2_f32.to_radians()) > 400.0, "no peeking at the real one");
        assert!(c.log.iter().any(|e| e.text.contains("lost sight of") && e.text.contains("last known position")));

        // Army pursuit on land.
        let rhin = c.armies.iter().find(|a| a.owner == 0 && a.name.contains("Rhin")).unwrap().id;
        let boh = c.armies.iter().find(|a| a.owner == 2 && a.name.contains("Bohemia")).unwrap().id;
        let put_army = |c: &mut Campaign, id: u32, at: (f32, f32)| {
            let a = c.armies.iter_mut().find(|a| a.id == id).unwrap();
            (a.lat, a.lon) = at;
            a.waypoints.clear();
            a.landing_penalty_days = 0.0;
        };
        put_army(&mut c, rhin, deg(48.7, 7.6));
        put_army(&mut c, boh, deg(48.8, 9.9));
        c.refresh_vision();
        assert!(c.order_army_pursue(w, rhin, PursuitTarget::Fleet(gb)).is_err(), "armies cannot chase fleets");
        let msg = c.order_army_pursue(w, rhin, PursuitTarget::Army(boh)).unwrap();
        assert!(msg.contains("pursues"));
        let rhin_start = (c.army(rhin).unwrap().lat, c.army(rhin).unwrap().lon);
        c.order_army(w, boh, 48.2_f32.to_radians(), 16.3_f32.to_radians()).unwrap();
        for _ in 0..12 {
            c.tick(0.5, w, &snap);
        }
        let a = c.army(rhin).unwrap();
        assert_eq!(a.pursue, Some(PursuitTarget::Army(boh)));
        assert!(a.lon > rhin_start.1 + 0.5_f32.to_radians(), "pursuer marched east");
        // Plain orders cancel pursuit.
        c.order_army(w, rhin, rhin_start.0, rhin_start.1).unwrap();
        assert_eq!(c.army(rhin).unwrap().pursue, None);
        // A destroyed quarry ends the chase cleanly.
        c.order_army_pursue(w, rhin, PursuitTarget::Army(boh)).unwrap();
        c.armies.retain(|a| a.id != boh);
        c.tick(0.5, w, &snap);
        assert_eq!(c.army(rhin).unwrap().pursue, None);

        // Scouts shadow a fleet from the coast.
        let sid = test_scout(&mut c, 0, deg(43.3, 5.4));
        put_fleet(&mut c, gb, deg(42.3, 6.2));
        c.refresh_vision();
        assert!(c.order_scout_pursue(w, sid, PursuitTarget::Fleet(gb)).unwrap().contains("shadow"));
        assert!(c.scout(sid).unwrap().waypoints.iter().any(|w| w.2), "dispatch boats put to sea");
    }

    #[test]
    fn isolated_army_cannot_self_supply() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        // Keep France alive at Paris/Brest, and drop a French army far east near Moscow
        // with its own local GPU bubble painted at Moscow (no friendly cities nearby).
        let moscow = city(&c, "Moscow");
        c.armies.retain(|a| a.owner == 0);
        let a = c.armies.iter_mut().find(|a| a.owner == 0).unwrap();
        let aid = a.id;
        a.lat = moscow.lat;
        a.lon = moscow.lon;
        let mut snap = fake_snapshot(&c);
        // Simulate the army's own GPU power-projection bubble right at Moscow.
        let (u, v) = crate::continuum::latlon_to_uv(moscow.lat, moscow.lon);
        let sx = ((u * SNAP_W as f32) as usize).min(SNAP_W - 1);
        let sy = ((v * SNAP_H as f32) as usize).min(SNAP_H - 1);
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let x = (sx as i32 + dx).rem_euclid(SNAP_W as i32) as usize;
                let y = (sy as i32 + dy).clamp(0, SNAP_H as i32 - 1) as usize;
                snap.land[y * SNAP_W + x].set(0, 0.9);
            }
        }
        assert!(snap.sample_land(moscow.lat, moscow.lon)[0] > 0.5, "army projects its own local bubble");
        c.tick(0.5, w, &snap);
        assert_eq!(c.army(aid).unwrap().supply, SupplyStatus::CutOff, "isolated army must not self-supply");
    }

    #[test]
    fn city_defender_beats_equal_attacker_and_militia_bleeds_besiegers() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let paris = city(&c, "Paris");
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        // Set up an exact 25k vs 25k clash at Paris (French capital).
        c.armies.clear();
        c.fleets.clear();
        c.seed_army(w, 0, "Paris Guard", (paris.lat, paris.lon));
        c.seed_army(w, aus, "Austrian Assault", (paris.lat, paris.lon + 0.008));
        let snap = fake_snapshot(&c);
        for _ in 0..80 {
            c.tick(0.25, w, &snap);
            if c.armies.len() < 2 {
                break;
            }
        }
        let def = c.armies.iter().find(|a| a.owner == 0);
        let att = c.armies.iter().find(|a| a.owner == aus);
        assert!(att.is_none(), "Equal 25k attacker should be shattered assaulting Paris");
        let surv = def.expect("Paris defender should survive").men_k;
        assert!(surv > 12.0, "Paris defender should win decisively (survived with {surv:.1}k)");

        // Even an undefended capital inflicts militia casualties on besiegers.
        c.armies.clear();
        c.seed_army(w, aus, "Raider", (paris.lat, paris.lon));
        let raider_id = c.armies[0].id;
        let start_men = c.armies[0].men_k;
        for _ in 0..8 {
            c.tick(0.25, w, &snap);
        }
        let after_men = c.army(raider_id).unwrap().men_k;
        assert!(after_men < start_men - 1.5, "Capital militia should bleed besiegers ({start_men:.1}k -> {after_men:.1}k)");
    }

    #[test]
    fn elevation_vision_shadows_across_alps_and_boosts_high_ground() {
        let w = world();
        let c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        // High ground in the Swiss Alps boosts sight radius over lowland plains.
        let (alps_la, alps_lo) = deg(46.5, 8.5);
        let (paris_la, paris_lo) = deg(48.86, 2.35);
        let r_alps = c.effective_vision_km(alps_la, alps_lo, SCOUT_VISION_KM);
        let r_paris = c.effective_vision_km(paris_la, paris_lo, SCOUT_VISION_KM);
        assert!(r_alps > r_paris + 45.0, "High ground should expand horizon: alps={r_alps:.0} vs paris={r_paris:.0}");

        // Looking from lowlands north of the Alps (Zurich/Basel) across the main crest
        // into Milan (Po Valley) is strongly shadowed by the Alps, whereas looking across
        // flat northern plains at the same distance is completely clear.
        let (north_la, north_lo) = deg(47.8, 8.8);
        let (milan_la, milan_lo) = deg(45.46, 9.19);
        let los_alps = c.los_transmittance(north_la, north_lo, milan_la, milan_lo);
        let (flat_a_la, flat_a_lo) = deg(48.86, 2.35);
        let (flat_b_la, flat_b_lo) = deg(47.2, 0.7);
        let los_flat = c.los_transmittance(flat_a_la, flat_a_lo, flat_b_la, flat_b_lo);
        assert!(los_flat > 0.95, "Flat plains LOS should be clear: {los_flat}");
        assert!(los_alps < 0.35, "Alpine wall should shadow lowlands behind it: {los_alps}");

        // Standing ON the Alpine ridge sees cleanly down into Milan.
        let los_from_crest = c.los_transmittance(alps_la, alps_lo, milan_la, milan_lo);
        assert!(los_from_crest > 0.75, "Ridge vantage should overlook valley below: {los_from_crest}");
    }

    #[test]
    fn ai_avoids_suicidal_assault_into_defended_city() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.sim_days = 60.0; // past calm days
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        let stras = city(&c, "Strasbourg");
        // Put 1 French 25k defender inside Strasbourg, and 1 lone Austrian 25k army nearby.
        c.armies.clear();
        c.seed_army(w, 0, "Strasbourg Guard", (stras.lat, stras.lon));
        let att_lat = stras.lat + 0.01;
        let att_lon = stras.lon + 0.035; // ~160 km east of Strasbourg
        c.seed_army(w, aus, "Lone Austrian", (att_lat, att_lon));
        let att_id = c.armies.iter().find(|a| a.owner == aus).unwrap().id;
        // Remove all other non-Austrian cities except Strasbourg so Strasbourg is the only target.
        c.cities.retain(|ci| ci.owner == aus || ci.id == stras.id);
        let snap = fake_snapshot(&c);
        c.ai_act(w, &snap, aus);
        let wp = &c.army(att_id).unwrap().waypoints;
        let charging_strasbourg = wp
            .last()
            .is_some_and(|w| great_circle_km(w.0, w.1, stras.lat, stras.lon) < 120.0);
        assert!(
            !charging_strasbourg,
            "Lone 25k Austrian army should not suicidally charge into a 25k garrison inside Strasbourg"
        );
    }

    #[test]
    fn split_army_conserves_men_and_establishment() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        let paris = city(&c, "Paris");
        let id = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        {
            let a = c.armies.iter_mut().find(|a| a.id == id).unwrap();
            a.lat = paris.lat;
            a.lon = paris.lon;
            a.men_k = 25.0;
            a.target_men_k = 25.0;
        }
        let child_id = c.split_army(id, 0.5).unwrap();
        let parent = c.army(id).unwrap().clone();
        let child = c.army(child_id).unwrap().clone();
        assert!((parent.men_k - 12.5).abs() < 1e-3 && (child.men_k - 12.5).abs() < 1e-3);
        assert!((parent.target_men_k + child.target_men_k - 25.0).abs() < 1e-3);

        // Bruise the child down to 10k and tick: it refills to its 12.5k establishment, never ballooning to 25k.
        c.armies.iter_mut().find(|a| a.id == child_id).unwrap().men_k = 10.0;
        for _ in 0..20 {
            c.tick(1.0, w, &snap);
        }
        let after = c.army(child_id).unwrap().men_k;
        assert!(after > 12.0 && after <= 12.55, "Split detachment should cap at 12.5k establishment, got {after:.2}k");

        // Re-merging restores the 25k corps and 25k establishment.
        let merged = c.merge_army(id, child_id).unwrap();
        assert!((merged - 25.0).abs() < 0.2, "Re-merged men {merged:.2}k");
        assert!(c.army(child_id).is_none());
        assert!((c.army(id).unwrap().target_men_k - 25.0).abs() < 0.2);

        // Refuses embarked, in-combat, and undersized armies.
        c.armies.iter_mut().find(|a| a.id == id).unwrap().men_k = 7.0;
        assert!(c.split_army(id, 0.5).is_err());
        c.armies.iter_mut().find(|a| a.id == id).unwrap().men_k = 20.0;
        c.armies.iter_mut().find(|a| a.id == id).unwrap().in_combat = true;
        assert!(c.split_army(id, 0.5).is_err());
        c.armies.iter_mut().find(|a| a.id == id).unwrap().in_combat = false;
        c.armies.iter_mut().find(|a| a.id == id).unwrap().embarked = true;
        assert!(c.split_army(id, 0.5).is_err());
    }

    #[test]
    fn combine_armies_packs_nearby_and_rallies_distant_to_auto_merge() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let paris = city(&c, "Paris");
        let lyon = city(&c, "Lyon");
        c.armies.clear();
        // Three 25k corps at Paris should pack cleanly into 45k + 30k (no tiny 5k leftover).
        c.seed_army(w, 0, "1st Army", (paris.lat, paris.lon));
        c.seed_army(w, 0, "2nd Army", (paris.lat, paris.lon));
        c.seed_army(w, 0, "3rd Army", (paris.lat, paris.lon));
        let ids: Vec<u32> = c.armies.iter().map(|a| a.id).collect();
        let out = c.combine_armies(w, &ids).unwrap();
        assert_eq!(out.survivors.len(), 2, "3x25k should pack into 2 corps");
        let mut strengths: Vec<f32> = out.survivors.iter().map(|&id| c.army(id).unwrap().men_k).collect();
        strengths.sort_by(|a, b| b.total_cmp(a));
        assert!((strengths[0] - MAX_CORPS_MEN_K).abs() < 1e-3 && (strengths[1] - 30.0).abs() < 1e-3, "{strengths:?}");

        // Distant army at Lyon rallying to merge into a 15k corps at Paris auto-merges on arrival.
        c.armies.clear();
        c.seed_army(w, 0, "Paris Corps", (paris.lat, paris.lon));
        c.seed_army(w, 0, "Lyon Corps", (lyon.lat, lyon.lon));
        let p_id = c.armies[0].id;
        let l_id = c.armies[1].id;
        c.armies[0].men_k = 15.0;
        c.armies[1].men_k = 12.0;
        let out2 = c.combine_armies(w, &[p_id, l_id]).unwrap();
        assert_eq!(out2.merged_count, 0);
        assert_eq!(out2.rallying_count, 1);
        assert_eq!(c.army(l_id).unwrap().merge_into, Some(p_id));
        assert!(!c.army(l_id).unwrap().waypoints.is_empty());

        // Halt clears march and pending merge cleanly.
        assert!(c.halt_unit(PursuitTarget::Army(l_id)));
        assert!(c.army(l_id).unwrap().merge_into.is_none());
        assert!(c.army(l_id).unwrap().waypoints.is_empty());

        // Re-issue combine and tick until arrival: Lyon Corps merges automatically into Paris Corps.
        let _ = c.combine_armies(w, &[p_id, l_id]).unwrap();
        let snap = fake_snapshot(&c);
        for _ in 0..25 {
            c.tick(1.0, w, &snap);
            if c.army(l_id).is_none() {
                break;
            }
        }
        assert!(c.army(l_id).is_none(), "Lyon Corps should have auto-merged into Paris Corps upon arrival");
        assert!(c.army(p_id).unwrap().men_k >= 26.5, "Combined corps men: {:.1}k", c.army(p_id).unwrap().men_k);
    }

    #[test]
    fn ai_commits_multiple_corps_in_one_turn_and_retreats_battered_army() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        let vienna = city(&c, "Vienna");
        let prague = city(&c, "Prague");
        let budapest = city(&c, "Budapest");
        let lemberg = city(&c, "Lemberg");

        // 3 French corps (75k) threaten Vienna; Austria has 3 idle corps at Prague, Budapest, Lemberg.
        c.armies.clear();
        for k in 0..3 {
            c.seed_army(w, 0, &format!("French {k}"), (vienna.lat + 0.01, vienna.lon - 0.03));
        }
        c.seed_army(w, aus, "Prague Corps", (prague.lat, prague.lon));
        c.seed_army(w, aus, "Budapest Corps", (budapest.lat, budapest.lon));
        c.seed_army(w, aus, "Lemberg Corps", (lemberg.lat, lemberg.lon));

        // Also seed a battered cut-off Austrian detachment deep in enemy territory far from Vienna.
        let paris = city(&c, "Paris");
        c.seed_army(w, aus, "Battered Corps", (paris.lat, paris.lon));
        let battered_id = c.armies.last().unwrap().id;
        {
            let b = c.armies.iter_mut().find(|a| a.id == battered_id).unwrap();
            b.men_k = 8.0;
            b.supply = SupplyStatus::CutOff;
        }

        let snap = fake_snapshot(&c);
        c.ai_act(w, &snap, aus);

        let defending_vienna = c
            .armies
            .iter()
            .filter(|a| {
                a.owner == aus
                    && a.id != battered_id
                    && a.waypoints.last().is_some_and(|wp| great_circle_km(wp.0, wp.1, vienna.lat, vienna.lon) < 160.0)
            })
            .count();
        assert!(
            defending_vienna >= 2,
            "AI should dispatch multiple corps in a single turn against a 75k threat (sent {defending_vienna})"
        );
        let battered_retreating = !c.army(battered_id).unwrap().waypoints.is_empty();
        assert!(battered_retreating, "Battered cut-off army should retreat toward friendly territory");
    }

    #[test]
    fn ai_hegemon_detection_and_naval_wolfpack_pursuit() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        c.sim_days = 200.0;
        // Hand half the map's cities to France (pid 0) -> France becomes hegemon.
        let half = c.cities.len() / 2;
        for ci in c.cities.iter_mut().take(half) {
            ci.owner = 0;
        }
        assert_eq!(c.ai_hegemon(), Some(0));

        // Naval wolfpack & convoy pursuit: two 60-strength British squadrons near a 95-strength French squadron
        // should team up via live pursuit instead of both running away 1v1.
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        c.fleets.clear();
        let (ch_lat, ch_lon) = deg(49.8, -2.5);
        c.seed_fleet(w, 0, "French Main", (ch_lat, ch_lon));
        let enemy_fid = c.fleets[0].id;
        c.fleets[0].strength = 95.0;
        c.seed_fleet(w, brit, "Home 1", (deg(50.2, -4.0).0, deg(50.2, -4.0).1));
        c.seed_fleet(w, brit, "Home 2", (deg(50.3, -1.0).0, deg(50.3, -1.0).1));
        for f in c.fleets.iter_mut().filter(|f| f.owner == brit) {
            f.strength = 60.0;
        }
        c.ai_fleet_order(w, &FieldSnapshot::new(), brit, Some(0), 4);
        let pursuing = c
            .fleets
            .iter()
            .filter(|f| f.owner == brit && f.pursue == Some(PursuitTarget::Fleet(enemy_fid)))
            .count();
        assert_eq!(pursuing, 2, "Two 60-str squadrons should form a wolfpack to pursue a 95-str rival squadron");
    }

    #[test]
    fn peace_blocks_combat_and_truce_guards_war_declarations() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        assert_eq!(c.dip_state(0, aus), DipState::Peace);

        // Park French army directly on Vienna while at peace: no combat, no siege.
        let vienna = city(&c, "Vienna");
        c.armies.clear();
        c.seed_army(w, 0, "French Envoy", (vienna.lat, vienna.lon));
        c.seed_army(w, aus, "Vienna Guard", (vienna.lat, vienna.lon));
        let snap = fake_snapshot(&c);
        for _ in 0..8 {
            c.tick(0.5, w, &snap);
        }
        assert!(c.armies.iter().all(|a| !a.in_combat));
        assert_eq!(city(&c, "Vienna").owner, aus);
        assert_eq!(city(&c, "Vienna").siege, 0.0);

        // Alliance defensive call to arms: Russia allied with Austria joins when France declares war on Austria.
        c.set_relation_state(aus, rus, DipState::Alliance, 0.0);
        c.declare_war(0, aus).unwrap();
        assert!(c.are_at_war(0, aus));
        assert!(c.are_at_war(0, rus), "Austria's ally Russia must answer defensive call to arms");
        c.tick(0.5, w, &snap);
        assert!(c.armies.iter().any(|a| a.in_combat), "Combat starts once at war");

        // Signing peace imposes a truce that prevents immediate re-declaration.
        c.sim_days += 65.0;
        c.offer_peace(0, aus).unwrap();
        assert_eq!(c.dip_state(0, aus), DipState::Peace);
        assert!(c.truce_remaining(0, aus) > 70.0);
        assert!(c.can_declare_war(0, aus).is_err());
    }

    #[test]
    fn alliance_shares_vision_supply_trade_and_war_target() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        let vienna = city(&c, "Vienna");
        let snap = fake_snapshot(&c);
        let empty_snap = FieldSnapshot::new();
        c.on_snapshot(&empty_snap);
        // Before alliance, Vienna is outside French live vision.
        assert!(!c.is_visible_to_player(vienna.lat, vienna.lon), "Vienna should be in fog before alliance");
        c.set_relation_state(0, aus, DipState::Alliance, 0.0);
        c.on_snapshot(&empty_snap);
        assert!(c.is_visible_to_player(vienna.lat, vienna.lon), "Alliance must share live vision over Vienna");
        c.on_snapshot(&snap);

        // French army standing inside allied Austria receives allied supply!
        let sup = c.land_supply_at(&snap, 0, vienna.lat, vienna.lon);
        assert!(sup >= SUPPLIED_LEVEL, "Allied territory must supply our armies (got {sup:.2})");

        // Alliance with Britain opens an international cross-realm sea lane earning trade for both!
        c.set_relation_state(0, brit, DipState::Alliance, 0.0);
        c.rebuild_lanes(w);
        assert!(
            c.lanes.iter().any(|l| l.partner_owner.is_some()),
            "Alliance between maritime realms should open an international sea lane"
        );
        c.on_snapshot(&snap);
        assert!(c.lanes.iter().any(|l| l.partner_owner.is_some() && l.cargo_value > 0.05));
    }

    #[test]
    fn ai_diplomacy_proposes_coalition_against_hegemon() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        c.sim_days = 150.0;
        // Make Russia a runaway hegemon holding half of Europe's cities.
        let half = c.cities.len() / 2 + 2;
        for ci in c.cities.iter_mut().filter(|ci| ci.owner != 0).take(half) {
            ci.owner = rus;
        }
        assert_eq!(c.ai_hegemon(), Some(rus));
        for k in 0..12 {
            c.rng ^= 0x9E37_79B9 * (k + 1);
            c.ai_diplomacy();
            if c.proposals.iter().any(|p| p.to == 0 && p.kind == ProposalKind::Coalition(rus)) {
                break;
            }
        }
        let prop = c
            .proposals
            .iter()
            .find(|p| p.to == 0 && p.kind == ProposalKind::Coalition(rus))
            .expect("Threatened AI should propose a Grand Coalition against hegemon Russia")
            .clone();
        c.accept_proposal(prop.id).unwrap();
        assert!(c.are_allied(0, prop.from));
        assert!(c.are_at_war(0, rus));
    }

    #[test]
    fn ai_respects_fog_for_convoys_unscouted_sites_and_pursuit() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        let snap = FieldSnapshot::new();

        // 1. French convoy in open Atlantic fog (outside British 380 km fleet & 300 km port vision):
        // British fleet at Portsmouth must NOT telepathically detect or pursue it!
        c.armies.clear();
        c.fleets.retain(|f| f.owner == brit);
        let portsmouth = c.port_cities().find(|p| p.name == "Portsmouth").unwrap().clone();
        let pm_water = portsmouth.water_pos().unwrap();
        c.fleets.clear();
        c.seed_fleet(w, brit, "Channel Fleet", pm_water);
        let brit_fid = c.fleets[0].id;
        let (fog_la, fog_lo) = deg(46.5, -10.5); // ~750 km SW of Portsmouth, open Bay of Biscay / Atlantic
        let paris_seed = city(&c, "Paris");
        c.seed_army(w, 0, "Stealth Convoy", (paris_seed.lat, paris_seed.lon));
        let conv_id = c.armies[0].id;
        c.armies[0].lat = fog_la;
        c.armies[0].lon = fog_lo;
        c.armies[0].embarked = true;
        assert!(!c.polity_sees_point(&snap, brit, fog_la, fog_lo), "Convoy should be hidden in Atlantic fog");
        c.ai_fleet_order(w, &snap, brit, None, 4);
        assert!(
            c.fleet(brit_fid).unwrap().pursue.is_none(),
            "British fleet must not lock onto a convoy hidden in fog"
        );

        // Once a British picket scout sails near the convoy, Britain sees it and pursues!
        let picket_id = test_scout(&mut c, brit, deg(47.2, -9.5));
        c.scouts.iter_mut().find(|s| s.id == picket_id).unwrap().embarked = true;
        assert!(c.polity_sees_point(&snap, brit, fog_la, fog_lo), "British picket should spot convoy");
        c.ai_fleet_order(w, &snap, brit, None, 4);
        assert_eq!(
            c.fleet(brit_fid).unwrap().pursue,
            Some(PursuitTarget::Army(conv_id)),
            "Once spotted by a scout, British fleet pursues the convoy"
        );

        // If the picket leaves and the convoy slips back into fog, AI pursuit drops symmetrically!
        c.scouts.clear();
        c.update_pursuits(w, &snap, 1.0);
        assert!(
            c.fleet(brit_fid).unwrap().pursue.is_none(),
            "AI pursuer must lose lock when quarry escapes into fog"
        );

        // 2. Unscouted undefended city in fog: AI does not know it is empty until scouted.
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        let paris = city(&c, "Paris");
        c.cities.retain(|ci| ci.owner == aus || ci.id == paris.id);
        c.armies.clear();
        c.sim_days = 60.0;
        // 16k Austrian detachment ~420 km east of Paris (outside 240 km army sight):
        // Paris is unscouted (assumes 20k capital garrison), so Austria does NOT recklessly snipe it.
        let (st_la, st_lo) = deg(48.6, 8.2);
        c.seed_army(w, aus, "Raider", (st_la, st_lo));
        c.armies[0].men_k = 16.0;
        let raider_id = c.armies[0].id;
        assert!(!c.polity_sees_point(&snap, aus, paris.lat, paris.lon));
        c.ai_act(w, &snap, aus);
        let charging_blind = c
            .army(raider_id)
            .unwrap()
            .waypoints
            .last()
            .is_some_and(|wp| great_circle_km(wp.0, wp.1, paris.lat, paris.lon) < 120.0);
        assert!(!charging_blind, "AI should not know an unscouted fogged capital is empty");
    }

    #[test]
    fn order_army_snaps_into_exact_city_center() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let paris = city(&c, "Paris");
        let aid = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        // Start an army ~150 km away, and click ~25 km off-center from Paris.
        let (start_la, start_lo) = deg(47.8, 1.9);
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            a.lat = start_la;
            a.lon = start_lo;
            a.waypoints.clear();
        }
        let off_lat = paris.lat + 0.18_f32.to_radians();
        let off_lon = paris.lon - 0.14_f32.to_radians();
        assert!(great_circle_km(off_lat, off_lon, paris.lat, paris.lon) < 35.0);
        c.order_army(w, aid, off_lat, off_lon).unwrap();
        let end = *c.army(aid).unwrap().waypoints.last().expect("route has waypoints");
        let err_km = great_circle_km(end.0, end.1, paris.lat, paris.lon);
        assert!(
            err_km < 0.2,
            "Army order near Paris should end at exact city center, not 0.25-deg pixel center (err {err_km:.2} km)"
        );

        // Even when the army already stands in the same 0.25-deg cell ~14 km from the city,
        // clicking the city marches it straight onto the exact city center.
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            a.lat = paris.lat - 0.10_f32.to_radians();
            a.lon = paris.lon + 0.08_f32.to_radians();
            a.waypoints.clear();
        }
        c.order_army(w, aid, paris.lat, paris.lon).unwrap();
        let end2 = *c.army(aid).unwrap().waypoints.last().expect("short march has waypoint");
        assert!(
            great_circle_km(end2.0, end2.1, paris.lat, paris.lon) < 0.2,
            "Short march inside same cell should still land on exact city center"
        );
    }

    #[test]
    fn strained_ally_demands_subsidy_paying_reassures_and_refusing_or_expiry_breaks_pact() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        c.sim_days = 20.0;
        c.set_relation_state(0, brit, DipState::Alliance, 0.0);
        // Age the alliance past ALLIANCE_MIN_STRAIN_AGE_DAYS and inject heavy border friction.
        c.sim_days = 90.0;
        c.relations[0][brit].friction = 68.0;
        c.relations[brit][0].friction = 68.0;
        c.refresh_opinions();
        assert!(c.opinion(0, brit) < ALLIANCE_STRAIN_OPINION);
        assert!(c.alliance_strain_reason(brit, 0).is_some());

        // Strained ally sends a graduated subsidy demand to the player.
        for k in 0..20 {
            c.rng ^= 0x9E37_79B9 * (k + 1);
            c.ai_diplomacy();
            if c.proposals
                .iter()
                .any(|p| p.from == brit && p.to == 0 && matches!(p.kind, ProposalKind::SubsidyDemand(_)))
            {
                break;
            }
        }
        let prop = c
            .proposals
            .iter()
            .find(|p| p.from == brit && p.to == 0 && matches!(p.kind, ProposalKind::SubsidyDemand(_)))
            .expect("Strained ally should send a SubsidyDemand dispatch")
            .clone();
        let ProposalKind::SubsidyDemand(gold) = prop.kind else { unreachable!() };
        assert!(gold >= 35);

        // Insufficient treasury fails without consuming the pending dispatch.
        c.polities[0].treasury = (gold as f32 - 5.0).max(0.0);
        assert!(c.accept_proposal(prop.id).is_err());
        assert!(c.proposals.iter().any(|p| p.id == prop.id), "Failed payment must preserve dispatch");

        // Paying transfers gold, boosts goodwill + opinion, and sets loyalty cooldown.
        c.polities[0].treasury = gold as f32 + 50.0;
        let brit_before = c.polities[brit].treasury;
        let op_before = c.opinion(0, brit);
        c.accept_proposal(prop.id).unwrap();
        assert!((c.polities[0].treasury - 50.0).abs() < 0.01);
        assert!((c.polities[brit].treasury - (brit_before + gold as f32)).abs() < 0.01);
        assert!(c.opinion(0, brit) >= op_before + SUBSIDY_DEMAND_GOODWILL - 0.5);
        assert!(c.relations[brit][0].loyalty_until >= c.sim_days + SUBSIDY_LOYALTY_DAYS - 0.5);
        assert!(c.are_allied(0, brit));

        // Refusing a subsidy demand dissolves the alliance with truce & negative goodwill.
        let pid2 = c.next_id();
        c.proposals.push(DipProposal {
            id: pid2,
            from: brit,
            to: 0,
            kind: ProposalKind::SubsidyDemand(75),
            created_day: c.sim_days,
            expires_day: c.sim_days + PROPOSAL_EXPIRY_DAYS,
            reason: "Test demand".into(),
            terms: PeaceTerms::default(),
        });
        c.decline_proposal(pid2).unwrap();
        assert_eq!(c.dip_state(0, brit), DipState::Peace);
        assert!(c.truce_remaining(0, brit) >= BREAK_ALLIANCE_TRUCE_DAYS - 1.0);
        assert!(c.relation_goodwill(0, brit) < 0.5);
        assert!(!c.will_accept_alliance(0, brit).0);

        // Letting a subsidy demand expire unanswered also dissolves the alliance.
        c.set_relation_state(0, brit, DipState::Alliance, 0.0);
        let pid3 = c.next_id();
        c.proposals.push(DipProposal {
            id: pid3,
            from: brit,
            to: 0,
            kind: ProposalKind::SubsidyDemand(60),
            created_day: c.sim_days - 45.0,
            expires_day: c.sim_days + 0.1,
            reason: "Expiring demand".into(),
            terms: PeaceTerms::default(),
        });
        let snap = FieldSnapshot::new();
        c.tick(0.5, w, &snap);
        assert_eq!(c.dip_state(0, brit), DipState::Peace, "Expired subsidy demand must dissolve pact");
        assert!(c.truce_remaining(0, brit) >= BREAK_ALLIANCE_TRUCE_DAYS - 1.0);
    }

    #[test]
    fn endgame_hegemon_and_last_two_powers_break_alliance_despite_goodwill() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        c.sim_days = 40.0;
        c.set_relation_state(0, brit, DipState::Alliance, 0.0);
        c.sim_days = 150.0;
        // Max out goodwill and loyalty cooldown — endgame fear must still outgrow bribery.
        c.adjust_goodwill(0, brit, GOODWILL_MAX);
        c.relations[0][brit].loyalty_until = c.sim_days + 90.0;
        c.relations[brit][0].loyalty_until = c.sim_days + 90.0;
        c.refresh_opinions();

        // Give France > 45% of all living cities while other powers still live.
        let need = (c.cities.len() * 55) / 100 + 2;
        for ci in c.cities.iter_mut().filter(|ci| ci.owner != brit).take(need) {
            ci.owner = 0;
        }
        assert!(c.endgame_break_reason(brit, 0).is_some());
        assert!(!c.will_accept_alliance(0, brit).0);
        for k in 0..16 {
            c.rng ^= 0x9E37_79B9 * (k + 1);
            c.ai_diplomacy();
            if !c.are_allied(0, brit) {
                break;
            }
        }
        assert_eq!(c.dip_state(0, brit), DipState::Peace, "Ally must break pact against 45%+ hegemon");
        assert!(c.truce_remaining(0, brit) >= BREAK_ALLIANCE_TRUCE_DAYS - 1.0);

        // Two-power endgame: even with balanced cities, the last two survivors cannot stay permanent allies.
        let mut c2 = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let brit2 = c2.polities.iter().position(|p| p.name == "Britain").unwrap();
        c2.sim_days = 40.0;
        c2.set_relation_state(0, brit2, DipState::Alliance, 0.0);
        c2.sim_days = 150.0;
        for p in &mut c2.polities {
            if p.id != 0 && p.id != brit2 {
                p.alive = false;
            }
        }
        assert!(c2.endgame_break_reason(brit2, 0).is_some());
        assert_eq!(c2.opinion_breakdown(0, brit2).hegemon_mod, -45.0);
        for k in 0..16 {
            c2.rng ^= 0x9E37_79B9 * (k + 1);
            c2.ai_diplomacy();
            if !c2.are_allied(0, brit2) {
                break;
            }
        }
        assert_eq!(c2.dip_state(0, brit2), DipState::Peace, "Last two surviving powers must dissolve alliance");
    }

    #[test]
    fn proactive_subsidies_court_neutrals_reassure_allies_and_decay_goodwill() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        // Set friction so Austria sits just below the +5 alliance threshold.
        c.relations[0][aus].friction = 12.0;
        c.relations[aus][0].friction = 12.0;
        c.refresh_opinions();
        assert!(!c.will_accept_alliance(0, aus).0);

        // Sending a proactive subsidy transfers gold, lifts opinion, and unlocks Alliance.
        let cost = c.proactive_subsidy_gold(0, aus);
        let f_before = c.polities[0].treasury;
        let a_before = c.polities[aus].treasury;
        c.send_subsidy(0, aus).unwrap();
        assert!((c.polities[0].treasury - (f_before - cost as f32)).abs() < 0.01);
        assert!((c.polities[aus].treasury - (a_before + cost as f32)).abs() < 0.01);
        assert!(c.will_accept_alliance(0, aus).0, "Proactive subsidy should lift neutral opinion into alliance range");
        assert!(c.can_send_subsidy(0, aus).is_err(), "Proactive subsidy should enforce cooldown");

        // Advance time and verify goodwill decays smoothly toward zero.
        let gw0 = c.relation_goodwill(0, aus);
        let snap = FieldSnapshot::new();
        for _ in 0..10 {
            c.tick(1.0, w, &snap);
        }
        let gw1 = c.relation_goodwill(0, aus);
        assert!(gw1 < gw0 && (gw0 - gw1 - 10.0 * GOODWILL_DECAY_PER_DAY).abs() < 0.05);
    }

    #[test]
    fn ai_avoids_suiciding_armies_into_awaiting_fleets() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let snap = FieldSnapshot::new();
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();

        // Give Russia Trieste (heavily blockaded) with Britain's fleet waiting 55 km off the pier.
        let trieste_pos = {
            let p = c.cities.iter_mut().find(|p| p.name == "Trieste").unwrap();
            p.owner = rus;
            let h = p.harbour.as_mut().unwrap();
            h.blockade = 1.0;
            (p.lat, p.lon, h.water_lat, h.water_lon)
        };
        c.fleets.clear();
        c.seed_fleet(w, brit, "Blockading Fleet", deg(45.13, 13.37));
        c.armies.clear();
        c.seed_army(w, rus, "9th Army", deg(47.60, 16.63));
        let rus_aid = c.armies[0].id;
        let genoa = deg(44.38, 9.63);

        // 1. ai_order_army refuses blockaded Trieste / awaiting fleet and routes strictly overland.
        c.ai_order_army(w, &snap, rus_aid, genoa.0, genoa.1).unwrap();
        let a = c.army(rus_aid).unwrap();
        assert!(!a.waypoints.is_empty(), "Overland route from Austria to Genoa should exist");
        assert!(
            a.waypoints.iter().all(|wp| !wp.2),
            "AI must march overland instead of embarking out of blockaded Trieste"
        );

        // 2. Pre-embarkation abort in ai_act: if an army already has a queued amphibious route
        //    through Trieste (e.g. from an earlier turn before fleets arrived), ai_act reroutes it overland.
        c.order_army(w, rus_aid, genoa.0, genoa.1).unwrap();
        assert!(
            c.army(rus_aid).unwrap().waypoints.iter().any(|wp| wp.2),
            "Sanity: raw order_army still picks the faster sea shortcut around Italy"
        );
        c.sim_days = 100.0;
        c.ai_act(w, &snap, rus);
        assert!(
            c.army(rus_aid).unwrap().waypoints.iter().all(|wp| !wp.2),
            "ai_act must abort unsafe pre-embarkation leg and switch overland"
        );

        // 3. Pier-side embarkation gate in move_units: an AI army standing right at Trieste's pier
        //    with a sea waypoint next must refuse to step off into the waiting hostile fleet.
        {
            let a = c.armies.iter_mut().find(|a| a.id == rus_aid).unwrap();
            a.lat = trieste_pos.0;
            a.lon = trieste_pos.1;
            a.embarked = false;
            a.waypoints = vec![(trieste_pos.2, trieste_pos.3, true), (deg(43.5, 15.0).0, deg(43.5, 15.0).1, true)];
        }
        c.move_units(w, &snap, 0.5);
        let a = c.army(rus_aid).unwrap();
        assert!(!a.embarked, "Pier-side gate must stop AI army from stepping off into awaiting fleet");
        assert!(a.waypoints.is_empty(), "Aborted embarkation clears suicidal sea waypoints");

        // 4. Overseas invasion (Britain -> Brest): blocked when French fleet guards Portsmouth,
        //    allowed once the Channel is clear.
        let pm = c.port_cities().find(|p| p.name == "Portsmouth").unwrap().clone();
        let pm_water = pm.water_pos().unwrap();
        let brest = c.port_cities().find(|p| p.name == "Brest").unwrap().clone();
        c.seed_army(w, brit, "Home Army", (pm.lat, pm.lon));
        let brit_aid = c.armies.last().unwrap().id;
        c.fleets.clear();
        c.seed_fleet(w, 0, "Channel Raiders", pm_water);
        assert!(
            c.ai_order_army(w, &snap, brit_aid, brest.lat, brest.lon).is_err(),
            "Britain must not embark Home Army straight into a French fleet off Portsmouth"
        );
        c.fleets.clear();
        c.ai_order_army(w, &snap, brit_aid, brest.lat, brest.lon).unwrap();
        assert!(
            c.army(brit_aid).unwrap().waypoints.iter().any(|wp| wp.2),
            "Once the Channel is clear, Britain should still launch amphibious crossings"
        );

        // 5. Mid-voyage convoy evasion: an embarked AI convoy spotting a hostile fleet blocking
        //    the Adriatic ~200 km ahead (inside the convoy's 240 km sight) turns back to Trieste.
        c.cities.iter_mut().find(|p| p.name == "Trieste").unwrap().harbour.as_mut().unwrap().blockade = 0.0;
        c.fleets.clear();
        c.seed_fleet(w, 0, "Adriatic Blockade", deg(42.3, 16.2));
        let convoy_pos = deg(43.8, 14.8);
        {
            let a = c.armies.iter_mut().find(|a| a.id == rus_aid).unwrap();
            a.lat = convoy_pos.0;
            a.lon = convoy_pos.1;
            a.embarked = true;
            a.waypoints = vec![
                (deg(42.5, 16.5).0, deg(42.5, 16.5).1, true),
                (deg(41.2, 17.8).0, deg(41.2, 17.8).1, true),
                (deg(39.8, 18.5).0, deg(39.8, 18.5).1, true),
            ];
        }
        assert!(c.polity_sees_point(&snap, rus, c.fleets[0].lat, c.fleets[0].lon));
        c.ai_act(w, &snap, rus);
        let dest = c.army(rus_aid).unwrap().waypoints.last().copied().expect("diverted route");
        assert!(
            great_circle_km(dest.0, dest.1, trieste_pos.0, trieste_pos.1) < 120.0,
            "Embarked convoy spotting a hostile fleet ahead should turn back to Trieste, got ({:.2}, {:.2})",
            dest.0.to_degrees(),
            dest.1.to_degrees()
        );
    }

    #[test]
    fn forced_overland_orders_and_pursuits_avoid_sea() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let snap = FieldSnapshot::new();
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();

        // Give player (0) Trieste so normal routing prefers the Adriatic/Med sea shortcut to Genoa.
        let trieste = {
            let p = c.cities.iter_mut().find(|p| p.name == "Trieste").unwrap();
            p.owner = 0;
            (p.lat, p.lon)
        };
        let genoa = deg(44.38, 9.63);
        c.armies.clear();
        c.seed_army(w, 0, "Alpine Corps", deg(47.60, 16.63));
        let aid = c.armies[0].id;

        // Normal order takes the faster sea shortcut; overland order marches strictly by land.
        c.order_army(w, aid, genoa.0, genoa.1).unwrap();
        assert!(
            c.army(aid).unwrap().waypoints.iter().any(|wp| wp.2),
            "Sanity: normal order_army should take the sea shortcut"
        );
        c.order_army_overland(w, aid, genoa.0, genoa.1).unwrap();
        let a = c.army(aid).unwrap();
        assert!(!a.waypoints.is_empty());
        assert!(
            a.waypoints.iter().all(|wp| !wp.2),
            "order_army_overland must stay strictly on land"
        );

        // Embarked army cannot march overland; island target has no overland route.
        let pm = c.port_cities().find(|p| p.name == "Portsmouth").unwrap().clone();
        assert!(c.order_army_overland(w, aid, pm.lat, pm.lon).is_err());
        c.armies.iter_mut().find(|a| a.id == aid).unwrap().embarked = true;
        assert!(c.order_army_overland(w, aid, genoa.0, genoa.1).is_err());
        c.armies.iter_mut().find(|a| a.id == aid).unwrap().embarked = false;

        // Scouts: normal order takes boats from Trieste coast; overland stays on land.
        let sid = test_scout(&mut c, 0, trieste);
        c.order_scout(w, sid, genoa.0, genoa.1).unwrap();
        assert!(
            c.scout(sid).unwrap().waypoints.iter().any(|wp| wp.2),
            "Sanity: normal order_scout should take boats from Trieste to Genoa"
        );
        c.order_scout_overland(w, sid, genoa.0, genoa.1).unwrap();
        let s = c.scout(sid).unwrap();
        assert!(!s.waypoints.is_empty());
        assert!(s.waypoints.iter().all(|wp| !wp.2), "order_scout_overland must stay on land");
        assert!(c.order_scout_overland(w, sid, pm.lat, pm.lon).is_err());

        // Overland pursuit persists across repath ticks when the quarry moves.
        c.seed_army(w, aus, "Target Corps", genoa);
        let target_id = c.armies.last().unwrap().id;
        // Put a friendly scout next to Genoa so the player has live sight on the quarry.
        test_scout(&mut c, 0, genoa);
        c.refresh_vision();
        let msg = c.order_army_pursue_overland(w, aid, PursuitTarget::Army(target_id)).unwrap();
        assert!(msg.contains("overland"), "{msg}");
        assert!(c.army(aid).unwrap().pursue_overland);
        assert!(c.army(aid).unwrap().waypoints.iter().all(|wp| !wp.2));

        // Shift quarry east past repath threshold and trigger update_pursuits.
        let shifted = deg(44.10, 10.60);
        if let Some(q) = c.armies.iter_mut().find(|a| a.id == target_id) {
            q.lat = shifted.0;
            q.lon = shifted.1;
        }
        c.refresh_vision();
        c.update_pursuits(w, &snap, PURSUIT_REPATH_DAYS + 0.5);
        let a = c.army(aid).unwrap();
        assert_eq!(a.pursue, Some(PursuitTarget::Army(target_id)));
        assert!(a.pursue_overland, "overland flag must survive repath");
        assert!(
            a.waypoints.iter().all(|wp| !wp.2),
            "overland pursuit repath must not switch to sea"
        );
    }

    fn owned_snapshot(pid: usize, val: f32) -> FieldSnapshot {
        let mut s = FieldSnapshot::new();
        for px in &mut s.land {
            px.set(pid, val);
        }
        s
    }

    #[test]
    fn city_and_port_upgrades_apply_effects_and_breach_on_capture() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        c.polities[0].treasury = 500.0;
        let paris_id = c.cities.iter().find(|x| x.name == "Paris").unwrap().id;
        let marseille_id = c.port_cities().find(|x| x.name == "Marseille").unwrap().id;
        for city in &mut c.cities {
            city.size = city.size.max(2.2); // room for every upgrade below
        }

        // University increases research output once built; Bastion requires Fortress + Artillery tech.
        let (b0, u0, _) = c.polity_research_rate(0);
        assert!(u0 == 0.0 && b0 > 0.0);
        c.build_city_upgrade(0, paris_id, CityBuilding::University).unwrap();
        assert_eq!(c.polity_research_rate(0).1, 0.0, "University must not grant RP before completion");
        c.step_construction(CityBuilding::University.build_days(), w);
        let (_, u1, _) = c.polity_research_rate(0);
        assert!(u1 >= 0.65 && u1 <= 1.25, "Capital University should add ~0.7-1.1 RP/d, got {u1}");
        assert!(c.can_build_city_upgrade(0, paris_id, CityBuilding::Bastion).is_err());

        // Fortress raises local defense and slows siege capture; unlocking Artillery allows Bastion.
        let snap = owned_snapshot(0, 1.0);
        let paris = c.city(paris_id).unwrap().clone();
        let def_base = c.defense_at(w, &snap, 0, paris.lat, paris.lon);
        c.build_city_upgrade(0, paris_id, CityBuilding::Fortress).unwrap();
        c.step_construction(CityBuilding::Fortress.build_days(), w);
        let def_fort = c.defense_at(w, &snap, 0, paris.lat, paris.lon);
        assert!(def_fort > def_base + 0.4, "Fortress should raise defense ({def_base} -> {def_fort})");

        c.polities[0].tech.unlocked.push(TechId::Artillery);
        c.build_city_upgrade(0, paris_id, CityBuilding::Bastion).unwrap();
        c.step_construction(CityBuilding::Bastion.build_days(), w);
        let def_bast = c.defense_at(w, &snap, 0, paris.lat, paris.lon);
        assert!(def_bast > def_fort + 0.4, "Bastion should raise defense further ({def_fort} -> {def_bast})");

        // Coastal city Drydock reduces shipyard cooldown; Coastal Battery reduces blockade & fires on blockaders.
        c.build_city_upgrade(0, marseille_id, CityBuilding::Drydock).unwrap();
        c.step_construction(CityBuilding::Drydock.build_days(), w);
        c.build_city_upgrade(0, marseille_id, CityBuilding::HarbourFort).unwrap();
        c.step_construction(CityBuilding::HarbourFort.build_days(), w);
        assert!(c.city(marseille_id).unwrap().has_building(CityBuilding::Drydock));

        // Siege capture breaches Bastion -> Fortress (while University survives).
        c.declare_war_all();
        c.armies.retain(|a| a.owner != 0);
        c.seed_army(w, 2, "Siege Corps", (paris.lat, paris.lon));
        let enemy_snap = owned_snapshot(2, 1.0);
        // At 3x rate, unfortified falls in ~1.4d, Bastion (3.2x) holds > 3.5d!
        c.resolve_captures(w, &enemy_snap, 2.0);
        assert_eq!(c.city(paris_id).unwrap().owner, 0, "Bastion must still hold after 2d");
        c.resolve_captures(w, &enemy_snap, 4.0);
        let captured = c.city(paris_id).unwrap();
        assert_eq!(captured.owner, 2);
        assert!(!captured.has_building(CityBuilding::Bastion), "Bastion breached on capture");
        assert!(captured.has_building(CityBuilding::Fortress), "Inner fortress remains after Bastion breach");
        assert!(captured.has_building(CityBuilding::University), "University survives capture");
    }

    #[test]
    fn tech_tree_evolves_epoch_and_patronage_boosts_research() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        assert_eq!(c.polity_era(0), Era::Ancient);
        c.polities[0].treasury = 1000.0;
        let paris_id = c.cities.iter().find(|x| x.name == "Paris").unwrap().id;
        c.build_city_upgrade(0, paris_id, CityBuilding::University).unwrap();
        c.step_construction(CityBuilding::University.build_days(), w);
        c.set_research_funding(0, ResearchFunding::Crash);
        let (b, u, f) = c.polity_research_rate(0);
        assert!(b + u + f > 3.5, "Capital + Uni + Crash patronage should exceed 3.5 RP/d, got {}", b + u + f);

        let snap = owned_snapshot(0, 1.0);
        // Tick ~200 days -> unlocks at least 4 Tier-1 techs and organically enters Napoleonic epoch!
        for _ in 0..200 {
            c.tick(1.0, w, &snap);
        }
        assert!(
            c.polities[0].tech.unlocked.len() >= 4,
            "Expected >= 4 techs unlocked, got {:?}",
            c.polities[0].tech.unlocked
        );
        assert!(c.polity_era(0).index() >= Era::Napoleonic.index());
        assert!(c.era.index() >= Era::Napoleonic.index());
    }

    #[test]
    fn two_universities_pace_tech_tree_near_fourteen_years_with_diminishing_returns() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        c.polities[0].treasury = 1000.0;

        let french_cities: Vec<u32> = c
            .cities
            .iter()
            .filter(|x| x.owner == 0)
            .map(|x| x.id)
            .collect();
        assert!(french_cities.len() >= 3, "France needs >= 3 cities for diminishing-return test");
        // Set representative city sizes & basins (capital + 2 major regional cities).
        let profiles = [(2.40_f32, 3.20_f32), (1.85, 2.15), (1.65, 1.80)];
        for (&cid, &(sz, bw)) in french_cities.iter().zip(profiles.iter()) {
            let city = c.cities.iter_mut().find(|x| x.id == cid).unwrap();
            city.size = sz;
            city.basin_wealth = bw;
        }

        c.build_city_upgrade(0, french_cities[0], CityBuilding::University).unwrap();
        c.step_construction(CityBuilding::University.build_days(), w);
        let (_, u1, _) = c.polity_research_rate(0);
        c.build_city_upgrade(0, french_cities[1], CityBuilding::University).unwrap();
        c.step_construction(CityBuilding::University.build_days(), w);
        let (_, u2, _) = c.polity_research_rate(0);
        let gain_2nd = u2 - u1;
        let raw_2nd = c.city(french_cities[1]).unwrap().university_rp(0.65);
        assert!(
            (gain_2nd - raw_2nd * UNIVERSITY_DIMINISHING_FACTOR).abs() < 1e-4,
            "2nd University should yield 65% of raw output ({gain_2nd:.3} vs {:.3})",
            raw_2nd * UNIVERSITY_DIMINISHING_FACTOR
        );

        // Simulate pure research cadence for 2 Universities (no patronage) from Ancient -> the full tree.
        let mut days = 0.0_f32;
        while c.polities[0].tech.unlocked.len() < TechId::ALL.len() && days < 8000.0 {
            c.step_research(1.0);
            days += 1.0;
        }
        assert_eq!(c.polities[0].tech.unlocked.len(), TechId::ALL.len());
        assert!(
            (4600.0..=5400.0).contains(&days),
            "2 typical Universities should clear the tree near ~14 years (5000d), got {days:.0}d"
        );

        // 3rd University adds strictly positive output, scaled by decay^2.
        let (_, u2_post, _) = c.polity_research_rate(0);
        let eff_uni_rp = c.polity_effects(0).university_rp;
        c.build_city_upgrade(0, french_cities[2], CityBuilding::University).unwrap();
        c.step_construction(CityBuilding::University.build_days(), w);
        let (_, u3_post, _) = c.polity_research_rate(0);
        let raw_3rd = c.city(french_cities[2]).unwrap().university_rp(eff_uni_rp);
        assert!(
            ((u3_post - u2_post) - raw_3rd * UNIVERSITY_DIMINISHING_FACTOR.powi(2)).abs() < 1e-4,
            "3rd University should yield decay^2 of raw output"
        );
    }

    #[test]
    fn signaling_order_cooldown_allows_pause_reissue_and_shortens_with_tech() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        let snap = owned_snapshot(0, 1.0);
        let aid = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        let lyon = c.cities.iter().find(|x| x.name == "Lyon").unwrap().clone();
        let paris = c.cities.iter().find(|x| x.name == "Paris").unwrap().clone();

        // Issue order while paused (sim_days == 0): re-issue freely!
        c.order_army(w, aid, lyon.lat, lyon.lon).unwrap();
        let (cd0, editable0) = c.unit_order_status(PursuitTarget::Army(aid));
        assert!((cd0 - 10.0).abs() < 0.01 && editable0);
        c.order_army(w, aid, paris.lat, paris.lon).unwrap();

        // Advance past grace window (1.0d): orders are now locked by courier cooldown!
        c.tick(1.0, w, &snap);
        let err = c.order_army(w, aid, lyon.lat, lyon.lon);
        assert!(err.is_err(), "Re-order after grace window should be blocked by cooldown");

        // Advance remaining cooldown (9.5d) -> ready again; unlock Telegraph -> cooldown drops to 2.0d!
        for _ in 0..10 {
            c.tick(1.0, w, &snap);
        }
        c.polities[0].tech.unlocked.push(TechId::Semaphore);
        c.polities[0].tech.unlocked.push(TechId::Telegraph);
        c.order_army(w, aid, lyon.lat, lyon.lon).unwrap();
        let (cd_tel, _) = c.unit_order_status(PursuitTarget::Army(aid));
        assert!((cd_tel - 2.0).abs() < 0.01, "Telegraph cooldown should be 2.0d, got {cd_tel}");
    }

    #[test]
    fn optics_scales_los_and_aerial_recon_cuts_ridge_shadow() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        let aid = c.armies.iter().find(|a| a.owner == 0).unwrap().id;
        let a = c.army(aid).unwrap().clone();
        let r0 = c.unit_vision_km(PursuitTarget::Army(aid), a.lat, a.lon);

        c.polities[0].tech.unlocked.push(TechId::Spyglass);
        let r1 = c.unit_vision_km(PursuitTarget::Army(aid), a.lat, a.lon);
        assert!(r1 > r0 * 1.20, "Spyglass should boost LoS by +25% ({r0} -> {r1})");

        // Across the Alps (Turin <-> Zurich), Aerial Recon reduces ridge blocking by 50%.
        let turin = deg(45.07, 7.69);
        let zurich = deg(47.37, 8.54);
        let t_ground = c.los_transmittance_scaled(turin.0, turin.1, zurich.0, zurich.1, 1.0);
        let t_aerial = c.los_transmittance_scaled(turin.0, turin.1, zurich.0, zurich.1, 0.5);
        assert!(t_aerial > t_ground, "Aerial Recon should pierce mountain shadow ({t_ground} -> {t_aerial})");
    }

    #[test]
    fn roads_and_railways_boost_march_speed_and_survive_save_load() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        c.polities[0].treasury = 500.0;
        let paris = c.cities.iter().find(|x| x.name == "Paris").unwrap().clone();
        let lyon = c.cities.iter().find(|x| x.name == "Lyon").unwrap().clone();
        let from = SiteRef::City(paris.id);
        let to = SiteRef::City(lyon.id);

        // Locked without ImperialRoads tech.
        assert!(c.can_build_road(w, 0, from, to, RoadTier::Road).is_err());

        // Unlock ImperialRoads and build Stone Highway Paris <-> Lyon.
        c.polities[0].tech.unlocked.push(TechId::ImperialRoads);
        let base_speed = c.road_speed_at_for(w, 0, paris.lat, paris.lon);
        assert_eq!(base_speed, 1.0);
        c.build_road(w, 0, from, to, RoadTier::Road).unwrap();
        c.step_construction(120.0, w);
        assert_eq!(c.roads.len(), 1);
        // Stone Highways boost both the builder and an Ancient rival symmetrically.
        assert!((c.road_speed_at_for(w, 0, paris.lat, paris.lon) - 2.0).abs() < 1e-4);
        assert!((c.road_speed_at_for(w, 3, paris.lat, paris.lon) - 2.0).abs() < 1e-4);

        // Upgrade Road -> Railway once Railways unlocked.
        c.polities[0].tech.unlocked.push(TechId::Railways);
        c.build_road(w, 0, from, to, RoadTier::Rail).unwrap();
        c.step_construction(120.0, w);
        assert_eq!(c.roads.len(), 1);
        assert_eq!(c.roads[0].tier, RoadTier::Rail);
        assert!((c.road_speed_at_for(w, 0, paris.lat, paris.lon) - 7.5).abs() < 1e-4);
        // Rival without Railways tech cannot operate trains: gets Stone Highway speed on the rail bed.
        assert!((c.road_speed_at_for(w, 3, paris.lat, paris.lon) - 2.0).abs() < 1e-4);

        // Save/load roundtrip preserves roads, buildings, and tech state and rebuilds road_grid.
        let json = serde_json::to_string(&c).unwrap();
        let mut loaded: Campaign = serde_json::from_str(&json).unwrap();
        loaded.restore_after_load(w);
        assert_eq!(loaded.roads.len(), 1);
        assert_eq!(loaded.roads[0].tier, RoadTier::Rail);
        assert!((loaded.road_speed_at_for(w, 0, paris.lat, paris.lon) - 7.5).abs() < 1e-4);
        assert!((loaded.road_speed_at_for(w, 3, paris.lat, paris.lon) - 2.0).abs() < 1e-4);
        assert!(loaded.polities[0].tech.has(TechId::Railways));
    }

    #[test]
    fn march_speed_requires_roads_is_symmetric_and_gates_rail_operation() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        c.polities[0].treasury = 800.0;
        c.polities[2].treasury = 800.0;
        let mut snap = FieldSnapshot::new();
        snap.land.fill(FieldCell::from_dense(&[0.8; 4]));

        // Polity 0 = Ancient, Polity 2 = ImperialRoads, Polity 3 = Railways (all foot armies).
        c.polities[2].tech.unlocked.push(TechId::ImperialRoads);
        c.polities[3].tech.unlocked.extend_from_slice(&[TechId::ImperialRoads, TechId::Railways]);

        let paris = c.cities.iter().find(|x| x.name == "Paris").unwrap().clone();
        let lyon = c.cities.iter().find(|x| x.name == "Lyon").unwrap().clone();

        // 1. Off-road: all three polities march at the exact same speed over unimproved terrain.
        c.armies.clear();
        c.seed_army(w, 0, "Ancient Corps", (paris.lat, paris.lon));
        c.seed_army(w, 2, "RoadTech Corps", (paris.lat, paris.lon));
        c.seed_army(w, 3, "RailTech Corps", (paris.lat, paris.lon));
        let (a0, a2, a3) = (c.armies[0].id, c.armies[1].id, c.armies[2].id);
        for aid in [a0, a2, a3] {
            c.order_army_overland(w, aid, lyon.lat, lyon.lon).unwrap();
        }
        c.move_units(w, &snap, 3.0);
        let d0_off = great_circle_km(paris.lat, paris.lon, c.army(a0).unwrap().lat, c.army(a0).unwrap().lon);
        let d2_off = great_circle_km(paris.lat, paris.lon, c.army(a2).unwrap().lat, c.army(a2).unwrap().lon);
        let d3_off = great_circle_km(paris.lat, paris.lon, c.army(a3).unwrap().lat, c.army(a3).unwrap().lon);
        assert!(d0_off > 30.0, "off-road march moves meaningfully ({d0_off:.1} km)");
        assert!((d0_off - d2_off).abs() < 0.1, "ImperialRoads grants no off-road boost ({d0_off:.2} vs {d2_off:.2})");
        assert!((d0_off - d3_off).abs() < 0.1, "Railways grants no off-road boost ({d0_off:.2} vs {d3_off:.2})");

        // 2. Build a Stone Highway Paris <-> Lyon: Ancient and RoadTech both gain the symmetric boost.
        c.polities[0].tech.unlocked.push(TechId::ImperialRoads);
        c.build_road(w, 0, SiteRef::City(paris.id), SiteRef::City(lyon.id), RoadTier::Road).unwrap();
        c.step_construction(120.0, w);
        // Reset polity 0 back to Ancient to verify an unupgraded realm still gets full road symmetry.
        c.polities[0].tech.unlocked.clear();

        c.armies.clear();
        c.seed_army(w, 0, "Ancient On Road", (paris.lat, paris.lon));
        c.seed_army(w, 2, "RoadTech On Road", (paris.lat, paris.lon));
        let (r0, r2) = (c.armies[0].id, c.armies[1].id);
        for aid in [r0, r2] {
            c.order_army_overland(w, aid, lyon.lat, lyon.lon).unwrap();
        }
        c.move_units(w, &snap, 3.0);
        let d0_road = great_circle_km(paris.lat, paris.lon, c.army(r0).unwrap().lat, c.army(r0).unwrap().lon);
        let d2_road = great_circle_km(paris.lat, paris.lon, c.army(r2).unwrap().lat, c.army(r2).unwrap().lon);
        assert!(d0_road > d0_off * 1.75, "Stone Highway speeds up Ancient army ({d0_off:.1} -> {d0_road:.1} km)");
        assert!((d0_road - d2_road).abs() < 0.1, "Stone Highway is symmetric ({d0_road:.2} vs {d2_road:.2})");

        // 3. Upgrade Paris <-> Lyon to a Railway: RailTech operates trains, non-RailTech stays at road speed.
        c.polities[0].tech.unlocked.extend_from_slice(&[TechId::ImperialRoads, TechId::Railways]);
        c.build_road(w, 0, SiteRef::City(paris.id), SiteRef::City(lyon.id), RoadTier::Rail).unwrap();
        c.step_construction(120.0, w);
        c.polities[0].tech.unlocked.clear();

        c.armies.clear();
        c.seed_army(w, 0, "Ancient On Rail", (paris.lat, paris.lon));
        c.seed_army(w, 2, "RoadTech On Rail", (paris.lat, paris.lon));
        c.seed_army(w, 3, "RailTech On Rail", (paris.lat, paris.lon));
        let (t0, t2, t3) = (c.armies[0].id, c.armies[1].id, c.armies[2].id);
        for aid in [t0, t2, t3] {
            c.order_army_overland(w, aid, lyon.lat, lyon.lon).unwrap();
        }
        c.move_units(w, &snap, 2.0);
        let d0_rail = great_circle_km(paris.lat, paris.lon, c.army(t0).unwrap().lat, c.army(t0).unwrap().lon);
        let d2_rail = great_circle_km(paris.lat, paris.lon, c.army(t2).unwrap().lat, c.army(t2).unwrap().lon);
        let d3_rail = great_circle_km(paris.lat, paris.lon, c.army(t3).unwrap().lat, c.army(t3).unwrap().lon);
        assert!(
            (d0_rail - d2_rail).abs() < 0.1,
            "Realms without Railways move identically on rail track ({d0_rail:.2} vs {d2_rail:.2})"
        );
        assert!(
            d3_rail > d2_rail * 3.0,
            "Railways-capable realm runs trains far faster than non-Rail realm ({d3_rail:.1} vs {d2_rail:.1} km)"
        );
    }

    #[test]
    fn per_polity_gpu_sim_params_diverge_by_tech() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        // Advance France (0) to Rail-tier techs while Russia (5) stays in Ancient.
        for t in [TechId::ImperialRoads, TechId::Railways, TechId::Semaphore, TechId::Telegraph, TechId::Cartography, TechId::Steamships] {
            c.polities[0].tech.unlocked.push(t);
        }
        let params = c.gpu_sim_params(0.1);
        assert!(
            params.polity_land_diff[0] > params.polity_land_diff[5] * 1.8,
            "France diff {} should exceed Ancient Russia {}",
            params.polity_land_diff[0],
            params.polity_land_diff[5]
        );
        assert!(params.polity_land_decay[0] < params.polity_land_decay[5]);
        assert!(params.polity_sea_scale[0] > params.polity_sea_scale[5] * 1.8);
    }

    #[test]
    fn fleet_lead_intercept_catches_crossing_squadron_across_eras() {
        let w = world();
        for era in [Era::Napoleonic, Era::Rail, Era::Modern] {
            let mut c = Campaign::new(w, era, "Europe & Med");
            c.declare_war_all();
            let mut snap = FieldSnapshot::new();
            snap.sea.fill(FieldCell::from_dense(&[0.6; 4]));
            // Keep only two squadrons in the open Western Mediterranean (away from land & AI noise).
            let fr_id = c.fleets.iter().find(|f| f.owner == 0).unwrap().id;
            let gb_id = c.fleets.iter().find(|f| f.owner == 1).unwrap().id;
            c.fleets.retain(|f| f.id == fr_id || f.id == gb_id);
            c.armies.clear();
            c.scouts.clear();
            // Place GB crossing east-south-east from near Menorca toward Sardinia (~260 km south of FR).
            let fr_start = deg(41.8, 4.5);
            let gb_start = deg(39.3, 3.8);
            {
                let f = c.fleets.iter_mut().find(|f| f.id == fr_id).unwrap();
                (f.lat, f.lon) = fr_start;
                f.waypoints.clear();
                f.order_cooldown = 0.0;
                let g = c.fleets.iter_mut().find(|f| f.id == gb_id).unwrap();
                (g.lat, g.lon) = gb_start;
                g.waypoints.clear();
                g.order_cooldown = 0.0;
                g.posture = UnitPosture::Hold; // Keep quarry sailing its planned course.
            }
            c.refresh_vision();
            // GB sails east across the open basin toward southern Sardinia / Tyrrhenian (~650 km).
            c.order_fleet(w, gb_id, 39.2_f32.to_radians(), 11.5_f32.to_radians()).unwrap();
            // Advance 1 short step so GB has observed velocity, then FR pursues.
            c.tick(0.25, w, &snap);
            assert!(c.fleet(gb_id).unwrap().vel_km_per_day > 50.0, "{era:?}: quarry has observed velocity");
            c.order_fleet_pursue(w, fr_id, PursuitTarget::Fleet(gb_id)).unwrap();
            let mut min_dist = f32::INFINITY;
            let mut engaged = false;
            for _ in 0..24 {
                c.tick(0.25, w, &snap);
                let (Some(f), Some(g)) = (c.fleet(fr_id), c.fleet(gb_id)) else {
                    engaged = true;
                    break;
                };
                let d = great_circle_km(f.lat, f.lon, g.lat, g.lon);
                min_dist = min_dist.min(d);
                if d <= FLEET_ENGAGE_KM || f.in_combat {
                    engaged = true;
                    break;
                }
            }
            assert!(
                engaged,
                "{era:?}: lead-intercept should close within {FLEET_ENGAGE_KM} km of crossing equal-speed squadron (min_dist={min_dist:.1} km)"
            );
        }
    }

    #[test]
    fn close_range_steering_respects_land_peninsulas() {
        let w = world();
        // Open Western Mediterranean sea arc is clear.
        assert!(sea_arc_clear(w, Era::Napoleonic, deg(41.5, 4.5), deg(39.5, 6.5)));
        // Arc slicing straight across the Italian peninsula (Tyrrhenian -> Adriatic) is blocked.
        assert!(!sea_arc_clear(w, Era::Napoleonic, deg(41.2, 12.0), deg(42.5, 16.0)));
        // Open plain land arc in northern France is clear.
        assert!(land_arc_clear(w, Era::Napoleonic, deg(48.8, 2.3), deg(49.2, 4.0)));
        // Arc slicing across the English Channel is not clear land.
        assert!(!land_arc_clear(w, Era::Napoleonic, deg(50.9, 1.8), deg(51.2, 1.3)));
    }

    #[test]
    fn combat_drag_and_hull_damage_slow_fleets() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let mut snap = FieldSnapshot::new();
        snap.sea.fill(FieldCell::from_dense(&[0.7; 4]));
        c.fleets.clear();
        c.armies.clear();
        c.seed_fleet(w, 0, "Fresh", deg(41.2, 4.2));
        c.seed_fleet(w, 0, "Crippled", deg(41.2, 4.2));
        c.seed_fleet(w, 0, "Engaged", deg(41.2, 4.2));
        let (fresh, crippled, engaged) = (c.fleets[0].id, c.fleets[1].id, c.fleets[2].id);
        c.fleets[1].strength = 20.0;
        c.fleets[2].in_combat = true;
        let goal = deg(38.8, 7.5);
        for id in [fresh, crippled, engaged] {
            c.order_fleet(w, id, goal.0, goal.1).unwrap();
        }
        let start = (c.fleets[0].lat, c.fleets[0].lon);
        c.move_units(w, &snap, 1.0);
        let d_fresh = great_circle_km(start.0, start.1, c.fleet(fresh).unwrap().lat, c.fleet(fresh).unwrap().lon);
        let d_crip = great_circle_km(start.0, start.1, c.fleet(crippled).unwrap().lat, c.fleet(crippled).unwrap().lon);
        let d_eng = great_circle_km(start.0, start.1, c.fleet(engaged).unwrap().lat, c.fleet(engaged).unwrap().lon);
        assert!(d_fresh > d_crip + 15.0, "Fresh ({d_fresh:.1}) should outpace crippled ({d_crip:.1})");
        assert!(d_fresh > d_eng + 35.0, "Fresh ({d_fresh:.1}) should outpace combat-dragged ({d_eng:.1})");
    }

    #[test]
    fn allied_fleets_do_not_engage_or_slow_player_fleets() {
        let w = world();
        let mut solo = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let mut with_ally = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let mut snap = FieldSnapshot::new();
        snap.sea.fill(FieldCell::from_dense(&[0.7; 4]));
        snap.land.fill(FieldCell::from_dense(&[0.7; 4]));

        let start = deg(41.2, 4.2);
        let goal = deg(38.8, 7.5);
        for c in [&mut solo, &mut with_ally] {
            c.set_relation_state(0, 1, DipState::Alliance, 0.0);
            c.fleets.clear();
            c.armies.clear();
            c.seed_fleet(w, 0, "Escadre", start);
            let fid = c.fleets[0].id;
            c.order_fleet(w, fid, goal.0, goal.1).unwrap();
        }
        // Park an allied squadron directly across the player's track (well inside FLEET_ENGAGE_KM).
        with_ally.seed_fleet(w, 1, "Allied Patrol", deg(40.8, 4.8));

        for _ in 0..8 {
            solo.tick(0.25, w, &snap);
            with_ally.tick(0.25, w, &snap);
        }
        let f_solo = solo.fleets.iter().find(|f| f.owner == 0).unwrap();
        let f_ally = with_ally.fleets.iter().find(|f| f.owner == 0).unwrap();
        assert!(!f_ally.in_combat, "Allied squadron must never trigger combat drag");
        assert!(f_ally.pursue.is_none(), "Engage posture must never latch onto an allied squadron");
        let diff_km = great_circle_km(f_solo.lat, f_solo.lon, f_ally.lat, f_ally.lon);
        assert!(diff_km < 1e-2, "Player fleet position drifted by {diff_km:.3} km near an allied fleet");
    }

    #[test]
    fn postures_control_engagement_latching_and_retreats() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let mut snap = FieldSnapshot::new();
        snap.sea.fill(FieldCell::from_dense(&[0.7; 4]));
        snap.land.fill(FieldCell::from_dense(&[0.7; 4]));

        // 1. Fleet posture: Engage auto-latches inside FLEET_ENGAGE_KM, Hold obeys its move order.
        let fr_id = c.fleets.iter().find(|f| f.owner == 0).unwrap().id;
        let gb_id = c.fleets.iter().find(|f| f.owner == 1).unwrap().id;
        c.fleets.retain(|f| f.id == fr_id || f.id == gb_id);
        c.armies.clear();
        {
            let f = c.fleets.iter_mut().find(|f| f.id == fr_id).unwrap();
            (f.lat, f.lon) = deg(41.0, 5.0);
            f.waypoints.clear();
            f.order_cooldown = 4.0;
            f.posture = UnitPosture::Engage;
            let g = c.fleets.iter_mut().find(|f| f.id == gb_id).unwrap();
            (g.lat, g.lon) = deg(40.1, 5.2); // ~100 km away (< 175 km)
            g.waypoints.clear();
            g.posture = UnitPosture::Hold;
        }
        c.refresh_vision();
        // Changing posture never consumes or blocks on order_cooldown.
        assert!(c.set_unit_posture(PursuitTarget::Fleet(fr_id), UnitPosture::Hold));
        assert!((c.fleet(fr_id).unwrap().order_cooldown - 4.0).abs() < 1e-4);
        c.fleet(fr_id).unwrap();
        c.fleets.iter_mut().find(|f| f.id == fr_id).unwrap().order_cooldown = 0.0;
        // Under Hold posture, sailing north away from GB does NOT divert to chase GB.
        c.order_fleet(w, fr_id, 43.0_f32.to_radians(), 5.0_f32.to_radians()).unwrap();
        c.tick(0.25, w, &snap);
        assert_eq!(c.fleet(fr_id).unwrap().pursue, None, "Hold fleet must not auto-latch");
        assert!(c.fleet(fr_id).unwrap().lat > 41.0_f32.to_radians(), "Hold fleet keeps sailing its ordered course");

        // Under Engage posture, fleet auto-latches onto GB within engagement distance and tracks it.
        c.set_unit_posture(PursuitTarget::Fleet(fr_id), UnitPosture::Engage);
        c.tick(0.25, w, &snap);
        assert_eq!(
            c.fleet(fr_id).unwrap().pursue,
            Some(PursuitTarget::Fleet(gb_id)),
            "Engage fleet should auto-latch onto visible hostile inside engagement range"
        );
        // Switching back to Hold immediately drops the auto-latched chase.
        c.set_unit_posture(PursuitTarget::Fleet(fr_id), UnitPosture::Hold);
        assert_eq!(c.fleet(fr_id).unwrap().pursue, None);

        // 2. Army posture: armies default to Hold (keeps trenches/city defense); Engage auto-latches within ARMY_ENGAGE_KM.
        c.seed_army(w, 0, "FR Corps", deg(48.8, 3.0));
        c.seed_army(w, 2, "AUS Corps", deg(48.8, 4.1)); // ~80 km away
        let (fa, ea) = (c.armies[0].id, c.armies[1].id);
        assert_eq!(c.armies[0].posture, UnitPosture::Hold, "Seeded armies should default to Hold");
        assert_eq!(c.armies[1].posture, UnitPosture::Hold, "Seeded armies should default to Hold");
        c.refresh_vision();
        c.tick(0.25, w, &snap);
        assert_eq!(c.army(fa).unwrap().pursue, None, "Hold army stays put");
        c.set_unit_posture(PursuitTarget::Army(fa), UnitPosture::Engage);
        c.tick(0.25, w, &snap);
        assert_eq!(c.army(fa).unwrap().pursue, Some(PursuitTarget::Army(ea)), "Engage army auto-latches");
    }

    #[test]
    fn army_entrenchment_digs_resets_erodes_and_follows_warfare_tech_arc() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.declare_war_all();
        c.armies.clear();
        c.fleets.clear();
        // Flat open plain far from cities (> 115 km from Paris/Frankfurt/etc.).
        let site = deg(47.2, 4.8);
        c.seed_army(w, 0, "Dug Corps", site);
        let aid = c.armies[0].id;
        c.armies[0].posture = UnitPosture::Hold;
        let mut snap = FieldSnapshot::new();
        snap.land.fill(FieldCell::from_dense(&[0.8; 4]));

        // 1. Stationary supplied army digs to full entrenchment over ~ENTRENCH_DAYS.
        for _ in 0..32 {
            c.tick(0.5, w, &snap);
        }
        assert!(
            c.army(aid).unwrap().entrenchment >= 0.99,
            "Stationary supplied corps should reach full entrenchment, got {}",
            c.army(aid).unwrap().entrenchment
        );
        // Rail era has Rifling and Machine Guns unlocked -> cap should be 1.00.
        assert!(
            (c.army_entrench_bonus(c.army(aid).unwrap()) - 1.00).abs() < 0.02,
            "Machine Guns entrenchment bonus should be ~1.00"
        );

        // 2. Cutting off supply erodes entrenchment instead of digging.
        let empty_snap = FieldSnapshot::new();
        c.update_supply(w, &empty_snap, 0.5);
        c.update_entrenchment(2.0);
        assert!(
            c.army(aid).unwrap().entrenchment < 0.92,
            "CutOff supply should erode entrenchment, got {}",
            c.army(aid).unwrap().entrenchment
        );

        // 3. Moving resets entrenchment to 0.
        c.order_army_overland(w, aid, 48.0_f32.to_radians(), 5.5_f32.to_radians()).unwrap();
        c.move_units(w, &snap, 0.5);
        assert_eq!(c.army(aid).unwrap().entrenchment, 0.0, "Marching clears field entrenchment");

        // 4. Combat comparison: entrenched Rifling defender resists non-piercing attacker,
        //    while CombinedArms pierces 55% of entrenchment.
        let run_clash = |entrenched: bool, attacker_combined_arms: bool| -> f32 {
            let mut sim = Campaign::new(w, Era::Rail, "Europe & Med");
            sim.declare_war_all();
            sim.armies.clear();
            sim.fleets.clear();
            if attacker_combined_arms {
                sim.polities[2].tech.unlocked.push(TechId::CombinedArms);
            }
            sim.seed_army(w, 0, "Defender", site);
            sim.seed_army(w, 2, "Attacker", deg(47.2, 5.2));
            sim.armies[0].entrenchment = if entrenched { 1.0 } else { 0.0 };
            let men_before = sim.armies[0].men_k;
            let atk_mult = sim.polity_effects(2).army_combat_mult;
            sim.resolve_combat(w, &snap, 1.0, false);
            // Normalize out raw firepower multiplier so we isolate entrenchment / piercing effect.
            (men_before - sim.armies[0].men_k) / atk_mult
        };
        let dmg_open = run_clash(false, false);
        let dmg_dug = run_clash(true, false);
        let dmg_pierced = run_clash(true, true);
        assert!(
            dmg_dug < dmg_open * 0.72,
            "Full Rifling trenches should cut incoming damage sharply (open={dmg_open:.3}, dug={dmg_dug:.3})"
        );
        assert!(
            dmg_pierced > dmg_dug * 1.18 && dmg_pierced < dmg_open,
            "CombinedArms should pierce most of the trench advantage (dug={dmg_dug:.3}, pierced={dmg_pierced:.3}, open={dmg_open:.3})"
        );
    }

    #[test]
    fn posture_and_entrenchment_round_trip_and_legacy_defaults() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        assert_eq!(c.armies[0].posture, UnitPosture::Hold, "Armies default to Hold");
        assert_eq!(c.fleets[0].posture, UnitPosture::Engage, "Fleets default to Engage");
        // Flip both away from their defaults to confirm non-default serialization round-trips.
        c.armies[0].posture = UnitPosture::Engage;
        c.armies[0].entrenchment = 0.75;
        c.fleets[0].posture = UnitPosture::Hold;

        let json = serde_json::to_string(&c).unwrap();
        let back: Campaign = serde_json::from_str(&json).unwrap();
        assert_eq!(back.armies[0].posture, UnitPosture::Engage);
        assert!((back.armies[0].entrenchment - 0.75).abs() < 1e-4);
        assert_eq!(back.fleets[0].posture, UnitPosture::Hold);

        // Strip posture and entrenchment to simulate a pre-feature save.
        let mut v = serde_json::to_value(&c).unwrap();
        v["armies"][0].as_object_mut().unwrap().remove("posture");
        v["armies"][0].as_object_mut().unwrap().remove("entrenchment");
        v["fleets"][0].as_object_mut().unwrap().remove("posture");
        let legacy: Campaign = serde_json::from_value(v).unwrap();
        assert_eq!(legacy.armies[0].posture, UnitPosture::Hold);
        assert_eq!(legacy.armies[0].entrenchment, 0.0);
        assert_eq!(legacy.fleets[0].posture, UnitPosture::Engage);
    }

    #[test]
    fn close_city_founding_is_allowed_and_metropolis_dominates_basin() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        // Isolate France with only Paris so basin effects are crystal clear.
        c.cities.retain(|x| x.name == "Paris");
        c.polities[0].treasury = 1000.0;
        let paris_id = c.cities[0].id;
        c.cities[0].size = 2.25;
        let paris_lat = c.cities[0].lat;
        let paris_lon = c.cities[0].lon;
        let snap = owned_snapshot(0, 1.0);
        c.on_snapshot(&snap);
        let solo_paris_basin = c.city(paris_id).unwrap().basin_wealth;
        assert!(solo_paris_basin > 2.5, "Solo Paris basin should be rich, got {solo_paris_basin:.2}");

        // Too close (< 30 km click floor) still rejected; 60 km from Paris is allowed!
        let (too_la, too_lo) = destination(paris_lat, paris_lon, 1.2, 18.0);
        assert!(c.can_found_city(w, &snap, 0, too_la, too_lo).is_err());

        let (near_la, near_lo) = destination(paris_lat, paris_lon, 1.2, 65.0);
        let near_outlook = c.found_city_outlook(&snap, 0, near_la, near_lo);
        assert!(
            near_outlook.overshadowed_by.as_ref().is_some_and(|(n, _)| n == "Paris"),
            "Near-Paris site should report Paris shadow: {near_outlook:?}"
        );
        let near_id = c.found_city(w, &snap, 0, near_la, near_lo).expect("65 km from Paris allowed");
        assert!((c.city(near_id).unwrap().size - CITY_FOUND_SIZE).abs() < 1e-4);

        // Found a second village 480 km away in an open fertile basin (southern France).
        let (far_la, far_lo) = (45.2_f32.to_radians(), 0.2_f32.to_radians());
        let far_outlook = c.found_city_outlook(&snap, 0, far_la, far_lo);
        assert!(
            far_outlook.target_size > near_outlook.target_size + 0.5,
            "Open basin target {:.2} should beat near-Paris {:.2}",
            far_outlook.target_size,
            near_outlook.target_size
        );
        let far_id = c.found_city(w, &snap, 0, far_la, far_lo).expect("open basin city");
        c.step_construction(CITY_BUILD_DAYS, w);

        // Snapshot and simulate 180 days of growth.
        for _ in 0..36 {
            c.on_snapshot(&snap);
            c.economy(5.0);
        }
        c.on_snapshot(&snap);

        let paris = c.city(paris_id).unwrap();
        let near = c.city(near_id).unwrap();
        let far = c.city(far_id).unwrap();
        assert!(
            paris.basin_wealth > 4.0 * near.basin_wealth,
            "Paris ({:.2}) should dominate basin over near village ({:.2})",
            paris.basin_wealth,
            near.basin_wealth
        );
        assert!(
            paris.basin_wealth + near.basin_wealth < solo_paris_basin * 1.12,
            "Packing a village beside Paris must not mint basin wealth: solo {solo_paris_basin:.2}, pair {:.2}",
            paris.basin_wealth + near.basin_wealth
        );
        assert!(
            far.size > near.size + 0.35,
            "Spread-out village ({:.2}) should outgrow overshadowed village ({:.2})",
            far.size,
            near.size
        );
        assert!(
            c.city_shadow(near_id).is_some_and(|(n, _)| n == "Paris"),
            "Near village should still sit in Paris's shadow"
        );
    }

    #[test]
    fn rival_metropolis_overshadows_border_town_and_war_reduces_shadow() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.cities.retain(|x| x.name == "Vienna");
        let vienna_id = c.cities[0].id;
        c.cities[0].size = 2.4;
        let (vla, vlo) = (c.cities[0].lat, c.cities[0].lon);

        // Place a French border village 80 km west of Vienna on French-held cells.
        let (bla, blo) = destination(vla, vlo, -std::f32::consts::FRAC_PI_2, 80.0);
        let mut snap = FieldSnapshot::new();
        for (i, cell) in snap.land.iter_mut().enumerate() {
            let (_, clo) = snap_cell_center(i);
            if clo < (vlo + blo) * 0.5 {
                cell.set(0, 1.0); // France holds west of the border
            } else {
                cell.set(2, 1.0); // Austria holds east of the border
            }
        }
        c.polities[0].treasury = 500.0;
        // Seed a distant French capital so the border town isn't treated as a fresh capital.
        c.seed_city(w, 0, "Paris", (48.86_f32.to_radians(), 2.35_f32.to_radians()), true);
        let border_id = c.found_city(w, &snap, 0, bla, blo).expect("border village");
        c.step_construction(CITY_BUILD_DAYS, w);

        // Under Peace, Austrian Vienna overshadows the French border village across the frontier.
        c.on_snapshot(&snap);
        let peace_basin = c.city(border_id).unwrap().basin_wealth;
        let vienna_basin = c.city(vienna_id).unwrap().basin_wealth;
        assert!(
            vienna_basin > 4.0 * peace_basin,
            "Rival metropolis Vienna ({vienna_basin:.2}) should dominate border town ({peace_basin:.2})"
        );
        assert!(
            c.city_shadow(border_id).is_some_and(|(n, o)| n == "Vienna" && o == 2),
            "Border town should report rival Vienna shadow: {:?}",
            c.city_shadow(border_id)
        );

        // When war breaks out, cross-border economic draw drops and the border town retains more of its side.
        c.declare_war_all();
        c.on_snapshot(&snap);
        let war_basin = c.city(border_id).unwrap().basin_wealth;
        assert!(
            war_basin > peace_basin * 1.35,
            "War should cut rival cross-border pull on border town ({peace_basin:.2} -> {war_basin:.2})"
        );
    }

    #[test]
    fn civic_buildings_gate_by_size_and_scale_while_forts_build_in_villages() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.polities[0].treasury = 1000.0;
        c.polities[0].tech.unlocked.push(TechId::Cartography);
        let paris_id = c.cities.iter().find(|x| x.name == "Paris").unwrap().id;
        let (pla, plo) = (c.city(paris_id).unwrap().lat, c.city(paris_id).unwrap().lon);
        let (vla, vlo) = destination(pla, plo, 1.0, 65.0);
        let snap = owned_snapshot(0, 1.0);
        let vil_id = c.found_city(w, &snap, 0, vla, vlo).unwrap();
        c.step_construction(CITY_BUILD_DAYS, w);
        c.on_snapshot(&snap);

        // Village (0.60) can build military forts & depots, but not Granary / Market / University.
        assert!(c.can_build_city_upgrade(0, vil_id, CityBuilding::Fortress).is_ok());
        assert!(c.can_build_city_upgrade(0, vil_id, CityBuilding::Depot).is_ok());
        assert!(c.can_build_city_upgrade(0, vil_id, CityBuilding::Granary).unwrap_err().contains("Town"));
        assert!(c.can_build_city_upgrade(0, vil_id, CityBuilding::Market).unwrap_err().contains("Town"));
        assert!(c.can_build_city_upgrade(0, vil_id, CityBuilding::University).unwrap_err().contains("City"));

        // Metropolis Paris qualifies for all civic upgrades and earns far more than a smaller town.
        let lyon_id = c.cities.iter().find(|x| x.name == "Lyon").unwrap().id;
        c.build_city_upgrade(0, paris_id, CityBuilding::Market).unwrap();
        c.build_city_upgrade(0, lyon_id, CityBuilding::Market).unwrap();
        c.step_construction(CityBuilding::Market.build_days(), w);
        let paris_tax = c.city(paris_id).unwrap().market_tax();
        let lyon_tax = c.city(lyon_id).unwrap().market_tax();
        assert!(
            paris_tax > lyon_tax * 1.25,
            "Metropolis Market ({paris_tax:.3}) should out-earn smaller Town Market ({lyon_tax:.3})"
        );
    }

    #[test]
    fn relaxed_port_spacing_allows_close_harbours_without_multiplying_sailors() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.cities.clear();
        c.polities[0].treasury = 500.0;
        let snap = owned_snapshot(0, 1.0);
        // Marseille + a second coastal town ~65 km east (Toulon area): < old 140 km, >= 35 km.
        let (mla, mlo) = w.nearest_land_near(43.30_f32.to_radians(), 5.37_f32.to_radians(), c.era, 2).unwrap();
        let mid = c.found_city(w, &snap, 0, mla, mlo).unwrap();
        assert!(c.city(mid).unwrap().is_port());
        c.step_construction(CITY_BUILD_DAYS, w);
        c.on_snapshot(&snap);
        let one_sailors = c.basin_manpower(&snap, 0, mla, mlo, SAILOR_RADIUS_KM).max_k;

        let (tla, tlo) = w.nearest_land_near(43.12_f32.to_radians(), 6.10_f32.to_radians(), c.era, 2).unwrap();
        let dist = great_circle_km(mla, mlo, tla, tlo);
        assert!(dist > CITY_MIN_SPACING_KM && dist < 120.0, "dist {dist:.1} km");
        let tid = c.found_city(w, &snap, 0, tla, tlo).expect("close sister coastal city allowed");
        assert!(c.city(tid).unwrap().is_port());
        c.step_construction(CITY_BUILD_DAYS, w);
        c.on_snapshot(&snap);
        let two_sailors = c.basin_manpower(&snap, 0, mla, mlo, SAILOR_RADIUS_KM).max_k;
        assert!(
            two_sailors < one_sailors + 0.8,
            "Sister coastal city must not print free sailors ({one_sailors:.2}k -> {two_sailors:.2}k)"
        );
    }

    #[test]
    fn basin_fields_round_trip_and_legacy_saves_seed_priors() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);
        let paris_basin = c.cities.iter().find(|x| x.name == "Paris").unwrap().basin_wealth;
        assert!(paris_basin > 1.0);

        let mut v = serde_json::to_value(&c).unwrap();
        for city in v["cities"].as_array_mut().unwrap() {
            let obj = city.as_object_mut().unwrap();
            obj.remove("basin_wealth");
            obj.remove("target_size");
        }
        let mut legacy: Campaign = serde_json::from_value(v).unwrap();
        legacy.restore_after_load(w);
        let p = legacy.cities.iter().find(|x| x.name == "Paris").unwrap();
        assert!(p.basin_wealth > 1.0 && p.target_size >= CITY_SIZE_MIN);
    }

    #[test]
    fn overland_road_and_rail_trade_supports_peaceful_borders_raiding_and_hub_growth() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.polities[0].treasury = 1000.0;
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);

        let paris_id = c.cities.iter().find(|x| x.name == "Paris").unwrap().id;
        let lyon_id = c.cities.iter().find(|x| x.name == "Lyon").unwrap().id;
        let marseille_id = c.port_cities().find(|x| x.name == "Marseille").unwrap().id;
        // Pick a peaceful neighbor city within reach of Lyon/Paris (e.g. Madrid or Vienna or Frankfurt/Milan).
        let neighbor = c
            .cities
            .iter()
            .filter(|x| x.owner != 0)
            .min_by(|a, b| {
                let lyon = c.city(lyon_id).unwrap();
                let da = great_circle_km(lyon.lat, lyon.lon, a.lat, a.lon);
                let db = great_circle_km(lyon.lat, lyon.lon, b.lat, b.lon);
                da.total_cmp(&db)
            })
            .unwrap()
            .clone();
        let nb_owner = neighbor.owner;

        let paris_basin_before = c.city(paris_id).unwrap().basin_wealth;
        let marseille_exp_before = c.city(marseille_id).unwrap().harbour.as_ref().unwrap().export_wealth;
        assert_eq!(c.polities[0].overland_trade_income, 0.0);

        // 1. Build Stone Highway Paris <-> Lyon: earns profitable overland trade & feeds city growth.
        c.build_road(w, 0, SiteRef::City(paris_id), SiteRef::City(lyon_id), RoadTier::Road).unwrap();
        c.step_construction(120.0, w);
        c.on_snapshot(&snap);
        let road_inc = c.polities[0].overland_trade_income;
        assert!(
            road_inc > RoadTier::Road.upkeep() * 3.0,
            "Stone Highway Paris-Lyon should comfortably exceed upkeep (got +{road_inc:.3}/d)"
        );
        assert!(c.roads[0].cargo_value > 0.1 && c.roads[0].trunk_count >= 1);
        assert!(c.city(paris_id).unwrap().road_trade > 0.05);
        assert!(
            c.city(paris_id).unwrap().basin_wealth > paris_basin_before + 0.03,
            "Overland trade should lift Paris basin wealth ({paris_basin_before:.2} -> {:.2})",
            c.city(paris_id).unwrap().basin_wealth
        );

        // 2. Upgrade Paris <-> Lyon to Railway: sharply boosts overland trade volume.
        c.build_road(w, 0, SiteRef::City(paris_id), SiteRef::City(lyon_id), RoadTier::Rail).unwrap();
        c.step_construction(120.0, w);
        c.on_snapshot(&snap);
        let rail_inc = c.polities[0].overland_trade_income;
        assert!(
            rail_inc > road_inc * 1.45,
            "Upgrading to Railway should significantly increase overland trade ({road_inc:.3} -> {rail_inc:.3})"
        );

        // 3. Connect Lyon <-> Marseille (Coastal City) by rail: channels inland export wealth straight to Marseille.
        c.build_road(w, 0, SiteRef::City(lyon_id), SiteRef::City(marseille_id), RoadTier::Rail).unwrap();
        c.step_construction(120.0, w);
        c.on_snapshot(&snap);
        let marseille_exp_after = c.city(marseille_id).unwrap().harbour.as_ref().unwrap().export_wealth;
        assert!(
            marseille_exp_after > marseille_exp_before * 1.15,
            "City-Port rail link should feed inland exports to Marseille ({marseille_exp_before:.2} -> {marseille_exp_after:.2})"
        );

        // 4. Peaceful cross-border link Lyon <-> neighbor works and pays both realms; war severs it.
        assert_eq!(c.dip_state(0, nb_owner), DipState::Peace);
        c.build_road(w, 0, SiteRef::City(lyon_id), SiteRef::City(neighbor.id), RoadTier::Road).unwrap();
        c.step_construction(120.0, w);
        c.on_snapshot(&snap);
        let peace_nb_inc = c.polities[nb_owner].overland_trade_income;
        assert!(
            peace_nb_inc > 0.05,
            "Peaceful cross-border road should earn overland trade for both realms (neighbor +{peace_nb_inc:.3}/d)"
        );

        // Alliance customs union earns more than plain peace on the same corridor.
        c.set_relation_state(0, nb_owner, DipState::Alliance, 0.0);
        c.on_snapshot(&snap);
        let allied_nb_inc = c.polities[nb_owner].overland_trade_income;
        assert!(
            allied_nb_inc > peace_nb_inc * 1.10,
            "Allied overland trade ({allied_nb_inc:.3}) should beat peaceful ({peace_nb_inc:.3})"
        );

        // War immediately severs the cross-border road corridor.
        c.set_relation_state(0, nb_owner, DipState::War, 0.0);
        c.on_snapshot(&snap);
        let cross_road = c.roads.iter().find(|r| r.connects(SiteRef::City(lyon_id), SiteRef::City(neighbor.id))).unwrap();
        assert_eq!(cross_road.throughput, 0.0, "War must shut cross-border road throughput");
        assert_eq!(c.polities[nb_owner].overland_trade_income, 0.0, "War must halt cross-border overland trade");

        // 5. Enemy army raiding the domestic Paris <-> Lyon railway chokes its throughput.
        let mid = c.roads[0].waypoints[c.roads[0].waypoints.len() / 2];
        c.armies.clear();
        c.seed_army(w, nb_owner, "Raiders", mid);
        for _ in 0..8 {
            c.sim_days += 3.0;
            c.on_snapshot(&snap);
        }
        assert!(
            c.roads[0].throughput < 0.35,
            "Enemy army raiding a domestic railway should choke throughput (got {:.2})",
            c.roads[0].throughput
        );
    }

    #[test]
    fn player_alerts_cover_war_march_siege_and_loss() {
        use crate::alerts::{AlertKind, AlertSite, ThreatKind};
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.fog_enabled = false;
        let me = c.player_id();
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        assert_ne!(me, rus);
        let ti = c.cities.iter().position(|x| x.owner == me && !x.is_capital).unwrap();
        c.cities[ti].buildings.clear();
        let (tlat, tlon, tid) = (c.cities[ti].lat, c.cities[ti].lon, c.cities[ti].id);
        let snap = fake_snapshot(&c);
        c.armies.clear();
        c.scan_player_threats(&snap);
        let kinds = |c: &Campaign| c.alerts.iter().map(|a| a.kind).collect::<Vec<_>>();
        assert!(kinds(&c).is_empty(), "no alerts in quiet peacetime");

        // Russia declares war: one critical alert, not repeated.
        c.set_relation_state(rus, me, DipState::War, 0.0);
        c.scan_player_threats(&snap);
        c.scan_player_threats(&snap);
        assert_eq!(kinds(&c), vec![AlertKind::WarDeclared]);

        // A Russian corps ~180 km out marching on the city: one grouped invasion warning.
        c.seed_army(w, rus, "Russian Guard", (tlat, tlon));
        let aid = c.armies.last().unwrap().id;
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            a.lat = tlat + 0.028;
            a.lon = tlon;
            a.waypoints = vec![(tlat, tlon, false)];
        }
        c.scan_player_threats(&snap);
        c.scan_player_threats(&snap);
        let approach: Vec<_> = c.alerts.iter().filter(|a| a.kind == AlertKind::EnemyApproaching).collect();
        assert_eq!(approach.len(), 1, "invasion warned exactly once: {:?}", kinds(&c));
        assert_eq!(approach[0].site, Some(AlertSite::City(tid)));
        assert!(c
            .player_threats(w, &snap)
            .iter()
            .any(|t| t.site == AlertSite::City(tid) && matches!(t.kind, ThreatKind::Approach { .. })));

        // A parked army far off is not a threat.
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            a.waypoints.clear();
        }
        assert!(!c.player_threats(w, &snap).iter().any(|t| t.site == AlertSite::City(tid)));

        // It arrives: siege begins, then the city is about to fall, then it is lost.
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            a.lat = tlat;
            a.lon = tlon;
        }
        for _ in 0..((CAPTURE_DAYS as usize) * 4 + 4) {
            c.resolve_captures(w, &snap, 0.5);
            c.scan_player_threats(&snap);
            if c.cities[ti].owner != me {
                break;
            }
        }
        assert_eq!(c.cities[ti].owner, rus, "undefended city falls");
        let k = kinds(&c);
        let pos = |want: AlertKind| k.iter().position(|&x| x == want).unwrap_or_else(|| panic!("missing {want:?} in {k:?}"));
        assert!(pos(AlertKind::SiegeBegun) < pos(AlertKind::SiegeCritical));
        assert!(pos(AlertKind::SiegeCritical) < pos(AlertKind::SiteLost));
        assert!(!k.contains(&AlertKind::SiegeLifted), "a capture is not a lifted siege");
        assert_eq!(k.iter().filter(|&&x| x == AlertKind::SiegeBegun).count(), 1);
        let seq: Vec<u64> = c.alerts.iter().map(|a| a.seq).collect();
        assert!(seq.windows(2).all(|w| w[1] == w[0] + 1));
        assert_eq!(c.alert_seq(), *seq.last().unwrap());
    }

    #[test]
    fn player_declared_war_raises_no_war_alert() {
        use crate::alerts::AlertKind;
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        let me = c.player_id();
        let snap = fake_snapshot(&c);
        c.scan_player_threats(&snap);
        let target = (0..c.polities.len()).find(|&p| p != me && c.declare_war(me, p).is_ok()).expect("some legal war");
        assert!(c.are_at_war(me, target));
        c.scan_player_threats(&snap);
        assert!(
            !c.alerts.iter().any(|a| a.kind == AlertKind::WarDeclared && a.other == Some(target)),
            "player's own declaration must not raise a war alert"
        );
    }

    #[test]
    fn truced_ally_does_not_block_siege_while_warring_ally_does() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        let ott = c.polities.iter().position(|p| p.name == "Ottomans").unwrap();
        let target_idx = c.cities.iter().position(|x| x.owner == rus && !x.is_capital).unwrap();
        let (tlat, tlon) = (c.cities[target_idx].lat, c.cities[target_idx].lon);
        c.cities[target_idx].buildings.clear();
        let snap = fake_snapshot(&c);

        // Russia & Ottomans are allied; France is at war with Russia but has a truce with Ottomans.
        c.set_relation_state(rus, ott, DipState::Alliance, 0.0);
        c.set_relation_state(0, rus, DipState::War, 0.0);
        c.set_relation_state(0, ott, DipState::Peace, 90.0);

        c.armies.clear();
        c.seed_army(w, 0, "French Siege Corps", (tlat, tlon));
        c.seed_army(w, ott, "Truced Ottoman Corps", (tlat, tlon));

        // Truced ally cannot act as an untouchable shield: France must progress and capture the city.
        for _ in 0..((CAPTURE_DAYS as usize) + 3) {
            c.resolve_captures(w, &snap, 1.0);
        }
        assert_eq!(
            c.cities[target_idx].owner, 0,
            "Truced ally of city owner must not block besieger from capturing the city"
        );

        // When the allied defender IS at war with the besieger, it properly contests the siege.
        c.cities[target_idx].owner = rus;
        c.cities[target_idx].siege = 0.0;
        c.cities[target_idx].siege_by = None;
        c.set_relation_state(0, ott, DipState::War, 0.0);
        for _ in 0..((CAPTURE_DAYS as usize) + 3) {
            c.resolve_captures(w, &snap, 1.0);
        }
        assert_eq!(c.cities[target_idx].owner, rus, "Warring ally must block enemy siege");
        assert_eq!(c.cities[target_idx].siege, 0.0, "Siege must not accumulate while warring ally defends");
    }

    #[test]
    fn split_corps_combat_conserves_firepower() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        c.set_relation_state(0, aus, DipState::War, 0.0);
        c.armies.clear();

        // Neutral open ground far from any city so terrain & home defense match identically.
        let pos = (47.0f32.to_radians(), 10.5f32.to_radians());
        c.cities.clear();
        let snap = fake_snapshot(&c);

        // 1x 40k French corps vs 2x 20k Austrian corps should trade evenly.
        c.seed_army(w, 0, "Grand Corps", pos);
        c.seed_army(w, aus, "Left Wing", pos);
        c.seed_army(w, aus, "Right Wing", pos);
        c.armies[0].men_k = 40.0;
        c.armies[1].men_k = 20.0;
        c.armies[2].men_k = 20.0;
        for a in &mut c.armies {
            a.supply = SupplyStatus::Supplied(1.0);
            a.entrenchment = 0.0;
        }
        c.resolve_combat(w, &snap, 1.0, false);

        let fr_loss = 40.0 - c.armies[0].men_k;
        let aus_loss = 40.0 - (c.armies[1].men_k + c.armies[2].men_k);
        assert!(
            (fr_loss - aus_loss).abs() < 0.05,
            "1x40k vs 2x20k must trade evenly instead of multiplying single-corps DPS (fr_loss={fr_loss:.3}, aus_loss={aus_loss:.3})"
        );

        // No meatshield exploit: 1x 40k vs (36k + 4k) focuses 90% of fire on the 36k corps.
        c.armies[0].men_k = 40.0;
        c.armies[1].men_k = 36.0;
        c.armies[2].men_k = 4.0;
        c.resolve_combat(w, &snap, 1.0, false);
        let big_loss = 36.0 - c.armies[1].men_k;
        let tiny_loss = 4.0 - c.armies[2].men_k;
        assert!(
            (big_loss / tiny_loss - 9.0).abs() < 0.25,
            "Proportional targeting must prevent a small remnant from soaking fire (big_loss={big_loss:.3}, tiny_loss={tiny_loss:.3})"
        );
    }

    #[test]
    fn ai_invests_in_universities_markets_custom_houses_and_roads() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let ott = c.polities.iter().position(|p| p.name == "Ottomans").unwrap();
        c.polities[ott].is_player = false;
        c.rebuild_lanes(w);
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);

        // Give the Ottomans healthy ongoing surplus so the unified planner builds out
        // their core tall economic stack (University, Grand Market, Custom House, Roads).
        for k in 0..16 {
            c.rng ^= 0x9E37_79B9 * (k + 1);
            c.polities[ott].treasury = 220.0;
            c.polities[ott].net_income = 2.6;
            c.ai_act(w, &snap, ott);
            c.step_construction(50.0, w);
        }

        let unis = c.cities.iter().filter(|x| x.owner == ott && x.has_building(CityBuilding::University)).count();
        let mkts = c.cities.iter().filter(|x| x.owner == ott && x.has_building(CityBuilding::Market)).count();
        let exgs = c.cities.iter().filter(|x| x.owner == ott && x.has_building(CityBuilding::CustomHouse)).count();
        let roads = c.roads.iter().filter(|r| r.owner == ott).count();

        assert!(unis >= 1, "AI should build at least one University (got {unis})");
        assert!(mkts >= 1, "AI should build at least one Grand Market (got {mkts})");
        assert!(exgs >= 1, "AI should build a Custom House in its rich harbour (got {exgs})");
        assert!(roads >= 1, "AI should lay profitable overland roads (got {roads})");
    }

    #[test]
    fn ai_steers_research_by_context_and_scales_patronage() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        let fra = c.polities.iter().position(|p| p.name == "France").unwrap();
        c.polities[fra].is_player = false;
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);

        // Peaceful maritime Britain rushes Cartography; continental Russia picks ImperialRoads.
        c.polities[brit].tech.progress_rp = 0.0;
        c.polities[rus].tech.progress_rp = 0.0;
        c.ai_manage_research(brit, false);
        c.ai_manage_research(rus, false);
        assert_eq!(
            c.polities[brit].tech.active,
            Some(TechId::Cartography),
            "Maritime Britain at peace should prioritize Cartography"
        );
        assert_eq!(
            c.polities[rus].tech.active,
            Some(TechId::ImperialRoads),
            "Continental Russia at peace should prioritize ImperialRoads"
        );

        // France at war pivots to Artillery when progress is fresh.
        c.set_relation_state(fra, rus, DipState::War, 0.0);
        c.polities[fra].tech.progress_rp = 5.0;
        c.ai_manage_research(fra, false);
        assert_eq!(
            c.polities[fra].tech.active,
            Some(TechId::Artillery),
            "Warring realm should pivot to Artillery"
        );

        // Patronage scales smoothly on pre-funding net income (including Crash when rich)
        // and does not oscillate once Modest is active.
        let paris_id = c.cities.iter().find(|x| x.owner == fra && x.is_capital).unwrap().id;
        c.polities[fra].treasury = 500.0;
        c.build_city_upgrade(fra, paris_id, CityBuilding::University).unwrap();

        c.polities[fra].treasury = 150.0;
        c.polities[fra].net_income = 2.0;
        c.polities[fra].tech.funding = ResearchFunding::None;
        c.ai_manage_research(fra, false);
        assert_eq!(c.polities[fra].tech.funding, ResearchFunding::Modest);
        // Calling again with post-funding net (0.5) must hold Modest, not flap back to None.
        c.ai_manage_research(fra, false);
        assert_eq!(
            c.polities[fra].tech.funding,
            ResearchFunding::Modest,
            "Patronage must evaluate pre-funding net so it does not flap off"
        );

        c.polities[fra].treasury = 450.0;
        c.polities[fra].net_income = 7.5;
        c.ai_manage_research(fra, false);
        assert_eq!(
            c.polities[fra].tech.funding,
            ResearchFunding::Crash,
            "Rich realms should engage Crash research patronage"
        );
    }

    #[test]
    fn ai_holds_cash_for_university_instead_of_sniping_peacetime_army() {
        let w = world();
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);

        let before_armies = c.polities[aus].armies_raised();
        // Treasury (82g) is above ARMY_COST + reserve (75g) but below University + buffer (98g).
        c.polities[aus].treasury = 82.0;
        c.polities[aus].net_income = AI_ARMY_MIN_NET + 0.5;
        c.ai_act(w, &snap, aus);
        assert_eq!(
            c.polities[aus].armies_raised(),
            before_armies,
            "Peacetime AI should hold cash for its first University instead of raising an extra army"
        );

        // Once treasury clears University + buffer, AI starts building the University immediately.
        c.polities[aus].treasury = 105.0;
        c.ai_act(w, &snap, aus);
        let unis = c.cities.iter().filter(|x| x.owner == aus && x.has_or_building(CityBuilding::University)).count();
        assert_eq!(unis, 1, "AI should spend saved cash on its first University");
    }

    #[test]
    fn rail_port_export_feed_splits_across_multiple_ports_without_duplicating() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.polities[0].treasury = 2000.0;
        let paris_id = c.cities.iter().find(|x| x.name == "Paris").unwrap().id;
        let marseille_id = c.port_cities().find(|x| x.name == "Marseille").unwrap().id;
        let brest_id = c.port_cities().find(|x| x.name == "Brest").unwrap().id;
        // Isolate France's single inland city (Paris, >420 km from both coastal cities) to test conservation cleanly.
        c.cities.retain(|x| x.id == paris_id || x.id == marseille_id || x.id == brest_id);
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);

        let m0 = c.city(marseille_id).unwrap().harbour.as_ref().unwrap().export_wealth;
        let b0 = c.city(brest_id).unwrap().harbour.as_ref().unwrap().export_wealth;

        // 1. Rail Paris <-> Marseille: unlocks Paris's inland exports to Marseille.
        c.build_road(w, 0, SiteRef::City(paris_id), SiteRef::City(marseille_id), RoadTier::Rail).unwrap();
        c.step_construction(120.0, w);
        c.on_snapshot(&snap);
        let m1 = c.city(marseille_id).unwrap().harbour.as_ref().unwrap().export_wealth;
        let b1 = c.city(brest_id).unwrap().harbour.as_ref().unwrap().export_wealth;
        let gain_one = (m1 - m0) + (b1 - b0);
        assert!(
            m1 > m0 + 0.15,
            "First city-to-port rail should channel inland Paris exports to Marseille ({m0:.3} -> {m1:.3})"
        );

        // 2. Add second rail Paris <-> Brest: splits Paris's export pool across both harbours
        // instead of duplicating `prod` into each port.
        c.build_road(w, 0, SiteRef::City(paris_id), SiteRef::City(brest_id), RoadTier::Rail).unwrap();
        c.step_construction(120.0, w);
        c.on_snapshot(&snap);
        let m2 = c.city(marseille_id).unwrap().harbour.as_ref().unwrap().export_wealth;
        let b2 = c.city(brest_id).unwrap().harbour.as_ref().unwrap().export_wealth;
        let gain_two = (m2 - m0) + (b2 - b0);

        assert!(
            m2 < m1 - 0.05 && b2 > b1 + 0.05,
            "Adding a second rail port must share Paris's exports between Marseille ({m1:.3} -> {m2:.3}) and Brest ({b1:.3} -> {b2:.3})"
        );
        // Combined export gain may rise modestly from the capped +0.20 hub road_bonus,
        // but must stay far below 1.35x of the single-port gain (never ~2x duplication).
        assert!(
            gain_two < gain_one * 1.35,
            "Two rail ports must split rather than duplicate inland city exports (one={gain_one:.3}, two={gain_two:.3})"
        );
    }

    #[test]
    fn holistic_hegemon_ignores_raw_site_spam_and_tracks_real_strength() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.sim_days = 280.0;
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();

        // Give France (pid 0) many small coastal towns and villages so it leads in
        // raw city count, while Russia dominates real economy, territory, and armies.
        let mut extra_taken = 0usize;
        for ci in &mut c.cities {
            if ci.is_port() && ci.owner != 0 && ci.owner != rus && extra_taken < 5 {
                ci.owner = 0;
                extra_taken += 1;
            }
        }
        for ci in c.cities.iter_mut().filter(|ci| ci.owner == 0) {
            ci.size = 0.85;
            ci.buildings.clear();
        }
        for ci in c.cities.iter_mut().filter(|ci| ci.owner == rus) {
            ci.size = 2.7;
            ci.buildings = vec![CityBuilding::University, CityBuilding::Market, CityBuilding::Granary];
        }
        for (pid, p) in c.polities.iter_mut().enumerate() {
            p.land_mass = if pid == rus { 1100.0 } else if pid == 0 { 520.0 } else { 320.0 };
            p.harvest_income = if pid == rus { 10.5 } else if pid == 0 { 4.2 } else { 2.8 };
            p.trade_income = if pid == rus { 4.0 } else { 1.0 };
            p.manpower_max_k = if pid == rus { 180.0 } else { 55.0 };
        }
        c.armies.clear();
        let moscow = city(&c, "Moscow");
        let paris = city(&c, "Paris");
        for i in 0..4 {
            c.seed_army(w, rus, &format!("Rus {i}"), (moscow.lat, moscow.lon));
        }
        c.seed_army(w, 0, "French Guard", (paris.lat, paris.lon));
        for p in &mut c.polities {
            if p.id == rus {
                p.tech.unlocked.push(TechId::Railways);
                p.tech.unlocked.push(TechId::Telegraph);
                p.tech.unlocked.push(TechId::Rifling);
            }
        }

        let shares = c.polity_power_shares();
        assert!(
            shares[rus] > shares[0] * 1.45,
            "Russia's real strength ({:.1}%) should clearly beat France's raw site spam ({:.1}%)",
            shares[rus] * 100.0,
            shares[0] * 100.0
        );
        assert_eq!(
            c.ai_hegemon(),
            Some(rus),
            "Holistic hegemon check should flag truly dominant Russia rather than port-heavy France"
        );
    }

    #[test]
    fn coalition_alliance_never_silently_flips_hegemons_ally_to_war() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        let aus = c.polities.iter().position(|p| p.name == "Austria").unwrap();
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        c.sim_days = 200.0;

        // Make France (pid 0) a clear hegemon.
        let half = c.cities.len() / 2 + 1;
        for ci in c.cities.iter_mut().take(half) {
            ci.owner = 0;
        }
        assert_eq!(c.ai_hegemon(), Some(0));

        // Britain is allied to France; Austria is already at war with France; Russia is neutral.
        c.set_relation_state(0, brit, DipState::Alliance, 0.0);
        c.set_relation_state(0, aus, DipState::War, 0.0);
        c.refresh_opinions();

        // 1. Even if Britain signs an alliance with Austria, Britain's alliance with France
        // must NOT silently turn into War.
        c.propose_alliance(brit, aus).unwrap();
        assert_eq!(
            c.dip_state(0, brit),
            DipState::Alliance,
            "propose_alliance must not silently overwrite an existing alliance with the hegemon into War"
        );

        // 2. When neutral Russia allies warring Austria against hegemon France, Russia joins
        // the coalition war AND emits a clear log entry.
        let log_before = c.log.len();
        c.propose_alliance(rus, aus).unwrap();
        assert_eq!(c.dip_state(0, rus), DipState::War);
        assert!(
            c.log[log_before..].iter().any(|e| e.text.contains("joins the coalition war")),
            "Coalition war entry via propose_alliance must be logged"
        );
    }

    #[test]
    fn global_64_seeds_64_realms_across_continents() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Global 64");
        assert!(c.awaiting_capital && c.polities.is_empty());
        c.found_custom_capital(w, 48.86_f32.to_radians(), 2.35_f32.to_radians())
            .expect("Global 64 capital placement");
        assert!(!c.awaiting_capital);
        assert_eq!(c.polities.len(), MAX_POLITIES);
        assert!(c.cities.len() >= MAX_POLITIES && c.cities.len() <= MAX_POLITIES * 2);
        assert_eq!(c.armies.len(), MAX_POLITIES);
        // Should span both hemispheres (Americas, Eurasia/Africa, Southern Hemisphere).
        assert!(c.cities.iter().any(|x| x.lon.to_degrees() < -50.0), "Americas represented");
        assert!(c.cities.iter().any(|x| x.lon.to_degrees() > 90.0), "East Asia / Oceania represented");
        assert!(c.cities.iter().any(|x| x.lat.to_degrees() < -15.0), "Southern Hemisphere represented");
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);
        c.tick(1.0, w, &snap);
        assert_eq!(c.relations.len(), MAX_POLITIES);
    }

    #[test]
    fn peacetime_troops_on_doorstep_build_trespass_grievance_that_fades() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.fog_enabled = false;
        let me = c.player_id();
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        c.set_relation_state(me, rus, DipState::Peace, 0.0);
        let ti = c.cities.iter().position(|x| x.owner == rus).unwrap();
        let (tlat, tlon) = (c.cities[ti].lat, c.cities[ti].lon);
        let snap = fake_snapshot(&c);
        c.armies.clear();
        let op0 = c.opinion(me, rus);

        c.seed_army(w, me, "Uninvited Guests", (tlat, tlon));
        for _ in 0..12 {
            c.update_trespass(&snap, 1.0);
        }
        let g = c.trespass_grievance(rus, me);
        assert!(g > 8.0, "a parked corps should anger its host (grievance {g:.1})");
        assert_eq!(c.trespass_grievance(me, rus), 0.0, "grievance is held by the host only");
        assert!(c.opinion(me, rus) < op0 - 8.0, "opinion falls with the grievance");
        assert!(
            c.log.iter().any(|l| l.polity == Some(me) && l.text.contains("protests your troops")),
            "player is told the host is protesting"
        );

        for _ in 0..200 {
            c.update_trespass(&snap, 1.0);
        }
        assert_eq!(c.trespass_grievance(rus, me), TRESPASS_MAX, "grievance is capped");
        assert!(c.opinion_breakdown(me, rus).trespass_mod >= -TRESPASS_MAX);

        // Allies may garrison each other; wars already count as hostility.
        for state in [DipState::Alliance, DipState::War] {
            c.relations[rus][me].trespass = 5.0;
            c.set_relation_state(me, rus, state, 0.0);
            c.update_trespass(&snap, 1.0);
            assert!(c.trespass_grievance(rus, me) < 5.0, "{state:?}: no new grievance, only fading");
        }

        // Withdrawn troops: the grievance fades over a few months.
        c.set_relation_state(me, rus, DipState::Peace, 0.0);
        c.relations[rus][me].trespass = TRESPASS_MAX;
        c.armies.clear();
        for _ in 0..30 {
            c.update_trespass(&snap, 1.0);
        }
        let g = c.trespass_grievance(rus, me);
        assert!(g < TRESPASS_MAX && g > 0.0, "fades gradually ({g:.1})");
        for _ in 0..200 {
            c.update_trespass(&snap, 1.0);
        }
        assert_eq!(c.trespass_grievance(rus, me), 0.0);
    }

    #[test]
    fn ai_garrisons_site_against_peacetime_foreign_army_without_attacking() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.fog_enabled = false;
        let me = c.player_id();
        let rus = c.polities.iter().position(|p| p.name == "Russia").unwrap();
        c.set_relation_state(me, rus, DipState::Peace, 0.0);
        // A Russian city far from where its own corps stands.
        let cap = c.cities.iter().find(|x| x.owner == rus && x.is_capital).map(|x| (x.lat, x.lon)).unwrap();
        let ti = c
            .cities
            .iter()
            .enumerate()
            .filter(|(_, x)| x.owner == rus)
            .max_by(|a, b| {
                great_circle_km(a.1.lat, a.1.lon, cap.0, cap.1).total_cmp(&great_circle_km(b.1.lat, b.1.lon, cap.0, cap.1))
            })
            .map(|(k, _)| k)
            .unwrap();
        let (tlat, tlon) = (c.cities[ti].lat, c.cities[ti].lon);
        assert!(great_circle_km(tlat, tlon, cap.0, cap.1) > 300.0);
        let snap = fake_snapshot(&c);
        c.armies.clear();
        c.seed_army(w, rus, "Home Guard", cap);
        c.seed_army(w, me, "Uninvited Guests", (tlat, tlon));
        let rid = c.armies.iter().find(|a| a.owner == rus).unwrap().id;
        c.armies.iter_mut().for_each(|a| a.order_cooldown = 0.0);
        c.polities[rus].treasury = 0.0; // no fresh levies: the existing corps must respond
        // Freshly arrived: no grievance yet, so no reaction.
        c.ai_act(w, &snap, rus);
        assert!(c.army(rid).unwrap().waypoints.is_empty(), "a passing column is not yet a threat");
        for _ in 0..6 {
            c.update_trespass(&snap, 1.0);
        }
        c.ai_act(w, &snap, rus);
        let a = c.army(rid).unwrap();
        assert!(a.pursue.is_none(), "never sally against a realm we are at peace with");
        let dest = a.waypoints.last().map(|w| (w.0, w.1)).expect("corps marches to cover the threatened city");
        assert!(great_circle_km(dest.0, dest.1, tlat, tlon) < 160.0, "garrisons the city the foreigners sit beside");
        assert_eq!(c.dip_state(me, rus), DipState::Peace);
    }

    #[test]
    fn city_and_port_founding_takes_time_blocks_early_use_and_razes_on_siege() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.polities[0].treasury = 500.0;
        let snap = owned_snapshot(0, 1.0);
        let paris = c.cities.iter().find(|x| x.name == "Paris").unwrap().clone();
        let (vla, vlo) = destination(paris.lat, paris.lon, 1.2, 180.0);
        let (vla, vlo) = w.nearest_land_near(vla, vlo, c.era, 2).unwrap();

        let base_land_sources = c.build_gpu_sources().0.len();
        let cid = c.found_city(w, &snap, 0, vla, vlo).unwrap();
        assert!(c.city(cid).unwrap().is_under_construction());
        // Unfinished city projects no GPU influence and cannot queue upgrades or roads yet.
        assert_eq!(c.build_gpu_sources().0.len(), base_land_sources);
        assert!(c.can_build_city_upgrade(0, cid, CityBuilding::Fortress).is_err());

        // Siege pauses founding progress and razes the site quickly.
        c.cities.iter_mut().find(|x| x.id == cid).unwrap().siege = 0.5;
        let before_rem = c.city(cid).unwrap().build_remaining;
        c.step_construction(5.0, w);
        assert_eq!(c.city(cid).unwrap().build_remaining, before_rem, "Siege must pause founding");

        c.declare_war_all();
        c.armies.retain(|a| a.owner != 0);
        c.seed_army(w, 2, "Raiders", (vla, vlo));
        let enemy_snap = owned_snapshot(2, 1.0);
        c.resolve_captures(w, &enemy_snap, 2.0);
        assert!(c.city(cid).is_none(), "Enemy besieging unfinished city should raze it");

        // Fresh coastal city also takes CITY_BUILD_DAYS before projecting sea/land sources or harbour works.
        let (mla, mlo) = w.nearest_land_near(43.12_f32.to_radians(), 6.10_f32.to_radians(), c.era, 2).unwrap();
        let sea_before = c.build_gpu_sources().1.len();
        let pid_port = c.found_city(w, &snap, 0, mla, mlo).unwrap();
        assert!(c.city(pid_port).unwrap().is_port());
        assert!(c.city(pid_port).unwrap().is_under_construction());
        assert_eq!(c.build_gpu_sources().1.len(), sea_before);
        assert!(c.can_build_city_upgrade(0, pid_port, CityBuilding::Drydock).is_err());
        c.step_construction(CITY_BUILD_DAYS, w);
        assert!(!c.city(pid_port).unwrap().is_under_construction());
        assert_eq!(c.build_gpu_sources().1.len(), sea_before + 1);
    }

    #[test]
    fn fortress_and_bastion_require_sequential_build_time_and_cancel_refunds_half_remaining() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.polities[0].treasury = 500.0;
        c.polities[0].tech.unlocked.push(TechId::Artillery);
        let paris_id = c.cities.iter().find(|x| x.name == "Paris").unwrap().id;
        let paris = c.city(paris_id).unwrap().clone();
        let snap = owned_snapshot(0, 1.0);
        let def_base = c.defense_at(w, &snap, 0, paris.lat, paris.lon);

        // Starting a Fortress grants zero immediate defense, and allows queuing Bastion & Depot behind it!
        c.build_city_upgrade(0, paris_id, CityBuilding::Fortress).unwrap();
        assert_eq!(c.city(paris_id).unwrap().fort_level(), 0);
        assert!((c.defense_at(w, &snap, 0, paris.lat, paris.lon) - def_base).abs() < 1e-4);
        assert!(c.can_build_city_upgrade(0, paris_id, CityBuilding::Bastion).is_ok());
        assert!(c.can_build_city_upgrade(0, paris_id, CityBuilding::Depot).is_ok());

        // Halfway through Fortress: cancelling refunds 50% of remaining cost (25% of total).
        c.step_construction(CityBuilding::Fortress.build_days() * 0.5, w);
        let treas_before = c.polities[0].treasury;
        c.cancel_city_upgrade(0, paris_id).unwrap();
        let expected_refund = (c.upgrade_price(0, CityBuilding::Fortress) * 0.25).round();
        assert!((c.polities[0].treasury - (treas_before + expected_refund)).abs() < 1.0);
        assert!(c.city(paris_id).unwrap().building_in_progress.is_none());

        // Re-start Fortress, complete it (30d), then start Bastion (45d) and verify capture cancels Bastion.
        c.build_city_upgrade(0, paris_id, CityBuilding::Fortress).unwrap();
        c.step_construction(CityBuilding::Fortress.build_days(), w);
        assert_eq!(c.city(paris_id).unwrap().fort_level(), 1);
        c.build_city_upgrade(0, paris_id, CityBuilding::Bastion).unwrap();
        c.step_construction(15.0, w);
        assert_eq!(c.city(paris_id).unwrap().fort_level(), 1, "Bastion must not apply before finishing");

        // Capture cancels active Bastion construction.
        c.declare_war_all();
        c.armies.retain(|a| a.owner != 0);
        c.seed_army(w, 2, "Assault", (paris.lat, paris.lon));
        let enemy_snap = owned_snapshot(2, 1.0);
        c.resolve_captures(w, &enemy_snap, 6.0);
        let cap = c.city(paris_id).unwrap();
        assert_eq!(cap.owner, 2);
        assert!(cap.building_in_progress.is_none(), "Capture must cancel active upgrade construction");
    }

    #[test]
    fn railway_grows_outward_from_origin_accelerates_laid_prefix_and_delays_trade() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.polities[0].treasury = 1000.0;
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);

        let paris_id = c.cities.iter().find(|x| x.name == "Paris").unwrap().id;
        let lyon_id = c.cities.iter().find(|x| x.name == "Lyon").unwrap().id;
        let paris = c.city(paris_id).unwrap().clone();
        let lyon = c.city(lyon_id).unwrap().clone();

        // Start laying Railway from Paris -> Lyon.
        c.build_road(w, 0, SiteRef::City(paris_id), SiteRef::City(lyon_id), RoadTier::Rail).unwrap();
        assert_eq!(c.roads.len(), 1);
        assert!(!c.roads[0].is_complete());
        assert_eq!(c.roads[0].from, SiteRef::City(paris_id));
        // Day 0: neither end has rail speed yet, and overland trade is 0.
        assert_eq!(c.road_speed_at_for(w, 0, paris.lat, paris.lon), 1.0);
        assert_eq!(c.road_speed_at_for(w, 0, lyon.lat, lyon.lon), 1.0);
        c.on_snapshot(&snap);
        assert_eq!(c.polities[0].overland_trade_income, 0.0, "Unfinished railway must not earn overland trade");

        // Advance to ~45% progress: Paris end has 7.5x rail speed, Lyon end still 1.0x!
        let total_days = c.roads[0].build_total_days;
        c.step_construction(total_days * 0.45, w);
        assert!((c.roads[0].built_frac - 0.45).abs() < 0.05);
        assert!((c.road_speed_at_for(w, 0, paris.lat, paris.lon) - 7.5).abs() < 1e-4, "Origin side behind railhead should have rail speed");
        assert!((c.road_speed_at_for(w, 0, lyon.lat, lyon.lon) - 1.0).abs() < 1e-4, "Destination ahead of railhead must stay off-road");
        c.on_snapshot(&snap);
        assert_eq!(c.polities[0].overland_trade_income, 0.0, "Partial railway still earns no overland trade");

        // Save/load preserves partial rail progress and rasterizes only the built prefix.
        let json = serde_json::to_string(&c).unwrap();
        let mut loaded: Campaign = serde_json::from_str(&json).unwrap();
        loaded.restore_after_load(w);
        assert!((loaded.roads[0].built_frac - c.roads[0].built_frac).abs() < 1e-4);
        assert!((loaded.road_speed_at_for(w, 0, paris.lat, paris.lon) - 7.5).abs() < 1e-4);
        assert!((loaded.road_speed_at_for(w, 0, lyon.lat, lyon.lon) - 1.0).abs() < 1e-4);

        // Finish construction: Lyon now has 7.5x rail speed and overland trade activates!
        c.step_construction(total_days * 0.60, w);
        assert!(c.roads[0].is_complete());
        assert!((c.road_speed_at_for(w, 0, lyon.lat, lyon.lon) - 7.5).abs() < 1e-4);
        c.on_snapshot(&snap);
        assert!(c.polities[0].overland_trade_income > 0.2);
    }

    #[test]
    fn road_upgrade_keeps_highway_active_and_stalls_on_war_or_hostiles() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.polities[0].treasury = 1000.0;
        let snap = fake_snapshot(&c);
        c.on_snapshot(&snap);

        let lyon_id = c.cities.iter().find(|x| x.name == "Lyon").unwrap().id;
        let lyon = c.city(lyon_id).unwrap().clone();
        // Nearest peaceful neighbor city to Lyon.
        let neighbor = c
            .cities
            .iter()
            .filter(|x| x.owner != 0)
            .min_by(|a, b| {
                great_circle_km(lyon.lat, lyon.lon, a.lat, a.lon)
                    .total_cmp(&great_circle_km(lyon.lat, lyon.lon, b.lat, b.lon))
            })
            .unwrap()
            .clone();
        let nb_owner = neighbor.owner;

        // Pass reversed args (foreign -> own): build_road must still orient growth from own site outward!
        c.build_road(w, 0, SiteRef::City(neighbor.id), SiteRef::City(lyon_id), RoadTier::Road).unwrap();
        assert_eq!(c.roads[0].from, SiteRef::City(lyon_id), "Road must grow outward from builder's own site");
        c.step_construction(120.0, w);
        assert!(c.roads[0].is_complete());
        c.on_snapshot(&snap);
        let road_trade = c.polities[0].overland_trade_income;
        assert!(road_trade > 0.05);

        // Begin upgrading to Rail: underlying Stone Highway stays active at 2.0x + Road trade while Rail grows.
        c.build_road(w, 0, SiteRef::City(lyon_id), SiteRef::City(neighbor.id), RoadTier::Rail).unwrap();
        let upg_days = c.roads[0].build_total_days;
        c.step_construction(upg_days * 0.40, w);
        assert!((c.road_speed_at_for(w, 0, lyon.lat, lyon.lon) - 7.5).abs() < 1e-4, "Laid rail prefix gets 7.5x");
        assert!((c.road_speed_at_for(w, 0, neighbor.lat, neighbor.lon) - 2.0).abs() < 1e-4, "Ahead of railhead keeps 2.0x Stone Highway");
        c.on_snapshot(&snap);
        assert!(c.polities[0].overland_trade_income > 0.05, "Underlying Stone Highway continues earning trade during Rail upgrade");

        // Declaring war stalls further railhead progress without erasing the 40% already laid.
        let frac_at_war = c.roads[0].built_frac;
        c.set_relation_state(0, nb_owner, DipState::War, 0.0);
        c.step_construction(15.0, w);
        assert!(c.roads[0].build_stalled, "War with destination must stall railhead");
        assert!((c.roads[0].built_frac - frac_at_war).abs() < 1e-5, "Stalled railhead must not advance");
        assert!((c.road_speed_at_for(w, 0, lyon.lat, lyon.lon) - 7.5).abs() < 1e-4, "Laid prefix remains usable");

        // Cancelling the stalled Rail upgrade reverts cleanly back to a completed Stone Highway.
        let rid = c.roads[0].id;
        c.cancel_road_construction(w, 0, rid).unwrap();
        assert_eq!(c.roads.len(), 1);
        assert_eq!(c.roads[0].tier, RoadTier::Road);
        assert!(c.roads[0].is_complete());
        assert!((c.road_speed_at_for(w, 0, lyon.lat, lyon.lon) - 2.0).abs() < 1e-4);
    }

    #[test]
    fn observer_mode_preset_global_and_custom_starts() {
        let w = world();
        // 1. Preset theater: all AI, spectator sees full map, AIs keep symmetric fog.
        let mut c = Campaign::new_observer(w, Era::Napoleonic, "Europe & Med");
        assert!(c.is_observer());
        assert!(c.polities.len() >= 6);
        assert!(c.polities.iter().all(|p| !p.is_player));
        assert!(c.live_player().is_none());
        assert!(c.fog_enabled, "AIs keep symmetric fog of war");
        assert!(!c.fog_active(), "spectator sees the whole map with no fog overlay");
        let istanbul = c.cities.iter().find(|x| x.owner == 3 && x.is_capital).unwrap().clone();
        assert!(c.is_visible_to_player(istanbul.lat, istanbul.lon));
        let snap = FieldSnapshot::new();
        assert!(
            !c.polity_sees_point(&snap, 0, istanbul.lat, istanbul.lon),
            "AI France must still obey fog over distant Istanbul"
        );

        // Switching to a human realm and back works cleanly.
        c.set_player(3);
        assert!(!c.is_observer());
        assert_eq!(c.live_player(), Some(3));
        assert!(c.fog_active());
        c.set_observer();
        assert!(c.is_observer());
        assert!(c.live_player().is_none());
        assert!(!c.fog_active());

        // 2. Global 64 observer seeds all 64 AI realms immediately with no capital click required.
        let g64 = Campaign::new_observer(w, Era::Ancient, "Global 64");
        assert!(g64.is_observer());
        assert!(!g64.awaiting_capital);
        assert_eq!(g64.polities.len(), MAX_POLITIES);
        assert!(g64.polities.iter().all(|p| !p.is_player));

        // 3. Custom Start observer waits for a land click, then spawns all-AI realms.
        let mut custom = Campaign::new_observer(w, Era::Ancient, "Custom Start");
        assert!(custom.is_observer());
        assert!(custom.awaiting_capital);
        custom.found_custom_capital(w, 48.85_f32.to_radians(), 2.35_f32.to_radians()).unwrap();
        assert!(!custom.awaiting_capital);
        assert!(custom.polities.len() >= 5);
        assert!(custom.polities.iter().all(|p| !p.is_player));
    }

    #[test]
    fn observer_mode_victory_resign_and_legacy_save_detection() {
        let w = world();
        let mut c = Campaign::new_observer(w, Era::Napoleonic, "Europe & Med");
        let winner = 2;
        let winner_name = c.polities[winner].name.clone();
        // Eliminate every polity except `winner` by clearing their cities.
        c.cities.retain(|ci| ci.owner == winner);
        let snap = FieldSnapshot::new();
        c.tick(0.5, w, &snap);
        assert_eq!(c.outcome, Some(CampaignOutcome::Victory));
        assert!(
            c.game_over.as_deref().is_some_and(|m| m.contains(&winner_name)),
            "game_over must name the winning AI power: {:?}",
            c.game_over
        );

        // Resign in observer mode concludes cleanly without mentioning "Your realm".
        let mut c2 = Campaign::new_observer(w, Era::Ancient, "Europe & Med");
        c2.resign();
        assert_eq!(c2.resolved_outcome(), Some(CampaignOutcome::Resigned));
        assert!(c2.game_over.as_deref().is_some_and(|m| m.contains("Observation")));

        // Legacy all-AI saves (observer field defaulted to false) auto-detect observer mode on load.
        let mut legacy = Campaign::new(w, Era::Ancient, "Europe & Med");
        for p in &mut legacy.polities {
            p.is_player = false;
        }
        assert!(!legacy.observer);
        legacy.restore_after_load(w);
        assert!(legacy.is_observer());
    }

    #[test]
    fn coastal_city_auto_becomes_port_and_migrates_legacy_ports() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.polities[0].treasury = 1000.0;
        let snap = owned_snapshot(0, 1.0);

        // Inland Tours: no harbour, rejects harbour upgrades and fleets.
        let (in_la, in_lo) = deg(47.3, 0.7);
        let in_id = c.found_city(w, &snap, 0, in_la, in_lo).unwrap();
        c.step_construction(CITY_BUILD_DAYS, w);
        assert!(!c.city(in_id).unwrap().is_port());
        assert!(c.can_build_city_upgrade(0, in_id, CityBuilding::Drydock).is_err());

        // Coastal Saint-Nazaire: automatically attaches harbour, unlocks harbour upgrades & sea source.
        let (co_la, co_lo) = w.nearest_land_near(47.22_f32.to_radians(), (-2.1_f32).to_radians(), c.era, 2).unwrap();
        let co_id = c.found_city(w, &snap, 0, co_la, co_lo).unwrap();
        c.step_construction(CITY_BUILD_DAYS, w);
        assert!(c.city(co_id).unwrap().is_port());
        assert!(c.can_build_city_upgrade(0, co_id, CityBuilding::Drydock).is_ok());

        // Legacy JSON with a separate `ports` array migrates into coastal cities on restore_after_load.
        let mut v = serde_json::to_value(&c).unwrap();
        let (w_la, w_lo) = c.coastal_water_for(w, co_la, co_lo).unwrap();
        v["ports"] = serde_json::json!([{
            "id": 9999,
            "owner": 0,
            "name": "Legacy Quay",
            "land_lat": 43.12_f32.to_radians(),
            "land_lon": 6.10_f32.to_radians(),
            "water_lat": w_la,
            "water_lon": w_lo,
            "buildings": ["Drydock"]
        }]);
        let mut migrated: Campaign = serde_json::from_value(v).unwrap();
        migrated.restore_after_load(w);
        let q = migrated.cities.iter().find(|x| x.name == "Legacy Quay").expect("legacy port migrated to coastal city");
        assert!(q.is_port());
        assert!(q.has_building(CityBuilding::Drydock));
    }

    #[test]
    fn city_upgrade_queue_chains_prereqs_promotes_and_cascades_cancel() {
        let w = world();
        let mut c = Campaign::new(w, Era::Rail, "Europe & Med");
        c.polities[0].treasury = 500.0;
        c.polities[0].tech.unlocked.push(TechId::Artillery);
        let paris_id = c.cities.iter().find(|x| x.name == "Paris").unwrap().id;

        // Start Fortress, then queue Bastion (prerequisite chained) and Depot.
        c.build_city_upgrade(0, paris_id, CityBuilding::Fortress).unwrap();
        c.build_city_upgrade(0, paris_id, CityBuilding::Bastion).unwrap();
        c.build_city_upgrade(0, paris_id, CityBuilding::Depot).unwrap();
        assert_eq!(c.city(paris_id).unwrap().building_queue, vec![CityBuilding::Bastion, CityBuilding::Depot]);

        // Removing queued Depot refunds 100% of its cost.
        let before_unq = c.polities[0].treasury;
        c.cancel_queued_city_upgrade(0, paris_id, 1).unwrap();
        assert!((c.polities[0].treasury - (before_unq + c.upgrade_price(0, CityBuilding::Depot))).abs() < 0.01);
        assert_eq!(c.city(paris_id).unwrap().building_queue, vec![CityBuilding::Bastion]);

        // Cancelling active Fortress cascades to remove dependent queued Bastion with 100% refund + 50% remaining on Fortress.
        let before_canc = c.polities[0].treasury;
        c.cancel_city_upgrade(0, paris_id).unwrap();
        let exp = c.upgrade_price(0, CityBuilding::Fortress) * 0.5 + c.upgrade_price(0, CityBuilding::Bastion);
        assert!((c.polities[0].treasury - (before_canc + exp)).abs() < 1.0);
        assert!(c.city(paris_id).unwrap().building_in_progress.is_none());
        assert!(c.city(paris_id).unwrap().building_queue.is_empty());

        // Queue Fortress -> Bastion again and step construction: Bastion promotes automatically when Fortress finishes.
        c.polities[0].treasury = 500.0;
        c.build_city_upgrade(0, paris_id, CityBuilding::Fortress).unwrap();
        c.build_city_upgrade(0, paris_id, CityBuilding::Bastion).unwrap();
        c.step_construction(CityBuilding::Fortress.build_days() + 1.0, w);
        let p = c.city(paris_id).unwrap();
        assert!(p.has_building(CityBuilding::Fortress));
        assert_eq!(p.building_in_progress.as_ref().map(|x| x.item), Some(CityBuilding::Bastion));
        assert!(p.building_queue.is_empty());
        c.step_construction(CityBuilding::Bastion.build_days(), w);
        assert!(c.city(paris_id).unwrap().has_building(CityBuilding::Bastion));
    }

    #[test]
    fn continuous_army_mustering_supports_pause_early_deploy_and_cancel() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let snap = fake_snapshot(&c);
        c.polities[0].treasury = 500.0;
        let paris = city(&c, "Paris");

        // Starting muster requires at least ARMY_MUSTER_START_GOLD, charges no lump upfront fee, and starts at 0.0k men.
        let gold0 = c.polities[0].treasury;
        let aid = c.try_raise_army(w, &snap, 0, paris.lat, paris.lon).unwrap();
        assert!((c.polities[0].treasury - gold0).abs() < 0.01);
        assert_eq!(c.army(aid).unwrap().men_k, 0.0);
        assert!(c.army(aid).unwrap().is_mustering());

        // Stepping 6 days grows men continuously and spends gold proportionally.
        let basin0 = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        for _ in 0..6 {
            c.step_army_musters(1.0, &snap);
        }
        let mid_men = c.army(aid).unwrap().men_k;
        let mid_gold = c.polities[0].treasury;
        assert!(mid_men > 5.0 && mid_men < TARGET_ARMY_LEVY_K, "mid muster {mid_men:.2}k");
        assert!(mid_gold < gold0 - 10.0);

        // Pausing halts both manpower draw and gold spend.
        c.set_army_muster_paused(0, aid, true).unwrap();
        for _ in 0..5 {
            c.step_army_musters(1.0, &snap);
        }
        assert!((c.army(aid).unwrap().men_k - mid_men).abs() < 1e-4);
        assert!((c.polities[0].treasury - mid_gold).abs() < 1e-4);

        // Cancelling returns 100% of drawn men to the basin and refunds 50% of spent gold.
        let spent = c.army(aid).unwrap().muster.as_ref().unwrap().gold_spent;
        let gold_before_cancel = c.polities[0].treasury;
        c.cancel_army_muster(0, aid, &snap).unwrap();
        assert!(c.army(aid).is_none());
        let basin_after = c.basin_manpower(&snap, 0, paris.lat, paris.lon, LEVY_RADIUS_KM).available_k;
        assert!((basin_after - basin0).abs() < 0.1, "basin {basin0:.2} -> {basin_after:.2}");
        assert!((c.polities[0].treasury - (gold_before_cancel + (spent * 0.5).round())).abs() < 0.05);

        // Early deploy converts a partially mustered corps into an active field army.
        let aid2 = c.try_raise_army(w, &snap, 0, paris.lat, paris.lon).unwrap();
        for _ in 0..8 {
            c.step_army_musters(1.0, &snap);
        }
        let partial = c.army(aid2).unwrap().men_k;
        assert!(partial > 6.0 && partial < TARGET_ARMY_LEVY_K);
        c.deploy_mustering_army(0, aid2).unwrap();
        let a2 = c.army(aid2).unwrap();
        assert!(!a2.is_mustering());
        assert!((a2.men_k - partial).abs() < 1e-4);
        assert!((a2.target_men_k - TARGET_ARMY_LEVY_K).abs() < 1e-4);
    }

    #[test]
    fn ai_does_not_order_or_embark_mustering_armies() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let snap = fake_snapshot(&c);
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        let fr = c.polities.iter().position(|p| p.name == "France").unwrap();
        c.polities[brit].is_player = false;
        c.polities[brit].treasury = 500.0;
        c.fleets.clear();
        c.armies.clear();

        // Give Britain Brest (across the Channel) and threaten it with a French army,
        // while Britain begins mustering a brand-new 0.0k army at London (a coastal port).
        let london = city(&c, "London");
        let brest = {
            let p = c.cities.iter_mut().find(|p| p.name == "Brest").unwrap();
            p.owner = brit;
            p.siege = 0.5;
            p.clone()
        };
        c.seed_army(w, fr, "French Besieger", (brest.lat, brest.lon));

        let muster_id = c.try_raise_army(w, &snap, brit, london.lat, london.lon).unwrap();
        assert_eq!(c.army(muster_id).unwrap().men_k, 0.0);
        assert!(c.army(muster_id).unwrap().is_mustering());

        // 1. Direct AI order must refuse a mustering army.
        assert!(
            c.ai_order_army(w, &snap, muster_id, brest.lat, brest.lon).is_err(),
            "ai_order_army must not order a mustering army"
        );

        // 2. Full AI turn under active siege must NOT dispatch or embark the 0k mustering army.
        c.sim_days = 100.0;
        c.ai_act(w, &snap, brit);
        c.move_units(w, &snap, 2.0);
        let a = c.army(muster_id).unwrap();
        assert!(a.is_mustering(), "mustering army must remain mustering");
        assert!(a.waypoints.is_empty(), "AI must not give waypoints to a 0k mustering army");
        assert!(!a.embarked, "AI must not embark a 0k mustering army");

        // 3. Engage posture must not auto-latch a mustering army onto an adjacent enemy.
        c.seed_army(w, fr, "Channel Raider", (london.lat, london.lon));
        c.armies.iter_mut().find(|a| a.id == muster_id).unwrap().posture = UnitPosture::Engage;
        c.update_posture_engagements(w, &snap);
        assert_eq!(
            c.army(muster_id).unwrap().pursue,
            None,
            "mustering army must not auto-latch pursuit in Engage posture"
        );

        // 4. Legacy save recovery: an already-embarked 0k mustering army is cleaned up by step_army_musters.
        c.armies.iter_mut().find(|a| a.id == muster_id).unwrap().embarked = true;
        c.step_army_musters(1.0, &snap);
        assert!(
            c.army(muster_id).is_none(),
            "embarked 0k mustering ghost must be dropped by step_army_musters"
        );
    }

    #[test]
    fn unbridged_river_fording_slows_and_exposes_army_while_bridge_waives_it() {
        let w = world();
        let snap = FieldSnapshot::new();
        // Crossing the Danube north -> south near 20.5E (rank 5 river).
        let north = deg(45.10, 20.50);
        let south = deg(44.55, 20.50);
        let (rank, clat, clon) = w.river_crossing(north, south).expect("Danube crossing");
        assert_eq!(rank, 5);

        // 1. Unbridged crossing triggers fording_days, clears entrenchment, and slows movement.
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        c.cities.clear();
        c.roads.clear();
        c.rebuild_road_grid(w);
        c.armies.clear();
        c.seed_army(w, 0, "Danube Corps", north);
        let aid = c.armies.last().unwrap().id;
        c.armies.last_mut().unwrap().entrenchment = 0.8;
        c.armies.last_mut().unwrap().waypoints = vec![(south.0, south.1, false)];
        let mut max_ford = 0.0f32;
        for _ in 0..12 {
            c.move_units(w, &snap, 0.5);
            let a = c.army(aid).unwrap();
            max_ford = max_ford.max(a.fording_days);
            if a.fording_days > 0.0 {
                assert_eq!(a.entrenchment, 0.0, "fording must clear entrenchment");
                assert_eq!(a.fording_rank, 5);
            }
        }
        assert!(max_ford >= 2.0, "Ancient Danube ford should exceed 2 days, got {max_ford}");

        // 2. Tech progression (SupplyTrains + CombinedArms + Motorization) reduces fording time.
        let mut c_mod = Campaign::new(w, Era::Modern, "Europe & Med");
        c_mod.cities.clear();
        c_mod.roads.clear();
        c_mod.rebuild_road_grid(w);
        c_mod.armies.clear();
        c_mod.seed_army(w, 0, "Modern Corps", north);
        let aid_m = c_mod.armies.last().unwrap().id;
        c_mod.armies.last_mut().unwrap().waypoints = vec![(south.0, south.1, false)];
        let mut max_ford_mod = 0.0f32;
        for _ in 0..12 {
            c_mod.move_units(w, &snap, 0.5);
            max_ford_mod = max_ford_mod.max(c_mod.army(aid_m).unwrap().fording_days);
        }
        assert!(
            max_ford_mod > 0.5 && max_ford_mod < max_ford * 0.60,
            "Modern bridging ({max_ford_mod:.2}d) should be much faster than Ancient ({max_ford:.2}d)"
        );

        // 3. Friendly city at the crossing point provides a permanent bridge (no fording penalty).
        let mut c_city = Campaign::new(w, Era::Ancient, "Europe & Med");
        let mut bridge_city = c_city.cities[0].clone();
        bridge_city.owner = 0;
        bridge_city.lat = clat;
        bridge_city.lon = clon;
        c_city.cities = vec![bridge_city];
        c_city.roads.clear();
        c_city.rebuild_road_grid(w);
        c_city.armies.clear();
        c_city.seed_army(w, 0, "Bridged Corps", north);
        let aid_b = c_city.armies.last().unwrap().id;
        c_city.armies.last_mut().unwrap().waypoints = vec![(south.0, south.1, false)];
        for _ in 0..12 {
            c_city.move_units(w, &snap, 0.5);
            assert_eq!(c_city.army(aid_b).unwrap().fording_days, 0.0, "friendly city bridge should waive fording");
        }
    }

    #[test]
    fn river_combat_gives_far_bank_defense_and_punishes_fording_and_beachheads() {
        let w = world();
        let snap = FieldSnapshot::new();
        // Two corps within ARMY_ENGAGE_KM (130 km) across the Rhine (~48.6N, 7.45E vs 8.15E, ~52 km apart).
        let west = deg(48.60, 7.45);
        let east = deg(48.60, 8.15);
        assert!(w.river_crossing_rank(west, east) >= 4, "positions must straddle the Rhine");

        let run_duel = |west_fording: bool, west_beach: bool, same_bank: bool| -> (f32, f32, f32, f32) {
            let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
            c.cities.clear();
            c.armies.clear();
            c.fleets.clear();
            c.declare_war_all();
            let pos_a = if same_bank { deg(48.60, 7.10) } else { west };
            let pos_b = if same_bank { deg(48.60, 7.40) } else { east };
            c.seed_army(w, 0, "Attacker", pos_a);
            let ia = c.armies.last().unwrap().id;
            c.seed_army(w, 1, "Defender", pos_b);
            let ib = c.armies.last().unwrap().id;
            for a in &mut c.armies {
                a.men_k = 25.0;
                a.morale = 1.0;
                a.supply = SupplyStatus::Supplied(1.0);
                a.vel_km_per_day = 0.0;
            }
            if west_fording {
                let a = c.armies.iter_mut().find(|x| x.id == ia).unwrap();
                a.fording_days = 2.0;
                a.fording_rank = 4;
            }
            if west_beach {
                let a = c.armies.iter_mut().find(|x| x.id == ia).unwrap();
                a.landing_penalty_days = crate::pathfind::BEACH_LANDING_DAYS;
            }
            c.resolve_combat(w, &snap, 1.0, false);
            let a = c.army(ia).unwrap();
            let b = c.army(ib).unwrap();
            (25.0 - a.men_k, 25.0 - b.men_k, 1.0 - a.morale, a.combat_river_rank as f32)
        };

        // Open ground baseline (both stationary on west bank).
        let (open_la, open_lb, open_ma, open_rk) = run_duel(false, false, true);
        assert_eq!(open_rk, 0.0);
        assert!((open_la - open_lb).abs() < 0.25, "open duel should be nearly symmetric: {open_la} vs {open_lb}");

        // Stationary across the Rhine: both banks get river-line cover, reducing mutual carnage.
        let (riv_la, riv_lb, _, riv_rk) = run_duel(false, false, false);
        assert!(riv_rk >= 4.0);
        assert!(riv_lb < open_lb * 0.78, "far-bank river defense should sharply cut losses: {riv_lb} vs {open_lb}");
        assert!(riv_la < open_la * 0.78);

        // Caught fording across the Rhine: attacker suffers heavy losses & morale shock, deals far less fire.
        let (ford_la, ford_lb, ford_ma, _) = run_duel(true, false, false);
        assert!(
            ford_la > open_la * 1.35,
            "fording army must take far heavier damage ({ford_la:.2} vs open {open_la:.2})"
        );
        assert!(
            ford_lb < riv_lb * 0.75,
            "fording army must deal less damage ({ford_lb:.2} vs bank {riv_lb:.2})"
        );
        assert!(
            ford_ma > open_ma * 1.5,
            "fording army must suffer heavier morale shock ({ford_ma:.3} vs {open_ma:.3})"
        );

        // Open beach landing exposure parity (on same bank, no river needed).
        let (beach_la, beach_lb, _, _) = run_duel(false, true, true);
        assert!(beach_la > open_la * 1.35, "beachhead army takes extra damage ({beach_la:.2} vs {open_la:.2})");
        assert!(beach_lb < open_lb * 0.75, "beachhead army deals less fire ({beach_lb:.2} vs {open_lb:.2})");

        // Save/load round-trip preserves fording_days & fording_rank and defaults cleanly for legacy saves.
        let mut c = Campaign::new(w, Era::Ancient, "Europe & Med");
        c.armies[0].fording_days = 1.75;
        c.armies[0].fording_rank = 5;
        let json = serde_json::to_string(&c).unwrap();
        let back: Campaign = serde_json::from_str(&json).unwrap();
        assert!((back.armies[0].fording_days - 1.75).abs() < 1e-4);
        assert_eq!(back.armies[0].fording_rank, 5);
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        v["armies"][0].as_object_mut().unwrap().remove("fording_days");
        v["armies"][0].as_object_mut().unwrap().remove("fording_rank");
        let legacy: Campaign = serde_json::from_value(v).unwrap();
        assert_eq!(legacy.armies[0].fording_days, 0.0);
        assert_eq!(legacy.armies[0].fording_rank, 0);
    }

    #[test]
    fn siege_and_militia_require_same_river_bank_and_completed_ford() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        let milan_idx = c.cities.iter().position(|x| x.name == "Milan").expect("Milan present");
        let milan_owner = c.cities[milan_idx].owner;
        let milan_pos = (c.cities[milan_idx].lat, c.cities[milan_idx].lon);
        let attacker = (0..c.polities.len()).find(|&p| p != milan_owner).unwrap();
        c.set_relation_state(attacker, milan_owner, DipState::War, 0.0);
        c.armies.clear();
        let snap = fake_snapshot(&c);

        // Pick a land point south of the Po River within CAPTURE_KM of Milan.
        let south_bank = (44.95_f32.to_radians(), 9.19_f32.to_radians());
        let dist_km = great_circle_km(south_bank.0, south_bank.1, milan_pos.0, milan_pos.1);
        assert!(dist_km < CAPTURE_KM, "south bank point must be inside CAPTURE_KM ({dist_km:.1} km)");
        assert!(
            w.has_river_crossing_at_least(south_bank, milan_pos, 1),
            "south bank point must lie across the Po from Milan"
        );

        // 1. Army on the far bank of the Po cannot besiege Milan and does not take Milan's militia fire.
        let aid = c.next_id();
        c.armies.push(Army::new(aid, attacker, "South Bank Corps".into(), south_bank.0, south_bank.1, 25.0));
        c.resolve_combat(w, &snap, 2.0, false);
        c.resolve_captures(w, &snap, 2.0);
        assert_eq!(c.cities[milan_idx].siege, 0.0, "far-bank army must not advance siege");
        assert_eq!(c.cities[milan_idx].siege_by, None);
        assert!(
            (c.army(aid).unwrap().men_k - 25.0).abs() < 1e-4,
            "city militia must not fire across the river at a non-besieging army"
        );
        assert!(!c.army_reaches_site(w, c.army(aid).unwrap(), milan_pos.0, milan_pos.1));

        // 2. Army that just crossed onto Milan's bank but is still fording cannot besiege or take militia fire yet.
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            a.lat = milan_pos.0;
            a.lon = milan_pos.1;
            a.fording_days = 1.5;
            a.fording_rank = 3;
        }
        c.resolve_combat(w, &snap, 1.0, false);
        c.resolve_captures(w, &snap, 1.0);
        assert_eq!(c.cities[milan_idx].siege, 0.0, "army still fording must not advance siege");
        assert!(
            (c.army(aid).unwrap().men_k - 25.0).abs() < 1e-4,
            "city militia must not fire while army has not finished fording"
        );

        // 3. Once fording completes on Milan's bank, a defender parked across the Po cannot block the siege.
        {
            let a = c.armies.iter_mut().find(|a| a.id == aid).unwrap();
            a.fording_days = 0.0;
            a.fording_rank = 0;
        }
        let did = c.next_id();
        c.armies.push(Army::new(did, milan_owner, "Far-Bank Guard".into(), south_bank.0, south_bank.1, 25.0));
        c.resolve_captures(w, &snap, 1.0);
        assert!(
            c.cities[milan_idx].siege > 0.0 && c.cities[milan_idx].siege_by == Some(attacker),
            "same-bank attacker must besiege Milan; far-bank defender must not contest"
        );
        c.resolve_combat(w, &snap, 1.0, false);
        assert!(
            c.army(aid).unwrap().men_k < 25.0,
            "same-bank besieger must take city militia attrition"
        );

        // 4. Moving the defender onto Milan's bank properly contests and decays the siege.
        let before_siege = c.cities[milan_idx].siege;
        {
            let d = c.armies.iter_mut().find(|a| a.id == did).unwrap();
            d.lat = milan_pos.0;
            d.lon = milan_pos.1;
        }
        c.resolve_captures(w, &snap, 0.5);
        assert!(
            c.cities[milan_idx].siege < before_siege,
            "same-bank defender must contest and decay the siege"
        );
    }

    #[test]
    fn beachhead_naval_supply_requires_sea_control_and_can_be_interdicted() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let fr = c.polities.iter().position(|p| p.name == "France").unwrap();
        let eg = c.polities.iter().position(|p| p.name == "Egypt").unwrap();
        let alex = city(&c, "Alexandria");
        let alex_water = alex.water_pos().expect("Alexandria is a port");

        // Drop a French expeditionary corps on Alexandria (~2,700 km from Marseille, well inside
        // Napoleonic 3,200 km sea reach, far beyond 1,000 km land supply anchor).
        c.armies.clear();
        c.fleets.clear();
        c.seed_army(w, fr, "Armee d'Orient", (alex.lat, alex.lon));
        let aid = c.armies[0].id;
        c.armies[0].men_k = 18.0; // Below target_men_k so we can check beachhead reinforcement.

        // Helper to paint sea influence around Alexandria's offshore waters.
        let paint_sea = |snap: &mut FieldSnapshot, pid: usize, val: f32| {
            let (u, v) = crate::continuum::latlon_to_uv(alex_water.0, alex_water.1);
            let sx = ((u * SNAP_W as f32) as usize).min(SNAP_W - 1);
            let sy = ((v * SNAP_H as f32) as usize).min(SNAP_H - 1);
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let x = (sx as i32 + dx).rem_euclid(SNAP_W as i32) as usize;
                    let y = (sy as i32 + dy).clamp(0, SNAP_H as i32 - 1) as usize;
                    snap.sea[y * SNAP_W + x].set(pid, val);
                }
            }
        };

        // 1. Without sea control or fleet cover, the beachhead is CutOff.
        let mut snap = fake_snapshot(&c);
        paint_sea(&mut snap, eg, 0.8);
        c.update_supply(w, &snap, 0.5);
        assert_eq!(c.army(aid).unwrap().supply, SupplyStatus::CutOff);
        assert!(!c.army(aid).unwrap().sea_supplied);

        // 2. With French sea control + an offshore French squadron, the beachhead is Supplied by sea
        //    even against Egypt's passive harbour aura — and does not reinforce locally over the beach.
        paint_sea(&mut snap, fr, 0.9);
        c.seed_fleet(w, fr, "Med Squadron", alex_water);
        let fr_fid = c.fleets[0].id;
        c.update_supply(w, &snap, 0.5);
        let a = c.army(aid).unwrap();
        assert!(
            matches!(a.supply, SupplyStatus::Supplied(_)),
            "Covered coastal beachhead should be Supplied by sea, got {:?}",
            a.supply
        );
        assert!(a.sea_supplied, "Beachhead army should report sea_supplied");
        assert_eq!(a.reinforce_k_per_day, 0.0, "Open beachhead must not reinforce locally");

        // 3. Driving off the French squadron and parking an enemy fleet offshore cuts off the beachhead.
        c.fleets.retain(|f| f.id != fr_fid);
        c.seed_fleet(w, eg, "Alexandrian Fleet", alex_water);
        c.update_supply(w, &snap, 0.5);
        assert_eq!(
            c.army(aid).unwrap().supply,
            SupplyStatus::CutOff,
            "Hostile fleet off an uncovered beachhead must interdict supply"
        );

        // 4. Restore French fleet cover, then remove all French ports: no port tether -> CutOff.
        c.fleets.clear();
        c.seed_fleet(w, fr, "Med Squadron", alex_water);
        for ci in &mut c.cities {
            if ci.owner == fr {
                ci.harbour = None;
            }
        }
        c.update_supply(w, &snap, 0.5);
        assert_eq!(
            c.army(aid).unwrap().supply,
            SupplyStatus::CutOff,
            "Without any friendly port in the same ocean, sea supply must fail"
        );
    }

    #[test]
    fn broken_sea_supplied_island_beachhead_routs_instead_of_surrendering() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let fr = c.polities.iter().position(|p| p.name == "France").unwrap();
        let brit = c.polities.iter().position(|p| p.name == "Britain").unwrap();
        let portsmouth = city(&c, "Portsmouth");
        let pm_water = portsmouth.water_pos().expect("Portsmouth is a port");

        // Land a French corps on Britain (an island with no French cities) under French naval cover.
        c.armies.clear();
        c.fleets.clear();
        c.seed_army(w, fr, "Channel Expedition", (portsmouth.lat, portsmouth.lon));
        let fr_aid = c.armies[0].id;
        c.seed_army(w, brit, "Home Army", (portsmouth.lat, portsmouth.lon));
        c.seed_fleet(w, fr, "Channel Cover", pm_water);

        let mut snap = fake_snapshot(&c);
        let (u, v) = crate::continuum::latlon_to_uv(pm_water.0, pm_water.1);
        let sx = ((u * SNAP_W as f32) as usize).min(SNAP_W - 1);
        let sy = ((v * SNAP_H as f32) as usize).min(SNAP_H - 1);
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let x = (sx as i32 + dx).rem_euclid(SNAP_W as i32) as usize;
                let y = (sy as i32 + dy).clamp(0, SNAP_H as i32 - 1) as usize;
                snap.sea[y * SNAP_W + x].set(fr, 1.0);
            }
        }
        c.update_supply(w, &snap, 0.25);
        assert!(matches!(c.army(fr_aid).unwrap().supply, SupplyStatus::Supplied(_)));

        // Push French morale right to the breaking threshold and run a combat tick.
        c.armies.iter_mut().find(|a| a.id == fr_aid).unwrap().morale = 0.26;
        c.resolve_combat(w, &snap, 1.0, false);
        let a = c.army(fr_aid).expect("Sea-supplied beachhead army must rout rather than insta-surrender");
        assert!(a.is_routing(), "Broken beachhead army should enter routing state");
    }

    #[test]
    fn ai_fleet_covers_distant_friendly_beachhead() {
        let w = world();
        let mut c = Campaign::new(w, Era::Napoleonic, "Europe & Med");
        c.declare_war_all();
        let fr = c.polities.iter().position(|p| p.name == "France").unwrap();
        let alex = city(&c, "Alexandria");
        let alex_water = alex.water_pos().expect("Alexandria is a port");
        let marseille = c.port_cities().find(|p| p.owner == fr && p.name == "Marseille").unwrap().clone();
        let mars_water = marseille.water_pos().unwrap();

        c.armies.clear();
        c.fleets.clear();
        // Put a French corps on Alexandria (> 2,500 km from Marseille) with an idle fleet waiting off Marseille.
        c.seed_army(w, fr, "Alexandria Landing", (alex.lat, alex.lon));
        c.armies[0].supply = SupplyStatus::CutOff;
        c.seed_fleet(w, fr, "Toulon Squadron", mars_water);
        let fid = c.fleets[0].id;

        let snap = fake_snapshot(&c);
        c.ai_fleet_order(w, &snap, fr, None, 4);
        let f = c.fleet(fid).unwrap();
        assert!(!f.waypoints.is_empty(), "Idle AI fleet should sail to cover distant friendly beachhead");
        let dest = *f.waypoints.last().unwrap();
        assert!(
            great_circle_km(dest.0, dest.1, alex_water.0, alex_water.1) < 250.0,
            "AI fleet destination should be off Alexandria beachhead, got {:.0} km away",
            great_circle_km(dest.0, dest.1, alex_water.0, alex_water.1)
        );
    }

}
