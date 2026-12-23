//! Continuous land / sea / amphibious routing directly on the 1440x720
//! continuum raster.
//!
//! * 8-connected A* with antimeridian wrap in `x` and pole clamping in `y`.
//! * Step costs use the true spherical pixel metric (`cos(lat)` east-west).
//! * The heuristic is the chord distance between pixel centres times the
//!   cheapest possible per-km multiplier, which never overestimates the
//!   great-circle cost (chord <= arc), so routes are optimal.
//! * Unreachable queries are rejected up front with cached connected
//!   components ([`ContinuumWorld::land_component`]), and every search has a
//!   node-pop budget.
//! * Raw pixel chains are string-pulled (line of sight, never more expensive
//!   than the raw route) and then Chaikin-smoothed with a line-of-sight guard,
//!   so ribbons and unit motion are smooth instead of staircase-jagged.
//!
//! All public coordinates are `(lat_rad, lon_rad)`.

use crate::continuum::{
    base_fording_days, great_circle_km, latlon_to_unit, unit_to_latlon, ContinuumWorld, Era, EARTH_RADIUS_KM,
    RASTER_NEIGH, WATER_LAND,
};
use crate::tech::RoadSpeedProfile;
use std::cell::RefCell;
use std::f32::consts::PI;

/// Node pops allowed for an overland search.
pub const LAND_POP_BUDGET: usize = 160_000;
/// Node pops allowed for a sea search (oceans are big, steps are cheap).
pub const SEA_POP_BUDGET: usize = 650_000;

/// Days lost embarking an army at a port.
pub const EMBARK_DAYS: f32 = 1.0;
/// Days lost landing on an unimproved beach.
pub const BEACH_LANDING_DAYS: f32 = 3.0;
/// Days lost disembarking at a friendly port.
pub const PORT_LANDING_DAYS: f32 = 0.4;
/// Troop convoys sail slower than warships.
pub const CONVOY_SPEED_FACTOR: f32 = 0.75;

const RIVER_MIN_RANK: f32 = 0.45;
/// Effective km penalty per day of unbridged river fording (guides A* toward bridges & upstream reaches).
const RIVER_CROSS_KM_PER_DAY: f32 = 35.0;

#[inline]
fn unbridged_river_cost(rank: u8) -> f32 {
    base_fording_days(rank) * RIVER_CROSS_KM_PER_DAY
}

// ---------------------------------------------------------------------------
// Public route types
// ---------------------------------------------------------------------------

/// A land / sea / land route for an army. `waypoints` are `(lat, lon, is_sea)`;
/// `is_sea` marks points of the embarked convoy leg.
#[derive(Clone, Debug, Default)]
pub struct ArmyRoute {
    pub waypoints: Vec<(f32, f32, bool)>,
    pub land_km: f32,
    pub sea_km: f32,
    /// Estimated travel time in days (terrain-weighted).
    pub est_days: f32,
    pub amphibious: bool,
    /// Index into `friendly_ports` of the embarkation port (if any).
    pub embark_port: Option<usize>,
    /// Index into `friendly_ports` of the landing port (`None` = open beach).
    pub landing_port: Option<usize>,
}

impl ArmyRoute {
    pub fn lands_on_beach(&self) -> bool {
        self.amphibious && self.landing_port.is_none()
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Smoothed overland route, or `None` if the goal is on another landmass or
/// beyond the search budget.
pub fn find_land_path(world: &ContinuumWorld, era: Era, start: (f32, f32), goal: (f32, f32)) -> Option<Vec<(f32, f32)>> {
    find_land_path_with_roads(world, era, start, goal, None, RoadSpeedProfile::foot_base())
}

/// Smoothed overland route, discounting travel cost along constructed roads/railways
/// according to the polity's [`RoadSpeedProfile`].
pub fn find_land_path_with_roads(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    roads: Option<&[u8]>,
    road_profile: RoadSpeedProfile,
) -> Option<Vec<(f32, f32)>> {
    land_route(world, era, start, goal, roads, road_profile).map(|r| r.points)
}

/// Smoothed sea route between two (near-)water points plus its length in km.
pub fn find_sea_path(world: &ContinuumWorld, era: Era, start: (f32, f32), goal: (f32, f32)) -> Option<(Vec<(f32, f32)>, f32)> {
    sea_route(world, era, start, goal).map(|r| {
        let km = polyline_km(&r.points);
        (r.points, km)
    })
}

/// Like [`find_sea_path`], but aborts A* early once no sea route can possibly fit
/// within `max_km` (using an exact era-aware admissible cost upper bound).
pub fn find_sea_path_bounded(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    max_km: f32,
) -> Option<(Vec<(f32, f32)>, f32)> {
    if !max_km.is_finite() || max_km <= 0.0 {
        return None;
    }
    if great_circle_km(start.0, start.1, goal.0, goal.1) > max_km {
        return None;
    }
    sea_route_bounded(world, era, start, goal, Some(max_km)).and_then(|r| {
        let km = polyline_km(&r.points);
        (km <= max_km).then_some((r.points, km))
    })
}

/// True when the direct great-circle arc between `a` and `b` stays entirely on
/// navigable water (used for lag-free close-range naval intercept steering).
pub fn sea_arc_clear(world: &ContinuumWorld, era: Era, a: (f32, f32), b: (f32, f32)) -> bool {
    let ua = latlon_to_unit(a.0, a.1);
    let ub = latlon_to_unit(b.0, b.1);
    let km = ua.dot(ub).clamp(-1.0, 1.0).acos() * EARTH_RADIUS_KM;
    let n = ((km / 4.0).ceil() as usize).max(2);
    for k in 0..=n {
        let p = ua.lerp(ub, k as f32 / n as f32);
        let (lat, lon) = unit_to_latlon(p);
        let (x, y) = world.latlon_to_px(lat, lon);
        if !world.is_navigable_water_px(x, y, era) {
            return false;
        }
    }
    true
}

/// True when the direct great-circle arc between `a` and `b` stays on passable
/// land without crossing high mountain barriers or major rivers (letting A*
/// route around peaks, coastlines, and toward bridges when needed).
pub fn land_arc_clear(world: &ContinuumWorld, era: Era, a: (f32, f32), b: (f32, f32)) -> bool {
    if world.has_river_crossing_at_least(a, b, 5) {
        return false;
    }
    let ua = latlon_to_unit(a.0, a.1);
    let ub = latlon_to_unit(b.0, b.1);
    let km = ua.dot(ub).clamp(-1.0, 1.0).acos() * EARTH_RADIUS_KM;
    let n = ((km / 4.0).ceil() as usize).max(2);
    for k in 0..=n {
        let p = ua.lerp(ub, k as f32 / n as f32);
        let (lat, lon) = unit_to_latlon(p);
        let (x, y) = world.latlon_to_px(lat, lon);
        if !world.is_land_px(x, y, era) {
            return false;
        }
        if world.elev_m[world.idx(x, y)] > 1400.0 {
            return false;
        }
    }
    true
}

/// Best army route: direct overland march vs. land -> friendly port ->
/// convoy -> landing (friendly port or open beach) -> land.
///
/// `friendly_ports` entries are `(land_lat, land_lon, water_lat, water_lon)`.
/// If `start` lies at sea (an embarked army), the route starts with a sea leg.
pub fn find_army_route(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    friendly_ports: &[(f32, f32, f32, f32)],
) -> Option<ArmyRoute> {
    let p = era.params();
    find_army_route_with_roads(
        world,
        era,
        start,
        goal,
        friendly_ports,
        None,
        RoadSpeedProfile::foot_base(),
        p.army_speed_km_per_day,
        p.fleet_speed_km_per_day * CONVOY_SPEED_FACTOR,
    )
}

/// Road-aware, per-polity-speed army routing.
#[allow(clippy::too_many_arguments)]
pub fn find_army_route_with_roads(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    friendly_ports: &[(f32, f32, f32, f32)],
    roads: Option<&[u8]>,
    road_profile: RoadSpeedProfile,
    army_speed_km_per_day: f32,
    convoy_speed_km_per_day: f32,
) -> Option<ArmyRoute> {
    find_army_route_with_roads_and_bridges(
        world,
        era,
        start,
        goal,
        friendly_ports,
        roads,
        road_profile,
        &[],
        army_speed_km_per_day,
        convoy_speed_km_per_day,
    )
}

/// Road- and city-bridge-aware, per-polity-speed army routing.
#[allow(clippy::too_many_arguments)]
pub fn find_army_route_with_roads_and_bridges(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    friendly_ports: &[(f32, f32, f32, f32)],
    roads: Option<&[u8]>,
    road_profile: RoadSpeedProfile,
    bridge_px: &[(usize, usize)],
    army_speed_km_per_day: f32,
    convoy_speed_km_per_day: f32,
) -> Option<ArmyRoute> {
    let (best, land_only) = find_army_route_pair_bridged(
        world,
        era,
        start,
        goal,
        friendly_ports,
        roads,
        road_profile,
        bridge_px,
        army_speed_km_per_day,
        convoy_speed_km_per_day,
        1.0,
    );
    best.or(land_only)
}

/// Like [`find_army_route_with_roads`], but computes the direct overland march
/// at most once and returns `(best_overall, direct_land_only)`.
/// Amphibious candidates are pruned unless they can beat
/// `direct_land.est_days * amphib_threshold` (e.g. `0.70` for AI sea-avoidance).
#[allow(clippy::too_many_arguments)]
pub fn find_army_route_pair(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    friendly_ports: &[(f32, f32, f32, f32)],
    roads: Option<&[u8]>,
    road_profile: RoadSpeedProfile,
    army_speed_km_per_day: f32,
    convoy_speed_km_per_day: f32,
    amphib_threshold: f32,
) -> (Option<ArmyRoute>, Option<ArmyRoute>) {
    find_army_route_pair_bridged(
        world,
        era,
        start,
        goal,
        friendly_ports,
        roads,
        road_profile,
        &[],
        army_speed_km_per_day,
        convoy_speed_km_per_day,
        amphib_threshold,
    )
}

/// Like [`find_army_route_pair`], waiving unbridged river-crossing penalties near
/// `bridge_px` (friendly city bridgeheads) in addition to road/rail pixels.
#[allow(clippy::too_many_arguments)]
pub fn find_army_route_pair_bridged(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    friendly_ports: &[(f32, f32, f32, f32)],
    roads: Option<&[u8]>,
    road_profile: RoadSpeedProfile,
    bridge_px: &[(usize, usize)],
    army_speed_km_per_day: f32,
    convoy_speed_km_per_day: f32,
    amphib_threshold: f32,
) -> (Option<ArmyRoute>, Option<ArmyRoute>) {
    let army_speed = army_speed_km_per_day.max(1.0);
    let convoy_speed = convoy_speed_km_per_day.max(1.0);

    let (raw_gx, raw_gy) = world.latlon_to_px(goal.0, goal.1);
    let goal_land = if world.is_land_px(raw_gx, raw_gy, era) {
        goal
    } else {
        match world.nearest_land_near(goal.0, goal.1, era, 3) {
            Some(p) => p,
            None => return (None, None),
        }
    };
    let (gx, gy) = world.latlon_to_px(goal_land.0, goal_land.1);
    let goal_comp = world.land_component(gx, gy, era);

    let (sx, sy) = world.latlon_to_px(start.0, start.1);
    let start_on_land = world.is_land_px(sx, sy, era);
    let start_at_sea = !start_on_land && world.is_navigable_water_px(sx, sy, era);
    let start_land = if start_on_land {
        Some(start)
    } else if start_at_sea {
        None
    } else {
        world.nearest_land_near(start.0, start.1, era, 2)
    };

    let drop_leading = |mut r: ArmyRoute| -> ArmyRoute {
        if let Some(&(a, b, _)) = r.waypoints.first() {
            if great_circle_km(a, b, start.0, start.1) < 1.0 && r.waypoints.len() > 1 {
                r.waypoints.remove(0);
            }
        }
        r
    };

    // ---- 1. Direct overland march ----
    let mut land_only: Option<ArmyRoute> = None;
    let start_comp = start_land.map(|s| {
        let (x, y) = world.latlon_to_px(s.0, s.1);
        world.land_component(x, y, era)
    });
    if let Some(s) = start_land {
        if start_comp == Some(goal_comp) {
            if let Some(r) = land_route_bridged(world, era, s, goal_land, roads, road_profile, bridge_px) {
                land_only = Some(drop_leading(ArmyRoute {
                    waypoints: r.points.iter().map(|&(a, b)| (a, b, false)).collect(),
                    land_km: r.km,
                    sea_km: 0.0,
                    est_days: r.cost_km / army_speed,
                    amphibious: false,
                    embark_port: None,
                    landing_port: None,
                }));
            }
        }
    }

    if friendly_ports.is_empty() && !start_at_sea {
        return (None, land_only);
    }

    // Best amphibious candidate (pruned against `amphib_cap`).
    let mut best_amphib: Option<ArmyRoute> = None;
    let base_cap = land_only.as_ref().map_or(f32::INFINITY, |l| l.est_days * amphib_threshold);
    let mut cap = base_cap;

    // ---- 2. Amphibious ----
    let min_land_mult = if roads.is_some() {
        0.65 / road_profile.max_mult()
    } else {
        0.65
    };
    let max_post_speed = convoy_speed.max(army_speed / min_land_mult);

    // Embarkation options: (port index or None when already at sea, land leg, water start).
    let mut embarks: Vec<Embark> = Vec::new();
    if start_at_sea {
        embarks.push((None, None, start));
    } else if let (Some(s), Some(sc)) = (start_land, start_comp) {
        if EMBARK_DAYS + PORT_LANDING_DAYS < cap {
            let mut cands: Vec<(usize, f32)> = friendly_ports
                .iter()
                .enumerate()
                .filter(|(_, fp)| {
                    let (x, y) = world.latlon_to_px(fp.0, fp.1);
                    world.land_component(x, y, era) == sc
                })
                .map(|(i, fp)| (i, great_circle_km(s.0, s.1, fp.0, fp.1)))
                .collect();
            cands.sort_by(|a, b| a.1.total_cmp(&b.1));
            for &(i, d) in cands.iter().take(2) {
                let min_embark_lb = d * min_land_mult / army_speed + EMBARK_DAYS + PORT_LANDING_DAYS;
                if min_embark_lb >= cap {
                    break;
                }
                let fp = friendly_ports[i];
                let port_to_goal_lb = great_circle_km(fp.0, fp.1, goal_land.0, goal_land.1) / max_post_speed;
                if min_embark_lb + port_to_goal_lb >= cap {
                    continue;
                }
                let leg = if d < 30.0 {
                    Some(RasterRoute::trivial(s, (fp.0, fp.1)))
                } else {
                    land_route_bridged(world, era, s, (fp.0, fp.1), roads, road_profile, bridge_px)
                };
                if let Some(leg) = leg {
                    let leg_lb = leg.cost_km / army_speed + EMBARK_DAYS + PORT_LANDING_DAYS + port_to_goal_lb;
                    if leg_lb < cap {
                        embarks.push((Some(i), Some(leg), (fp.2, fp.3)));
                    }
                }
            }
        }
    }

    if !embarks.is_empty() {
        let min_embark_days = embarks
            .iter()
            .map(|(_, leg, _)| leg.as_ref().map_or(0.0, |l| l.cost_km / army_speed + EMBARK_DAYS))
            .fold(f32::INFINITY, f32::min);
        let mut landings: Vec<Landing> = Vec::new();
        let mut port_cands: Vec<(usize, f32)> = friendly_ports
            .iter()
            .enumerate()
            .filter(|(_, fp)| {
                let (x, y) = world.latlon_to_px(fp.0, fp.1);
                world.land_component(x, y, era) == goal_comp
            })
            .map(|(i, fp)| (i, great_circle_km(goal_land.0, goal_land.1, fp.0, fp.1)))
            .filter(|&(_, d)| d < 700.0)
            .collect();
        port_cands.sort_by(|a, b| a.1.total_cmp(&b.1));
        if let Some(&(i, _)) = port_cands.first() {
            let fp = friendly_ports[i];
            landings.push((Some(i), (fp.2, fp.3), (fp.0, fp.1)));
        }
        if min_embark_days + BEACH_LANDING_DAYS < cap {
            if let Some(beach) = find_beach(world, era, goal_land, goal_comp) {
                landings.push((None, beach.0, beach.1));
            }
        }

        for (ei, land_leg, water_start) in &embarks {
            let embark_days = land_leg
                .as_ref()
                .map_or(0.0, |leg| leg.cost_km / army_speed + EMBARK_DAYS);
            for (li, water_end, shore) in &landings {
                if ei.is_some() && ei == li {
                    continue;
                }
                let land_pen = if li.is_some() { PORT_LANDING_DAYS } else { BEACH_LANDING_DAYS };
                let sea_chord_km = great_circle_km(water_start.0, water_start.1, water_end.0, water_end.1);
                let shore_km = great_circle_km(shore.0, shore.1, goal_land.0, goal_land.1);
                let lb_before_sea = embark_days + land_pen + sea_chord_km / convoy_speed + shore_km * min_land_mult / army_speed;
                if lb_before_sea >= cap {
                    continue;
                }
                let max_sea_km = if cap.is_finite() {
                    let rem_days = cap - embark_days - land_pen - shore_km * min_land_mult / army_speed;
                    if rem_days <= 0.0 {
                        continue;
                    }
                    Some(rem_days * convoy_speed)
                } else {
                    None
                };
                let Some(sea) = sea_route_bounded(world, era, *water_start, *water_end, max_sea_km) else {
                    continue;
                };
                let sea_km = sea.km;
                let lb_after_sea = embark_days + land_pen + sea_km / convoy_speed + shore_km * min_land_mult / army_speed;
                if lb_after_sea >= cap {
                    continue;
                }
                let landing_leg = if shore_km < 30.0 {
                    Some(RasterRoute::trivial(*shore, goal_land))
                } else {
                    land_route_bridged(world, era, *shore, goal_land, roads, road_profile, bridge_px)
                };
                let Some(landing_leg) = landing_leg else {
                    continue;
                };
                let mut wps: Vec<(f32, f32, bool)> = Vec::new();
                let mut land_km = landing_leg.km;
                let mut days = sea_km / convoy_speed + landing_leg.cost_km / army_speed;
                if let Some(leg) = land_leg {
                    wps.extend(leg.points.iter().map(|&(a, b)| (a, b, false)));
                    land_km += leg.km;
                    days += leg.cost_km / army_speed + EMBARK_DAYS;
                }
                wps.extend(sea.points.iter().map(|&(a, b)| (a, b, true)));
                wps.extend(landing_leg.points.iter().map(|&(a, b)| (a, b, false)));
                days += land_pen;
                if days < cap {
                    cap = days;
                    best_amphib = Some(drop_leading(ArmyRoute {
                        waypoints: wps,
                        land_km,
                        sea_km,
                        est_days: days,
                        amphibious: true,
                        embark_port: *ei,
                        landing_port: *li,
                    }));
                }
            }
        }
    }

    (best_amphib, land_only)
}

/// Total great-circle length of a `(lat, lon)` polyline in km.
pub fn polyline_km(points: &[(f32, f32)]) -> f32 {
    points
        .windows(2)
        .map(|w| great_circle_km(w[0].0, w[0].1, w[1].0, w[1].1))
        .sum()
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

/// Embarkation option: (friendly port index or `None` when already at sea,
/// land leg to the port, sea start point).
type Embark = (Option<usize>, Option<RasterRoute>, (f32, f32));
/// Landing option: (friendly port index or `None` for a beach, sea end point, shore point).
type Landing = (Option<usize>, (f32, f32), (f32, f32));
/// Landing beach: (coastal water point, adjacent shore point).
type BeachSite = ((f32, f32), (f32, f32));
/// Raw A* result: pixel chain and cumulative cost per pixel.
type RawPath = (Vec<(usize, usize)>, Vec<f32>);

#[derive(Clone, Debug)]
struct RasterRoute {
    points: Vec<(f32, f32)>,
    /// Terrain-weighted cost in "effective km".
    cost_km: f32,
    km: f32,
}

impl RasterRoute {
    fn trivial(a: (f32, f32), b: (f32, f32)) -> Self {
        let km = great_circle_km(a.0, a.1, b.0, b.1);
        Self {
            points: vec![a, b],
            cost_km: km,
            km,
        }
    }
}

/// Coastal water near `goal` reachable by sea and its adjacent shore pixel on
/// the goal's landmass: `(water, shore)`.
fn find_beach(world: &ContinuumWorld, era: Era, goal: (f32, f32), goal_comp: u32) -> Option<BeachSite> {
    let (gx, gy) = world.latlon_to_px(goal.0, goal.1);
    // (distance to goal, (water, shore))
    let mut best: Option<(f32, BeachSite)> = None;
    let r = 18i32;
    for dy in -r..=r {
        let y = gy as i32 + dy;
        if y < 0 || y >= world.height as i32 {
            continue;
        }
        for dx in -r..=r {
            let (x, y) = world.wrap_px(gx as i32 + dx, y);
            if !world.is_land_px(x, y, era) || world.land_component(x, y, era) != goal_comp {
                continue;
            }
            // A shore pixel: some 8-neighbour is navigable water.
            let mut water = None;
            'n: for ny in -1i32..=1 {
                for nx in -1i32..=1 {
                    let (wx, wy) = world.wrap_px(x as i32 + nx, y as i32 + ny);
                    if world.is_navigable_water_px(wx, wy, era) {
                        water = Some((wx, wy));
                        break 'n;
                    }
                }
            }
            let Some((wx, wy)) = water else { continue };
            let shore = world.px_to_latlon(x, y);
            let d = great_circle_km(shore.0, shore.1, goal.0, goal.1);
            if best.as_ref().map_or(true, |b| d < b.0) {
                best = Some((d, (world.px_to_latlon(wx, wy), shore)));
            }
        }
    }
    best.map(|(_, site)| site)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Land,
    Sea,
}

/// Precomputed spherical tables for one raster.
struct Metric {
    w: usize,
    h: usize,
    px_km: f32,
    /// East-west pixel length per row.
    ew_km: Vec<f32>,
    /// Diagonal pixel length between row `y` and `y + 1`.
    diag_km: Vec<f32>,
    row_cos: Vec<f32>,
    row_sin: Vec<f32>,
    col_cos: Vec<f32>,
    col_sin: Vec<f32>,
}

impl Metric {
    fn new(w: usize, h: usize) -> Self {
        let px_km = EARTH_RADIUS_KM * PI / h as f32;
        let mut ew_km = Vec::with_capacity(h);
        let mut row_cos = Vec::with_capacity(h);
        let mut row_sin = Vec::with_capacity(h);
        for y in 0..h {
            let lat = PI * 0.5 - (y as f32 + 0.5) / h as f32 * PI;
            ew_km.push(EARTH_RADIUS_KM * 2.0 * PI / w as f32 * lat.cos().max(0.01));
            row_cos.push(lat.cos());
            row_sin.push(lat.sin());
        }
        let mut diag_km = Vec::with_capacity(h);
        for y in 0..h {
            let y1 = (y + 1).min(h - 1);
            let ew = 0.5 * (ew_km[y] + ew_km[y1]);
            diag_km.push((ew * ew + px_km * px_km).sqrt());
        }
        let mut col_cos = Vec::with_capacity(w);
        let mut col_sin = Vec::with_capacity(w);
        for x in 0..w {
            let lon = (x as f32 + 0.5) / w as f32 * 2.0 * PI - PI;
            col_cos.push(lon.cos());
            col_sin.push(lon.sin());
        }
        Self {
            w,
            h,
            px_km,
            ew_km,
            diag_km,
            row_cos,
            row_sin,
            col_cos,
            col_sin,
        }
    }

    #[inline]
    fn unit(&self, x: usize, y: usize) -> [f32; 3] {
        let c = self.row_cos[y];
        [c * self.col_sin[x], self.row_sin[y], c * self.col_cos[x]]
    }

    /// Chord length in km (always <= great-circle distance).
    #[inline]
    fn chord_km(&self, a: [f32; 3], b: [f32; 3]) -> f32 {
        let d0 = a[0] - b[0];
        let d1 = a[1] - b[1];
        let d2 = a[2] - b[2];
        (d0 * d0 + d1 * d1 + d2 * d2).sqrt() * EARTH_RADIUS_KM
    }

    #[inline]
    fn step_km(&self, y0: usize, y1: usize, dx: i32, dy: i32) -> f32 {
        if dy == 0 {
            self.ew_km[y0]
        } else if dx == 0 {
            self.px_km
        } else {
            self.diag_km[y0.min(y1)]
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Cache-friendly 4-ary min-heap on finite `f` values (faster than std binary heap).
#[derive(Default)]
struct MinHeap4 {
    data: Vec<HeapItem>,
}

impl MinHeap4 {
    fn with_capacity(cap: usize) -> Self {
        Self { data: Vec::with_capacity(cap) }
    }

    #[inline]
    fn clear(&mut self) {
        self.data.clear();
    }

    #[inline]
    fn push(&mut self, item: HeapItem) {
        let mut i = self.data.len();
        self.data.push(item);
        while i > 0 {
            let p = (i - 1) >> 2;
            if item.f < self.data[p].f {
                self.data[i] = self.data[p];
                i = p;
            } else {
                break;
            }
        }
        self.data[i] = item;
    }

    #[inline]
    fn pop(&mut self) -> Option<HeapItem> {
        let len = self.data.len();
        if len == 0 {
            return None;
        }
        let top = self.data[0];
        let last = self.data.pop().unwrap();
        let n = len - 1;
        if n > 0 {
            let mut i = 0usize;
            loop {
                let c0 = (i << 2) + 1;
                if c0 >= n {
                    break;
                }
                let end = (c0 + 4).min(n);
                let mut best = c0;
                let mut best_f = self.data[c0].f;
                let mut c = c0 + 1;
                while c < end {
                    let cf = self.data[c].f;
                    if cf < best_f {
                        best_f = cf;
                        best = c;
                    }
                    c += 1;
                }
                if best_f < last.f {
                    self.data[i] = self.data[best];
                    i = best;
                } else {
                    break;
                }
            }
            self.data[i] = last;
        }
        Some(top)
    }
}

#[derive(Default)]
struct Scratch {
    metric: Option<Metric>,
    gen: u32,
    stamp: Vec<u32>,
    closed: Vec<u32>,
    g: Vec<f32>,
    parent: Vec<u32>,
    heap: MinHeap4,
    /// L2-resident bitset (`w * h` bits, ~130 KB) of 3×3 city-bridge pixels for O(1) lookup.
    bridge_bits: Vec<u64>,
    /// Reusable crossing scratch buffer for `segment_cost` (avoids per-chord Vec allocations).
    river_hits: Vec<(f32, u8, f32, f32)>,
}

impl Scratch {
    fn prepare(&mut self, w: usize, h: usize) {
        if self.metric.as_ref().map_or(true, |m| m.w != w || m.h != h) {
            self.metric = Some(Metric::new(w, h));
            self.stamp = vec![0; w * h];
            self.closed = vec![0; w * h];
            self.g = vec![0.0; w * h];
            self.parent = vec![0; w * h];
            self.heap = MinHeap4::with_capacity(8192);
            self.bridge_bits = vec![0u64; (w * h + 63) / 64];
            self.gen = 0;
        } else {
            self.heap.clear();
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.stamp.fill(0);
            self.closed.fill(0);
            self.gen = 1;
        }
    }

    fn stamp_bridges(&mut self, w: usize, h: usize, bridge_px: &[(usize, usize)]) {
        let h_i32 = h as i32;
        let w_m1 = w - 1;
        for &(bx, by) in bridge_px {
            let y0 = (by as i32 - 1).max(0) as usize;
            let y1 = (by as i32 + 1).min(h_i32 - 1) as usize;
            let xs = [
                if bx == 0 { w_m1 } else { bx - 1 },
                bx,
                if bx == w_m1 { 0 } else { bx + 1 },
            ];
            for y in y0..=y1 {
                let row = y * w;
                for &x in &xs {
                    let idx = row + x;
                    self.bridge_bits[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
    }

    fn clear_bridges(&mut self, w: usize, h: usize, bridge_px: &[(usize, usize)]) {
        let h_i32 = h as i32;
        let w_m1 = w - 1;
        for &(bx, by) in bridge_px {
            let y0 = (by as i32 - 1).max(0) as usize;
            let y1 = (by as i32 + 1).min(h_i32 - 1) as usize;
            let xs = [
                if bx == 0 { w_m1 } else { bx - 1 },
                bx,
                if bx == w_m1 { 0 } else { bx + 1 },
            ];
            for y in y0..=y1 {
                let row = y * w;
                for &x in &xs {
                    let idx = row + x;
                    self.bridge_bits[idx >> 6] = 0;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct HeapItem {
    f: f32,
    node: u32,
}

/// Per-pixel cost model for one mode / era, backed by precomputed static tables.
struct CostModel<'a> {
    world: &'a ContinuumWorld,
    mode: Mode,
    /// Precomputed base multiplier per pixel (`0.0` = impassable).
    base_mult: &'a [f32],
    roads: Option<&'a [u8]>,
    road_profile: RoadSpeedProfile,
    /// Precomputed 8-neighbor cross-river rank per land pixel (`None` for Sea).
    river_edges: Option<&'a [u32]>,
    /// Pre-stamped 3×3 friendly city-bridge bitset (`None` when sea or no bridges).
    bridge_bits: Option<&'a [u64]>,
}

impl<'a> CostModel<'a> {
    fn new(
        world: &'a ContinuumWorld,
        era: Era,
        mode: Mode,
        roads: Option<&'a [u8]>,
        road_profile: RoadSpeedProfile,
        bridge_bits: Option<&'a [u64]>,
    ) -> Self {
        let base_mult = match mode {
            Mode::Land => world.land_base_mult_table(era),
            Mode::Sea => world.sea_mult_table(era),
        };
        let river_edges = (mode == Mode::Land).then(|| world.river_edge_cross_table());
        Self {
            world,
            mode,
            base_mult,
            roads,
            road_profile,
            river_edges,
            bridge_bits,
        }
    }

    #[inline]
    fn near_city_bridge_idx(&self, idx: usize) -> bool {
        self.bridge_bits
            .is_some_and(|bits| ((bits[idx >> 6] >> (idx & 63)) & 1) != 0)
    }

    #[inline]
    fn is_bridged_edge(&self, ni: usize, nn: usize) -> bool {
        if let Some(r) = self.roads {
            if r[ni] != 0 && r[nn] != 0 {
                return true;
            }
        }
        if let Some(bits) = self.bridge_bits {
            if ((bits[ni >> 6] >> (ni & 63)) & 1) != 0 || ((bits[nn >> 6] >> (nn & 63)) & 1) != 0 {
                return true;
            }
        }
        false
    }

    #[inline]
    fn is_bridged_point(&self, lat: f32, lon: f32) -> bool {
        let (x, y) = self.world.latlon_to_px(lat, lon);
        let w = self.world.width;
        let idx = y * w + x;
        if let Some(r) = self.roads {
            let h = self.world.height;
            if r[idx] != 0 {
                return true;
            }
            // Roads rasterize onto 0.25° pixels; check 4-neighbors so a river line falling
            // cleanly on a pixel edge between two road pixels still registers as bridged.
            for &(dx, dy) in &RASTER_NEIGH[..4] {
                let ny = y as i32 + dy;
                if ny < 0 || ny >= h as i32 {
                    continue;
                }
                let nx = (x as i32 + dx).rem_euclid(w as i32) as usize;
                if r[ny as usize * w + nx] != 0 {
                    return true;
                }
            }
        }
        self.near_city_bridge_idx(idx)
    }

    /// Cheapest possible per-km multiplier (exact lower bound).
    fn min_mult(&self) -> f32 {
        match self.mode {
            Mode::Land => {
                if self.roads.is_some() {
                    0.65 / self.road_profile.max_mult()
                } else {
                    0.65
                }
            }
            Mode::Sea => 1.0,
        }
    }

    /// Heuristic multiplier for A*'s `f = g + h`. For railways (`max_mult` up to 7.5x),
    /// clamping the divisor at `2.0` prevents off-rail searches from degenerating into
    /// radial Dijkstra while staying 4x-11x below wilderness terrain so routes still
    /// pull strongly onto nearby rail corridors.
    fn heuristic_mult(&self) -> f32 {
        match self.mode {
            Mode::Land => {
                if self.roads.is_some() {
                    0.65 / self.road_profile.max_mult().min(2.0)
                } else {
                    0.65
                }
            }
            Mode::Sea => 1.0,
        }
    }

    #[inline]
    fn passable_idx(&self, i: usize) -> bool {
        self.base_mult[i] > 0.0
    }

    #[inline]
    fn river(&self, i: usize) -> f32 {
        let r = self.world.river_rank[i] as f32 * (1.0 / 255.0);
        ((r - RIVER_MIN_RANK) * (1.0 / (0.95 - RIVER_MIN_RANK))).clamp(0.0, 1.0)
    }

    #[inline]
    fn px_mult_idx(&self, i: usize) -> f32 {
        if self.mode == Mode::Land {
            if let Some(roads) = self.roads {
                let road_byte = roads[i];
                if road_byte != 0 {
                    let mut cond = match self.world.water_class[i] {
                        WATER_LAND => self.world.land_cond[i] as f32 * (1.0 / 255.0),
                        _ => 0.55,
                    };
                    let (road_mult, min_cond) = self.road_profile.for_byte(road_byte);
                    cond = cond.max(min_cond);
                    let base = 1.0 / cond.max(0.06);
                    return (base * (1.0 - 0.35 * self.river(i))) / road_mult;
                }
            }
        }
        self.base_mult[i]
    }
}

const NEIGH: [(i32, i32); 8] = RASTER_NEIGH;

/// Raw A*; returns the pixel chain from start to goal (inclusive) and the
/// cumulative cost at each pixel. If `max_f` is `Some(cap)`, aborts as soon as
/// the minimum `f` in the open set exceeds `cap`.
#[allow(clippy::too_many_arguments)]
fn astar_with_scratch(
    model: &CostModel,
    m: &Metric,
    gen: u32,
    stamp: &mut [u32],
    closed: &mut [u32],
    g_arr: &mut [f32],
    parent: &mut [u32],
    heap: &mut MinHeap4,
    start: (usize, usize),
    goal: (usize, usize),
    budget: usize,
    max_f: Option<f32>,
) -> Option<RawPath> {
    let world = model.world;
    let (w, h) = (world.width, world.height);
    let base_mult = model.base_mult;
    let elev_m = &world.elev_m;
    let is_land = model.mode == Mode::Land;
    let roads = if is_land { model.roads } else { None };
    let road_profile = model.road_profile;
    let river_edges = model.river_edges;

    let hmul = if max_f.is_some() {
        model.min_mult()
    } else {
        model.heuristic_mult()
    };
    let goal_u = m.unit(goal.0, goal.1);
    let si = (start.1 * w + start.0) as u32;
    let gi = (goal.1 * w + goal.0) as u32;

    stamp[si as usize] = gen;
    g_arr[si as usize] = 0.0;
    parent[si as usize] = si;
    heap.push(HeapItem {
        f: m.chord_km(m.unit(start.0, start.1), goal_u) * hmul,
        node: si,
    });
    let mut pops = 0usize;
    let mut found = false;

    let h_i32 = h as i32;
    let w_m1 = w - 1;

    let f_cap = max_f.unwrap_or(f32::INFINITY);
    while let Some(HeapItem { f, node }) = heap.pop() {
        if f > f_cap {
            break;
        }
        let ni = node as usize;
        if closed[ni] == gen {
            continue;
        }
        closed[ni] = gen;
        if node == gi {
            found = true;
            break;
        }
        pops += 1;
        if pops > budget {
            break;
        }
        let y = ni / w;
        let x = ni - y * w;
        let g0 = g_arr[ni];
        let m0 = model.px_mult_idx(ni);
        let e0 = if is_land { elev_m[ni].max(0.0) } else { 0.0 };
        let rb0 = roads.map_or(0, |r| r[ni]);
        let re = river_edges.map_or(0, |t| t[ni]);

        for (dir, &(dx, dy)) in NEIGH.iter().enumerate() {
            let ny_i = y as i32 + dy;
            if ny_i < 0 || ny_i >= h_i32 {
                continue;
            }
            let nx = if dx == -1 {
                if x == 0 { w_m1 } else { x - 1 }
            } else if dx == 1 {
                if x == w_m1 { 0 } else { x + 1 }
            } else {
                x
            };
            let ny = ny_i as usize;
            let nn = ny * w + nx;
            if closed[nn] == gen {
                continue;
            }
            let bm1 = base_mult[nn];
            if bm1 <= 0.0 {
                continue;
            }
            let km = m.step_km(y, ny, dx, dy);
            let m1 = if let Some(r) = roads {
                if r[nn] != 0 {
                    model.px_mult_idx(nn)
                } else {
                    bm1
                }
            } else {
                bm1
            };
            let mut step_c = km * 0.5 * (m0 + m1);
            if is_land {
                let e1 = elev_m[nn].max(0.0);
                let climb = e1 - e0;
                if climb != 0.0 {
                    let grade_cost = if climb > 0.0 { climb * (1.0 / 40.0) } else { (-climb) * (1.0 / 160.0) };
                    if let Some(r) = roads {
                        let rb = rb0.min(r[nn]);
                        if rb != 0 {
                            step_c += grade_cost / road_profile.for_byte(rb).0;
                        } else {
                            step_c += grade_cost;
                        }
                    } else {
                        step_c += grade_cost;
                    }
                }
                if re != 0 {
                    let cr = ((re >> (dir * 3)) & 7) as u8;
                    if cr > 0 && !model.is_bridged_edge(ni, nn) {
                        step_c += unbridged_river_cost(cr);
                    }
                }
            }
            let g1 = g0 + step_c;
            if stamp[nn] != gen || g1 < g_arr[nn] {
                let f = g1 + m.chord_km(m.unit(nx, ny), goal_u) * hmul;
                if f <= f_cap {
                    stamp[nn] = gen;
                    g_arr[nn] = g1;
                    parent[nn] = node;
                    heap.push(HeapItem { f, node: nn as u32 });
                }
            }
        }
    }
    if !found {
        return None;
    }
    let mut chain = Vec::new();
    let mut cost = Vec::new();
    let mut cur = gi;
    loop {
        let c = cur as usize;
        chain.push((c % w, c / w));
        cost.push(g_arr[c]);
        if cur == si {
            break;
        }
        cur = parent[c];
    }
    chain.reverse();
    cost.reverse();
    Some((chain, cost))
}

/// Fast `asin` approximation on `[-1, 1]` (Abramowitz & Stegun 4.4.46, max err < 2e-7 rad).
#[inline]
fn fast_asin(x: f32) -> f32 {
    let ax = x.abs().min(1.0);
    let r = (1.0 - ax).sqrt();
    let p = 1.5707963
        + ax * (-0.2145988
            + ax * (0.0889790
                + ax * (-0.0501743
                    + ax * (0.0308919 + ax * (-0.0170881 + ax * (0.0066701 - 0.0012625 * ax))))));
    let out = std::f32::consts::FRAC_PI_2 - r * p;
    out.copysign(x)
}

/// Fast `atan2(y, x)` approximation (max err < 2e-6 rad, < 0.0005 px on 1440x720).
#[inline]
fn fast_atan2(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let a = ax.min(ay) / ax.max(ay).max(1e-30);
    let s = a * a;
    let mut r = a
        * (0.99997726
            + s * (-0.33262347
                + s * (0.19354346 + s * (-0.11643287 + s * (0.05265332 - 0.01172120 * s)))));
    if ay > ax {
        r = std::f32::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        -r
    } else {
        r
    }
}

/// Fast unit-vector-to-pixel conversion (avoids libm `asinf`, `atan2f`, `fmodf`).
#[inline]
fn vec3_to_px(p: glam::Vec3, w: usize, h: usize) -> (usize, usize) {
    let len_sq = p.length_squared();
    let inv_len = if len_sq > 0.0 { len_sq.sqrt().recip() } else { 0.0 };
    let lat = fast_asin((p.y * inv_len).clamp(-1.0, 1.0));
    let lon = fast_atan2(p.x, p.z);
    let raw_u = (lon + PI) * (1.0 / std::f32::consts::TAU);
    let u = raw_u - raw_u.floor();
    let v = ((std::f32::consts::FRAC_PI_2 - lat) * (1.0 / PI)).clamp(0.0, 1.0);
    let x = ((u * w as f32) as usize).min(w - 1);
    let y = ((v * h as f32) as usize).min(h - 1);
    (x, y)
}

/// Unwrapped continuous pixel coordinates (x may leave `[0, W)` so that the
/// chain never jumps across the antimeridian).
fn unwrap_chain(chain: &[(usize, usize)], w: usize) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(chain.len());
    let mut offset = 0i64;
    let mut prev_x: Option<i64> = None;
    for &(x, y) in chain {
        let x = x as i64;
        if let Some(px) = prev_x {
            let d = x - px;
            if d > w as i64 / 2 {
                offset -= w as i64;
            } else if d < -(w as i64) / 2 {
                offset += w as i64;
            }
        }
        prev_x = Some(x);
        out.push(((x + offset) as f32 + 0.5, y as f32 + 0.5));
    }
    out
}

/// Sample the great-circle arc between two continuous pixel positions (the
/// same arc the renderer and unit movement follow). Returns `Some(cost)` if
/// passable and within `max_cost`, or `None` otherwise.
fn segment_cost(
    model: &CostModel,
    _m: &Metric,
    a: (f32, f32),
    b: (f32, f32),
    max_cost: f32,
    river_hits: &mut Vec<(f32, u8, f32, f32)>,
) -> Option<f32> {
    let world = model.world;
    let (w, h) = (world.width, world.height);
    let (la, lo) = px_to_latlon_f(world, a.0, a.1);
    let (lb, lob) = px_to_latlon_f(world, b.0, b.1);
    let is_land = model.mode == Mode::Land;
    let mut cost = 0.0f32;
    if is_land {
        world.river_crossings_along_into((la, lo), (lb, lob), river_hits);
        for &(_, rank, clat, clon) in river_hits.iter() {
            if !model.is_bridged_point(clat, clon) {
                cost += unbridged_river_cost(rank);
                if cost > max_cost {
                    return None;
                }
            }
        }
    }
    let ua = latlon_to_unit(la, lo);
    let ub = latlon_to_unit(lb, lob);
    let total_km = ua.dot(ub).clamp(-1.0, 1.0).acos() * EARTH_RADIUS_KM;
    // Scale sample spacing with cos(max_lat) so we sample ~4x per pixel without wasting cycles.
    let max_lat = la.abs().max(lb.abs());
    let target_step = (6.5 * max_lat.cos().max(0.25)).max(2.5);
    let n = ((total_km / target_step).ceil() as usize).max(1);
    let step_km = total_km / n as f32;
    let inv_n = 1.0 / n as f32;
    let mut prev_idx = usize::MAX;
    let mut prev_mult = 0.0f32;
    for k in 0..=n {
        let p = ua.lerp(ub, k as f32 * inv_n);
        let (x, y) = vec3_to_px(p, w, h);
        let idx = y * w + x;
        if idx != prev_idx {
            if !model.passable_idx(idx) {
                return None;
            }
            let cur_mult = model.px_mult_idx(idx);
            if k > 0 {
                cost += step_km * cur_mult;
                if is_land && prev_idx != usize::MAX {
                    let e0 = world.elev_m[prev_idx].max(0.0);
                    let e1 = world.elev_m[idx].max(0.0);
                    let climb = e1 - e0;
                    if climb != 0.0 {
                        let grade_cost = if climb > 0.0 { climb * (1.0 / 40.0) } else { (-climb) * (1.0 / 160.0) };
                        if let Some(r) = model.roads {
                            let rb = r[prev_idx].min(r[idx]);
                            if rb != 0 {
                                cost += grade_cost / model.road_profile.for_byte(rb).0;
                            } else {
                                cost += grade_cost;
                            }
                        } else {
                            cost += grade_cost;
                        }
                    }
                }
                if cost > max_cost {
                    return None;
                }
            }
            prev_idx = idx;
            prev_mult = cur_mult;
        } else if k > 0 {
            cost += step_km * prev_mult;
        }
    }
    (cost <= max_cost).then_some(cost)
}

/// Fast passability-only check along a great-circle chord (for Chaikin smoothing).
fn segment_passable(model: &CostModel, a: (f32, f32), b: (f32, f32)) -> bool {
    let world = model.world;
    let (w, h) = (world.width, world.height);
    let (la, lo) = px_to_latlon_f(world, a.0, a.1);
    let (lb, lob) = px_to_latlon_f(world, b.0, b.1);
    let ua = latlon_to_unit(la, lo);
    let ub = latlon_to_unit(lb, lob);
    let total_km = ua.dot(ub).clamp(-1.0, 1.0).acos() * EARTH_RADIUS_KM;
    let max_lat = la.abs().max(lb.abs());
    let target_step = (6.5 * max_lat.cos().max(0.25)).max(2.5);
    let n = ((total_km / target_step).ceil() as usize).max(1);
    let inv_n = 1.0 / n as f32;
    let mut prev_idx = usize::MAX;
    for k in 0..=n {
        let p = ua.lerp(ub, k as f32 * inv_n);
        let (x, y) = vec3_to_px(p, w, h);
        let idx = y * w + x;
        if idx != prev_idx {
            if !model.passable_idx(idx) {
                return false;
            }
            prev_idx = idx;
        }
    }
    true
}

/// Greedy line-of-sight string pulling using galloping + binary search so long
/// straight legs take O(log N) visibility checks instead of O(N^2).
fn string_pull(
    model: &CostModel,
    m: &Metric,
    pts: &[(f32, f32)],
    cum: &[f32],
    river_hits: &mut Vec<(f32, u8, f32, f32)>,
) -> Vec<(f32, f32)> {
    let len = pts.len();
    if len <= 2 {
        return pts.to_vec();
    }
    let mut ok = |i: usize, j: usize| -> bool {
        let max_cost = (cum[j] - cum[i]) * 1.04 + 2.0;
        segment_cost(model, m, pts[i], pts[j], max_cost, river_hits).is_some()
    };
    let mut out = vec![pts[0]];
    let mut i = 0;
    while i < len - 1 {
        let mut best = i + 1;
        // Gallop exponentially from `best`: +1, +2, +4, +8, ...
        let mut step = 1usize;
        while best < len - 1 {
            let hi = (best + step).min(len - 1);
            if ok(i, hi) {
                best = hi;
                if best == len - 1 {
                    break;
                }
                step *= 2;
            } else {
                // Binary search between `best` (good) and `hi` (bad).
                let mut lo = best;
                let mut r = hi;
                while lo + 1 < r {
                    let mid = lo + (r - lo) / 2;
                    if ok(i, mid) {
                        lo = mid;
                    } else {
                        r = mid;
                    }
                }
                best = lo;
                // Check a small lookahead window beyond `best` in case a tiny
                // corner was barely clipped (mirrors the original 6-miss window).
                let limit = (best + 6).min(len - 1);
                let mut probe = best + 2;
                let mut jumped = false;
                while probe <= limit {
                    if ok(i, probe) {
                        best = probe;
                        step = 1;
                        jumped = true;
                        break;
                    }
                    probe += 1;
                }
                if !jumped {
                    break;
                }
            }
        }
        out.push(pts[best]);
        i = best;
    }
    out
}

/// Chaikin corner cutting; a corner is only cut if the new chord stays on
/// passable ground without introducing a new unbridged river crossing.
fn chaikin(model: &CostModel, _m: &Metric, pts: &[(f32, f32)], iterations: usize) -> Vec<(f32, f32)> {
    let mut cur = pts.to_vec();
    let is_land = model.mode == Mode::Land;
    for _ in 0..iterations {
        if cur.len() < 3 {
            break;
        }
        let mut out = Vec::with_capacity(cur.len() * 2);
        out.push(cur[0]);
        for k in 1..cur.len() - 1 {
            let (a, b, c) = (cur[k - 1], cur[k], cur[k + 1]);
            let q = (b.0 + 0.25 * (a.0 - b.0), b.1 + 0.25 * (a.1 - b.1));
            let r = (b.0 + 0.25 * (c.0 - b.0), b.1 + 0.25 * (c.1 - b.1));
            let mut ok = segment_passable(model, q, r);
            if ok && is_land {
                let ql = px_to_latlon_f(model.world, q.0, q.1);
                let rl = px_to_latlon_f(model.world, r.0, r.1);
                if let Some((_, clat, clon)) = model.world.river_crossing(ql, rl) {
                    if !model.is_bridged_point(clat, clon) {
                        let bl = px_to_latlon_f(model.world, b.0, b.1);
                        let orig_crossed = model.world.has_river_crossing_at_least(ql, bl, 1)
                            || model.world.has_river_crossing_at_least(bl, rl, 1);
                        if !orig_crossed {
                            ok = false;
                        }
                    }
                }
            }
            if ok {
                out.push(q);
                out.push(r);
            } else {
                out.push(b);
            }
        }
        out.push(*cur.last().unwrap());
        cur = out;
    }
    cur
}

fn px_to_latlon_f(world: &ContinuumWorld, fx: f32, fy: f32) -> (f32, f32) {
    let u = fx / world.width as f32;
    let v = fy / world.height as f32;
    crate::continuum::uv_to_latlon(u, v)
}

fn route(
    world: &ContinuumWorld,
    era: Era,
    mode: Mode,
    start: (f32, f32),
    goal: (f32, f32),
    roads: Option<&[u8]>,
    road_profile: RoadSpeedProfile,
    bridge_px: &[(usize, usize)],
    max_f: Option<f32>,
) -> Option<RasterRoute> {
    let snap = |p: (f32, f32), r: i32| -> Option<(f32, f32)> {
        match mode {
            Mode::Land => world.nearest_land_near(p.0, p.1, era, r),
            Mode::Sea => world.nearest_water_near(p.0, p.1, era, r),
        }
    };
    let s = snap(start, if mode == Mode::Sea { 6 } else { 3 })?;
    let g = snap(goal, if mode == Mode::Sea { 6 } else { 3 })?;
    let (sx, sy) = world.latlon_to_px(s.0, s.1);
    let (gx, gy) = world.latlon_to_px(g.0, g.1);
    let (cs, cg) = match mode {
        Mode::Land => (world.land_component(sx, sy, era), world.land_component(gx, gy, era)),
        Mode::Sea => (world.sea_component(sx, sy, era), world.sea_component(gx, gy, era)),
    };
    if cs == 0 || cs != cg {
        return None;
    }
    // Keep the exact endpoints when they are themselves passable.
    let exact_start = if world.latlon_to_px(start.0, start.1) == (sx, sy) { start } else { s };
    let exact_goal = if world.latlon_to_px(goal.0, goal.1) == (gx, gy) { goal } else { g };
    if (sx, sy) == (gx, gy) {
        return Some(RasterRoute::trivial(exact_start, exact_goal));
    }

    let budget = match mode {
        Mode::Land => LAND_POP_BUDGET,
        Mode::Sea => SEA_POP_BUDGET,
    };
    let (w, h) = (world.width, world.height);
    let (smoothed, total_cost, min_mult) = SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.prepare(w, h);
        let has_bridges = mode == Mode::Land && !bridge_px.is_empty();
        if has_bridges {
            sc.stamp_bridges(w, h, bridge_px);
        }
        let res = {
            let sc = &mut *sc;
            let bridge_bits = has_bridges.then_some(sc.bridge_bits.as_slice());
            let model = CostModel::new(world, era, mode, roads, road_profile, bridge_bits);
            let m = sc.metric.as_ref().unwrap();
            let raw = astar_with_scratch(
                &model,
                m,
                sc.gen,
                &mut sc.stamp,
                &mut sc.closed,
                &mut sc.g,
                &mut sc.parent,
                &mut sc.heap,
                (sx, sy),
                (gx, gy),
                budget,
                max_f,
            );
            raw.map(|(chain, cum)| {
                let total_cost = *cum.last().unwrap_or(&0.0);
                let pts = unwrap_chain(&chain, w);
                let pulled = string_pull(&model, m, &pts, &cum, &mut sc.river_hits);
                let smoothed = chaikin(&model, m, &pulled, 2);
                (smoothed, total_cost, model.min_mult())
            })
        };
        if has_bridges {
            sc.clear_bridges(w, h, bridge_px);
        }
        res
    })?;

    let mut points: Vec<(f32, f32)> = smoothed.iter().map(|&(fx, fy)| px_to_latlon_f(world, fx, fy)).collect();
    if let Some(p) = points.first_mut() {
        *p = exact_start;
    }
    if let Some(p) = points.last_mut() {
        *p = exact_goal;
    }
    let km = polyline_km(&points);
    Some(RasterRoute {
        points,
        cost_km: total_cost.max(km * min_mult),
        km,
    })
}

fn land_route(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    roads: Option<&[u8]>,
    road_profile: RoadSpeedProfile,
) -> Option<RasterRoute> {
    route(world, era, Mode::Land, start, goal, roads, road_profile, &[], None)
}

fn land_route_bridged(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    roads: Option<&[u8]>,
    road_profile: RoadSpeedProfile,
    bridge_px: &[(usize, usize)],
) -> Option<RasterRoute> {
    route(world, era, Mode::Land, start, goal, roads, road_profile, bridge_px, None)
}

fn sea_max_cost_for_km(era: Era, max_km: f32) -> f32 {
    // Upper bound on cost_km / true_km for the era's sea_mult_table plus staircase margin.
    let mult = match era {
        Era::Ancient => 2.68,
        Era::Napoleonic | Era::Rail => 1.06,
        Era::Modern => 1.86,
    };
    max_km * mult + 40.0
}

fn sea_route_bounded(
    world: &ContinuumWorld,
    era: Era,
    start: (f32, f32),
    goal: (f32, f32),
    max_km: Option<f32>,
) -> Option<RasterRoute> {
    let max_f = max_km.map(|km| sea_max_cost_for_km(era, km));
    route(world, era, Mode::Sea, start, goal, None, RoadSpeedProfile::foot_base(), &[], max_f)
}

fn sea_route(world: &ContinuumWorld, era: Era, start: (f32, f32), goal: (f32, f32)) -> Option<RasterRoute> {
    sea_route_bounded(world, era, start, goal, None)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::OnceLock;
    use std::time::Instant;

    fn world() -> &'static ContinuumWorld {
        static W: OnceLock<ContinuumWorld> = OnceLock::new();
        W.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
            ContinuumWorld::load_dir(&dir).expect("load continuum + overlays")
        })
    }

    fn ll(lat: f32, lon: f32) -> (f32, f32) {
        (lat.to_radians(), lon.to_radians())
    }

    /// 8-connected one-pixel straits / isthmuses are crossed diagonally
    /// through a shared pixel corner; samples right at such a corner are fine.
    fn at_pixel_corner(w: &ContinuumWorld, lat: f32, lon: f32) -> bool {
        let (u, v) = crate::continuum::latlon_to_uv(lat, lon);
        let fx = u * w.width as f32;
        let fy = v * w.height as f32;
        (fx - fx.round()).abs() < 0.2 && (fy - fy.round()).abs() < 0.2
    }

    fn densified(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
        // Sample every ~5 km along each great-circle segment.
        let mut out = Vec::new();
        for w in points.windows(2) {
            let a = crate::continuum::latlon_to_unit(w[0].0, w[0].1);
            let b = crate::continuum::latlon_to_unit(w[1].0, w[1].1);
            let km = great_circle_km(w[0].0, w[0].1, w[1].0, w[1].1);
            let n = ((km / 1.0).ceil() as usize).max(1);
            for k in 0..=n {
                let p = a.lerp(b, k as f32 / n as f32);
                out.push(crate::continuum::unit_to_latlon(p));
            }
        }
        out
    }

    #[test]
    fn marseille_to_alexandria_stays_at_sea() {
        let w = world();
        let s = w.nearest_water_near(43.30_f32.to_radians(), 5.37_f32.to_radians(), Era::Napoleonic, 6).unwrap();
        let g = w.nearest_water_near(31.20_f32.to_radians(), 29.92_f32.to_radians(), Era::Napoleonic, 6).unwrap();
        let (pts, km) = find_sea_path(w, Era::Napoleonic, s, g).expect("Marseille -> Alexandria");
        assert!(pts.len() >= 2);
        assert!((2400.0..4200.0).contains(&km), "Marseille-Alexandria {km} km");
        for (lat, lon) in densified(&pts) {
            assert!(
                w.is_navigable_water(lat, lon, Era::Napoleonic) || at_pixel_corner(w, lat, lon),
                "land at {:.2},{:.2}",
                lat.to_degrees(),
                lon.to_degrees()
            );
        }
    }

    #[test]
    fn suez_shortens_london_to_mumbai() {
        let w = world();
        let london = ll(51.2, 1.6);
        let mumbai = ll(18.9, 72.6);
        let (_, nap) = find_sea_path(w, Era::Napoleonic, london, mumbai).expect("Napoleonic route around Africa");
        let (_, rail) = find_sea_path(w, Era::Rail, london, mumbai).expect("Rail route via Suez");
        let (_, modern) = find_sea_path(w, Era::Modern, london, mumbai).expect("Modern route via Suez");
        assert!(nap > 17_000.0, "Cape route {nap} km");
        assert!(rail < 13_500.0, "Suez route {rail} km");
        assert!(rail < 0.7 * nap && modern < 0.7 * nap, "nap {nap} rail {rail} modern {modern}");
    }

    #[test]
    fn odessa_to_lisbon_threads_the_straits() {
        let w = world();
        let odessa = w.nearest_water_near(46.48_f32.to_radians(), 30.73_f32.to_radians(), Era::Napoleonic, 6).unwrap();
        let lisbon = w.nearest_water_near(38.72_f32.to_radians(), (-9.14_f32).to_radians(), Era::Napoleonic, 6).unwrap();
        let (pts, km) = find_sea_path(w, Era::Napoleonic, odessa, lisbon).expect("Odessa -> Lisbon");
        assert!((3500.0..6500.0).contains(&km), "Odessa-Lisbon {km} km");
        let near = |lat: f32, lon: f32, r: f32| densified(&pts).iter().any(|&(a, b)| great_circle_km(a, b, lat.to_radians(), lon.to_radians()) < r);
        assert!(near(41.1, 29.05, 60.0), "route misses the Bosporus");
        assert!(near(35.95, -5.6, 60.0), "route misses Gibraltar");
    }

    #[test]
    fn paris_to_milan_marches_overland() {
        let w = world();
        let pts = find_land_path(w, Era::Napoleonic, ll(48.86, 2.35), ll(45.46, 9.19)).expect("Paris -> Milan");
        assert!(pts.len() >= 2);
        for (lat, lon) in densified(&pts) {
            assert!(
                w.is_land(lat, lon, Era::Napoleonic) || at_pixel_corner(w, lat, lon),
                "water at {:.2},{:.2}",
                lat.to_degrees(),
                lon.to_degrees()
            );
        }
        let km = polyline_km(&pts);
        assert!((600.0..1300.0).contains(&km), "Paris-Milan {km} km");
        // Smoothing removes the pixel staircase.
        assert!(pts.len() < 120, "{} waypoints", pts.len());
    }

    #[test]
    fn unreachable_land_query_fails_fast() {
        let w = world();
        let _ = w.land_component(0, 0, Era::Napoleonic); // build the cache
        let t = Instant::now();
        assert!(find_land_path(w, Era::Napoleonic, ll(48.86, 2.35), ll(40.71, -74.0)).is_none());
        assert!(t.elapsed().as_millis() < 50);
    }

    #[test]
    fn army_route_goes_amphibious_across_the_channel() {
        let w = world();
        let era = Era::Napoleonic;
        let calais = ll(50.95, 1.85);
        let water = w.nearest_water_near(calais.0, calais.1, era, 4).unwrap();
        let ports = [(calais.0, calais.1, water.0, water.1)];
        let route = find_army_route(w, era, ll(48.86, 2.35), ll(51.51, -0.13), &ports).expect("Paris -> London");
        assert!(route.amphibious && route.sea_km > 10.0);
        assert!(route.lands_on_beach());
        assert!(route.waypoints.iter().any(|p| p.2) && !route.waypoints.last().unwrap().2);
        // Without a port there is no way across.
        assert!(find_army_route(w, era, ll(48.86, 2.35), ll(51.51, -0.13), &[]).is_none());
        // Overland stays overland.
        let r = find_army_route(w, era, ll(48.86, 2.35), ll(48.21, 16.37), &ports).expect("Paris -> Vienna");
        assert!(!r.amphibious && r.waypoints.iter().all(|p| !p.2));
    }

    #[test]
    fn antimeridian_sea_route_wraps() {
        let w = world();
        // Fiji-ish waters to Samoa-ish waters straddle 180 deg.
        let a = w.nearest_water_near(ll(-17.5, 177.0).0, ll(-17.5, 177.0).1, Era::Modern, 6).unwrap();
        let b = w.nearest_water_near(ll(-14.0, -172.0).0, ll(-14.0, -172.0).1, Era::Modern, 6).unwrap();
        let (pts, km) = find_sea_path(w, Era::Modern, a, b).expect("cross-antimeridian route");
        assert!(km < 1800.0, "{km} km (should not go the long way)");
        assert!(pts.len() >= 2);
    }

    #[test]
    fn rail_route_discounts_only_when_rail_capable() {
        let w = world();
        let paris = ll(48.86, 2.35);
        let lyon = ll(45.76, 4.83);
        let base_pts = find_land_path(w, Era::Ancient, paris, lyon).expect("Paris -> Lyon");
        let mut grid = vec![0u8; w.width * w.height];
        for (la, lo) in densified(&base_pts) {
            let (cx, cy) = w.latlon_to_px(la, lo);
            for dy in -1i32..=1 {
                let ny = (cy as i32 + dy).clamp(0, w.height as i32 - 1) as usize;
                for dx in -1i32..=1 {
                    let nx = (cx as i32 + dx).rem_euclid(w.width as i32) as usize;
                    grid[ny * w.width + nx] = crate::tech::RoadTier::Rail.raster_value();
                }
            }
        }
        let foot = RoadSpeedProfile::foot_base();
        let rail = RoadSpeedProfile {
            road_mult: 2.0,
            rail_mult: 7.5,
            can_use_rail: true,
        };
        let r_none = find_army_route_with_roads(w, Era::Ancient, paris, lyon, &[], None, foot, 18.0, 60.0).unwrap();
        let r_foot_on_rail = find_army_route_with_roads(w, Era::Ancient, paris, lyon, &[], Some(&grid), foot, 18.0, 60.0).unwrap();
        let r_rail_on_rail = find_army_route_with_roads(w, Era::Ancient, paris, lyon, &[], Some(&grid), rail, 18.0, 60.0).unwrap();
        assert!(
            r_foot_on_rail.est_days < r_none.est_days * 0.60,
            "Non-rail realm still gets road-grade speedup along graded track ({:.1}d -> {:.1}d)",
            r_none.est_days,
            r_foot_on_rail.est_days
        );
        assert!(
            r_rail_on_rail.est_days < r_foot_on_rail.est_days * 0.35,
            "Rail-capable realm estimates far faster transit over track ({:.1}d vs {:.1}d)",
            r_rail_on_rail.est_days,
            r_foot_on_rail.est_days
        );
    }

    #[test]
    fn bounded_sea_path_respects_max_km() {
        let w = world();
        // London -> Mumbai in Napoleonic era must round the Cape (~19,000+ km), even though
        // the straight great-circle chord is ~7,200 km.
        let london = ll(51.2, 1.6);
        let mumbai = ll(18.9, 72.6);
        assert!(find_sea_path_bounded(w, Era::Napoleonic, london, mumbai, 10_000.0).is_none());
        let (pts_unbounded, km_unbounded) = find_sea_path(w, Era::Napoleonic, london, mumbai).unwrap();
        let (pts_bounded, km_bounded) =
            find_sea_path_bounded(w, Era::Napoleonic, london, mumbai, km_unbounded + 200.0).unwrap();
        assert!((km_bounded - km_unbounded).abs() < 1.0, "{km_bounded} vs {km_unbounded}");
        assert_eq!(pts_bounded.len(), pts_unbounded.len());
    }

    #[test]
    fn unbridged_river_penalty_steers_toward_bridge() {
        let w = world();
        // Opposite banks of the Danube near Belgrade (rank 5 great river).
        let north = ll(45.25, 20.50);
        let south = ll(44.45, 20.50);
        let (_, clat, clon) = w.river_crossing(north, south).expect("Danube crossing");
        let bridge_px = w.latlon_to_px(clat, clon);
        let foot = RoadSpeedProfile::foot_base();
        let unbridged = find_army_route_with_roads_and_bridges(w, Era::Ancient, north, south, &[], None, foot, &[], 18.0, 60.0).unwrap();
        let bridged =
            find_army_route_with_roads_and_bridges(w, Era::Ancient, north, south, &[], None, foot, &[bridge_px], 18.0, 60.0)
                .unwrap();
        assert!(
            bridged.est_days + 1.5 < unbridged.est_days,
            "bridged Danube crossing ({:.2}d) should beat unbridged ({:.2}d)",
            bridged.est_days,
            unbridged.est_days
        );
    }
}
