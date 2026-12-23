//! Continuous 0.25 deg Earth raster (`data/continuum.bin`) plus vector overlays
//! (`data/overlays.bin`), with spherical math and era-aware sampling helpers.
//! Render-only companions: the 4K visual atlas (`data/visual_4k.bin`, see
//! [`VisualAtlas`]) and real-world place names (`data/places.bin`).
//!
//! Raster convention (matches `scripts/bake_continuum.py`):
//! pixel `(x, y)` centre is `lon = -180 + (x + 0.5) * 360 / W`,
//! `lat = 90 - (y + 0.5) * 180 / H`; row 0 is the north edge, +x east, +y south.
//! Texture convention: `u = (lon + PI) / TAU`, `v = (PI/2 - lat) / PI`, so
//! uploading rows in order makes GL texture row 0 (t = 0) the north edge.

use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

pub const MAX_POLITIES: usize = 64;

pub const WATER_LAND: u8 = 0;
pub const WATER_LAKE: u8 = 1;
pub const WATER_COASTAL: u8 = 2;
pub const WATER_OPEN_OCEAN: u8 = 3;
pub const WATER_SEA_ICE: u8 = 4;
pub const WATER_SUEZ: u8 = 5;
pub const WATER_PANAMA: u8 = 6;

/// 8-connected raster neighbor offsets shared by pathfinding and river-edge tables.
pub const RASTER_NEIGH: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, 1),
    (1, -1),
    (-1, -1),
];

/// Base sim-days an unbridged army spends fording a river of `rank` (`2..=5` in overlays).
#[inline]
pub fn base_fording_days(rank: u8) -> f32 {
    match rank {
        0 => 0.0,
        1 => 0.5,
        2 => 0.8,
        3 => 1.3,
        4 => 1.9,
        _ => 2.6,
    }
}

/// Additive combat defense bonus held by an army defending a river line of `rank`.
#[inline]
pub fn river_defense_bonus(rank: u8) -> f32 {
    match rank {
        0 => 0.0,
        1 => 0.20,
        2 => 0.30,
        3 => 0.45,
        4 => 0.60,
        _ => 0.75,
    }
}

#[derive(Clone, Copy)]
struct RiverSeg {
    a_lat: f32,
    a_lon: f32,
    b_lat: f32,
    b_lon: f32,
    rank: u8,
}

/// 1°×1° spatial index over `overlays.rivers` for O(1) exact river-crossing queries.
struct RiverIndex {
    /// Highest rank of any river segment touching each cell (`0` = empty; L2-cached fast reject).
    cell_max_rank: Vec<u8>,
    /// CSR offsets into `cell_segs` for `W * H` cells (`y * W + x`).
    offsets: Vec<u32>,
    /// Inline river segments per cell, sorted by `rank` descending for early exit.
    cell_segs: Vec<RiverSeg>,
    /// Highest rank present anywhere in the index.
    max_rank: u8,
    /// True when every segment spans `< 1.0` rad in longitude (guarantees wrap-free AABB fast path).
    short_segs: bool,
}

impl RiverIndex {
    const W: usize = 360;
    const H: usize = 180;

    #[inline]
    fn lon_to_cx(lon: f32) -> i32 {
        ((lon + PI) * (Self::W as f32 / TAU)).floor() as i32
    }

    #[inline]
    fn lat_to_cy(lat: f32) -> usize {
        (((FRAC_PI_2 - lat) * (Self::H as f32 / PI)).floor() as i32).clamp(0, Self::H as i32 - 1) as usize
    }

    fn build(rivers: &[OverlayPolyline]) -> Self {
        let mut segs = Vec::new();
        let mut max_rank = 0u8;
        let mut short_segs = true;
        for poly in rivers {
            if poly.rank == 0 || poly.points.len() < 2 {
                continue;
            }
            max_rank = max_rank.max(poly.rank);
            for w in poly.points.windows(2) {
                let (a_lat, a_lon) = w[0];
                let (b_lat, b_lon) = w[1];
                let dlon = (b_lon - a_lon).abs();
                if dlon > PI {
                    continue;
                }
                if (b_lat - a_lat).abs() < 1e-7 && dlon < 1e-7 {
                    continue;
                }
                if dlon >= 1.0 || a_lon < -PI || a_lon > PI || b_lon < -PI || b_lon > PI {
                    short_segs = false;
                }
                segs.push(RiverSeg {
                    a_lat,
                    a_lon,
                    b_lat,
                    b_lon,
                    rank: poly.rank,
                });
            }
        }

        let n_cells = Self::W * Self::H;
        let mut counts = vec![0u32; n_cells];
        let mut cell_max_rank = vec![0u8; n_cells];

        for s in &segs {
            let x0 = Self::lon_to_cx(s.a_lon.min(s.b_lon));
            let x1 = Self::lon_to_cx(s.a_lon.max(s.b_lon));
            let y0 = Self::lat_to_cy(s.a_lat.max(s.b_lat));
            let y1 = Self::lat_to_cy(s.a_lat.min(s.b_lat));
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    let wx = cx.rem_euclid(Self::W as i32) as usize;
                    let idx = cy * Self::W + wx;
                    counts[idx] += 1;
                    if s.rank > cell_max_rank[idx] {
                        cell_max_rank[idx] = s.rank;
                    }
                }
            }
        }

        let mut offsets = vec![0u32; n_cells + 1];
        for i in 0..n_cells {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut cell_segs = vec![
            RiverSeg {
                a_lat: 0.0,
                a_lon: 0.0,
                b_lat: 0.0,
                b_lon: 0.0,
                rank: 0,
            };
            offsets[n_cells] as usize
        ];
        let mut write = offsets[..n_cells].to_vec();
        for &s in &segs {
            let x0 = Self::lon_to_cx(s.a_lon.min(s.b_lon));
            let x1 = Self::lon_to_cx(s.a_lon.max(s.b_lon));
            let y0 = Self::lat_to_cy(s.a_lat.max(s.b_lat));
            let y1 = Self::lat_to_cy(s.a_lat.min(s.b_lat));
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    let wx = cx.rem_euclid(Self::W as i32) as usize;
                    let idx = cy * Self::W + wx;
                    cell_segs[write[idx] as usize] = s;
                    write[idx] += 1;
                }
            }
        }

        // Sort each cell's segments by rank descending so rank-threshold queries can break early.
        for cell in 0..n_cells {
            let s = offsets[cell] as usize;
            let e = offsets[cell + 1] as usize;
            if e - s > 1 {
                cell_segs[s..e].sort_unstable_by(|a, b| b.rank.cmp(&a.rank));
            }
        }

        Self {
            cell_max_rank,
            offsets,
            cell_segs,
            max_rank,
            short_segs,
        }
    }

    #[inline]
    fn wrap_dlon(a: f32, b: f32) -> f32 {
        let mut d = b - a;
        if d > PI {
            d -= TAU;
        } else if d < -PI {
            d += TAU;
        }
        d
    }

    #[inline]
    fn norm_lon(mut lon: f32) -> f32 {
        if lon > PI {
            lon -= TAU;
        } else if lon < -PI {
            lon += TAU;
        }
        lon
    }

    /// Exact segment-segment intersection test returning `Some(t)` in `(1e-5, 1 - 1e-5]`.
    #[inline]
    fn intersect_seg(
        seg: &RiverSeg,
        p0x: f32,
        p0y: f32,
        rx: f32,
        ry: f32,
        p_min_lat: f32,
        p_max_lat: f32,
        p_min_lon: f32,
        p_max_lon: f32,
        no_wrap: bool,
    ) -> Option<f32> {
        let s_min_lat = seg.a_lat.min(seg.b_lat);
        let s_max_lat = seg.a_lat.max(seg.b_lat);
        if s_max_lat < p_min_lat || s_min_lat > p_max_lat {
            return None;
        }
        let (q0x, sx) = if no_wrap {
            let s_min_lon = seg.a_lon.min(seg.b_lon);
            let s_max_lon = seg.a_lon.max(seg.b_lon);
            if s_max_lon < p_min_lon || s_min_lon > p_max_lon {
                return None;
            }
            (seg.a_lon, seg.b_lon - seg.a_lon)
        } else {
            let q0x = p0x + Self::wrap_dlon(p0x, seg.a_lon);
            (q0x, seg.b_lon - seg.a_lon)
        };
        let sy = seg.b_lat - seg.a_lat;
        let denom = rx * sy - ry * sx;
        if denom.abs() < 1e-12 {
            return None;
        }
        let qpx = q0x - p0x;
        let qpy = seg.a_lat - p0y;
        let num_t = qpx * sy - qpy * sx;
        let num_u = qpx * ry - qpy * rx;
        // Division-free bounds reject; only divide when an actual crossing occurs.
        if denom > 0.0 {
            if !(num_t > 1e-5 * denom && num_t <= (1.0 - 1e-5) * denom && num_u >= 0.0 && num_u <= denom) {
                return None;
            }
        } else if !(num_t < 1e-5 * denom && num_t >= (1.0 - 1e-5) * denom && num_u <= 0.0 && num_u >= denom) {
            return None;
        }
        Some(num_t / denom)
    }

    /// Visit every cell entered by segment `a -> b` (row-clipped so diagonal spans are O(dx + dy)).
    #[inline]
    fn visit_cells(
        &self,
        a: (f32, f32),
        b: (f32, f32),
        mut f: impl FnMut(usize, f32, f32, f32, f32, f32, f32, f32, f32, bool) -> bool,
    ) {
        let ry = b.0 - a.0;
        let rx = Self::wrap_dlon(a.1, b.1);
        if ry.abs() < 1e-7 && rx.abs() < 1e-7 {
            return;
        }
        let p0x = a.1;
        let p0y = a.0;
        let p1x = p0x + rx;
        let p1y = b.0;

        let p_min_lon = p0x.min(p1x);
        let p_max_lon = p0x.max(p1x);
        let p_min_lat = p0y.min(p1y);
        let p_max_lat = p0y.max(p1y);

        let x0 = Self::lon_to_cx(p_min_lon);
        let x1 = Self::lon_to_cx(p_max_lon);
        // Guard against degenerate full-globe spans (> 60° longitude).
        if (x1 - x0) > (Self::W as i32 / 6) {
            return;
        }
        let y0 = Self::lat_to_cy(p_max_lat);
        let y1 = Self::lat_to_cy(p_min_lat);
        let no_wrap = self.short_segs && x0 >= 0 && x1 < Self::W as i32;

        if x0 == x1 && y0 == y1 {
            let wx = if no_wrap { x0 as usize } else { x0.rem_euclid(Self::W as i32) as usize };
            let cell = y0 * Self::W + wx;
            let _ = f(cell, p0x, p0y, rx, ry, p_min_lat, p_max_lat, p_min_lon, p_max_lon, no_wrap);
            return;
        }

        if y0 == y1 || x0 == x1 {
            for cy in y0..=y1 {
                let row = cy * Self::W;
                for cx in x0..=x1 {
                    let wx = if no_wrap { cx as usize } else { cx.rem_euclid(Self::W as i32) as usize };
                    if !f(row + wx, p0x, p0y, rx, ry, p_min_lat, p_max_lat, p_min_lon, p_max_lon, no_wrap) {
                        return;
                    }
                }
            }
            return;
        }

        // Row-clipped traversal for multi-row, multi-column segments.
        let lat_step = PI / Self::H as f32;
        let inv_ry = 1.0 / ry;
        for cy in y0..=y1 {
            let lat_top = FRAC_PI_2 - cy as f32 * lat_step;
            let lat_bot = lat_top - lat_step;
            let ta = ((lat_top - p0y) * inv_ry).clamp(0.0, 1.0);
            let tb = ((lat_bot - p0y) * inv_ry).clamp(0.0, 1.0);
            let la = p0x + ta * rx;
            let lb = p0x + tb * rx;
            let rx0 = Self::lon_to_cx(la.min(lb) - 1e-6).max(x0);
            let rx1 = Self::lon_to_cx(la.max(lb) + 1e-6).min(x1);
            let row = cy * Self::W;
            for cx in rx0..=rx1 {
                let wx = if no_wrap { cx as usize } else { cx.rem_euclid(Self::W as i32) as usize };
                if !f(row + wx, p0x, p0y, rx, ry, p_min_lat, p_max_lat, p_min_lon, p_max_lon, no_wrap) {
                    return;
                }
            }
        }
    }

    /// Strongest river polyline rank (`0` = none) crossed along `a -> b`, zero allocations.
    #[inline]
    fn max_crossing_rank(&self, a: (f32, f32), b: (f32, f32)) -> u8 {
        let mut best = 0u8;
        let max_r = self.max_rank;
        self.visit_cells(a, b, |cell, p0x, p0y, rx, ry, min_la, max_la, min_lo, max_lo, no_wrap| {
            if self.cell_max_rank[cell] <= best {
                return true;
            }
            let start = self.offsets[cell] as usize;
            let end = self.offsets[cell + 1] as usize;
            for seg in &self.cell_segs[start..end] {
                if seg.rank <= best {
                    break;
                }
                if Self::intersect_seg(seg, p0x, p0y, rx, ry, min_la, max_la, min_lo, max_lo, no_wrap).is_some() {
                    best = seg.rank;
                    if best >= max_r {
                        return false;
                    }
                    break;
                }
            }
            true
        });
        best
    }

    /// True if any river segment with `rank >= min_rank` crosses `a -> b` (zero allocs, early exit).
    #[inline]
    fn has_crossing_at_least(&self, a: (f32, f32), b: (f32, f32), min_rank: u8) -> bool {
        let mut found = false;
        self.visit_cells(a, b, |cell, p0x, p0y, rx, ry, min_la, max_la, min_lo, max_lo, no_wrap| {
            if self.cell_max_rank[cell] < min_rank {
                return true;
            }
            let start = self.offsets[cell] as usize;
            let end = self.offsets[cell + 1] as usize;
            for seg in &self.cell_segs[start..end] {
                if seg.rank < min_rank {
                    break;
                }
                if Self::intersect_seg(seg, p0x, p0y, rx, ry, min_la, max_la, min_lo, max_lo, no_wrap).is_some() {
                    found = true;
                    return false;
                }
            }
            true
        });
        found
    }

    /// Strongest river crossing with `rank >= min_rank` along `a -> b`, zero allocations.
    #[inline]
    fn strongest_crossing(&self, a: (f32, f32), b: (f32, f32), min_rank: u8) -> Option<(u8, f32, f32)> {
        let mut best_rank = min_rank.saturating_sub(1);
        let mut best_pos = (0.0f32, 0.0f32);
        let mut hit = false;
        let max_r = self.max_rank;
        self.visit_cells(a, b, |cell, p0x, p0y, rx, ry, min_la, max_la, min_lo, max_lo, no_wrap| {
            if self.cell_max_rank[cell] <= best_rank {
                return true;
            }
            let start = self.offsets[cell] as usize;
            let end = self.offsets[cell + 1] as usize;
            for seg in &self.cell_segs[start..end] {
                if seg.rank <= best_rank {
                    break;
                }
                if let Some(t) = Self::intersect_seg(seg, p0x, p0y, rx, ry, min_la, max_la, min_lo, max_lo, no_wrap) {
                    best_rank = seg.rank;
                    best_pos = (p0y + t * ry, Self::norm_lon(p0x + t * rx));
                    hit = true;
                    if best_rank >= max_r {
                        return false;
                    }
                    break;
                }
            }
            true
        });
        hit.then_some((best_rank, best_pos.0, best_pos.1))
    }

    /// Collect all distinct river crossings along segment `a -> b` into `out` as `(t, rank, lat, lon)`.
    /// Near-coincident vertex hits (within `2e-3` in `t`) are merged keeping the highest rank.
    fn crossings_along(&self, a: (f32, f32), b: (f32, f32), out: &mut Vec<(f32, u8, f32, f32)>) {
        out.clear();
        self.visit_cells(a, b, |cell, p0x, p0y, rx, ry, min_la, max_la, min_lo, max_lo, no_wrap| {
            if self.cell_max_rank[cell] == 0 {
                return true;
            }
            let start = self.offsets[cell] as usize;
            let end = self.offsets[cell + 1] as usize;
            for seg in &self.cell_segs[start..end] {
                let Some(t) = Self::intersect_seg(seg, p0x, p0y, rx, ry, min_la, max_la, min_lo, max_lo, no_wrap) else {
                    continue;
                };
                let clat = p0y + t * ry;
                let clon = Self::norm_lon(p0x + t * rx);
                if let Some(prev) = out.iter_mut().find(|x| (x.0 - t).abs() < 2e-3) {
                    if seg.rank > prev.1 {
                        prev.1 = seg.rank;
                        prev.2 = clat;
                        prev.3 = clon;
                    }
                } else {
                    out.push((t, seg.rank, clat, clon));
                }
            }
            true
        });
        if out.len() > 1 {
            out.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
    }
}

pub const EARTH_RADIUS_KM: f32 = 6371.0;

const CONTINUUM_MAGIC: &[u8; 8] = b"NFRC0001";
const OVERLAYS_MAGIC: &[u8; 8] = b"NFRO0001";
const VISUAL_MAGIC: &[u8; 8] = b"NFRV0001";
const PLACES_MAGIC: &[u8; 8] = b"NFRP0001";

// ---------------------------------------------------------------------------
// Eras
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Era {
    Ancient,
    Napoleonic,
    Rail,
    Modern,
}

impl Era {
    pub const ALL: [Era; 4] = [Era::Ancient, Era::Napoleonic, Era::Rail, Era::Modern];

    pub fn label(self) -> &'static str {
        match self {
            Era::Ancient => "Ancient",
            Era::Napoleonic => "Napoleonic",
            Era::Rail => "Railway Age",
            Era::Modern => "Modern",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Era::Ancient => "Ancient",
            Era::Napoleonic => "Napoleonic",
            Era::Rail => "Rail",
            Era::Modern => "Modern",
        }
    }

    pub fn params(self) -> EraParams {
        EraParams::for_era(self)
    }

    /// Dense index `0..4` (for per-era caches).
    pub fn index(self) -> usize {
        match self {
            Era::Ancient => 0,
            Era::Napoleonic => 1,
            Era::Rail => 2,
            Era::Modern => 3,
        }
    }
}

/// Physical knobs for the influence PDE. Rates are "per simulated day"; diffusion
/// rates are in raster pixels^2 / day (one pixel = 0.25 deg ~ 27.8 km N-S).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EraParams {
    /// Overland fluid diffusion speed.
    pub land_diff_rate: f32,
    /// Elevation-step e-folding scale (m) beyond a 140 m free step.
    pub mountain_barrier_m: f32,
    /// Extra conductance along river arteries.
    pub river_boost: f32,
    /// Downstream flow bias along `river_flow`.
    pub river_advect: f32,
    /// Spill conductance for land influence across shelf / narrow straits.
    pub coastal_spill: f32,
    /// Naval sea-control diffusion on coastal shelves (class 2).
    pub sea_coastal_diff: f32,
    /// Naval sea-control diffusion on the open ocean (class 3).
    pub sea_ocean_diff: f32,
    pub sea_ice_passable: bool,
    pub suez_open: bool,
    pub panama_open: bool,
    pub army_speed_km_per_day: f32,
    pub fleet_speed_km_per_day: f32,
    /// Max *single-leg* sea hop (km) between two ports. Longer voyages must
    /// relay through intermediate waystation ports (e.g. Brest -> Greenland ->
    /// Newfoundland in the Napoleonic era); trade trunks chain up to 4 legs.
    pub shipping_max_km: f32,
    /// Baseline land-influence decay (1/day), modulated by arability & conductance.
    pub land_decay: f32,
    /// Land-influence decay on the coastal shelf (1/day): fades within 1-3 px offshore.
    pub shelf_land_decay: f32,
    /// Sea-control decay (1/day).
    pub sea_decay: f32,
    /// Lotka-Volterra mutual inhibition between rival polities.
    pub compete: f32,
}

impl EraParams {
    pub fn for_era(era: Era) -> Self {
        match era {
            Era::Ancient => Self {
                land_diff_rate: 0.70,
                mountain_barrier_m: 380.0,
                river_boost: 3.4,
                river_advect: 1.4,
                coastal_spill: 0.22,
                sea_coastal_diff: 1.0,
                sea_ocean_diff: 0.12,
                sea_ice_passable: false,
                suez_open: false,
                panama_open: false,
                army_speed_km_per_day: 18.0,
                fleet_speed_km_per_day: 80.0,
                shipping_max_km: 1200.0,
                land_decay: 0.036,
                shelf_land_decay: 0.30,
                sea_decay: 0.034,
                compete: 0.15,
            },
            Era::Napoleonic => Self {
                land_diff_rate: 1.0,
                mountain_barrier_m: 460.0,
                river_boost: 3.5,
                river_advect: 1.5,
                coastal_spill: 0.26,
                sea_coastal_diff: 1.4,
                sea_ocean_diff: 1.1,
                sea_ice_passable: false,
                suez_open: false,
                panama_open: false,
                army_speed_km_per_day: 25.0,
                fleet_speed_km_per_day: 160.0,
                shipping_max_km: 3200.0,
                land_decay: 0.026,
                shelf_land_decay: 0.30,
                sea_decay: 0.026,
                compete: 0.18,
            },
            Era::Rail => Self {
                land_diff_rate: 1.8,
                mountain_barrier_m: 900.0,
                river_boost: 2.6,
                river_advect: 1.0,
                coastal_spill: 0.30,
                sea_coastal_diff: 2.2,
                sea_ocean_diff: 2.0,
                sea_ice_passable: false,
                suez_open: true,
                panama_open: false,
                army_speed_km_per_day: 120.0,
                fleet_speed_km_per_day: 380.0,
                shipping_max_km: 6500.0,
                land_decay: 0.022,
                shelf_land_decay: 0.28,
                sea_decay: 0.022,
                compete: 0.22,
            },
            Era::Modern => Self {
                land_diff_rate: 2.6,
                mountain_barrier_m: 1300.0,
                river_boost: 1.8,
                river_advect: 0.7,
                coastal_spill: 0.34,
                sea_coastal_diff: 3.0,
                sea_ocean_diff: 2.8,
                sea_ice_passable: true,
                suez_open: true,
                panama_open: true,
                army_speed_km_per_day: 300.0,
                fleet_speed_km_per_day: 650.0,
                shipping_max_km: 14000.0,
                land_decay: 0.018,
                shelf_land_decay: 0.26,
                sea_decay: 0.018,
                compete: 0.25,
            },
        }
    }
}

/// Era-aware hover label for a canal pixel (`None` for other water classes).
pub fn canal_label(water_class: u8, era: Era) -> Option<&'static str> {
    let p = era.params();
    match water_class {
        WATER_SUEZ if p.suez_open => Some("Suez Canal (open)"),
        WATER_SUEZ => Some("Suez isthmus (canal opens in Railway Age)"),
        WATER_PANAMA if p.panama_open => Some("Panama Canal (open)"),
        WATER_PANAMA => Some("Panama isthmus (canal opens in Modern era)"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Overlays (NFRO0001)
// ---------------------------------------------------------------------------

pub struct OverlayPolyline {
    pub rank: u8,
    /// `(lat_rad, lon_rad)`
    pub points: Vec<(f32, f32)>,
}

#[derive(Clone, Debug)]
pub struct OverlayCity {
    pub name: String,
    pub lat_rad: f32,
    pub lon_rad: f32,
    pub pop_rank: u8,
}

pub struct Overlays {
    pub coastlines: Vec<OverlayPolyline>,
    pub rivers: Vec<OverlayPolyline>,
    pub borders: Vec<OverlayPolyline>,
    pub cities: Vec<OverlayCity>,
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
    what: &'static str,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8], what: &'static str) -> Self {
        Self { data, pos: 0, what }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!("Unexpected EOF in {}", self.what));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

impl Overlays {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        let mut r = ByteReader::new(&data, "overlays.bin");
        if r.take(8)? != OVERLAYS_MAGIC {
            return Err("Invalid magic in overlays.bin".into());
        }
        let coast_n = r.u32()? as usize;
        let river_n = r.u32()? as usize;
        let border_n = r.u32()? as usize;
        let city_n = r.u32()? as usize;

        fn read_group(r: &mut ByteReader, count: usize) -> Result<Vec<OverlayPolyline>, String> {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let hdr = r.take(3)?;
                let rank = hdr[0];
                let pts_n = u16::from_le_bytes([hdr[1], hdr[2]]) as usize;
                let mut points = Vec::with_capacity(pts_n);
                for _ in 0..pts_n {
                    let lat = r.f32()?;
                    let lon = r.f32()?;
                    points.push((lat, lon));
                }
                out.push(OverlayPolyline { rank, points });
            }
            Ok(out)
        }

        let coastlines = read_group(&mut r, coast_n)?;
        let rivers = read_group(&mut r, river_n)?;
        let borders = read_group(&mut r, border_n)?;

        let mut cities = Vec::with_capacity(city_n);
        for _ in 0..city_n {
            let lat_rad = r.f32()?;
            let lon_rad = r.f32()?;
            let meta = r.take(2)?;
            let pop_rank = meta[0];
            let name_len = meta[1] as usize;
            let name = String::from_utf8_lossy(r.take(name_len)?).into_owned();
            cities.push(OverlayCity {
                name,
                lat_rad,
                lon_rad,
                pop_rank,
            });
        }

        Ok(Self {
            coastlines,
            rivers,
            borders,
            cities,
        })
    }
}

// ---------------------------------------------------------------------------
// Real-world place names (NFRP0001)
// ---------------------------------------------------------------------------

/// Load `data/places.bin` (Natural Earth populated places + curated extras):
/// `magic | count u32 | count x (lat_rad f32, lon_rad f32, pop_rank u8, name_len u8, name utf8)`.
pub fn load_places(path: &Path) -> Result<Vec<OverlayCity>, String> {
    let data = fs::read(path).map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
    let mut r = ByteReader::new(&data, "places.bin");
    if r.take(8)? != PLACES_MAGIC {
        return Err("Invalid magic in places.bin".into());
    }
    let count = r.u32()? as usize;
    let mut out = Vec::with_capacity(count.min(1 << 16));
    for _ in 0..count {
        let lat_rad = r.f32()?;
        let lon_rad = r.f32()?;
        let meta = r.take(2)?;
        let name = String::from_utf8_lossy(r.take(meta[1] as usize)?).into_owned();
        out.push(OverlayCity { name, lat_rad, lon_rad, pop_rank: meta[0].min(10) });
    }
    if r.pos != data.len() {
        return Err(format!("places.bin has {} trailing bytes", data.len() - r.pos));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 4K visual atlas (NFRV0001) -- render-only, never read by the simulation
// ---------------------------------------------------------------------------

/// Crisp `4096 x 2048` relief companion to the `1440 x 720` simulation raster
/// (same pixel / texture convention). Only the globe renderer uses it, so the
/// GPU PDE and pathfinding keep their 0.25 deg speed.
pub struct VisualAtlas {
    pub width: usize,
    pub height: usize,
    /// RGB = 4K relief / bathymetry albedo, A = anti-aliased land mask (0..255).
    pub albedo_land_rgba: Vec<u8>,
    /// Elevation in metres (clamped -11000..=9000).
    pub elev_i16: Vec<i16>,
}

impl VisualAtlas {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        let mut r = ByteReader::new(&data, "visual_4k.bin");
        if r.take(8)? != VISUAL_MAGIC {
            return Err("Invalid magic in visual_4k.bin".into());
        }
        let width = r.u32()? as usize;
        let height = r.u32()? as usize;
        let n = width
            .checked_mul(height)
            .filter(|&n| n > 0 && n <= 1 << 26)
            .ok_or("visual_4k.bin has invalid dimensions")?;
        let expected = 16 + n * 6;
        if data.len() != expected {
            return Err(format!("visual_4k.bin size {} != expected {expected} for {width}x{height}", data.len()));
        }
        let albedo_land_rgba = r.take(n * 4)?.to_vec();
        let elev_i16 = r
            .take(n * 2)?
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        Ok(Self { width, height, albedo_land_rgba, elev_i16 })
    }

    #[inline]
    fn px(&self, lat_rad: f32, lon_rad: f32) -> usize {
        let (u, v) = latlon_to_uv(lat_rad, lon_rad);
        let x = ((u * self.width as f32).floor() as i32).rem_euclid(self.width as i32) as usize;
        let y = ((v * self.height as f32).floor() as i32).clamp(0, self.height as i32 - 1) as usize;
        y * self.width + x
    }

    /// Nearest-texel elevation (m).
    pub fn elev_at(&self, lat_rad: f32, lon_rad: f32) -> f32 {
        self.elev_i16[self.px(lat_rad, lon_rad)] as f32
    }

    /// Anti-aliased land coverage `0..=255` at a point (nearest texel).
    pub fn land_mask_at(&self, lat_rad: f32, lon_rad: f32) -> u8 {
        self.albedo_land_rgba[self.px(lat_rad, lon_rad) * 4 + 3]
    }

    /// Whether every texel within `reach` rows of `dir` (and the matching
    /// longitudes) is fully land.
    pub fn is_inland(&self, dir: Vec3, reach: usize) -> bool {
        let (lat, lon) = unit_to_latlon(dir);
        let (u, v) = latlon_to_uv(lat, lon);
        let (cx, cy) = ((u * self.width as f32) as i32, (v * self.height as f32) as i32);
        let (w, ry) = (self.width as i32, reach as i32);
        let rx = ((reach as f32 / lat.cos().max(0.05)).ceil() as i32).min(w / 2);
        (cy - ry..=cy + ry).all(|y| {
            let row = y.clamp(0, self.height as i32 - 1) * w;
            (cx - rx..=cx + rx).all(|x| self.albedo_land_rgba[(row + x.rem_euclid(w)) as usize * 4 + 3] == 255)
        })
    }

    /// Mean land height (m, sea floor counted as 0) over the `[u0, u1) x
    /// [v0, v1)` texture-space box (u wraps, v clamps). The globe builds its
    /// displaced mesh from these box means so 4K peaks never alias into spikes.
    pub fn land_elev_box_mean_uv(&self, u0: f32, u1: f32, v0: f32, v1: f32) -> f32 {
        let (w, h) = (self.width as i32, self.height as i32);
        let x0 = (u0 * w as f32).floor() as i32;
        let x1 = ((u1 * w as f32).ceil() as i32).max(x0 + 1);
        let y0 = ((v0 * h as f32).floor() as i32).clamp(0, h - 1);
        let y1 = ((v1 * h as f32).ceil() as i32).clamp(y0 + 1, h);
        let mut sum = 0i64;
        for y in y0..y1 {
            let row = y as usize * self.width;
            for x in x0..x1 {
                sum += self.elev_i16[row + x.rem_euclid(w) as usize].max(0) as i64;
            }
        }
        sum as f32 / ((x1 - x0) * (y1 - y0)) as f32
    }
}

// ---------------------------------------------------------------------------
// Spherical math (free functions)
// ---------------------------------------------------------------------------

/// Right-handed unit sphere: Y = North Pole, Z = Prime Meridian, X = 90 deg E.
#[inline]
pub fn latlon_to_unit(lat_rad: f32, lon_rad: f32) -> Vec3 {
    let cl = lat_rad.cos();
    Vec3::new(cl * lon_rad.sin(), lat_rad.sin(), cl * lon_rad.cos())
}

/// Inverse of [`latlon_to_unit`]; `p` need not be normalized.
#[inline]
pub fn unit_to_latlon(p: Vec3) -> (f32, f32) {
    let n = p.normalize_or_zero();
    let lat = n.y.clamp(-1.0, 1.0).asin();
    let lon = n.x.atan2(n.z);
    (lat, lon)
}

/// `u = (lon + PI) / TAU` wrapped to `[0, 1)`, `v = (PI/2 - lat) / PI` clamped to `[0, 1]`.
#[inline]
pub fn latlon_to_uv(lat_rad: f32, lon_rad: f32) -> (f32, f32) {
    let raw = (lon_rad + PI) * (1.0 / TAU);
    let mut u = raw - raw.floor();
    if u >= 1.0 {
        u = 0.0;
    }
    let v = ((FRAC_PI_2 - lat_rad) * (1.0 / PI)).clamp(0.0, 1.0);
    (u, v)
}

/// Inverse of [`latlon_to_uv`]; returns `(lat_rad, lon_rad)` with lon in `[-PI, PI)`.
#[inline]
pub fn uv_to_latlon(u: f32, v: f32) -> (f32, f32) {
    let lat = FRAC_PI_2 - v.clamp(0.0, 1.0) * PI;
    let mut uw = u - u.floor();
    if uw >= 1.0 {
        uw = 0.0;
    }
    let lon = uw * TAU - PI;
    (lat, lon)
}

/// Great-circle distance in km (haversine, stable for tiny and antipodal spans).
#[inline]
pub fn great_circle_km(lat1: f32, lon1: f32, lat2: f32, lon2: f32) -> f32 {
    let dlat = (lat2 - lat1) as f64;
    let dlon = (lon2 - lon1) as f64;
    let a = (dlat * 0.5).sin().powi(2)
        + (lat1 as f64).cos() * (lat2 as f64).cos() * (dlon * 0.5).sin().powi(2);
    let c = 2.0 * a.sqrt().min(1.0).asin();
    (c * EARTH_RADIUS_KM as f64) as f32
}

// ---------------------------------------------------------------------------
// ContinuumWorld
// ---------------------------------------------------------------------------

pub struct ContinuumWorld {
    pub width: usize,
    pub height: usize,
    pub elev_m: Vec<f32>,
    pub ruggedness: Vec<u8>,
    pub arability: Vec<u8>,
    pub land_cond: Vec<u8>,
    pub water_class: Vec<u8>,
    /// Downstream unit tangent * 127 in raster space (+x east, +y south).
    pub river_flow: Vec<[i8; 2]>,
    pub river_rank: Vec<u8>,
    pub albedo_rgb: Vec<[u8; 3]>,
    pub overlays: Overlays,
    /// Real-world place names for founding cities / ports (`data/places.bin`,
    /// falling back to the curated `overlays.cities`).
    pub places: Vec<OverlayCity>,
    /// Lazily computed 8-connected component labels per era (0 = not traversable).
    land_components: [OnceLock<Vec<u32>>; 4],
    sea_components: [OnceLock<Vec<u32>>; 4],
    /// Lazily computed per-pixel base pathfinding multipliers per era (0.0 = impassable).
    land_base_mult: [OnceLock<Vec<f32>>; 4],
    sea_mult: [OnceLock<Vec<f32>>; 4],
    /// Lazily built spatial index over `overlays.rivers`.
    river_index: OnceLock<RiverIndex>,
    /// Lazily computed per-pixel 8-neighbor cross-river rank (3 bits per `RASTER_NEIGH` dir).
    river_edge_cross: OnceLock<Vec<u32>>,
}

impl ContinuumWorld {
    pub fn load(continuum_path: &Path, overlays_path: &Path) -> Result<Self, String> {
        let data = fs::read(continuum_path)
            .map_err(|e| format!("Failed reading {}: {e}", continuum_path.display()))?;
        let mut r = ByteReader::new(&data, "continuum.bin");
        if r.take(8)? != CONTINUUM_MAGIC {
            return Err("Invalid magic in continuum.bin".into());
        }
        let width = r.u32()? as usize;
        let height = r.u32()? as usize;
        let n = width
            .checked_mul(height)
            .filter(|&n| n > 0)
            .ok_or("continuum.bin has invalid dimensions")?;
        let expected = 16 + n * 14;
        if data.len() != expected {
            return Err(format!(
                "continuum.bin size {} != expected {} for {width}x{height}",
                data.len(),
                expected
            ));
        }

        let elev_m: Vec<f32> = r
            .take(n * 4)?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let ruggedness = r.take(n)?.to_vec();
        let arability = r.take(n)?.to_vec();
        let land_cond = r.take(n)?.to_vec();
        let water_class = r.take(n)?.to_vec();
        let river_flow: Vec<[i8; 2]> = r
            .take(n * 2)?
            .chunks_exact(2)
            .map(|b| [b[0] as i8, b[1] as i8])
            .collect();
        let river_rank = r.take(n)?.to_vec();
        let albedo_rgb: Vec<[u8; 3]> = r
            .take(n * 3)?
            .chunks_exact(3)
            .map(|b| [b[0], b[1], b[2]])
            .collect();

        let overlays = Overlays::load(overlays_path)?;
        let places = load_places(&overlays_path.with_file_name("places.bin"))
            .ok()
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| overlays.cities.clone());

        Ok(Self {
            width,
            height,
            elev_m,
            ruggedness,
            arability,
            land_cond,
            water_class,
            river_flow,
            river_rank,
            albedo_rgb,
            overlays,
            places,
            land_components: Default::default(),
            sea_components: Default::default(),
            land_base_mult: Default::default(),
            sea_mult: Default::default(),
            river_index: OnceLock::new(),
            river_edge_cross: OnceLock::new(),
        })
    }

    /// Load `data/continuum.bin` + `data/overlays.bin` relative to `data_dir`.
    pub fn load_dir(data_dir: &Path) -> Result<Self, String> {
        Self::load(&data_dir.join("continuum.bin"), &data_dir.join("overlays.bin"))
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    /// Wrap x around the antimeridian and clamp y at the poles.
    #[inline]
    pub fn wrap_px(&self, x: i32, y: i32) -> (usize, usize) {
        let w = self.width as i32;
        let h = self.height as i32;
        (x.rem_euclid(w) as usize, y.clamp(0, h - 1) as usize)
    }

    #[inline]
    pub fn latlon_to_px(&self, lat_rad: f32, lon_rad: f32) -> (usize, usize) {
        let (u, v) = latlon_to_uv(lat_rad, lon_rad);
        let x = ((u * self.width as f32).floor() as i32).rem_euclid(self.width as i32) as usize;
        let y = ((v * self.height as f32).floor() as i32).clamp(0, self.height as i32 - 1) as usize;
        (x, y)
    }

    /// Pixel centre `(lat_rad, lon_rad)`.
    #[inline]
    pub fn px_to_latlon(&self, x: usize, y: usize) -> (f32, f32) {
        let u = (x as f32 + 0.5) / self.width as f32;
        let v = (y as f32 + 0.5) / self.height as f32;
        uv_to_latlon(u, v)
    }

    #[inline]
    fn at(&self, lat_rad: f32, lon_rad: f32) -> usize {
        let (x, y) = self.latlon_to_px(lat_rad, lon_rad);
        self.idx(x, y)
    }

    #[inline]
    pub fn elev_at(&self, lat_rad: f32, lon_rad: f32) -> f32 {
        self.elev_m[self.at(lat_rad, lon_rad)]
    }

    /// Bilinear elevation in texture space (identical to GL_LINEAR sampling with
    /// REPEAT in u and CLAMP_TO_EDGE in v).
    pub fn elev_bilinear_uv(&self, u: f32, v: f32) -> f32 {
        let fx = u * self.width as f32 - 0.5;
        let fy = (v * self.height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = fx - x0;
        let ty = fy - y0;
        let (xa, ya) = self.wrap_px(x0 as i32, y0 as i32);
        let (xb, yb) = self.wrap_px(x0 as i32 + 1, y0 as i32 + 1);
        let e = |x: usize, y: usize| self.elev_m[self.idx(x, y)];
        let top = e(xa, ya) * (1.0 - tx) + e(xb, ya) * tx;
        let bot = e(xa, yb) * (1.0 - tx) + e(xb, yb) * tx;
        top * (1.0 - ty) + bot * ty
    }

    /// Arability in `[0, 1]`.
    #[inline]
    pub fn arability_at(&self, lat_rad: f32, lon_rad: f32) -> f32 {
        self.arability[self.at(lat_rad, lon_rad)] as f32 / 255.0
    }

    /// Overland conductance in `[0, 1]` (0 on water).
    #[inline]
    pub fn land_cond_at(&self, lat_rad: f32, lon_rad: f32) -> f32 {
        self.land_cond[self.at(lat_rad, lon_rad)] as f32 / 255.0
    }

    /// Ruggedness in `[0, 1]` (5x5 sub-block elevation std / 600 m).
    #[inline]
    pub fn ruggedness_at(&self, lat_rad: f32, lon_rad: f32) -> f32 {
        self.ruggedness[self.at(lat_rad, lon_rad)] as f32 / 255.0
    }

    #[inline]
    pub fn water_class_at(&self, lat_rad: f32, lon_rad: f32) -> u8 {
        self.water_class[self.at(lat_rad, lon_rad)]
    }

    #[inline]
    pub fn river_rank_at(&self, lat_rad: f32, lon_rad: f32) -> u8 {
        self.river_rank[self.at(lat_rad, lon_rad)]
    }

    fn river_index(&self) -> &RiverIndex {
        self.river_index.get_or_init(|| RiverIndex::build(&self.overlays.rivers))
    }

    /// Strongest river polyline crossed along segment `a -> b`, returning
    /// `(rank, cross_lat_rad, cross_lon_rad)` if any river is crossed.
    #[inline]
    pub fn river_crossing(&self, a: (f32, f32), b: (f32, f32)) -> Option<(u8, f32, f32)> {
        self.river_index().strongest_crossing(a, b, 1)
    }

    /// Strongest river polyline with `rank >= min_rank` crossed along `a -> b`.
    #[inline]
    pub fn river_crossing_at_least(&self, a: (f32, f32), b: (f32, f32), min_rank: u8) -> Option<(u8, f32, f32)> {
        self.river_index().strongest_crossing(a, b, min_rank)
    }

    /// Strongest river polyline rank (`0` = none, `2..=5` = minor..great river) crossed along `a -> b`.
    #[inline]
    pub fn river_crossing_rank(&self, a: (f32, f32), b: (f32, f32)) -> u8 {
        self.river_index().max_crossing_rank(a, b)
    }

    /// True if any river polyline with `rank >= min_rank` crosses `a -> b`.
    #[inline]
    pub fn has_river_crossing_at_least(&self, a: (f32, f32), b: (f32, f32), min_rank: u8) -> bool {
        self.river_index().has_crossing_at_least(a, b, min_rank)
    }

    /// All distinct river crossings along `a -> b` ordered by travel fraction, as `(rank, lat, lon)`.
    pub fn river_crossings_along(&self, a: (f32, f32), b: (f32, f32)) -> Vec<(u8, f32, f32)> {
        let mut hits = Vec::new();
        self.river_index().crossings_along(a, b, &mut hits);
        hits.into_iter().map(|(_, rank, lat, lon)| (rank, lat, lon)).collect()
    }

    /// Populate `out` with all distinct river crossings along `a -> b` ordered by travel fraction
    /// as `(t, rank, lat, lon)`, reusing `out`'s allocation across calls.
    #[inline]
    pub fn river_crossings_along_into(&self, a: (f32, f32), b: (f32, f32), out: &mut Vec<(f32, u8, f32, f32)>) {
        self.river_index().crossings_along(a, b, out);
    }

    /// Precomputed per-pixel 8-neighbor cross-river rank table (3 bits per `RASTER_NEIGH` direction).
    pub fn river_edge_cross_table(&self) -> &[u32] {
        self.river_edge_cross.get_or_init(|| {
            // Segment-driven rasterization over the ~7k river segments: each segment only
            // touches its small pixel bounding box and tests the 4 undirected forward edges,
            // setting both endpoints' 3-bit slots symmetrically.
            const FWD_DIRS: [(usize, usize, i32, i32); 4] = [
                (0, 1, 1, 0),
                (2, 3, 0, 1),
                (4, 7, 1, 1),
                (5, 6, -1, 1),
            ];
            let (w, h) = (self.width, self.height);
            let mut out = vec![0u32; w * h];
            let px_lon: Vec<f32> = (0..w).map(|x| ((x as f32 + 0.5) / w as f32) * TAU - PI).collect();
            let px_lat: Vec<f32> = (0..h).map(|y| FRAC_PI_2 - ((y as f32 + 0.5) / h as f32) * PI).collect();
            let inv_tau = w as f32 / TAU;
            let inv_pi = h as f32 / PI;
            let w_i32 = w as i32;
            let h_i32 = h as i32;

            for poly in &self.overlays.rivers {
                let rank = poly.rank.min(7);
                if rank == 0 || poly.points.len() < 2 {
                    continue;
                }
                let rank_u32 = rank as u32;
                for win in poly.points.windows(2) {
                    let (a_lat, a_lon) = win[0];
                    let (b_lat, b_lon) = win[1];
                    let dlon = b_lon - a_lon;
                    if dlon.abs() > PI {
                        continue;
                    }
                    if (b_lat - a_lat).abs() < 1e-7 && dlon.abs() < 1e-7 {
                        continue;
                    }
                    let seg = RiverSeg {
                        a_lat,
                        a_lon,
                        b_lat,
                        b_lon,
                        rank,
                    };
                    let s_min_lon = a_lon.min(b_lon);
                    let s_max_lon = a_lon.max(b_lon);
                    let s_min_lat = a_lat.min(b_lat);
                    let s_max_lat = a_lat.max(b_lat);

                    let px0 = ((s_min_lon + PI) * inv_tau - 0.5).floor() as i32 - 1;
                    let px1 = ((s_max_lon + PI) * inv_tau - 0.5).ceil() as i32 + 1;
                    let py0 = (((FRAC_PI_2 - s_max_lat) * inv_pi - 0.5).floor() as i32 - 1).clamp(0, h_i32 - 1);
                    let py1 = (((FRAC_PI_2 - s_min_lat) * inv_pi - 0.5).ceil() as i32 + 1).clamp(0, h_i32 - 1);

                    for py in py0..=py1 {
                        let y = py as usize;
                        let p0y = px_lat[y];
                        for px in px0..=px1 {
                            let x = px.rem_euclid(w_i32) as usize;
                            let p0x = px_lon[x];
                            let idx = y * w + x;
                            let cur_packed = out[idx];
                            for &(dir, opp, dx, dy) in &FWD_DIRS {
                                let ny_i = py + dy;
                                if ny_i >= h_i32 {
                                    continue;
                                }
                                let ny = ny_i as usize;
                                let nx = (x as i32 + dx).rem_euclid(w_i32) as usize;
                                let nidx = ny * w + nx;
                                let cur_f = (cur_packed >> (dir * 3)) & 7;
                                let cur_r = (out[nidx] >> (opp * 3)) & 7;
                                if cur_f >= rank_u32 && cur_r >= rank_u32 {
                                    continue;
                                }
                                let p1y = px_lat[ny];
                                let rx = RiverIndex::wrap_dlon(p0x, px_lon[nx]);
                                let ry = p1y - p0y;
                                let p1x = p0x + rx;
                                let no_wrap = (dx == 0) || (x > 0 && x + 1 < w);
                                if RiverIndex::intersect_seg(
                                    &seg,
                                    p0x,
                                    p0y,
                                    rx,
                                    ry,
                                    p0y.min(p1y),
                                    p0y.max(p1y),
                                    p0x.min(p1x),
                                    p0x.max(p1x),
                                    no_wrap,
                                )
                                .is_some()
                                {
                                    if rank_u32 > cur_f {
                                        out[idx] = (out[idx] & !(7 << (dir * 3))) | (rank_u32 << (dir * 3));
                                    }
                                    if rank_u32 > cur_r {
                                        out[nidx] = (out[nidx] & !(7 << (opp * 3))) | (rank_u32 << (opp * 3));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out
        })
    }

    /// Land for armies: class 0, plus a canal that is not yet open in `era`.
    #[inline]
    pub fn is_land_px(&self, x: usize, y: usize, era: Era) -> bool {
        let p = era.params();
        match self.water_class[self.idx(x, y)] {
            WATER_LAND => true,
            WATER_SUEZ => !p.suez_open,
            WATER_PANAMA => !p.panama_open,
            _ => false,
        }
    }

    /// Navigable by fleets in `era` (lakes are excluded: they are inland water).
    #[inline]
    pub fn is_navigable_water_px(&self, x: usize, y: usize, era: Era) -> bool {
        let p = era.params();
        match self.water_class[self.idx(x, y)] {
            WATER_COASTAL | WATER_OPEN_OCEAN => true,
            WATER_SUEZ => p.suez_open,
            WATER_PANAMA => p.panama_open,
            WATER_SEA_ICE => p.sea_ice_passable,
            _ => false,
        }
    }

    pub fn is_land(&self, lat_rad: f32, lon_rad: f32, era: Era) -> bool {
        let (x, y) = self.latlon_to_px(lat_rad, lon_rad);
        self.is_land_px(x, y, era)
    }

    pub fn is_navigable_water(&self, lat_rad: f32, lon_rad: f32, era: Era) -> bool {
        let (x, y) = self.latlon_to_px(lat_rad, lon_rad);
        self.is_navigable_water_px(x, y, era)
    }

    /// Search outward (true km distance, longitude-wrapped, pole-clamped) for the
    /// nearest pixel satisfying `pred`; returns its centre `(lat_rad, lon_rad)`.
    fn nearest_px_where(
        &self,
        lat_rad: f32,
        lon_rad: f32,
        max_px_radius: i32,
        pred: impl Fn(usize, usize) -> bool,
    ) -> Option<(f32, f32)> {
        let (cx, cy) = self.latlon_to_px(lat_rad, lon_rad);
        if pred(cx, cy) {
            return Some(self.px_to_latlon(cx, cy));
        }
        let r = max_px_radius.max(0);
        let mut best: Option<(f32, f32, f32)> = None;
        for dy in -r..=r {
            let y = cy as i32 + dy;
            if y < 0 || y >= self.height as i32 {
                continue;
            }
            for dx in -r..=r {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let (x, y) = self.wrap_px(cx as i32 + dx, y);
                if !pred(x, y) {
                    continue;
                }
                let (plat, plon) = self.px_to_latlon(x, y);
                let d = great_circle_km(lat_rad, lon_rad, plat, plon);
                if best.map_or(true, |(bd, _, _)| d < bd) {
                    best = Some((d, plat, plon));
                }
            }
        }
        best.map(|(_, la, lo)| (la, lo))
    }

    /// Nearest navigable water pixel centre (port placement / launch point).
    pub fn nearest_water_near(
        &self,
        lat_rad: f32,
        lon_rad: f32,
        era: Era,
        max_px_radius: i32,
    ) -> Option<(f32, f32)> {
        self.nearest_px_where(lat_rad, lon_rad, max_px_radius, |x, y| {
            self.is_navigable_water_px(x, y, era)
        })
    }

    /// Nearest land pixel centre (landing point).
    pub fn nearest_land_near(
        &self,
        lat_rad: f32,
        lon_rad: f32,
        era: Era,
        max_px_radius: i32,
    ) -> Option<(f32, f32)> {
        self.nearest_px_where(lat_rad, lon_rad, max_px_radius, |x, y| {
            self.is_land_px(x, y, era)
        })
    }

    /// 8-connected landmass id of pixel `(x, y)` in `era` (0 = not land).
    /// Two land pixels with different ids can never be joined by a land route.
    pub fn land_component(&self, x: usize, y: usize, era: Era) -> u32 {
        self.land_components[era.index()]
            .get_or_init(|| self.label_components(|x, y| self.is_land_px(x, y, era)))[self.idx(x, y)]
    }

    /// 8-connected navigable-water body id of pixel `(x, y)` (0 = not navigable).
    pub fn sea_component(&self, x: usize, y: usize, era: Era) -> u32 {
        self.sea_components[era.index()]
            .get_or_init(|| self.label_components(|x, y| self.is_navigable_water_px(x, y, era)))[self.idx(x, y)]
    }

    /// Precomputed per-pixel base overland cost multiplier (`0.0` = impassable).
    pub fn land_base_mult_table(&self, era: Era) -> &[f32] {
        self.land_base_mult[era.index()].get_or_init(|| {
            let p = era.params();
            let n = self.width * self.height;
            let mut out = vec![0.0f32; n];
            for i in 0..n {
                let wc = self.water_class[i];
                let passable = match wc {
                    WATER_LAND => true,
                    WATER_SUEZ => !p.suez_open,
                    WATER_PANAMA => !p.panama_open,
                    _ => false,
                };
                if !passable {
                    continue;
                }
                let cond = if wc == WATER_LAND {
                    self.land_cond[i] as f32 * (1.0 / 255.0)
                } else {
                    0.55
                };
                let base = 1.0 / cond.max(0.06);
                let r = self.river_rank[i] as f32 * (1.0 / 255.0);
                let river = ((r - 0.45) * (1.0 / (0.95 - 0.45))).clamp(0.0, 1.0);
                out[i] = base * (1.0 - 0.35 * river);
            }
            out
        })
    }

    /// Precomputed per-pixel sea cost multiplier (`0.0` = impassable).
    pub fn sea_mult_table(&self, era: Era) -> &[f32] {
        self.sea_mult[era.index()].get_or_init(|| {
            let p = era.params();
            let open_ocean_mult = if era == Era::Ancient { 2.6 } else { 1.0 };
            let n = self.width * self.height;
            let mut out = vec![0.0f32; n];
            for i in 0..n {
                out[i] = match self.water_class[i] {
                    WATER_COASTAL => 1.0,
                    WATER_OPEN_OCEAN => open_ocean_mult,
                    WATER_SUEZ if p.suez_open => 1.0,
                    WATER_PANAMA if p.panama_open => 1.0,
                    WATER_SEA_ICE if p.sea_ice_passable => 1.8,
                    _ => 0.0,
                };
            }
            out
        })
    }

    fn label_components(&self, pred: impl Fn(usize, usize) -> bool) -> Vec<u32> {
        let (w, h) = (self.width, self.height);
        let mut label = vec![0u32; w * h];
        let mut next = 1u32;
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for sy in 0..h {
            for sx in 0..w {
                if label[sy * w + sx] != 0 || !pred(sx, sy) {
                    continue;
                }
                label[sy * w + sx] = next;
                stack.push((sx, sy));
                while let Some((x, y)) = stack.pop() {
                    for dy in -1i32..=1 {
                        let ny = y as i32 + dy;
                        if ny < 0 || ny >= h as i32 {
                            continue;
                        }
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = (x as i32 + dx).rem_euclid(w as i32) as usize;
                            let ni = ny as usize * w + nx;
                            if label[ni] == 0 && pred(nx, ny as usize) {
                                label[ni] = next;
                                stack.push((nx, ny as usize));
                            }
                        }
                    }
                }
                next += 1;
            }
        }
        label
    }

    pub fn nearest_city(&self, lat_rad: f32, lon_rad: f32, max_km: f32) -> Option<(&OverlayCity, f32)> {
        let mut best: Option<(&OverlayCity, f32)> = None;
        for city in &self.overlays.cities {
            let d = great_circle_km(lat_rad, lon_rad, city.lat_rad, city.lon_rad);
            if d <= max_km && best.map_or(true, |(_, bd)| d < bd) {
                best = Some((city, d));
            }
        }
        best
    }

    /// Best real place within `max_km` whose name is not `is_used`: the closest
    /// one, with each `pop_rank` step worth 6 km so a famous city beats a
    /// village that is only a little nearer.
    pub fn nearest_unused_place(
        &self,
        lat_rad: f32,
        lon_rad: f32,
        max_km: f32,
        is_used: impl Fn(&str) -> bool,
    ) -> Option<&OverlayCity> {
        let mut best: Option<(&OverlayCity, f32)> = None;
        for p in &self.places {
            let d = great_circle_km(lat_rad, lon_rad, p.lat_rad, p.lon_rad);
            if d > max_km {
                continue;
            }
            let score = d + 6.0 * (10.0 - p.pop_rank.min(10) as f32);
            if best.map_or(true, |(_, bs)| score < bs) && !is_used(&p.name) {
                best = Some((p, score));
            }
        }
        best.map(|(p, _)| p)
    }

    pub fn find_city(&self, name: &str) -> Option<&OverlayCity> {
        self.overlays
            .cities
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    fn world() -> &'static ContinuumWorld {
        static W: OnceLock<ContinuumWorld> = OnceLock::new();
        W.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
            ContinuumWorld::load_dir(&dir).expect("load continuum + overlays")
        })
    }

    fn ll(lat_deg: f32, lon_deg: f32) -> (f32, f32) {
        (lat_deg.to_radians(), lon_deg.to_radians())
    }

    #[test]
    fn loads_continuum_and_overlays() {
        let w = world();
        assert_eq!((w.width, w.height), (1440, 720));
        let n = w.width * w.height;
        assert_eq!(w.elev_m.len(), n);
        assert_eq!(w.river_flow.len(), n);
        assert_eq!(w.albedo_rgb.len(), n);
        assert!(w.water_class.iter().all(|&c| c <= WATER_PANAMA));
        assert!(w.water_class.iter().any(|&c| c == WATER_SUEZ));
        assert!(w.water_class.iter().any(|&c| c == WATER_PANAMA));
        assert!(!w.overlays.coastlines.is_empty());
        assert!(!w.overlays.rivers.is_empty());
        assert!(!w.overlays.cities.is_empty());
        let (lat, lon) = ll(48.86, 2.35);
        let (c, d) = w.nearest_city(lat, lon, 200.0).expect("a city near Paris");
        assert!(d < 200.0, "{} at {d} km", c.name);
    }

    fn atlas() -> &'static VisualAtlas {
        static A: OnceLock<VisualAtlas> = OnceLock::new();
        A.get_or_init(|| {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/visual_4k.bin");
            VisualAtlas::load(&path).expect("load data/visual_4k.bin (uv run scripts/bake_continuum.py)")
        })
    }

    #[test]
    fn visual_atlas_is_crisp_4k_relief() {
        let a = atlas();
        assert_eq!((a.width, a.height), (4096, 2048));
        assert_eq!(a.albedo_land_rgba.len(), 4096 * 2048 * 4);
        assert_eq!(a.elev_i16.len(), 4096 * 2048);
        let mask = |lat: f32, lon: f32| {
            let (la, lo) = ll(lat, lon);
            a.land_mask_at(la, lo)
        };
        assert!(mask(48.86, 2.35) > 200, "Paris mask {}", mask(48.86, 2.35));
        assert!(mask(30.0, -40.0) < 10, "mid-Atlantic mask {}", mask(30.0, -40.0));
        assert!(mask(35.90, 14.45) > 100, "Malta mask {}", mask(35.90, 14.45));
        // Coastlines are anti-aliased, not a hard 0/255 step.
        let partial = a.albedo_land_rgba.chunks_exact(4).filter(|p| p[3] > 0 && p[3] < 255).count();
        assert!(partial > 50_000, "{partial} anti-aliased coast texels");
        let (la, lo) = ll(46.54, 7.96); // Jungfrau
        assert!(a.elev_at(la, lo) > 2000.0, "Alps elev {}", a.elev_at(la, lo));
        let (la, lo) = ll(30.0, -40.0);
        assert!(a.elev_at(la, lo) < -2000.0, "mid-Atlantic depth {}", a.elev_at(la, lo));
        // 4K resolves relief the 0.25 deg block mean smooths away.
        let w = world();
        let (la, lo) = ll(27.99, 86.93); // Everest
        assert!(a.elev_at(la, lo) > w.elev_at(la, lo), "4K {} vs 0.25deg {}", a.elev_at(la, lo), w.elev_at(la, lo));
        // Box means: ~0 over open ocean, high over the Himalaya.
        let (u, v) = latlon_to_uv(ll(30.0, -40.0).0, ll(30.0, -40.0).1);
        assert_eq!(a.land_elev_box_mean_uv(u, u + 1.0 / 512.0, v, v + 1.0 / 256.0), 0.0);
        let (u, v) = latlon_to_uv(ll(28.0, 86.9).0, ll(28.0, 86.9).1);
        assert!(a.land_elev_box_mean_uv(u - 1.0 / 1024.0, u + 1.0 / 1024.0, v - 1.0 / 512.0, v + 1.0 / 512.0) > 3000.0);
    }

    #[test]
    fn places_are_real_world_names() {
        let w = world();
        assert!(w.places.len() > 500, "{} places", w.places.len());
        for &(name, lat, lon) in &[
            ("Amsterdam", 52.37, 4.90),
            ("Nuuk", 64.18, -51.72),
            ("St. John's", 47.56, -52.71),
            ("Venice", 45.44, 12.33),
            ("Hamburg", 53.55, 10.0),
            ("Reykjavík", 64.15, -21.94),
            ("Lisbon", 38.72, -9.14),
        ] {
            let (la, lo) = ll(lat, lon);
            let p = w
                .nearest_unused_place(la, lo, 160.0, |_| false)
                .unwrap_or_else(|| panic!("no place near {name}"));
            assert_eq!(p.name, name);
            assert!(great_circle_km(la, lo, p.lat_rad, p.lon_rad) < 25.0);
        }
        // A used name falls through to the next real place nearby.
        let (la, lo) = ll(52.37, 4.90);
        let p = w.nearest_unused_place(la, lo, 160.0, |n| n == "Amsterdam").expect("a Dutch neighbour");
        assert_ne!(p.name, "Amsterdam");
        assert!(great_circle_km(la, lo, p.lat_rad, p.lon_rad) < 160.0);
        assert!(w.nearest_unused_place(la, lo, 160.0, |_| true).is_none());
        // Mid-ocean has no place.
        let (la, lo) = ll(30.0, -40.0);
        assert!(w.nearest_unused_place(la, lo, 160.0, |_| false).is_none());
    }

    #[test]
    fn unit_and_uv_round_trip() {
        for lat_deg in (-85..=85).step_by(17) {
            for lon_deg in (-175..=175).step_by(25) {
                let (lat, lon) = ll(lat_deg as f32, lon_deg as f32);
                let p = latlon_to_unit(lat, lon);
                assert!((p.length() - 1.0).abs() < 1e-5);
                let (la, lo) = unit_to_latlon(p * 3.7);
                assert!((la - lat).abs() < 1e-4, "lat {lat} vs {la}");
                assert!((lo - lon).abs() < 1e-4, "lon {lon} vs {lo}");

                let (u, v) = latlon_to_uv(lat, lon);
                assert!((0.0..1.0).contains(&u) && (0.0..=1.0).contains(&v));
                let (la, lo) = uv_to_latlon(u, v);
                assert!((la - lat).abs() < 1e-5);
                assert!((lo - lon).abs() < 1e-5);
            }
        }
        // Convention checks: prime meridian -> +Z, 90E -> +X, north pole -> +Y.
        assert!((latlon_to_unit(0.0, 0.0) - Vec3::Z).length() < 1e-6);
        assert!((latlon_to_unit(0.0, FRAC_PI_2) - Vec3::X).length() < 1e-6);
        assert!((latlon_to_unit(FRAC_PI_2, 0.0) - Vec3::Y).length() < 1e-6);
        // Antimeridian wraps into [0, 1).
        let (u, _) = latlon_to_uv(0.0, PI);
        assert!(u.abs() < 1e-6);
    }

    #[test]
    fn pixel_mapping_matches_baker() {
        let w = world();
        // baker: x = floor((lon + 180) / 0.25), y = floor((90 - lat) / 0.25)
        let (x, y) = w.latlon_to_px(48.86_f32.to_radians(), 2.35_f32.to_radians());
        assert_eq!((x, y), (729, 164));
        for &(x, y) in &[(0usize, 0usize), (729, 164), (1439, 719), (720, 360)] {
            let (lat, lon) = w.px_to_latlon(x, y);
            assert_eq!(w.latlon_to_px(lat, lon), (x, y));
        }
    }

    #[test]
    fn great_circle_sanity() {
        let (a, b) = ll(48.8566, 2.3522); // Paris
        let (c, d) = ll(51.5074, -0.1278); // London
        let km = great_circle_km(a, b, c, d);
        assert!((km - 344.0).abs() < 6.0, "Paris-London {km} km");
        assert!(great_circle_km(0.0, 0.0, 0.0, PI) > 20_000.0);
    }

    #[test]
    fn fertile_capitals_are_conductive_land() {
        let w = world();
        for &(name, lat, lon) in &[
            ("Paris", 48.86, 2.35),
            ("Vienna", 48.21, 16.37),
            ("Istanbul", 41.02, 28.95),
            ("Cairo", 30.04, 31.24),
            ("New Orleans", 29.95, -90.07),
        ] {
            let (la, lo) = ll(lat, lon);
            // Allow a 1 px nudge: cities sit on coasts/rivers at 0.25 deg.
            let (la, lo) = w.nearest_land_near(la, lo, Era::Napoleonic, 1).unwrap_or((la, lo));
            assert!(w.is_land(la, lo, Era::Napoleonic), "{name} not land");
            let ar = w.arability_at(la, lo);
            let cond = w.land_cond_at(la, lo);
            assert!(ar > 0.30, "{name} arability {ar}");
            assert!(cond > 0.45, "{name} land_cond {cond}");
        }
    }

    #[test]
    fn mountains_are_low_conductance_land() {
        let w = world();
        for &(name, lat, lon) in &[
            ("Alps (Jungfrau)", 46.54, 7.96),
            ("Himalaya (Everest)", 27.99, 86.93),
            ("Himalaya (Annapurna)", 28.60, 83.82),
        ] {
            let (la, lo) = ll(lat, lon);
            assert!(w.is_land(la, lo, Era::Napoleonic), "{name} not land");
            let cond = w.land_cond_at(la, lo);
            assert!(cond < 0.30, "{name} land_cond {cond}");
            assert!(w.elev_at(la, lo) > 1500.0, "{name} elev {}", w.elev_at(la, lo));
        }
    }

    #[test]
    fn seas_are_navigable() {
        let w = world();
        for &(name, lat, lon) in &[
            ("Mid-Atlantic", 30.0, -40.0),
            ("Bay of Biscay", 45.5, -5.0),
            ("Western Med", 39.0, 5.0),
            ("Eastern Med", 34.0, 25.0),
        ] {
            let (la, lo) = ll(lat, lon);
            for era in Era::ALL {
                assert!(w.is_navigable_water(la, lo, era), "{name} not navigable in {era:?}");
                assert!(!w.is_land(la, lo, era), "{name} is land in {era:?}");
            }
        }
    }

    #[test]
    fn single_leg_reach_grows_by_era() {
        let reach: Vec<f32> = Era::ALL.iter().map(|e| e.params().shipping_max_km).collect();
        assert_eq!(reach, vec![1200.0, 3200.0, 6500.0, 14000.0]);
    }

    #[test]
    fn canal_labels_follow_the_era() {
        assert_eq!(canal_label(WATER_SUEZ, Era::Napoleonic), Some("Suez isthmus (canal opens in Railway Age)"));
        assert_eq!(canal_label(WATER_SUEZ, Era::Rail), Some("Suez Canal (open)"));
        assert_eq!(canal_label(WATER_PANAMA, Era::Rail), Some("Panama isthmus (canal opens in Modern era)"));
        assert_eq!(canal_label(WATER_PANAMA, Era::Modern), Some("Panama Canal (open)"));
        assert_eq!(canal_label(WATER_COASTAL, Era::Modern), None);
    }

    #[test]
    fn suez_opens_in_rail_era() {
        let w = world();
        let idx = w
            .water_class
            .iter()
            .position(|&c| c == WATER_SUEZ)
            .expect("suez pixels");
        let (x, y) = (idx % w.width, idx / w.width);
        let (lat, lon) = w.px_to_latlon(x, y);
        assert!((lat.to_degrees() - 30.6).abs() < 1.5 && (lon.to_degrees() - 32.4).abs() < 1.5);
        assert!(w.is_land_px(x, y, Era::Napoleonic));
        assert!(!w.is_navigable_water_px(x, y, Era::Napoleonic));
        assert!(!w.is_land_px(x, y, Era::Rail));
        assert!(w.is_navigable_water_px(x, y, Era::Rail));
        // Panama only in the modern era.
        let idx = w.water_class.iter().position(|&c| c == WATER_PANAMA).unwrap();
        let (x, y) = (idx % w.width, idx / w.width);
        assert!(w.is_land_px(x, y, Era::Rail));
        assert!(w.is_navigable_water_px(x, y, Era::Modern));
    }

    #[test]
    fn nearest_water_finds_coasts_not_inland() {
        let w = world();
        for &(name, lat, lon) in &[
            ("Marseille", 43.30, 5.37),
            ("London", 51.51, -0.13),
            ("Istanbul", 41.02, 28.95),
        ] {
            let (la, lo) = ll(lat, lon);
            let (wl, wo) = w
                .nearest_water_near(la, lo, Era::Napoleonic, 6)
                .unwrap_or_else(|| panic!("no water near {name}"));
            assert!(w.is_navigable_water(wl, wo, Era::Napoleonic));
            let d = great_circle_km(la, lo, wl, wo);
            assert!(d < 150.0, "{name} water {d} km away");
            let c = w.water_class_at(wl, wo);
            assert!(c == WATER_COASTAL || c == WATER_OPEN_OCEAN, "{name} class {c}");
        }
        for &(name, lat, lon) in &[("Moscow", 55.76, 37.62), ("Denver", 39.74, -104.99)] {
            let (la, lo) = ll(lat, lon);
            assert!(
                w.nearest_water_near(la, lo, Era::Napoleonic, 6).is_none(),
                "unexpected water near {name}"
            );
            assert!(w.nearest_land_near(la, lo, Era::Napoleonic, 2).is_some());
        }
    }

    #[test]
    fn river_index_detects_crossings_without_false_bank_hits() {
        let w = world();
        // Crossing the Rhine east-west near Strasbourg (~48.6N, 7.2E -> 8.2E).
        let rhine = w.river_crossing(ll(48.6, 7.2), ll(48.6, 8.2));
        assert!(rhine.is_some_and(|(r, _, _)| r >= 4), "expected Rhine crossing rank >= 4, got {rhine:?}");
        // Crossing the Danube north-south near Belgrade (~45.3N -> 44.3N, 20.5E).
        let danube = w.river_crossing(ll(45.3, 20.5), ll(44.3, 20.5));
        assert!(danube.is_some_and(|(r, _, _)| r == 5), "expected Danube crossing rank 5, got {danube:?}");
        // Marching parallel strictly west of the Rhine (~7.1E) should not falsely trigger a crossing.
        let parallel = w.river_crossing(ll(48.4, 7.1), ll(48.8, 7.1));
        assert!(parallel.is_none(), "expected no crossing along west bank, got {parallel:?}");
        // Precomputed 8-neighbor edge table must record crossings on river-adjacent pixels.
        let tbl = w.river_edge_cross_table();
        assert_eq!(tbl.len(), w.width * w.height);
        let river_edges = tbl.iter().filter(|&&v| v != 0).count();
        assert!(river_edges > 2_000, "expected thousands of river-crossing pixels, got {river_edges}");
    }
}
