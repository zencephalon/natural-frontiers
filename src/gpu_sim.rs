//! OpenGL 3.3 Core sparse top-K GPU fluid-influence simulator.
//!
//! Pure `#version 330 core` fragment-shader ping-pong over 4-attachment MRT
//! framebuffers at the full 1440x720 continuum resolution (no compute shaders,
//! so it runs on macOS' GL 4.1 core profile).
//!
//! Instead of dense per-polity attachments (capped at 8 polities), each texel
//! stores the **top-4 `(polity_id, value)` pairs** sorted descending for land
//! and top-4 for naval sea control (still 4 MRT attachments total, supporting
//! up to 64+ polities at flat memory and bandwidth):
//!
//! * attachment 0 (`RGBA8UI`):  top-4 land polity IDs (`255` = empty)
//! * attachment 1 (`RGBA32F`):  top-4 land influence values (sorted descending)
//! * attachment 2 (`RGBA8UI`):  top-4 sea polity IDs (`255` = empty)
//! * attachment 3 (`RGBA32F`):  top-4 naval sea control values (sorted descending)
//!
//! Sources (cities, ports, armies, fleets) are binned on the CPU into a coarse
//! `90x45` (`16x16` px) tile index and baked in a single full-screen pass into
//! a sparse top-4 source MRT (`src_field`), so the PDE pass costs four texel
//! fetches for all sources regardless of their count (up to [`MAX_SOURCES`]
//! per kind) without needing integer-attachment blending or compute atomics.
//!
//! Stability: every candidate polity in the 3x3 neighbourhood + local source is
//! integrated in one semi-implicit (Jacobi-style) update,
//! `L' = (L + dt*(D*sum_k*L_k + S*T)) / (1 + dt*(D*sum_k + S + decay + compete*others))`.
//! Every update is a convex combination of the old value, the 3x3 neighbourhood
//! and the source target, so it is positive, bounded and stable for any `dt`.

use crate::continuum::{ContinuumWorld, Era, MAX_POLITIES};
use eframe::glow::{self, HasContext};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::num::NonZeroU32;
use std::ops::Index;

pub const SIM_W: usize = 1440;
pub const SIM_H: usize = 720;
pub const SNAP_W: usize = 240;
pub const SNAP_H: usize = 120;
/// Top-K polities retained per texel for land and sea separately.
pub const TOP_K: usize = 4;
/// Sentinel polity ID for an unused top-K slot.
pub const EMPTY_POLITY: u8 = 255;
/// Max sources per kind (land and sea each).
pub const MAX_SOURCES: usize = 2048;
/// Field values are clamped to `[0, FIELD_MAX]`.
pub const FIELD_MAX: f32 = 1.5;
/// Below this a polity is considered absent from a location.
pub const MIN_PRESENCE: f32 = 0.02;

const SRC_TEX_W: i32 = MAX_SOURCES as i32;
const SRC_TEX_H: i32 = 4; // rows 0..1 = land, rows 2..3 = sea
const TILE_PX: usize = 16;
const TILES_X: usize = SIM_W / TILE_PX; // 90
const TILES_Y: usize = SIM_H / TILE_PX; // 45
const TILE_LIST_W: usize = 1024;
const TILE_LIST_H: usize = 64;
const TILE_LIST_CAP: usize = TILE_LIST_W * TILE_LIST_H;
/// Activity tiles (`180x90` of `8x8` px). Most of the world holds no influence,
/// so the PDE only visits tiles that do, plus a one-tile ring they can spread into.
const ACT_PX: usize = 8;
pub(crate) const ACT_W: usize = SIM_W / ACT_PX;
pub(crate) const ACT_H: usize = SIM_H / ACT_PX;
/// Influence spreads at most 1 px per substep, so the one-tile ring stays exact
/// for this many substeps before the mask has to be rebuilt.
const ACT_SUBSTEPS: u32 = ACT_PX as u32;

/// Legacy 8-polity dense binary sidecar magic (`*.field`).
pub const FIELD_SNAPSHOT_MAGIC_V1: &[u8; 8] = b"NFRS0001";
/// Sparse top-4 binary [`FieldSnapshot`] sidecar magic (`*.field`).
pub const FIELD_SNAPSHOT_MAGIC: &[u8; 8] = b"NFRS0002";

static ZERO_F32: f32 = 0.0;

// ---------------------------------------------------------------------------
// Public data types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldSource {
    pub lat_rad: f32,
    pub lon_rad: f32,
    /// Gaussian e-folding radius in radians (`g = exp(-(d / r)^2)`).
    pub radius_rad: f32,
    /// Relaxation rate toward the source target (1 / day).
    pub strength: f32,
    pub polity: u8,
}

/// Sparse top-4 `(polity_id, value)` cell, always maintained sorted descending
/// by value with [`EMPTY_POLITY`] / `0.0` in unused trailing slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldCell {
    pub ids: [u8; TOP_K],
    pub vals: [f32; TOP_K],
}

impl Default for FieldCell {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl FieldCell {
    pub const EMPTY: Self = Self {
        ids: [EMPTY_POLITY; TOP_K],
        vals: [0.0; TOP_K],
    };

    /// Single-polity cell (useful in tests and mock snapshots).
    pub fn single(pid: usize, val: f32) -> Self {
        let mut c = Self::EMPTY;
        c.set(pid, val);
        c
    }

    /// Pack the top-4 entries of a dense slice into a [`FieldCell`].
    pub fn from_dense(vals: &[f32]) -> Self {
        let mut c = Self::EMPTY;
        for (pid, &v) in vals.iter().enumerate().take(MAX_POLITIES) {
            if v > 0.0 {
                c.insert_sorted(pid as u8, v);
            }
        }
        c
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vals[0] <= 0.0 || self.ids[0] == EMPTY_POLITY
    }

    #[inline]
    pub fn get(&self, pid: usize) -> f32 {
        if pid >= MAX_POLITIES {
            return 0.0;
        }
        let target = pid as u8;
        for k in 0..TOP_K {
            if self.ids[k] == target {
                return self.vals[k];
            }
            if self.vals[k] <= 0.0 {
                break;
            }
        }
        0.0
    }

    #[inline]
    pub fn total(&self) -> f32 {
        self.vals[0] + self.vals[1] + self.vals[2] + self.vals[3]
    }

    /// Iterate over active `(polity_id, value)` entries in descending order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        (0..TOP_K)
            .take_while(|&k| self.vals[k] > 0.0 && (self.ids[k] as usize) < MAX_POLITIES)
            .map(|k| (self.ids[k] as usize, self.vals[k]))
    }

    /// Set `pid`'s value (removing it if `val <= 0.0`), maintaining descending
    /// top-4 order.
    pub fn set(&mut self, pid: usize, val: f32) {
        if pid >= MAX_POLITIES {
            return;
        }
        let target = pid as u8;
        // Remove existing entry for `pid` if present.
        if let Some(pos) = (0..TOP_K).find(|&k| self.ids[k] == target) {
            for j in pos..TOP_K - 1 {
                self.ids[j] = self.ids[j + 1];
                self.vals[j] = self.vals[j + 1];
            }
            self.ids[TOP_K - 1] = EMPTY_POLITY;
            self.vals[TOP_K - 1] = 0.0;
        }
        if val > 0.0 {
            self.insert_sorted(target, val);
        }
    }

    /// Add `delta` to `pid`'s value (used during bilinear / scatter merges).
    pub fn add(&mut self, pid: usize, delta: f32) {
        if delta <= 0.0 || pid >= MAX_POLITIES {
            return;
        }
        let cur = self.get(pid);
        self.set(pid, cur + delta);
    }

    /// Insert a polity known not to be present yet, keeping top-4 descending.
    #[inline]
    fn insert_sorted(&mut self, id: u8, val: f32) {
        if val <= self.vals[TOP_K - 1] || id == EMPTY_POLITY {
            return;
        }
        let mut pos = TOP_K - 1;
        while pos > 0 && val > self.vals[pos - 1] {
            self.ids[pos] = self.ids[pos - 1];
            self.vals[pos] = self.vals[pos - 1];
            pos -= 1;
        }
        self.ids[pos] = id;
        self.vals[pos] = val;
    }

    /// `(winner_polity, winner_val, runner_up_val)`; `None` if nobody is present.
    #[inline]
    pub fn dominant(&self) -> Option<(usize, f32, f32)> {
        if self.vals[0] >= MIN_PRESENCE && (self.ids[0] as usize) < MAX_POLITIES {
            let ru = if (self.ids[1] as usize) < MAX_POLITIES {
                self.vals[1].max(0.0)
            } else {
                0.0
            };
            Some((self.ids[0] as usize, self.vals[0], ru))
        } else {
            None
        }
    }

    /// Construct from raw `(ids, vals)` arrays, sanitizing and sorting descending.
    pub fn from_raw(ids: [u8; TOP_K], vals: [f32; TOP_K]) -> Self {
        let mut out = Self::EMPTY;
        for k in 0..TOP_K {
            let id = ids[k];
            let v = vals[k];
            if (id as usize) < MAX_POLITIES && v > 0.0 {
                out.add(id as usize, v);
            }
        }
        out
    }
}

impl Index<usize> for FieldCell {
    type Output = f32;

    #[inline]
    fn index(&self, pid: usize) -> &f32 {
        if pid < MAX_POLITIES {
            let target = pid as u8;
            for k in 0..TOP_K {
                if self.ids[k] == target {
                    return &self.vals[k];
                }
                if self.vals[k] <= 0.0 {
                    break;
                }
            }
        }
        &ZERO_F32
    }
}

/// Uniforms for one simulation substep (see [`crate::continuum::EraParams`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSimParams {
    /// Substep length in days.
    pub dt: f32,
    pub land_diff: f32,
    pub mountain_barrier_m: f32,
    pub river_boost: f32,
    pub river_advect: f32,
    pub coastal_spill: f32,
    pub shelf_land_decay: f32,
    pub land_decay: f32,
    pub compete: f32,
    pub sea_coastal_diff: f32,
    pub sea_ocean_diff: f32,
    /// 0 unless sea ice is passable.
    pub sea_ice_diff: f32,
    pub sea_decay: f32,
    pub sea_compete: f32,
    pub suez_open: bool,
    pub panama_open: bool,
    /// Level the sources relax toward (below `FIELD_MAX`).
    pub source_target: f32,
    /// Per-polity overland diffusion rates.
    pub polity_land_diff: [f32; MAX_POLITIES],
    /// Per-polity overland decay rates.
    pub polity_land_decay: [f32; MAX_POLITIES],
    /// Per-polity sea diffusion scale factors.
    pub polity_sea_scale: [f32; MAX_POLITIES],
    /// Per-polity sea decay rates.
    pub polity_sea_decay: [f32; MAX_POLITIES],
}

impl GpuSimParams {
    /// Largest substep (days) that keeps the semi-implicit diffusion in its
    /// accurate regime (`dt * D * sum_k <~ 1.5` on open plains), capped at 0.25.
    pub fn max_substep_days(era: Era) -> f32 {
        Self::max_substep_days_for_diff(era.params().land_diff_rate)
    }

    /// Substep cap for an arbitrary peak polity diffusion rate.
    pub fn max_substep_days_for_diff(max_land_diff: f32) -> f32 {
        (1.5 / (11.0 * max_land_diff.max(0.05))).clamp(0.03, 0.25)
    }

    pub fn from_era(era: Era, dt_days: f32) -> Self {
        let p = era.params();
        Self {
            dt: dt_days.max(0.0),
            land_diff: p.land_diff_rate,
            mountain_barrier_m: p.mountain_barrier_m.max(1.0),
            river_boost: p.river_boost,
            river_advect: p.river_advect,
            coastal_spill: p.coastal_spill,
            shelf_land_decay: p.shelf_land_decay,
            land_decay: p.land_decay,
            compete: p.compete,
            sea_coastal_diff: p.sea_coastal_diff,
            sea_ocean_diff: p.sea_ocean_diff,
            sea_ice_diff: if p.sea_ice_passable { 0.25 * p.sea_ocean_diff } else { 0.0 },
            sea_decay: p.sea_decay,
            sea_compete: p.compete * 0.8,
            suez_open: p.suez_open,
            panama_open: p.panama_open,
            source_target: 1.25,
            polity_land_diff: [p.land_diff_rate; MAX_POLITIES],
            polity_land_decay: [p.land_decay; MAX_POLITIES],
            polity_sea_scale: [1.0; MAX_POLITIES],
            polity_sea_decay: [p.sea_decay; MAX_POLITIES],
        }
    }
}

/// CPU cache of the sparse top-4 fields at 240x120 (1.5 deg), row 0 = north edge.
#[derive(Clone, Debug)]
pub struct FieldSnapshot {
    pub width: usize,
    pub height: usize,
    pub land: Vec<FieldCell>,
    pub sea: Vec<FieldCell>,
    /// Simulated days at the time of readback.
    pub sim_days: f64,
}

impl Default for FieldSnapshot {
    fn default() -> Self {
        Self::new()
    }
}

impl FieldSnapshot {
    pub fn new() -> Self {
        Self {
            width: SNAP_W,
            height: SNAP_H,
            land: vec![FieldCell::EMPTY; SNAP_W * SNAP_H],
            sea: vec![FieldCell::EMPTY; SNAP_W * SNAP_H],
            sim_days: 0.0,
        }
    }

    #[inline]
    fn bilinear_coords(&self, lat_rad: f32, lon_rad: f32) -> (usize, usize, usize, usize, f32, f32) {
        let (u, v) = crate::continuum::latlon_to_uv(lat_rad, lon_rad);
        let (w, h) = (self.width as i32, self.height as i32);
        let fx = u * w as f32 - 0.5;
        let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = fx - x0;
        let ty = fy - y0;
        let xa = (x0 as i32).rem_euclid(w) as usize;
        let xb = (x0 as i32 + 1).rem_euclid(w) as usize;
        let ya = y0 as usize;
        let yb = (y0 as i32 + 1).min(h - 1) as usize;
        (ya * self.width + xa, ya * self.width + xb, yb * self.width + xa, yb * self.width + xb, tx, ty)
    }

    #[inline]
    fn bilinear(&self, data: &[FieldCell], lat_rad: f32, lon_rad: f32) -> FieldCell {
        let (ia, ib, ic, id, tx, ty) = self.bilinear_coords(lat_rad, lon_rad);
        let ca = &data[ia];
        let cb = &data[ib];
        let cc = &data[ic];
        let cd = &data[id];
        // Fast path: all four corners empty.
        if ca.is_empty() && cb.is_empty() && cc.is_empty() && cd.is_empty() {
            return FieldCell::EMPTY;
        }
        let wa = (1.0 - tx) * (1.0 - ty);
        let wb = tx * (1.0 - ty);
        let wc = (1.0 - tx) * ty;
        let wd = tx * ty;
        // Fast path (~90% of queries): every non-empty corner holds the same single polity.
        if ca.ids[1] == EMPTY_POLITY
            && cb.ids[1] == EMPTY_POLITY
            && cc.ids[1] == EMPTY_POLITY
            && cd.ids[1] == EMPTY_POLITY
        {
            let mut p = EMPTY_POLITY;
            let mut single = true;
            for c in [ca, cb, cc, cd] {
                if !c.is_empty() {
                    if p == EMPTY_POLITY {
                        p = c.ids[0];
                    } else if c.ids[0] != p {
                        single = false;
                        break;
                    }
                }
            }
            if single && (p as usize) < MAX_POLITIES {
                let v = ca.vals[0] * wa + cb.vals[0] * wb + cc.vals[0] * wc + cd.vals[0] * wd;
                if v > 0.0 {
                    return FieldCell {
                        ids: [p, EMPTY_POLITY, EMPTY_POLITY, EMPTY_POLITY],
                        vals: [v, 0.0, 0.0, 0.0],
                    };
                }
                return FieldCell::EMPTY;
            }
        }
        // General case: merge matching polity IDs across the 4 corners (at most 16 entries).
        let mut ids = [EMPTY_POLITY; 16];
        let mut vals = [0.0f32; 16];
        let mut n = 0usize;
        for (cell, w) in [(ca, wa), (cb, wb), (cc, wc), (cd, wd)] {
            if w <= 0.0 || cell.is_empty() {
                continue;
            }
            for (pid, v) in cell.iter() {
                let contrib = v * w;
                let p = pid as u8;
                if let Some(pos) = (0..n).find(|&k| ids[k] == p) {
                    vals[pos] += contrib;
                } else if n < 16 {
                    ids[n] = p;
                    vals[n] = contrib;
                    n += 1;
                }
            }
        }
        let mut out = FieldCell::EMPTY;
        for k in 0..n {
            out.insert_sorted(ids[k], vals[k]);
        }
        out
    }

    fn bilinear_of(&self, data: &[FieldCell], lat_rad: f32, lon_rad: f32, pid: usize) -> f32 {
        let (ia, ib, ic, id, tx, ty) = self.bilinear_coords(lat_rad, lon_rad);
        let a = data[ia].get(pid);
        let b = data[ib].get(pid);
        let c = data[ic].get(pid);
        let d = data[id].get(pid);
        let top = a + (b - a) * tx;
        let bot = c + (d - c) * tx;
        top + (bot - top) * ty
    }

    pub fn sample_land(&self, lat_rad: f32, lon_rad: f32) -> FieldCell {
        self.bilinear(&self.land, lat_rad, lon_rad)
    }

    pub fn sample_sea(&self, lat_rad: f32, lon_rad: f32) -> FieldCell {
        self.bilinear(&self.sea, lat_rad, lon_rad)
    }

    pub fn sample_land_of(&self, lat_rad: f32, lon_rad: f32, pid: usize) -> f32 {
        self.bilinear_of(&self.land, lat_rad, lon_rad, pid)
    }

    pub fn sample_sea_of(&self, lat_rad: f32, lon_rad: f32, pid: usize) -> f32 {
        self.bilinear_of(&self.sea, lat_rad, lon_rad, pid)
    }

    /// `(winner_polity, winner_val, runner_up_val)`; `None` if nobody is present.
    pub fn dominant(cell: &FieldCell) -> Option<(usize, f32, f32)> {
        cell.dominant()
    }

    pub fn dominant_land(&self, lat_rad: f32, lon_rad: f32) -> Option<(usize, f32, f32)> {
        self.sample_land(lat_rad, lon_rad).dominant()
    }

    pub fn dominant_sea(&self, lat_rad: f32, lon_rad: f32) -> Option<(usize, f32, f32)> {
        self.sample_sea(lat_rad, lon_rad).dominant()
    }

    /// Compact binary sidecar (`NFRS0002`): `width: u32`, `height: u32`,
    /// `sim_days: f64` (all little-endian), then `width*height*8` land bytes
    /// (4 polity IDs + 4 quantized values per cell) and as many sea bytes.
    /// A 240x120 snapshot stays ~460 KB regardless of polity count (up to 255).
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.width * self.height;
        let mut out = Vec::with_capacity(24 + n * TOP_K * 2 * 2);
        out.extend_from_slice(FIELD_SNAPSHOT_MAGIC);
        out.extend_from_slice(&(self.width as u32).to_le_bytes());
        out.extend_from_slice(&(self.height as u32).to_le_bytes());
        out.extend_from_slice(&self.sim_days.to_le_bytes());
        let q = |v: f32| (v / FIELD_MAX * 255.0).round().clamp(0.0, 255.0) as u8;
        for data in [&self.land, &self.sea] {
            for i in 0..n {
                let px = data.get(i).copied().unwrap_or(FieldCell::EMPTY);
                out.extend_from_slice(&px.ids);
                out.extend(px.vals.iter().map(|&v| q(v)));
            }
        }
        out
    }

    /// Inverse of [`FieldSnapshot::to_bytes`]; also reads legacy `NFRS0001`
    /// 8-polity dense sidecars so older saves remain loadable.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 24 {
            return Err("not a field snapshot (too short)".into());
        }
        let magic = &bytes[..8];
        let is_v2 = magic == FIELD_SNAPSHOT_MAGIC;
        let is_v1 = magic == FIELD_SNAPSHOT_MAGIC_V1;
        if !is_v2 && !is_v1 {
            return Err("not a field snapshot (bad magic)".into());
        }
        let width = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let sim_days = f64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let n = width
            .checked_mul(height)
            .filter(|&n| n > 0 && n <= SIM_W * SIM_H)
            .ok_or_else(|| format!("field snapshot has invalid size {width}x{height}"))?;
        let body = &bytes[24..];
        let expected = n * 8 * 2;
        if body.len() != expected {
            return Err(format!(
                "field snapshot body is {} bytes, expected {expected} for {width}x{height}",
                body.len(),
            ));
        }
        let scale = FIELD_MAX / 255.0;
        let (land_raw, sea_raw) = body.split_at(n * 8);
        let decode = |chunk: &[u8]| -> Vec<FieldCell> {
            if is_v2 {
                chunk
                    .chunks_exact(8)
                    .map(|c| {
                        let ids = [c[0], c[1], c[2], c[3]];
                        let vals = [
                            c[4] as f32 * scale,
                            c[5] as f32 * scale,
                            c[6] as f32 * scale,
                            c[7] as f32 * scale,
                        ];
                        FieldCell::from_raw(ids, vals)
                    })
                    .collect()
            } else {
                chunk
                    .chunks_exact(8)
                    .map(|c| {
                        let dense: [f32; 8] = std::array::from_fn(|k| c[k] as f32 * scale);
                        FieldCell::from_dense(&dense)
                    })
                    .collect()
            }
        };
        Ok(Self {
            width,
            height,
            land: decode(land_raw),
            sea: decode(sea_raw),
            sim_days,
        })
    }

    /// Texel data for the four sparse field attachments:
    /// `[land_ids (RGBA8UI), land_vals (RGBA8), sea_ids (RGBA8UI), sea_vals (RGBA8)]`,
    /// row 0 = north.
    pub fn attachment_bytes(&self) -> [Vec<u8>; 4] {
        let n = self.width * self.height;
        let q = |v: f32| (v / FIELD_MAX * 255.0).round().clamp(0.0, 255.0) as u8;
        let mut land_ids = Vec::with_capacity(n * 4);
        let mut land_vals = Vec::with_capacity(n * 4);
        let mut sea_ids = Vec::with_capacity(n * 4);
        let mut sea_vals = Vec::with_capacity(n * 4);
        for i in 0..n {
            let l = self.land.get(i).copied().unwrap_or(FieldCell::EMPTY);
            land_ids.extend_from_slice(&l.ids);
            land_vals.extend(l.vals.iter().map(|&v| q(v)));
            let s = self.sea.get(i).copied().unwrap_or(FieldCell::EMPTY);
            sea_ids.extend_from_slice(&s.ids);
            sea_vals.extend(s.vals.iter().map(|&v| q(v)));
        }
        [land_ids, land_vals, sea_ids, sea_vals]
    }
}

// ---------------------------------------------------------------------------
// Shared GL helpers
// ---------------------------------------------------------------------------

pub(crate) fn compile_program(gl: &glow::Context, vert_src: &str, frag_src: &str) -> Result<glow::Program, String> {
    unsafe {
        let program = gl.create_program()?;
        let mut shaders = Vec::with_capacity(2);
        for (kind, src, label) in [
            (glow::VERTEX_SHADER, vert_src, "vertex"),
            (glow::FRAGMENT_SHADER, frag_src, "fragment"),
        ] {
            let sh = gl.create_shader(kind)?;
            gl.shader_source(sh, src);
            gl.compile_shader(sh);
            if !gl.get_shader_compile_status(sh) {
                let log = gl.get_shader_info_log(sh);
                gl.delete_shader(sh);
                for s in shaders {
                    gl.delete_shader(s);
                }
                gl.delete_program(program);
                return Err(format!("{label} shader error: {log}"));
            }
            gl.attach_shader(program, sh);
            shaders.push(sh);
        }
        gl.link_program(program);
        let ok = gl.get_program_link_status(program);
        let log = if ok { String::new() } else { gl.get_program_info_log(program) };
        for sh in shaders {
            gl.detach_shader(program, sh);
            gl.delete_shader(sh);
        }
        if !ok {
            gl.delete_program(program);
            return Err(format!("shader link error: {log}"));
        }
        Ok(program)
    }
}

/// Create a 2D texture, `REPEAT` in S (longitude wraps) and `CLAMP_TO_EDGE` in T.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn create_texture(
    gl: &glow::Context,
    width: usize,
    height: usize,
    internal: u32,
    format: u32,
    ty: u32,
    filter: u32,
    data: Option<&[u8]>,
) -> Result<glow::Texture, String> {
    let tex = gl.create_texture()?;
    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::REPEAT as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
    gl.tex_image_2d(
        glow::TEXTURE_2D,
        0,
        internal as i32,
        width as i32,
        height as i32,
        0,
        format,
        ty,
        data,
    );
    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
    gl.bind_texture(glow::TEXTURE_2D, None);
    Ok(tex)
}

pub(crate) unsafe fn set_sampler(gl: &glow::Context, program: glow::Program, name: &str, unit: i32) {
    if let Some(loc) = gl.get_uniform_location(program, name) {
        gl.uniform_1_i32(Some(&loc), unit);
    }
}

pub(crate) unsafe fn bind_tex(gl: &glow::Context, unit: u32, tex: Option<glow::Texture>) {
    gl.active_texture(glow::TEXTURE0 + unit);
    gl.bind_texture(glow::TEXTURE_2D, tex);
}

fn framebuffer_from_id(id: i32) -> Option<glow::Framebuffer> {
    NonZeroU32::new(id as u32).map(glow::NativeFramebuffer)
}

/// Human-readable OpenGL driver summary for startup logs, crash reports, and F12 bundles.
pub fn gl_driver_summary(gl: &glow::Context) -> String {
    unsafe {
        let vendor = gl.get_parameter_string(glow::VENDOR);
        let renderer = gl.get_parameter_string(glow::RENDERER);
        let version = gl.get_parameter_string(glow::VERSION);
        let glsl = gl.get_parameter_string(glow::SHADING_LANGUAGE_VERSION);
        let max_tex = gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE);
        let max_mrt = gl.get_parameter_i32(glow::MAX_DRAW_BUFFERS);
        format!("{vendor} | {renderer} | GL {version} | GLSL {glsl} | max_tex={max_tex} max_mrt={max_mrt}")
    }
}

/// Snapshot of the GL state the simulator touches, so egui and overlays (e.g. Steam) never see a change.
pub(crate) struct SavedGlState {
    draw_fbo: i32,
    read_fbo: i32,
    viewport: [i32; 4],
    active_texture: i32,
    scissor: bool,
    blend: bool,
    depth: bool,
    cull: bool,
    depth_mask: bool,
    color_mask: [bool; 4],
}

impl SavedGlState {
    pub(crate) unsafe fn capture(gl: &glow::Context) -> Self {
        let mut viewport = [0i32; 4];
        gl.get_parameter_i32_slice(glow::VIEWPORT, &mut viewport);
        let mut cm = [1i32; 4];
        gl.get_parameter_i32_slice(glow::COLOR_WRITEMASK, &mut cm);
        Self {
            draw_fbo: gl.get_parameter_i32(glow::DRAW_FRAMEBUFFER_BINDING),
            read_fbo: gl.get_parameter_i32(glow::READ_FRAMEBUFFER_BINDING),
            viewport,
            active_texture: gl.get_parameter_i32(glow::ACTIVE_TEXTURE),
            scissor: gl.is_enabled(glow::SCISSOR_TEST),
            blend: gl.is_enabled(glow::BLEND),
            depth: gl.is_enabled(glow::DEPTH_TEST),
            cull: gl.is_enabled(glow::CULL_FACE),
            depth_mask: gl.get_parameter_i32(glow::DEPTH_WRITEMASK) != 0,
            color_mask: [cm[0] != 0, cm[1] != 0, cm[2] != 0, cm[3] != 0],
        }
    }

    pub(crate) unsafe fn restore(&self, gl: &glow::Context) {
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, framebuffer_from_id(self.draw_fbo));
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, framebuffer_from_id(self.read_fbo));
        let [x, y, w, h] = self.viewport;
        gl.viewport(x, y, w, h);
        let toggle = |cap: u32, on: bool| {
            if on {
                gl.enable(cap)
            } else {
                gl.disable(cap)
            }
        };
        toggle(glow::SCISSOR_TEST, self.scissor);
        toggle(glow::BLEND, self.blend);
        toggle(glow::DEPTH_TEST, self.depth);
        toggle(glow::CULL_FACE, self.cull);
        gl.depth_mask(self.depth_mask);
        gl.color_mask(self.color_mask[0], self.color_mask[1], self.color_mask[2], self.color_mask[3]);
        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.active_texture(self.active_texture as u32);
    }
}

/// A 4-attachment sparse MRT: `(land_ids RGBA8UI, land_vals, sea_ids RGBA8UI, sea_vals)`.
struct SparseMrtTarget {
    fbo: glow::Framebuffer,
    tex: [glow::Texture; 4],
    width: usize,
    height: usize,
}

const DRAW_BUFFERS: [u32; 4] = [
    glow::COLOR_ATTACHMENT0,
    glow::COLOR_ATTACHMENT1,
    glow::COLOR_ATTACHMENT2,
    glow::COLOR_ATTACHMENT3,
];

impl SparseMrtTarget {
    unsafe fn new(
        gl: &glow::Context,
        width: usize,
        height: usize,
        val_internal: u32,
        val_ty: u32,
        label: &str,
    ) -> Result<Self, String> {
        let t0 = create_texture(
            gl,
            width,
            height,
            glow::RGBA8UI,
            glow::RGBA_INTEGER,
            glow::UNSIGNED_BYTE,
            glow::NEAREST,
            None,
        )?;
        let t1 = create_texture(gl, width, height, val_internal, glow::RGBA, val_ty, glow::NEAREST, None)?;
        let t2 = create_texture(
            gl,
            width,
            height,
            glow::RGBA8UI,
            glow::RGBA_INTEGER,
            glow::UNSIGNED_BYTE,
            glow::NEAREST,
            None,
        )?;
        let t3 = create_texture(gl, width, height, val_internal, glow::RGBA, val_ty, glow::NEAREST, None)?;
        let tex = [t0, t1, t2, t3];
        let fbo = gl.create_framebuffer()?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        for (i, &t) in tex.iter().enumerate() {
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, DRAW_BUFFERS[i], glow::TEXTURE_2D, Some(t), 0);
        }
        gl.draw_buffers(&DRAW_BUFFERS);
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(fbo);
            for t in tex {
                gl.delete_texture(t);
            }
            return Err(format!("{label} framebuffer incomplete: 0x{status:04X}"));
        }
        Ok(Self {
            fbo,
            tex,
            width,
            height,
        })
    }

    unsafe fn bind_draw(&self, gl: &glow::Context) {
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.fbo));
        gl.draw_buffers(&DRAW_BUFFERS);
        gl.color_mask(true, true, true, true);
        gl.viewport(0, 0, self.width as i32, self.height as i32);
    }

    unsafe fn clear(&self, gl: &glow::Context) {
        self.bind_draw(gl);
        let empty_id = [EMPTY_POLITY as u32; 4];
        gl.clear_buffer_u32_slice(glow::COLOR, 0, &empty_id);
        gl.clear_buffer_f32_slice(glow::COLOR, 1, &[0.0; 4]);
        gl.clear_buffer_u32_slice(glow::COLOR, 2, &empty_id);
        gl.clear_buffer_f32_slice(glow::COLOR, 3, &[0.0; 4]);
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_framebuffer(self.fbo);
        for &t in &self.tex {
            gl.delete_texture(t);
        }
    }
}

const COND_DRAW_BUFFERS: [u32; 5] = [
    glow::COLOR_ATTACHMENT0,
    glow::COLOR_ATTACHMENT1,
    glow::COLOR_ATTACHMENT2,
    glow::COLOR_ATTACHMENT3,
    glow::COLOR_ATTACHMENT4,
];

/// Pre-baked static terrain/infra conductance MRT (`1440x720`):
/// * att 0 (`RGBA16F`): land `kl[0..4]` (premultiplied by spherical `wg`)
/// * att 1 (`RGBA16F`): land `kl[4..8]`
/// * att 2 (`RGBA16F`): sea `ks[0..4]`
/// * att 3 (`RGBA16F`): sea `ks[4..8]`
/// * att 4 (`RG16F`):   `(land_decay_fac | -1.0 shelf | 0.0 none, sea_fac | 0.0 none)`
struct CondMrtTarget {
    fbo: glow::Framebuffer,
    tex: [glow::Texture; 5],
}

impl CondMrtTarget {
    unsafe fn new(gl: &glow::Context, width: usize, height: usize) -> Result<Self, String> {
        let t0 = create_texture(gl, width, height, glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT, glow::NEAREST, None)?;
        let t1 = create_texture(gl, width, height, glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT, glow::NEAREST, None)?;
        let t2 = create_texture(gl, width, height, glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT, glow::NEAREST, None)?;
        let t3 = create_texture(gl, width, height, glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT, glow::NEAREST, None)?;
        let t4 = create_texture(gl, width, height, glow::RG16F, glow::RG, glow::HALF_FLOAT, glow::NEAREST, None)?;
        let tex = [t0, t1, t2, t3, t4];
        let fbo = gl.create_framebuffer()?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        for (i, &t) in tex.iter().enumerate() {
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, COND_DRAW_BUFFERS[i], glow::TEXTURE_2D, Some(t), 0);
        }
        gl.draw_buffers(&COND_DRAW_BUFFERS);
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(fbo);
            for t in tex {
                gl.delete_texture(t);
            }
            return Err(format!("conductance cache framebuffer incomplete: 0x{status:04X}"));
        }
        Ok(Self { fbo, tex })
    }

    unsafe fn bind_draw(&self, gl: &glow::Context) {
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.fbo));
        gl.draw_buffers(&COND_DRAW_BUFFERS);
        gl.color_mask(true, true, true, true);
        gl.viewport(0, 0, SIM_W as i32, SIM_H as i32);
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_framebuffer(self.fbo);
        for &t in &self.tex {
            gl.delete_texture(t);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CondKey {
    barrier_bits: u32,
    river_boost_bits: u32,
    river_advect_bits: u32,
    coastal_spill_bits: u32,
    sea_coast_bits: u32,
    sea_ocean_bits: u32,
    sea_ice_bits: u32,
    suez_open: bool,
    panama_open: bool,
}

impl CondKey {
    fn from_params(p: &GpuSimParams) -> Self {
        Self {
            barrier_bits: p.mountain_barrier_m.max(1.0).to_bits(),
            river_boost_bits: p.river_boost.to_bits(),
            river_advect_bits: p.river_advect.to_bits(),
            coastal_spill_bits: p.coastal_spill.to_bits(),
            sea_coast_bits: p.sea_coastal_diff.to_bits(),
            sea_ocean_bits: p.sea_ocean_diff.to_bits(),
            sea_ice_bits: p.sea_ice_diff.to_bits(),
            suez_open: p.suez_open,
            panama_open: p.panama_open,
        }
    }
}

/// Single-attachment `R8UI` target holding one activity bitmask per tile
/// (bit 0 = land, bit 1 = sea, bit 2 = just fell idle).
struct ActTarget {
    fbo: glow::Framebuffer,
    tex: glow::Texture,
}

impl ActTarget {
    unsafe fn new(gl: &glow::Context) -> Result<Self, String> {
        let tex = create_texture(
            gl,
            ACT_W,
            ACT_H,
            glow::R8UI,
            glow::RED_INTEGER,
            glow::UNSIGNED_BYTE,
            glow::NEAREST,
            None,
        )?;
        let fbo = gl.create_framebuffer()?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(tex), 0);
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(fbo);
            gl.delete_texture(tex);
            return Err(format!("activity framebuffer incomplete: 0x{status:04X}"));
        }
        Ok(Self { fbo, tex })
    }

    unsafe fn bind_draw(&self, gl: &glow::Context) {
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.fbo));
        gl.color_mask(true, true, true, true);
        gl.viewport(0, 0, ACT_W as i32, ACT_H as i32);
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_framebuffer(self.fbo);
        gl.delete_texture(self.tex);
    }
}

/// Which tiles [`GpuFieldSim::pool_activity`] has to look into.
#[derive(Clone, Copy)]
enum PoolGate {
    /// All of them.
    Open,
    /// Those set in an activity mask.
    Activity(glow::Texture),
    /// Those whose `90x45` source bin is not empty.
    Header(glow::Texture),
}

struct SimUniforms {
    u_dt: Option<glow::UniformLocation>,
    u_polity_params: Option<glow::UniformLocation>,
    u_shelf_decay: Option<glow::UniformLocation>,
    u_compete: Option<glow::UniformLocation>,
    u_sea_compete: Option<glow::UniformLocation>,
    u_src_target: Option<glow::UniformLocation>,
}

struct CondUniforms {
    u_barrier: Option<glow::UniformLocation>,
    u_river_boost: Option<glow::UniformLocation>,
    u_river_advect: Option<glow::UniformLocation>,
    u_coastal_spill: Option<glow::UniformLocation>,
    u_sea_coast_diff: Option<glow::UniformLocation>,
    u_sea_ocean_diff: Option<glow::UniformLocation>,
    u_sea_ice_diff: Option<glow::UniformLocation>,
    u_suez_open: Option<glow::UniformLocation>,
    u_panama_open: Option<glow::UniformLocation>,
}

/// `glow::Fence` is a GLsync handle always used exclusively on the GL context thread.
struct SendFence(glow::Fence);
unsafe impl Send for SendFence {}

struct PboInFlight {
    slot: usize,
    sim_days: f64,
    fence: SendFence,
}

// ---------------------------------------------------------------------------
// GpuFieldSim
// ---------------------------------------------------------------------------

pub struct GpuFieldSim {
    terrain_tex: glow::Texture,
    meta_tex: glow::Texture,
    albedo_tex: glow::Texture,
    infra_tex: glow::Texture,
    src_data_tex: glow::Texture,
    tile_header_tex: glow::Texture,
    tile_list_tex: glow::Texture,
    src_field: SparseMrtTarget,
    fields: [SparseMrtTarget; 2],
    cur: usize,
    /// Tiles holding any source, any influence, and any influence plus the
    /// one-tile ring it can reach before the next rebuild.
    act_src: ActTarget,
    act_raw: ActTarget,
    /// The previous mask feeds the next one, so tiles that fall idle get wiped.
    act: [ActTarget; 2],
    act_cur: usize,
    /// Whether `act[act_cur]` covers everything in `fields[cur]`.
    act_valid: bool,
    /// Substeps `act[act_cur]` still covers, and how many it has already seen.
    act_left: u32,
    act_age: u32,
    /// Substeps that must still start from a full clear, because their target
    /// may hold influence outside the activity mask.
    full_clears: u32,
    /// Bumped whenever `fields[cur]` changes, so renderers can cache what they derive.
    version: u64,
    act_pool_program: glow::Program,
    act_pool_u_gate_mode: Option<glow::UniformLocation>,
    act_grow_program: glow::Program,
    act_grow_u_keep: Option<glow::UniformLocation>,
    readback: SparseMrtTarget,
    cond_target: CondMrtTarget,
    cond_key: Option<CondKey>,
    /// Dirty pixel rects `[x0, y0, x1, y1]` in `infra_tex` waiting to re-bake into `cond_target`.
    cond_dirty_rects: Vec<[usize; 4]>,
    sim_program: glow::Program,
    sim_uniforms: SimUniforms,
    cond_bake_program: glow::Program,
    cond_uniforms: CondUniforms,
    src_bake_program: glow::Program,
    down_program: glow::Program,
    down_u_inv_max: Option<glow::UniformLocation>,
    seed_program: glow::Program,
    seed_u_max: Option<glow::UniformLocation>,
    nudge_program: glow::Program,
    nudge_u_max: Option<glow::UniformLocation>,
    nudge_u_alpha: Option<glow::UniformLocation>,
    nudge_u_deadband: Option<glow::UniformLocation>,
    seed_tex: [glow::Texture; 4],
    vao: glow::VertexArray,
    land_src_count: usize,
    sea_src_count: usize,
    sim_days: f64,
    readback_ids_buf: Vec<u8>,
    readback_vals_buf: Vec<u8>,
    /// Double-buffered PBOs for zero-stall async readback in the live frame loop.
    pbos: [[glow::Buffer; 4]; 2],
    pbo_write: usize,
    pbo_in_flight: Option<PboInFlight>,
    /// Reusable CPU staging buffers for zero-alloc `set_sources` & `set_infra_rect`.
    src_data_buf: Vec<f32>,
    tile_counts_land: Vec<u32>,
    tile_counts_sea: Vec<u32>,
    tile_header_buf: Vec<u32>,
    tile_list_buf: Vec<u16>,
    src_spans_land: Vec<(u16, usize, usize, i32, i32, bool)>,
    src_spans_sea: Vec<(u16, usize, usize, i32, i32, bool)>,
    infra_patch_buf: Vec<u8>,
}

impl GpuFieldSim {
    pub fn new(gl: &glow::Context, world: &ContinuumWorld) -> Result<Self, String> {
        if world.width != SIM_W || world.height != SIM_H {
            return Err(format!(
                "GpuFieldSim expects a {SIM_W}x{SIM_H} continuum, got {}x{}",
                world.width, world.height
            ));
        }
        let n = SIM_W * SIM_H;

        // Static terrain: R elev/6000, G arability, B land_cond, A ruggedness.
        let mut terrain = Vec::with_capacity(n * 4);
        for i in 0..n {
            terrain.extend_from_slice(&[
                world.elev_m[i] / 6000.0,
                world.arability[i] as f32 / 255.0,
                world.land_cond[i] as f32 / 255.0,
                world.ruggedness[i] as f32 / 255.0,
            ]);
        }
        // Meta (NEAREST): R water_class, G river_rank, B/A flow + 127 (decode b*255-127).
        let mut meta = Vec::with_capacity(n * 4);
        for i in 0..n {
            let [fx, fy] = world.river_flow[i];
            meta.extend_from_slice(&[
                world.water_class[i],
                world.river_rank[i],
                (fx as i16 + 127).clamp(0, 254) as u8,
                (fy as i16 + 127).clamp(0, 254) as u8,
            ]);
        }
        let mut albedo = Vec::with_capacity(n * 4);
        for rgb in &world.albedo_rgb {
            albedo.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
        }

        unsafe {
            let saved = SavedGlState::capture(gl);
            let terrain_tex = create_texture(
                gl,
                SIM_W,
                SIM_H,
                glow::RGBA16F,
                glow::RGBA,
                glow::FLOAT,
                glow::LINEAR,
                Some(bytemuck::cast_slice(&terrain)),
            )?;
            let meta_tex = create_texture(
                gl,
                SIM_W,
                SIM_H,
                glow::RGBA8,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::NEAREST,
                Some(&meta),
            )?;
            let albedo_tex = create_texture(
                gl,
                SIM_W,
                SIM_H,
                glow::RGBA8,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::LINEAR,
                Some(&albedo),
            )?;
            let infra_tex = create_texture(
                gl,
                SIM_W,
                SIM_H,
                glow::R8,
                glow::RED,
                glow::UNSIGNED_BYTE,
                glow::NEAREST,
                Some(&vec![0u8; n]),
            )?;
            let src_data_tex = create_texture(
                gl,
                SRC_TEX_W as usize,
                SRC_TEX_H as usize,
                glow::RGBA32F,
                glow::RGBA,
                glow::FLOAT,
                glow::NEAREST,
                Some(bytemuck::cast_slice(&vec![0.0f32; (SRC_TEX_W * SRC_TEX_H * 4) as usize])),
            )?;
            let tile_header_tex = create_texture(
                gl,
                TILES_X,
                TILES_Y,
                glow::RGBA32UI,
                glow::RGBA_INTEGER,
                glow::UNSIGNED_INT,
                glow::NEAREST,
                Some(bytemuck::cast_slice(&vec![0u32; TILES_X * TILES_Y * 4])),
            )?;
            let tile_list_tex = create_texture(
                gl,
                TILE_LIST_W,
                TILE_LIST_H,
                glow::R16UI,
                glow::RED_INTEGER,
                glow::UNSIGNED_SHORT,
                glow::NEAREST,
                Some(bytemuck::cast_slice(&vec![0u16; TILE_LIST_CAP])),
            )?;

            let src_field = SparseMrtTarget::new(gl, SIM_W, SIM_H, glow::RGBA16F, glow::HALF_FLOAT, "source field")?;
            // Normalized [0, 1] -> [0, FIELD_MAX] in RGBA16 (16-bit precision, half VRAM bandwidth of RGBA32F).
            let fields = [
                SparseMrtTarget::new(gl, SIM_W, SIM_H, glow::RGBA16, glow::UNSIGNED_SHORT, "field ping")?,
                SparseMrtTarget::new(gl, SIM_W, SIM_H, glow::RGBA16, glow::UNSIGNED_SHORT, "field pong")?,
            ];
            let readback = SparseMrtTarget::new(gl, SNAP_W, SNAP_H, glow::RGBA8, glow::UNSIGNED_BYTE, "readback")?;
            let cond_target = CondMrtTarget::new(gl, SIM_W, SIM_H)?;

            let seed_tex = [
                create_texture(gl, SNAP_W, SNAP_H, glow::RGBA8UI, glow::RGBA_INTEGER, glow::UNSIGNED_BYTE, glow::NEAREST, None)?,
                create_texture(gl, SNAP_W, SNAP_H, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE, glow::NEAREST, None)?,
                create_texture(gl, SNAP_W, SNAP_H, glow::RGBA8UI, glow::RGBA_INTEGER, glow::UNSIGNED_BYTE, glow::NEAREST, None)?,
                create_texture(gl, SNAP_W, SNAP_H, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE, glow::NEAREST, None)?,
            ];

            let pbo_bytes = (SNAP_W * SNAP_H * 4) as i32;
            let create_pbo_set = || -> Result<[glow::Buffer; 4], String> {
                let mut set = Vec::with_capacity(4);
                for _ in 0..4 {
                    let b = gl.create_buffer()?;
                    gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(b));
                    gl.buffer_data_size(glow::PIXEL_PACK_BUFFER, pbo_bytes, glow::STREAM_READ);
                    set.push(b);
                }
                gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
                Ok([set[0], set[1], set[2], set[3]])
            };
            let pbos = [create_pbo_set()?, create_pbo_set()?];

            let act_src = ActTarget::new(gl)?;
            let act_raw = ActTarget::new(gl)?;
            let act = [ActTarget::new(gl)?, ActTarget::new(gl)?];
            let act_pool_program = compile_program(gl, FULLSCREEN_VERT_SHADER, ACT_POOL_FRAG_SHADER)
                .map_err(|e| format!("activity pool program: {e}"))?;
            let act_grow_program = compile_program(gl, FULLSCREEN_VERT_SHADER, ACT_GROW_FRAG_SHADER)
                .map_err(|e| format!("activity grow program: {e}"))?;
            gl.use_program(Some(act_pool_program));
            set_sampler(gl, act_pool_program, "u_land_vals", 0);
            set_sampler(gl, act_pool_program, "u_sea_vals", 1);
            set_sampler(gl, act_pool_program, "u_gate", 2);
            gl.use_program(Some(act_grow_program));
            set_sampler(gl, act_grow_program, "u_raw", 0);
            set_sampler(gl, act_grow_program, "u_src", 1);
            set_sampler(gl, act_grow_program, "u_prev", 2);

            let sim_program = compile_program(gl, ACT_TILE_VERT_SHADER, SIM_FRAG_SHADER)
                .map_err(|e| format!("sim program: {e}"))?;
            let cond_bake_program = compile_program(gl, FULLSCREEN_VERT_SHADER, COND_BAKE_FRAG_SHADER)
                .map_err(|e| format!("cond bake program: {e}"))?;
            let src_bake_program = compile_program(gl, FULLSCREEN_VERT_SHADER, SRC_BAKE_FRAG_SHADER)
                .map_err(|e| format!("src bake program: {e}"))?;
            let down_program = compile_program(gl, FULLSCREEN_VERT_SHADER, DOWNSAMPLE_FRAG_SHADER)
                .map_err(|e| format!("downsample program: {e}"))?;
            let seed_program = compile_program(gl, FULLSCREEN_VERT_SHADER, SEED_FRAG_SHADER)
                .map_err(|e| format!("seed program: {e}"))?;
            let nudge_program = compile_program(gl, FULLSCREEN_VERT_SHADER, NUDGE_FRAG_SHADER)
                .map_err(|e| format!("nudge program: {e}"))?;

            gl.use_program(Some(sim_program));
            for (name, unit) in [
                ("u_land_ids", 0),
                ("u_land_vals", 1),
                ("u_sea_ids", 2),
                ("u_sea_vals", 3),
                ("u_src_land_ids", 4),
                ("u_src_land_vals", 5),
                ("u_src_sea_ids", 6),
                ("u_src_sea_vals", 7),
                ("u_land_k03", 8),
                ("u_land_k47", 9),
                ("u_sea_k03", 10),
                ("u_sea_k47", 11),
                ("u_cell_flags", 12),
                ("u_act", 13),
            ] {
                set_sampler(gl, sim_program, name, unit);
            }
            let sim_uniforms = SimUniforms {
                u_dt: gl.get_uniform_location(sim_program, "u_dt"),
                u_polity_params: gl.get_uniform_location(sim_program, "u_polity_params"),
                u_shelf_decay: gl.get_uniform_location(sim_program, "u_shelf_decay"),
                u_compete: gl.get_uniform_location(sim_program, "u_compete"),
                u_sea_compete: gl.get_uniform_location(sim_program, "u_sea_compete"),
                u_src_target: gl.get_uniform_location(sim_program, "u_src_target"),
            };

            gl.use_program(Some(cond_bake_program));
            set_sampler(gl, cond_bake_program, "u_terrain", 0);
            set_sampler(gl, cond_bake_program, "u_meta", 1);
            set_sampler(gl, cond_bake_program, "u_infra", 2);
            let cond_uniforms = CondUniforms {
                u_barrier: gl.get_uniform_location(cond_bake_program, "u_barrier"),
                u_river_boost: gl.get_uniform_location(cond_bake_program, "u_river_boost"),
                u_river_advect: gl.get_uniform_location(cond_bake_program, "u_river_advect"),
                u_coastal_spill: gl.get_uniform_location(cond_bake_program, "u_coastal_spill"),
                u_sea_coast_diff: gl.get_uniform_location(cond_bake_program, "u_sea_coast_diff"),
                u_sea_ocean_diff: gl.get_uniform_location(cond_bake_program, "u_sea_ocean_diff"),
                u_sea_ice_diff: gl.get_uniform_location(cond_bake_program, "u_sea_ice_diff"),
                u_suez_open: gl.get_uniform_location(cond_bake_program, "u_suez_open"),
                u_panama_open: gl.get_uniform_location(cond_bake_program, "u_panama_open"),
            };

            gl.use_program(Some(src_bake_program));
            set_sampler(gl, src_bake_program, "u_src_data", 0);
            set_sampler(gl, src_bake_program, "u_tile_header", 1);
            set_sampler(gl, src_bake_program, "u_tile_list", 2);

            gl.use_program(Some(down_program));
            for (i, name) in ["u_land_ids", "u_land_vals", "u_sea_ids", "u_sea_vals"].iter().enumerate() {
                set_sampler(gl, down_program, name, i as i32);
            }
            set_sampler(gl, down_program, "u_act", 4);
            let down_u_inv_max = gl.get_uniform_location(down_program, "u_inv_max");

            gl.use_program(Some(seed_program));
            for (i, name) in ["u_s_land_ids", "u_s_land_vals", "u_s_sea_ids", "u_s_sea_vals", "u_meta"]
                .iter()
                .enumerate()
            {
                set_sampler(gl, seed_program, name, i as i32);
            }
            let seed_u_max = gl.get_uniform_location(seed_program, "u_max");

            gl.use_program(Some(nudge_program));
            for (i, name) in [
                "u_cur_land_ids",
                "u_cur_land_vals",
                "u_cur_sea_ids",
                "u_cur_sea_vals",
                "u_s_land_ids",
                "u_s_land_vals",
                "u_s_sea_ids",
                "u_s_sea_vals",
                "u_meta",
            ]
            .iter()
            .enumerate()
            {
                set_sampler(gl, nudge_program, name, i as i32);
            }
            let nudge_u_max = gl.get_uniform_location(nudge_program, "u_max");
            let nudge_u_alpha = gl.get_uniform_location(nudge_program, "u_alpha");
            let nudge_u_deadband = gl.get_uniform_location(nudge_program, "u_deadband");

            let vao = gl.create_vertex_array()?;

            // Pre-warm seed_program pipeline (1x1 scissor) so first save/load has zero compile hitch.
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(0, 0, 1, 1);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.use_program(Some(seed_program));
            gl.bind_vertex_array(Some(vao));
            if let Some(loc) = &seed_u_max {
                gl.uniform_1_f32(Some(loc), 1.0);
            }
            for (i, &t) in seed_tex.iter().enumerate() {
                bind_tex(gl, i as u32, Some(t));
            }
            bind_tex(gl, 4, Some(meta_tex));
            fields[0].bind_draw(gl);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            for u in 0..5 {
                bind_tex(gl, u, None);
            }

            let tile_count = TILES_X * TILES_Y;
            let mut sim = Self {
                terrain_tex,
                meta_tex,
                albedo_tex,
                infra_tex,
                src_data_tex,
                tile_header_tex,
                tile_list_tex,
                src_field,
                fields,
                cur: 0,
                act_src,
                act_raw,
                act,
                act_cur: 0,
                act_valid: false,
                act_left: 0,
                act_age: 0,
                full_clears: 2,
                version: 0,
                act_pool_u_gate_mode: gl.get_uniform_location(act_pool_program, "u_gate_mode"),
                act_grow_u_keep: gl.get_uniform_location(act_grow_program, "u_keep"),
                act_pool_program,
                act_grow_program,
                readback,
                cond_target,
                cond_key: None,
                cond_dirty_rects: Vec::new(),
                sim_program,
                sim_uniforms,
                cond_bake_program,
                cond_uniforms,
                src_bake_program,
                down_program,
                down_u_inv_max,
                seed_program,
                seed_u_max,
                nudge_program,
                nudge_u_max,
                nudge_u_alpha,
                nudge_u_deadband,
                seed_tex,
                vao,
                land_src_count: 0,
                sea_src_count: 0,
                sim_days: 0.0,
                readback_ids_buf: vec![0u8; SNAP_W * SNAP_H * 4],
                readback_vals_buf: vec![0u8; SNAP_W * SNAP_H * 4],
                pbos,
                pbo_write: 0,
                pbo_in_flight: None,
                src_data_buf: vec![0.0f32; (SRC_TEX_W * SRC_TEX_H * 4) as usize],
                tile_counts_land: vec![0u32; tile_count],
                tile_counts_sea: vec![0u32; tile_count],
                tile_header_buf: vec![0u32; tile_count * 4],
                tile_list_buf: Vec::with_capacity(TILE_LIST_W * 8),
                src_spans_land: Vec::with_capacity(256),
                src_spans_sea: Vec::with_capacity(128),
                infra_patch_buf: Vec::new(),
            };
            gl.disable(glow::SCISSOR_TEST);
            sim.clear_sources(gl);
            sim.fields[0].clear(gl);
            sim.fields[1].clear(gl);
            saved.restore(gl);
            sim.cur = 0;
            Ok(sim)
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            if let Some(f) = &self.pbo_in_flight {
                gl.delete_sync(f.fence.0);
            }
            for set in &self.pbos {
                for &b in set {
                    gl.delete_buffer(b);
                }
            }
            for t in [
                self.terrain_tex,
                self.meta_tex,
                self.albedo_tex,
                self.infra_tex,
                self.src_data_tex,
                self.tile_header_tex,
                self.tile_list_tex,
            ] {
                gl.delete_texture(t);
            }
            for &t in &self.seed_tex {
                gl.delete_texture(t);
            }
            self.src_field.destroy(gl);
            self.fields[0].destroy(gl);
            self.fields[1].destroy(gl);
            self.readback.destroy(gl);
            self.cond_target.destroy(gl);
            for a in [&self.act_src, &self.act_raw, &self.act[0], &self.act[1]] {
                a.destroy(gl);
            }
            gl.delete_program(self.act_pool_program);
            gl.delete_program(self.act_grow_program);
            gl.delete_program(self.sim_program);
            gl.delete_program(self.cond_bake_program);
            gl.delete_program(self.src_bake_program);
            gl.delete_program(self.down_program);
            gl.delete_program(self.seed_program);
            gl.delete_program(self.nudge_program);
            gl.delete_vertex_array(self.vao);
        }
    }

    // ---- Texture getters (zero-copy sampling by the globe renderer) --------

    pub fn terrain_tex(&self) -> glow::Texture {
        self.terrain_tex
    }
    pub fn meta_tex(&self) -> glow::Texture {
        self.meta_tex
    }
    pub fn albedo_tex(&self) -> glow::Texture {
        self.albedo_tex
    }
    /// `[land_ids (RGBA8UI), land_vals (RGBA32F)]` of the most recently written state.
    pub fn current_land_textures(&self) -> [glow::Texture; 2] {
        let t = &self.fields[self.cur].tex;
        [t[0], t[1]]
    }
    /// `[sea_ids (RGBA8UI), sea_vals (RGBA32F)]` of the most recently written state.
    pub fn current_sea_textures(&self) -> [glow::Texture; 2] {
        let t = &self.fields[self.cur].tex;
        [t[2], t[3]]
    }
    pub fn version(&self) -> u64 {
        self.version
    }
    /// Tile mask covering all current influence: bit 0 = land, bit 1 = sea.
    pub(crate) fn activity_tex(&mut self, gl: &glow::Context) -> glow::Texture {
        if !self.act_valid {
            unsafe {
                let saved = SavedGlState::capture(gl);
                gl.disable(glow::SCISSOR_TEST);
                gl.disable(glow::BLEND);
                gl.disable(glow::DEPTH_TEST);
                gl.disable(glow::CULL_FACE);
                self.update_activity(gl);
                saved.restore(gl);
            }
        }
        self.act[self.act_cur].tex
    }
    pub fn sim_days(&self) -> f64 {
        self.sim_days
    }
    pub fn source_counts(&self) -> (usize, usize) {
        (self.land_src_count, self.sea_src_count)
    }

    // ---- Control ----------------------------------------------------------

    /// Zero both ping-pong states (sources are kept).
    pub fn reset(&mut self, gl: &glow::Context) {
        unsafe {
            if let Some(f) = self.pbo_in_flight.take() {
                gl.delete_sync(f.fence.0);
            }
            let saved = SavedGlState::capture(gl);
            gl.disable(glow::SCISSOR_TEST);
            self.fields[0].clear(gl);
            self.fields[1].clear(gl);
            saved.restore(gl);
        }
        self.cur = 0;
        self.act_valid = false;
        self.full_clears = 2;
        self.version += 1;
        self.sim_days = 0.0;
    }

    /// Upload sources (truncated to [`MAX_SOURCES`] per kind; polities >= [`MAX_POLITIES`]
    /// are dropped), bin them into the `90x45` tile grid using reusable flat CSR buffers,
    /// and bake the sparse top-4 source field in a single full-screen pass.
    pub fn set_sources(&mut self, gl: &glow::Context, land: &[FieldSource], sea: &[FieldSource]) {
        let tile_count = TILES_X * TILES_Y;
        self.tile_counts_land.fill(0);
        self.tile_counts_sea.fill(0);
        self.src_spans_land.clear();
        self.src_spans_sea.clear();

        let pack_and_count = |list: &[FieldSource],
                              row_base: usize,
                              src_data: &mut [f32],
                              counts: &mut [u32],
                              spans: &mut Vec<(u16, usize, usize, i32, i32, bool)>|
         -> usize {
            let mut n = 0usize;
            for s in list
                .iter()
                .filter(|s| (s.polity as usize) < MAX_POLITIES && s.strength > 0.0 && s.radius_rad > 0.0)
                .take(MAX_SOURCES)
            {
                let p = crate::continuum::latlon_to_unit(s.lat_rad, s.lon_rad);
                let i0 = (row_base * MAX_SOURCES + n) * 4;
                src_data[i0..i0 + 4].copy_from_slice(&[p.x, p.y, p.z, s.radius_rad]);
                let i1 = ((row_base + 1) * MAX_SOURCES + n) * 4;
                src_data[i1..i1 + 4].copy_from_slice(&[s.strength, s.polity as f32, 0.0, 0.0]);

                let lat = s.lat_rad;
                let lon = s.lon_rad;
                let (cu, cv) = crate::continuum::latlon_to_uv(lat, lon);
                let reach = 3.0 * s.radius_rad;
                let ev = reach / PI;
                let lat_hi = (lat.abs() + reach).min(FRAC_PI_2);
                let eu = reach / (TAU * lat_hi.cos().max(1e-3));

                let ty0 = (((cv - ev) * TILES_Y as f32).floor() as i32).clamp(0, TILES_Y as i32 - 1) as usize;
                let ty1 = (((cv + ev) * TILES_Y as f32).floor() as i32).clamp(0, TILES_Y as i32 - 1) as usize;
                let full_row = lat_hi > 1.45 || eu >= 0.49;
                if full_row {
                    for ty in ty0..=ty1 {
                        let row = ty * TILES_X;
                        for tx in 0..TILES_X {
                            counts[row + tx] += 1;
                        }
                    }
                    spans.push((n as u16, ty0, ty1, 0, TILES_X as i32, true));
                } else {
                    let tx0 = ((cu - eu) * TILES_X as f32).floor() as i32;
                    let tx1 = ((cu + eu) * TILES_X as f32).floor() as i32;
                    let span = (tx1 - tx0 + 1).min(TILES_X as i32);
                    for ty in ty0..=ty1 {
                        let row = ty * TILES_X;
                        for dt in 0..span {
                            let tx = (tx0 + dt).rem_euclid(TILES_X as i32) as usize;
                            counts[row + tx] += 1;
                        }
                    }
                    spans.push((n as u16, ty0, ty1, tx0, span, false));
                }
                n += 1;
            }
            n
        };

        self.land_src_count = pack_and_count(
            land,
            0,
            &mut self.src_data_buf,
            &mut self.tile_counts_land,
            &mut self.src_spans_land,
        );
        self.sea_src_count = pack_and_count(
            sea,
            2,
            &mut self.src_data_buf,
            &mut self.tile_counts_sea,
            &mut self.src_spans_sea,
        );

        let mut total = 0usize;
        for t in 0..tile_count {
            let l_start = total;
            let l_take = (self.tile_counts_land[t] as usize).min(TILE_LIST_CAP.saturating_sub(total));
            total += l_take;
            let s_start = total;
            let s_take = (self.tile_counts_sea[t] as usize).min(TILE_LIST_CAP.saturating_sub(total));
            total += s_take;
            self.tile_header_buf[t * 4] = l_start as u32;
            self.tile_header_buf[t * 4 + 1] = l_take as u32;
            self.tile_header_buf[t * 4 + 2] = s_start as u32;
            self.tile_header_buf[t * 4 + 3] = s_take as u32;
            // Reuse counts as write cursors for pass 2.
            self.tile_counts_land[t] = 0;
            self.tile_counts_sea[t] = 0;
        }
        let used_rows = total.div_ceil(TILE_LIST_W).max(1).min(TILE_LIST_H);
        self.tile_list_buf.resize(used_rows * TILE_LIST_W, 0);

        let scatter = |spans: &[(u16, usize, usize, i32, i32, bool)],
                       hdr: &[u32],
                       start_off: usize,
                       cursors: &mut [u32],
                       list_buf: &mut [u16]| {
            for &(idx, ty0, ty1, tx0, span, full_row) in spans {
                for ty in ty0..=ty1 {
                    let row = ty * TILES_X;
                    if full_row {
                        for tx in 0..TILES_X {
                            let t = row + tx;
                            let cap = hdr[t * 4 + start_off + 1];
                            let cur = cursors[t];
                            if cur < cap {
                                list_buf[(hdr[t * 4 + start_off] + cur) as usize] = idx;
                                cursors[t] = cur + 1;
                            }
                        }
                    } else {
                        for dt in 0..span {
                            let tx = (tx0 + dt).rem_euclid(TILES_X as i32) as usize;
                            let t = row + tx;
                            let cap = hdr[t * 4 + start_off + 1];
                            let cur = cursors[t];
                            if cur < cap {
                                list_buf[(hdr[t * 4 + start_off] + cur) as usize] = idx;
                                cursors[t] = cur + 1;
                            }
                        }
                    }
                }
            }
        };
        scatter(&self.src_spans_land, &self.tile_header_buf, 0, &mut self.tile_counts_land, &mut self.tile_list_buf);
        scatter(&self.src_spans_sea, &self.tile_header_buf, 2, &mut self.tile_counts_sea, &mut self.tile_list_buf);

        unsafe {
            let saved = SavedGlState::capture(gl);
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            // Upload only active source columns when counts are small.
            let upload_cols = self.land_src_count.max(self.sea_src_count).max(1) as i32;
            gl.bind_texture(glow::TEXTURE_2D, Some(self.src_data_tex));
            if upload_cols == SRC_TEX_W {
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    0,
                    0,
                    SRC_TEX_W,
                    SRC_TEX_H,
                    glow::RGBA,
                    glow::FLOAT,
                    glow::PixelUnpackData::Slice(bytemuck::cast_slice(&self.src_data_buf)),
                );
            } else {
                for row in 0..SRC_TEX_H as usize {
                    let row_start = row * MAX_SOURCES * 4;
                    let row_end = row_start + upload_cols as usize * 4;
                    gl.tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        0,
                        row as i32,
                        upload_cols,
                        1,
                        glow::RGBA,
                        glow::FLOAT,
                        glow::PixelUnpackData::Slice(bytemuck::cast_slice(&self.src_data_buf[row_start..row_end])),
                    );
                }
            }
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tile_header_tex));
            gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                TILES_X as i32,
                TILES_Y as i32,
                glow::RGBA_INTEGER,
                glow::UNSIGNED_INT,
                glow::PixelUnpackData::Slice(bytemuck::cast_slice(&self.tile_header_buf)),
            );
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tile_list_tex));
            gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                TILE_LIST_W as i32,
                used_rows as i32,
                glow::RED_INTEGER,
                glow::UNSIGNED_SHORT,
                glow::PixelUnpackData::Slice(bytemuck::cast_slice(&self.tile_list_buf)),
            );
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);

            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);

            if self.land_src_count == 0 && self.sea_src_count == 0 {
                self.clear_sources(gl);
            } else {
                self.src_field.bind_draw(gl);
                gl.use_program(Some(self.src_bake_program));
                gl.bind_vertex_array(Some(self.vao));
                bind_tex(gl, 0, Some(self.src_data_tex));
                bind_tex(gl, 1, Some(self.tile_header_tex));
                bind_tex(gl, 2, Some(self.tile_list_tex));
                gl.draw_arrays(glow::TRIANGLES, 0, 3);
                for u in 0..3 {
                    bind_tex(gl, u, None);
                }
                self.pool_activity(gl, &self.src_field, &self.act_src, PoolGate::Header(self.tile_header_tex));
            }
            self.act_left = 0;
            saved.restore(gl);
        }
    }

    unsafe fn clear_sources(&self, gl: &glow::Context) {
        self.src_field.clear(gl);
        self.act_src.bind_draw(gl);
        gl.clear_buffer_u32_slice(glow::COLOR, 0, &[0; 4]);
    }

    /// Mark every tile of `dst` whose `8x8` px block holds any value in `field`,
    /// looking only where `gate` allows for one.
    unsafe fn pool_activity(&self, gl: &glow::Context, field: &SparseMrtTarget, dst: &ActTarget, gate: PoolGate) {
        let (mode, gate_tex) = match gate {
            PoolGate::Open => (0, None),
            PoolGate::Activity(t) => (1, Some(t)),
            PoolGate::Header(t) => (2, Some(t)),
        };
        dst.bind_draw(gl);
        gl.use_program(Some(self.act_pool_program));
        gl.uniform_1_i32(self.act_pool_u_gate_mode.as_ref(), mode);
        gl.bind_vertex_array(Some(self.vao));
        bind_tex(gl, 0, Some(field.tex[1]));
        bind_tex(gl, 1, Some(field.tex[3]));
        bind_tex(gl, 2, gate_tex.or(Some(self.act_src.tex)));
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
        for i in 0..3 {
            bind_tex(gl, i, None);
        }
    }

    /// Rebuild the activity mask from the current field and sources; exact for
    /// the next [`ACT_SUBSTEPS`] substeps.
    unsafe fn update_activity(&mut self, gl: &glow::Context) {
        let prev = self.act[self.act_cur].tex;
        let gate = if self.act_valid { PoolGate::Activity(prev) } else { PoolGate::Open };
        self.pool_activity(gl, &self.fields[self.cur], &self.act_raw, gate);

        // Both ping-pong targets may still hold what the previous mask covered;
        // a tile it was already wiping needs one substep per target.
        let keep = match (self.act_valid, self.act_age) {
            (false, _) => 0,
            (true, 0 | 1) => 7,
            (true, _) => 3,
        };
        self.act_cur = 1 - self.act_cur;
        self.act[self.act_cur].bind_draw(gl);
        gl.use_program(Some(self.act_grow_program));
        gl.uniform_1_u32(self.act_grow_u_keep.as_ref(), keep);
        gl.bind_vertex_array(Some(self.vao));
        bind_tex(gl, 0, Some(self.act_raw.tex));
        bind_tex(gl, 1, Some(self.act_src.tex));
        bind_tex(gl, 2, Some(prev));
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
        for i in 0..3 {
            bind_tex(gl, i, None);
        }
        self.act_valid = true;
        self.act_left = ACT_SUBSTEPS;
        self.act_age = 0;
    }

    /// Upload the `1440 x 720` `R8` infrastructure raster (`0` = wilderness,
    /// `~115` = stone highway, `255` = railway) into `u_infra`.
    pub fn set_infra(&mut self, gl: &glow::Context, road_grid: &[u8]) {
        self.set_infra_rects(gl, road_grid, None);
    }

    /// Incremental `u_infra` upload: when `dirty_rects` is `Some(rects)` (non-empty),
    /// uploads only those small bounding boxes and schedules scissored conductance re-bakes.
    pub fn set_infra_rects(&mut self, gl: &glow::Context, road_grid: &[u8], dirty_rects: Option<&[[usize; 4]]>) {
        if road_grid.len() != SIM_W * SIM_H {
            return;
        }
        unsafe {
            let saved = SavedGlState::capture(gl);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.infra_tex));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            if let Some(rects) = dirty_rects.filter(|r| !r.is_empty()) {
                for &[rx0, ry0, rx1, ry1] in rects {
                    let x0 = rx0.min(SIM_W - 1);
                    let y0 = ry0.min(SIM_H - 1);
                    let x1 = rx1.min(SIM_W - 1).max(x0);
                    let y1 = ry1.min(SIM_H - 1).max(y0);
                    let rw = x1 - x0 + 1;
                    let rh = y1 - y0 + 1;
                    self.infra_patch_buf.clear();
                    self.infra_patch_buf.reserve(rw * rh);
                    for y in y0..=y1 {
                        let row = y * SIM_W;
                        self.infra_patch_buf.extend_from_slice(&road_grid[row + x0..row + x1 + 1]);
                    }
                    gl.tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        x0 as i32,
                        y0 as i32,
                        rw as i32,
                        rh as i32,
                        glow::RED,
                        glow::UNSIGNED_BYTE,
                        glow::PixelUnpackData::Slice(&self.infra_patch_buf),
                    );
                    let pad = [
                        x0.saturating_sub(1),
                        y0.saturating_sub(1),
                        (x1 + 1).min(SIM_W - 1),
                        (y1 + 1).min(SIM_H - 1),
                    ];
                    if x0 == 0 || x1 == SIM_W - 1 {
                        self.cond_key = None;
                        self.cond_dirty_rects.clear();
                    } else if self.cond_key.is_some() {
                        self.cond_dirty_rects.push(pad);
                    }
                }
            } else {
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    0,
                    0,
                    SIM_W as i32,
                    SIM_H as i32,
                    glow::RED,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(road_grid),
                );
                self.cond_key = None;
                self.cond_dirty_rects.clear();
            }
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            gl.bind_texture(glow::TEXTURE_2D, None);
            saved.restore(gl);
        }
    }

    /// Bake static terrain/infra conductance weights into `self.cond_target`
    /// (full screen when era/canal params changed, or scissored rects when only roads grew).
    unsafe fn ensure_conductance(&mut self, gl: &glow::Context, params: &GpuSimParams) {
        let key = CondKey::from_params(params);
        let full_bake = self.cond_key != Some(key);
        if !full_bake && self.cond_dirty_rects.is_empty() {
            return;
        }
        self.cond_key = Some(key);

        self.cond_target.bind_draw(gl);
        gl.use_program(Some(self.cond_bake_program));
        gl.bind_vertex_array(Some(self.vao));
        let u = &self.cond_uniforms;
        if let Some(loc) = &u.u_barrier { gl.uniform_1_f32(Some(loc), params.mountain_barrier_m.max(1.0)); }
        if let Some(loc) = &u.u_river_boost { gl.uniform_1_f32(Some(loc), params.river_boost); }
        if let Some(loc) = &u.u_river_advect { gl.uniform_1_f32(Some(loc), params.river_advect); }
        if let Some(loc) = &u.u_coastal_spill { gl.uniform_1_f32(Some(loc), params.coastal_spill); }
        if let Some(loc) = &u.u_sea_coast_diff { gl.uniform_1_f32(Some(loc), params.sea_coastal_diff); }
        if let Some(loc) = &u.u_sea_ocean_diff { gl.uniform_1_f32(Some(loc), params.sea_ocean_diff); }
        if let Some(loc) = &u.u_sea_ice_diff { gl.uniform_1_f32(Some(loc), params.sea_ice_diff); }
        if let Some(loc) = &u.u_suez_open { gl.uniform_1_i32(Some(loc), params.suez_open as i32); }
        if let Some(loc) = &u.u_panama_open { gl.uniform_1_i32(Some(loc), params.panama_open as i32); }

        bind_tex(gl, 0, Some(self.terrain_tex));
        bind_tex(gl, 1, Some(self.meta_tex));
        bind_tex(gl, 2, Some(self.infra_tex));
        if full_bake {
            self.cond_dirty_rects.clear();
            gl.disable(glow::SCISSOR_TEST);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
        } else {
            gl.enable(glow::SCISSOR_TEST);
            for [x0, y0, x1, y1] in self.cond_dirty_rects.drain(..) {
                gl.scissor(x0 as i32, y0 as i32, (x1 - x0 + 1) as i32, (y1 - y0 + 1) as i32);
                gl.draw_arrays(glow::TRIANGLES, 0, 3);
            }
            gl.disable(glow::SCISSOR_TEST);
        }
    }

    /// Advance the PDE by `substeps` steps of `params.dt` days each.
    pub fn step(&mut self, gl: &glow::Context, params: &GpuSimParams, substeps: u32) {
        if substeps == 0 {
            return;
        }
        self.version += 1;
        let mut polity_params = [0.0f32; MAX_POLITIES * 4];
        for i in 0..MAX_POLITIES {
            polity_params[i * 4] = params.polity_land_diff[i];
            polity_params[i * 4 + 1] = params.polity_land_decay[i];
            polity_params[i * 4 + 2] = params.polity_sea_scale[i];
            polity_params[i * 4 + 3] = params.polity_sea_decay[i];
        }
        unsafe {
            let saved = SavedGlState::capture(gl);
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);

            self.ensure_conductance(gl, params);

            gl.use_program(Some(self.sim_program));
            let u = &self.sim_uniforms;
            if let Some(loc) = &u.u_dt { gl.uniform_1_f32(Some(loc), params.dt); }
            if let Some(loc) = &u.u_polity_params { gl.uniform_4_f32_slice(Some(loc), &polity_params); }
            if let Some(loc) = &u.u_shelf_decay { gl.uniform_1_f32(Some(loc), params.shelf_land_decay); }
            if let Some(loc) = &u.u_compete { gl.uniform_1_f32(Some(loc), params.compete); }
            if let Some(loc) = &u.u_sea_compete { gl.uniform_1_f32(Some(loc), params.sea_compete); }
            if let Some(loc) = &u.u_src_target { gl.uniform_1_f32(Some(loc), params.source_target.min(FIELD_MAX)); }

            let mut left = substeps;
            while left > 0 {
                if !self.act_valid || self.act_left == 0 {
                    self.update_activity(gl);
                }
                let burst = left.min(self.act_left);
                left -= burst;
                self.act_left -= burst;
                self.act_age += burst;

                gl.use_program(Some(self.sim_program));
                gl.bind_vertex_array(Some(self.vao));
                for i in 0..4 {
                    bind_tex(gl, 4 + i as u32, Some(self.src_field.tex[i]));
                }
                for i in 0..5 {
                    bind_tex(gl, 8 + i as u32, Some(self.cond_target.tex[i]));
                }
                bind_tex(gl, 13, Some(self.act[self.act_cur].tex));
                for _ in 0..burst {
                    let next = 1 - self.cur;
                    // Tiles outside the mask are empty in both targets already.
                    if self.full_clears > 0 {
                        self.full_clears -= 1;
                        self.fields[next].clear(gl);
                    } else {
                        self.fields[next].bind_draw(gl);
                    }
                    for i in 0..4 {
                        bind_tex(gl, i as u32, Some(self.fields[self.cur].tex[i]));
                    }
                    gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, (ACT_W * ACT_H) as i32);
                    self.cur = next;
                    self.sim_days += params.dt as f64;
                }
            }

            for unit in 0..14 {
                bind_tex(gl, unit, None);
            }
            saved.restore(gl);
        }
    }

    /// Restore both ping-pong states from a saved [`FieldSnapshot`] via manual
    /// sparse 2x2 bilinear upsampling masked to land / navigable water.
    pub fn seed_from_snapshot(&mut self, gl: &glow::Context, snap: &FieldSnapshot) -> Result<(), String> {
        let n = snap.width * snap.height;
        if n == 0 || snap.land.len() != n || snap.sea.len() != n {
            return Err(format!(
                "snapshot {}x{} has {} land / {} sea cells",
                snap.width,
                snap.height,
                snap.land.len(),
                snap.sea.len()
            ));
        }
        let planes = snap.attachment_bytes();
        unsafe {
            if let Some(f) = self.pbo_in_flight.take() {
                gl.delete_sync(f.fence.0);
            }
            let saved = SavedGlState::capture(gl);
            let specs = [
                (glow::RGBA8UI, glow::RGBA_INTEGER),
                (glow::RGBA8, glow::RGBA),
                (glow::RGBA8UI, glow::RGBA_INTEGER),
                (glow::RGBA8, glow::RGBA),
            ];
            let reuse_persistent = snap.width == SNAP_W && snap.height == SNAP_H;
            let mut temp_tex: Vec<glow::Texture> = Vec::new();
            let tex_handles: [glow::Texture; 4] = if reuse_persistent {
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                for (i, (plane, &(_, format))) in planes.iter().zip(&specs).enumerate() {
                    gl.bind_texture(glow::TEXTURE_2D, Some(self.seed_tex[i]));
                    gl.tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        0,
                        0,
                        SNAP_W as i32,
                        SNAP_H as i32,
                        format,
                        glow::UNSIGNED_BYTE,
                        glow::PixelUnpackData::Slice(plane),
                    );
                }
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
                self.seed_tex
            } else {
                for (plane, &(internal, format)) in planes.iter().zip(&specs) {
                    match create_texture(
                        gl,
                        snap.width,
                        snap.height,
                        internal,
                        format,
                        glow::UNSIGNED_BYTE,
                        glow::NEAREST,
                        Some(plane),
                    ) {
                        Ok(t) => temp_tex.push(t),
                        Err(e) => {
                            for t in temp_tex {
                                gl.delete_texture(t);
                            }
                            saved.restore(gl);
                            return Err(e);
                        }
                    }
                }
                [temp_tex[0], temp_tex[1], temp_tex[2], temp_tex[3]]
            };
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.use_program(Some(self.seed_program));
            gl.bind_vertex_array(Some(self.vao));
            if let Some(loc) = &self.seed_u_max {
                gl.uniform_1_f32(Some(loc), 1.0);
            }
            for (i, &t) in tex_handles.iter().enumerate() {
                bind_tex(gl, i as u32, Some(t));
            }
            bind_tex(gl, 4, Some(self.meta_tex));
            for target in &self.fields {
                target.bind_draw(gl);
                gl.draw_arrays(glow::TRIANGLES, 0, 3);
            }
            for unit in 0..5 {
                bind_tex(gl, unit, None);
            }
            for t in temp_tex {
                gl.delete_texture(t);
            }
            saved.restore(gl);
        }
        self.cur = 0;
        self.act_valid = false;
        self.full_clears = 2;
        self.version += 1;
        self.sim_days = snap.sim_days;
        Ok(())
    }

    /// Low-frequency client reconciliation pass: uploads `snap` (`240x120`) and
    /// gently nudges full-res `1440x720` texels toward the upsampled host
    /// snapshot by `alpha` wherever disagreement exceeds `deadband`, preserving
    /// sharp river tendrils and alpine contours while bounding visual drift.
    pub fn nudge_from_snapshot(
        &mut self,
        gl: &glow::Context,
        snap: &FieldSnapshot,
        alpha: f32,
        deadband: f32,
    ) -> Result<(), String> {
        let alpha = alpha.clamp(0.0, 1.0);
        if alpha <= 0.0 {
            return Ok(());
        }
        let n = snap.width * snap.height;
        if snap.width != SNAP_W || snap.height != SNAP_H || snap.land.len() != n || snap.sea.len() != n {
            return Err(format!(
                "nudge_from_snapshot expects {}x{} snapshot, got {}x{}",
                SNAP_W, SNAP_H, snap.width, snap.height
            ));
        }
        let planes = snap.attachment_bytes();
        let src_idx = self.cur;
        let dst_idx = 1 - self.cur;
        unsafe {
            let saved = SavedGlState::capture(gl);
            let specs = [
                glow::RGBA_INTEGER,
                glow::RGBA,
                glow::RGBA_INTEGER,
                glow::RGBA,
            ];
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            for (i, (plane, &format)) in planes.iter().zip(&specs).enumerate() {
                gl.bind_texture(glow::TEXTURE_2D, Some(self.seed_tex[i]));
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    0,
                    0,
                    SNAP_W as i32,
                    SNAP_H as i32,
                    format,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(plane),
                );
            }
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);

            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.use_program(Some(self.nudge_program));
            gl.bind_vertex_array(Some(self.vao));
            if let Some(loc) = &self.nudge_u_max {
                gl.uniform_1_f32(Some(loc), 1.0);
            }
            if let Some(loc) = &self.nudge_u_alpha {
                gl.uniform_1_f32(Some(loc), alpha);
            }
            if let Some(loc) = &self.nudge_u_deadband {
                gl.uniform_1_f32(Some(loc), (deadband.max(0.0) / FIELD_MAX).clamp(0.0, 1.0));
            }
            for i in 0..4 {
                bind_tex(gl, i as u32, Some(self.fields[src_idx].tex[i]));
                bind_tex(gl, (4 + i) as u32, Some(self.seed_tex[i]));
            }
            bind_tex(gl, 8, Some(self.meta_tex));
            self.fields[dst_idx].bind_draw(gl);
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            for unit in 0..9 {
                bind_tex(gl, unit, None);
            }
            saved.restore(gl);
        }
        self.cur = dst_idx;
        self.act_valid = false;
        self.full_clears = 2;
        self.version += 1;
        self.sim_days = snap.sim_days;
        Ok(())
    }

    /// Bloom starting territories: `substeps` steps at a coarse `dt`.
    pub fn seed_burst(&mut self, gl: &glow::Context, params: &GpuSimParams, substeps: u32) {
        let mut burst = *params;
        burst.dt = params.dt.max(0.5);
        let days = self.sim_days;
        self.step(gl, &burst, substeps);
        self.sim_days = days;
    }

    fn unpack_readback_planes(&self, kind: usize, out: &mut FieldSnapshot) {
        let scale = FIELD_MAX / 255.0;
        let dst = if kind == 0 { &mut out.land } else { &mut out.sea };
        for ((px, ids), vals) in dst
            .iter_mut()
            .zip(self.readback_ids_buf.chunks_exact(4))
            .zip(self.readback_vals_buf.chunks_exact(4))
        {
            let mut c = FieldCell::EMPTY;
            for k in 0..TOP_K {
                let id = ids[k];
                let v = vals[k] as f32 * scale;
                if (id as usize) < MAX_POLITIES && v > 0.0 {
                    c.ids[k] = id;
                    c.vals[k] = v;
                } else {
                    break;
                }
            }
            *px = c;
        }
    }

    unsafe fn draw_downsample(&mut self, gl: &glow::Context) {
        if !self.act_valid {
            self.update_activity(gl);
        }
        self.readback.bind_draw(gl);
        gl.use_program(Some(self.down_program));
        gl.bind_vertex_array(Some(self.vao));
        if let Some(loc) = &self.down_u_inv_max {
            gl.uniform_1_f32(Some(loc), 1.0);
        }
        for i in 0..4 {
            bind_tex(gl, i as u32, Some(self.fields[self.cur].tex[i]));
        }
        bind_tex(gl, 4, Some(self.act[self.act_cur].tex));
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
        for i in 0..5 {
            bind_tex(gl, i, None);
        }
    }

    /// Enqueue a non-blocking GPU downsample + async PBO pack (returns immediately
    /// without stalling the CPU-GPU pipeline). Poll completion via [`Self::poll_readback`].
    pub fn enqueue_readback(&mut self, gl: &glow::Context) {
        if self.pbo_in_flight.is_some() {
            return;
        }
        let slot = self.pbo_write;
        self.pbo_write = 1 - slot;
        unsafe {
            let saved = SavedGlState::capture(gl);
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);

            self.draw_downsample(gl);

            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.readback.fbo));
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
            let pbo = self.pbos[slot];
            for (att_i, &(att, fmt)) in [
                (DRAW_BUFFERS[0], glow::RGBA_INTEGER),
                (DRAW_BUFFERS[1], glow::RGBA),
                (DRAW_BUFFERS[2], glow::RGBA_INTEGER),
                (DRAW_BUFFERS[3], glow::RGBA),
            ]
            .iter()
            .enumerate()
            {
                gl.read_buffer(att);
                gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(pbo[att_i]));
                gl.read_pixels(
                    0,
                    0,
                    SNAP_W as i32,
                    SNAP_H as i32,
                    fmt,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::BufferOffset(0),
                );
            }
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            if let Ok(fence) = gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) {
                self.pbo_in_flight = Some(PboInFlight {
                    slot,
                    sim_days: self.sim_days,
                    fence: SendFence(fence),
                });
            }
            saved.restore(gl);
        }
    }

    /// Check if an in-flight async PBO readback has completed without stalling;
    /// if ready, copies it into `out` and returns `true`.
    pub fn poll_readback(&mut self, gl: &glow::Context, out: &mut FieldSnapshot) -> bool {
        let Some(ref in_flight) = self.pbo_in_flight else {
            return false;
        };
        unsafe {
            let status = gl.client_wait_sync(in_flight.fence.0, 0, 0);
            if status != glow::ALREADY_SIGNALED && status != glow::CONDITION_SATISFIED {
                return false;
            }
            let done = self.pbo_in_flight.take().unwrap();
            gl.delete_sync(done.fence.0);
            out.width = SNAP_W;
            out.height = SNAP_H;
            out.land.resize(SNAP_W * SNAP_H, FieldCell::EMPTY);
            out.sea.resize(SNAP_W * SNAP_H, FieldCell::EMPTY);
            let pbo = self.pbos[done.slot];
            for kind in 0..2 {
                gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(pbo[kind * 2]));
                gl.get_buffer_sub_data(glow::PIXEL_PACK_BUFFER, 0, &mut self.readback_ids_buf);
                gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(pbo[kind * 2 + 1]));
                gl.get_buffer_sub_data(glow::PIXEL_PACK_BUFFER, 0, &mut self.readback_vals_buf);
                self.unpack_readback_planes(kind, out);
            }
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            out.sim_days = done.sim_days;
            true
        }
    }

    /// Downsample the current fields to 240x120 and read them back synchronously to `out`.
    pub fn readback_snapshot(&mut self, gl: &glow::Context, out: &mut FieldSnapshot) {
        unsafe {
            if let Some(f) = self.pbo_in_flight.take() {
                gl.delete_sync(f.fence.0);
            }
            let saved = SavedGlState::capture(gl);
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);

            self.draw_downsample(gl);

            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.readback.fbo));
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
            out.width = SNAP_W;
            out.height = SNAP_H;
            out.land.resize(SNAP_W * SNAP_H, FieldCell::EMPTY);
            out.sea.resize(SNAP_W * SNAP_H, FieldCell::EMPTY);

            for (kind, (id_att, val_att)) in [(0usize, (DRAW_BUFFERS[0], DRAW_BUFFERS[1])), (1, (DRAW_BUFFERS[2], DRAW_BUFFERS[3]))] {
                gl.read_buffer(id_att);
                gl.read_pixels(
                    0,
                    0,
                    SNAP_W as i32,
                    SNAP_H as i32,
                    glow::RGBA_INTEGER,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::Slice(&mut self.readback_ids_buf),
                );
                gl.read_buffer(val_att);
                gl.read_pixels(
                    0,
                    0,
                    SNAP_W as i32,
                    SNAP_H as i32,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::Slice(&mut self.readback_vals_buf),
                );
                self.unpack_readback_planes(kind, out);
            }
            out.sim_days = self.sim_days;
            saved.restore(gl);
        }
    }

    /// Exact fp32 top-4 `(land, sea)` field values of raster pixel `(x, y)` (row 0 = north).
    pub fn read_pixel(&self, gl: &glow::Context, x: usize, y: usize) -> (FieldCell, FieldCell) {
        let (x, y) = (x.min(SIM_W - 1) as i32, y.min(SIM_H - 1) as i32);
        let mut out = [FieldCell::EMPTY; 2];
        unsafe {
            let saved = SavedGlState::capture(gl);
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.fields[self.cur].fbo));
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
            for (kind, (id_att, val_att)) in [(0usize, (DRAW_BUFFERS[0], DRAW_BUFFERS[1])), (1, (DRAW_BUFFERS[2], DRAW_BUFFERS[3]))] {
                let mut ids = [EMPTY_POLITY; 4];
                let mut vals = [0.0f32; 4];
                gl.read_buffer(id_att);
                gl.read_pixels(
                    x,
                    y,
                    1,
                    1,
                    glow::RGBA_INTEGER,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::Slice(&mut ids),
                );
                gl.read_buffer(val_att);
                gl.read_pixels(
                    x,
                    y,
                    1,
                    1,
                    glow::RGBA,
                    glow::FLOAT,
                    glow::PixelPackData::Slice(bytemuck::cast_slice_mut(&mut vals)),
                );
                for v in &mut vals {
                    *v *= FIELD_MAX;
                }
                out[kind] = FieldCell::from_raw(ids, vals);
            }
            saved.restore(gl);
        }
        (out[0], out[1])
    }

    /// Read the current fields back at full 1440x720 resolution (slow: for
    /// calibration and tests, not per frame).
    pub fn readback_full(&self, gl: &glow::Context) -> FieldSnapshot {
        let n = SIM_W * SIM_H;
        let mut out = FieldSnapshot {
            width: SIM_W,
            height: SIM_H,
            land: vec![FieldCell::EMPTY; n],
            sea: vec![FieldCell::EMPTY; n],
            sim_days: self.sim_days,
        };
        let mut id_buf = vec![0u8; n * 4];
        let mut val_buf = vec![0.0f32; n * 4];
        unsafe {
            let saved = SavedGlState::capture(gl);
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.fields[self.cur].fbo));
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
            for (kind, (id_att, val_att)) in [(0usize, (DRAW_BUFFERS[0], DRAW_BUFFERS[1])), (1, (DRAW_BUFFERS[2], DRAW_BUFFERS[3]))] {
                gl.read_buffer(id_att);
                gl.read_pixels(
                    0,
                    0,
                    SIM_W as i32,
                    SIM_H as i32,
                    glow::RGBA_INTEGER,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::Slice(&mut id_buf),
                );
                gl.read_buffer(val_att);
                gl.read_pixels(
                    0,
                    0,
                    SIM_W as i32,
                    SIM_H as i32,
                    glow::RGBA,
                    glow::FLOAT,
                    glow::PixelPackData::Slice(bytemuck::cast_slice_mut(&mut val_buf)),
                );
                let dst = if kind == 0 { &mut out.land } else { &mut out.sea };
                for ((px, ids), vals) in dst
                    .iter_mut()
                    .zip(id_buf.chunks_exact(4))
                    .zip(val_buf.chunks_exact(4))
                {
                    *px = FieldCell::from_raw(
                        [ids[0], ids[1], ids[2], ids[3]],
                        [vals[0] * FIELD_MAX, vals[1] * FIELD_MAX, vals[2] * FIELD_MAX, vals[3] * FIELD_MAX],
                    );
                }
            }
            saved.restore(gl);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------

/// Attributeless full-screen triangle.
pub(crate) const FULLSCREEN_VERT_SHADER: &str = r#"#version 330 core
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"#;

/// `8x8` px block -> 1 tile: does any texel hold land (bit 0) or sea (bit 1) influence?
const ACT_POOL_FRAG_SHADER: &str = r#"#version 330 core
uniform sampler2D u_land_vals;
uniform sampler2D u_sea_vals;
uniform usampler2D u_gate;
uniform int u_gate_mode;       // 0 = look everywhere, 1 = activity mask, 2 = source bins
layout(location = 0) out uint o_act;

bool any_value(sampler2D vals, ivec2 base) {
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; ++i) {
            if (texelFetch(vals, base + ivec2(i, j), 0).x > 0.0) return true;
        }
    }
    return false;
}

void main() {
    ivec2 tile = ivec2(gl_FragCoord.xy);
    o_act = 0u;
    if (u_gate_mode == 1 && texelFetch(u_gate, tile, 0).r == 0u) return;
    if (u_gate_mode == 2) {
        uvec4 bin = texelFetch(u_gate, tile / 2, 0);   // (land start, count, sea start, count)
        if ((bin.g | bin.a) == 0u) return;
    }
    ivec2 base = tile * 8;
    o_act = (any_value(u_land_vals, base) ? 1u : 0u) | (any_value(u_sea_vals, base) ? 2u : 0u);
}
"#;

/// Grow the occupied tiles by the ring influence can reach (longitude wraps).
/// Tiles of the previous mask that fell idle get bit 2: drawn once more, as empty.
const ACT_GROW_FRAG_SHADER: &str = r#"#version 330 core
uniform usampler2D u_raw;
uniform usampler2D u_src;
uniform usampler2D u_prev;
uniform uint u_keep;           // bits of the previous mask that still need wiping
layout(location = 0) out uint o_act;

void main() {
    ivec2 size = textureSize(u_raw, 0);
    ivec2 c = ivec2(gl_FragCoord.xy);
    uint act = 0u;
    for (int j = -1; j <= 1; ++j) {
        int y = c.y + j;
        if (y < 0 || y >= size.y) continue;
        for (int i = -1; i <= 1; ++i) {
            ivec2 q = ivec2((c.x + i + size.x) % size.x, y);
            // A source can bloom and spread within the same burst of substeps.
            act |= texelFetch(u_raw, q, 0).r | texelFetch(u_src, q, 0).r;
        }
    }
    if (act == 0u && (texelFetch(u_prev, c, 0).r & u_keep) != 0u) act = 4u;
    o_act = act;
}
"#;

/// One quad per active tile; idle tiles collapse outside the clip volume.
const ACT_TILE_VERT_SHADER: &str = r#"#version 330 core
uniform usampler2D u_act;
flat out uint v_act;

void main() {
    ivec2 tiles = textureSize(u_act, 0);
    ivec2 t = ivec2(gl_InstanceID % tiles.x, gl_InstanceID / tiles.x);
    v_act = texelFetch(u_act, t, 0).r;
    vec2 corner = vec2(t + ivec2(gl_VertexID & 1, gl_VertexID >> 1));
    gl_Position = v_act == 0u ? vec4(2.0, 2.0, 2.0, 1.0)
                              : vec4(corner / vec2(tiles) * 2.0 - 1.0, 0.0, 1.0);
}
"#;

/// Single-pass tile-binned Gaussian source baker into sparse top-4 MRT.
const SRC_BAKE_FRAG_SHADER: &str = r#"#version 330 core
uniform sampler2D u_src_data;      // MAX_SOURCES x 4: rows 0..1 land, rows 2..3 sea
uniform usampler2D u_tile_header;  // 90 x 45 RGBA32UI: (land_start, land_count, sea_start, sea_count)
uniform usampler2D u_tile_list;    // 1024 x 64 R16UI: flat source indices

layout(location = 0) out uvec4 o_land_ids;
layout(location = 1) out vec4  o_land_vals;
layout(location = 2) out uvec4 o_sea_ids;
layout(location = 3) out vec4  o_sea_vals;

const float PI = 3.14159265358979;
const float TAU = 6.28318530717959;
const uint EMPTY_ID = 255u;
const int TILE_LIST_W = 1024;
const int ACC_MAX = 8;

void top4_insert(inout uvec4 ids, inout vec4 vals, uint id, float v) {
    if (v <= 1e-5 || id >= EMPTY_ID) return;
    if (v > vals.x) {
        ids = uvec4(id, ids.xyz);
        vals = vec4(v, vals.xyz);
    } else if (v > vals.y) {
        ids = uvec4(ids.x, id, ids.yz);
        vals = vec4(vals.x, v, vals.yz);
    } else if (v > vals.z) {
        ids = uvec4(ids.xy, id, ids.z);
        vals = vec4(vals.xy, v, vals.z);
    } else if (v > vals.w) {
        ids.w = id;
        vals.w = v;
    }
}

void eval_kind(vec3 p, uint start, uint count, int row_base, out uvec4 out_ids, out vec4 out_vals) {
    out_ids = uvec4(EMPTY_ID);
    out_vals = vec4(0.0);
    if (count == 0u) return;

    uint aid[ACC_MAX];
    float aval[ACC_MAX];
    int an = 0;

    for (uint i = 0u; i < count; ++i) {
        uint idx_pos = start + i;
        int lx = int(idx_pos & 1023u);
        int ly = int(idx_pos >> 10u);
        int si = int(texelFetch(u_tile_list, ivec2(lx, ly), 0).r);
        vec4 s = texelFetch(u_src_data, ivec2(si, row_base), 0);
        vec4 m = texelFetch(u_src_data, ivec2(si, row_base + 1), 0);
        vec3 dd = p - normalize(s.xyz);
        float r = max(s.w, 1e-5);
        float g = exp(-dot(dd, dd) / (r * r)) * m.x;
        if (g < 1e-5) continue;

        uint pol = uint(m.y + 0.5);
        int found = -1;
        for (int k = 0; k < an; ++k) {
            if (aid[k] == pol) { found = k; break; }
        }
        if (found >= 0) {
            aval[found] += g;
        } else if (an < ACC_MAX) {
            aid[an] = pol;
            aval[an] = g;
            an += 1;
        } else {
            int min_k = 0;
            for (int k = 1; k < ACC_MAX; ++k) {
                if (aval[k] < aval[min_k]) min_k = k;
            }
            if (g > aval[min_k]) {
                aid[min_k] = pol;
                aval[min_k] = g;
            }
        }
    }
    for (int k = 0; k < an; ++k) {
        top4_insert(out_ids, out_vals, aid[k], aval[k]);
    }
}

void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    uvec4 hdr = texelFetch(u_tile_header, c >> 4, 0);
    if (hdr.y == 0u && hdr.w == 0u) {
        o_land_ids = uvec4(EMPTY_ID);
        o_land_vals = vec4(0.0);
        o_sea_ids = uvec4(EMPTY_ID);
        o_sea_vals = vec4(0.0);
        return;
    }
    vec2 uv = gl_FragCoord.xy / vec2(1440.0, 720.0);
    float lat = 0.5 * PI - uv.y * PI;
    float lon = uv.x * TAU - PI;
    vec3 p = vec3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));

    eval_kind(p, hdr.x, hdr.y, 0, o_land_ids, o_land_vals);
    eval_kind(p, hdr.z, hdr.w, 2, o_sea_ids, o_sea_vals);
}
"#;

/// Pre-bake static 8-neighbour land/sea conductance weights and per-cell decay flags
/// whenever era parameters or roads change (eliminates 27 terrain/meta/infra fetches
/// and 24 exp/smoothstep calls per pixel per PDE substep).
const COND_BAKE_FRAG_SHADER: &str = r#"#version 330 core
uniform sampler2D u_terrain;
uniform sampler2D u_meta;
uniform sampler2D u_infra;

uniform float u_barrier;
uniform float u_river_boost;
uniform float u_river_advect;
uniform float u_coastal_spill;
uniform float u_sea_coast_diff;
uniform float u_sea_ocean_diff;
uniform float u_sea_ice_diff;
uniform int u_suez_open;
uniform int u_panama_open;

layout(location = 0) out vec4 o_land_k03;
layout(location = 1) out vec4 o_land_k47;
layout(location = 2) out vec4 o_sea_k03;
layout(location = 3) out vec4 o_sea_k47;
layout(location = 4) out vec2 o_cell_flags;

const float PI = 3.14159265358979;
const ivec2 NB[8] = ivec2[8](
    ivec2( 1,  0), ivec2(-1,  0), ivec2( 0,  1), ivec2( 0, -1),
    ivec2( 1,  1), ivec2(-1,  1), ivec2( 1, -1), ivec2(-1, -1)
);

struct Px {
    int cls;
    float elev;
    float arab;
    float cond;
    float rank;
    vec2 flow;
    float road;
};

int fetch_cls(ivec2 c) {
    int wc = int(texelFetch(u_meta, c, 0).r * 255.0 + 0.5);
    if (wc == 5 || wc == 6) {
        bool open_ = (wc == 5) ? (u_suez_open != 0) : (u_panama_open != 0);
        return open_ ? 5 : 0;
    }
    return wc;
}

Px fetch_px(ivec2 c) {
    vec4 t = texelFetch(u_terrain, c, 0);
    vec4 m = texelFetch(u_meta, c, 0);
    int wc = int(m.r * 255.0 + 0.5);
    Px p;
    p.elev = t.r * 6000.0;
    p.arab = t.g;
    p.cond = t.b;
    p.rank = m.g;
    p.flow = (m.ba * 255.0 - 127.0) / 127.0;
    p.road = texelFetch(u_infra, c, 0).r;
    p.cls = wc;
    if (wc == 5 || wc == 6) {
        bool open_ = (wc == 5) ? (u_suez_open != 0) : (u_panama_open != 0);
        if (open_) {
            p.cls = 5;
        } else {
            p.cls = 0;
            p.cond = 0.55;
            p.arab = 0.25;
            p.elev = max(p.elev, 0.0);
        }
    }
    return p;
}

bool land_like(int cls) { return cls == 0; }
float barren(float arab) { return 1.0 - smoothstep(0.02, 0.35, arab); }
bool shelf_like(int cls) { return cls == 2 || cls == 5; }

float land_k(Px c, Px n, vec2 off) {
    if (land_like(c.cls) && land_like(n.cls)) {
        float step_m = abs(n.elev - c.elev);
        float k = min(c.cond, n.cond) * exp(-max(step_m - 140.0, 0.0) / u_barrier);
        float rc = smoothstep(0.42, 0.95, c.rank);
        float rn = smoothstep(0.42, 0.95, n.rank);
        float bank_step = abs(rc - rn);
        k *= 1.0 - 0.7 * bank_step * barren(min(c.arab, n.arab));
        float road_w = min(c.road, n.road);
        if (bank_step > 0.0 && road_w <= 0.05) {
            vec2 rf = (c.rank >= n.rank) ? c.flow : n.flow;
            float rfl2 = dot(rf, rf);
            if (rfl2 > 0.04) {
                float align = abs(dot(off, rf)) * inversesqrt(dot(off, off) * rfl2);
                // Unbridged cross-river drag at river banks: influence pools against major river
                // frontiers unless carried across by a constructed highway or railway bridge,
                // while in-channel steps keep full river corridor conductance around bends.
                float perp = smoothstep(0.65, 0.15, align);
                k *= 1.0 - 0.48 * perp * bank_step;
            }
        }
        float rw = min(rc, rn);
        if (rw > 0.0) {
            float gorge = exp(-max(step_m - 140.0, 0.0) / (2.0 * u_barrier));
            k += u_river_boost * rw * gorge;
            float along = dot(normalize(-off), n.flow);
            k += u_river_advect * smoothstep(0.42, 0.95, n.rank) * max(along, 0.0) * gorge;
        }
        if (road_w > 0.05) {
            float pass = exp(-max(step_m - 140.0, 0.0) / (u_barrier * (1.0 + 1.8 * road_w)));
            k += (1.1 + 1.4 * road_w) * road_w * pass;
        }
        return k;
    }
    bool c_ok = land_like(c.cls) || shelf_like(c.cls);
    bool n_ok = land_like(n.cls) || shelf_like(n.cls);
    if (c_ok && n_ok) {
        float cc = land_like(c.cls) ? c.cond : 1.0;
        float nc = land_like(n.cls) ? n.cond : 1.0;
        return u_coastal_spill * min(cc, nc);
    }
    return 0.0;
}

float sea_d(int cls) {
    if (cls == 2 || cls == 5) return u_sea_coast_diff;
    if (cls == 3) return u_sea_ocean_diff;
    if (cls == 4) return u_sea_ice_diff;
    if (cls == 1) return 0.6 * u_sea_coast_diff;
    return 0.0;
}

void main() {
    ivec2 size = textureSize(u_meta, 0);
    ivec2 c = ivec2(gl_FragCoord.xy);
    int cls_c = fetch_cls(c);
    bool is_land = land_like(cls_c);
    bool is_shelf = shelf_like(cls_c);
    bool do_land = is_land || is_shelf;
    float sea_c = sea_d(cls_c);
    bool do_sea = sea_c > 0.0;

    float lat = 0.5 * PI - (float(c.y) + 0.5) / float(size.y) * PI;
    float cl = max(cos(lat), 0.35);
    float w_ew = 1.0 / (cl * cl);
    float w_ns = 1.0;
    float w_dg = 1.41421356 / (cl * cl + 1.0);

    float lk[8] = float[8](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    float sk[8] = float[8](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    float land_flag = 0.0;

    if (do_land) {
        Px C = fetch_px(c);
        if (is_land) {
            float decay_fac = (0.45 + 2.4 * barren(C.arab)) * (1.45 - 0.6 * C.cond);
            decay_fac *= 1.0 - 0.6 * smoothstep(0.42, 0.95, C.rank);
            decay_fac *= 1.0 - 0.35 * C.road;
            land_flag = max(decay_fac, 1e-4);
        } else {
            land_flag = -1.0;
        }
        for (int i = 0; i < 8; ++i) {
            ivec2 o = NB[i];
            int ny = c.y + o.y;
            if (ny < 0 || ny >= size.y) continue;
            int nx = c.x + o.x;
            if (nx < 0) nx += size.x; else if (nx >= size.x) nx -= size.x;
            float wg = (i < 2) ? w_ew : ((i < 4) ? w_ns : w_dg);
            lk[i] = wg * land_k(C, fetch_px(ivec2(nx, ny)), vec2(o));
        }
    }

    float sea_flag = 0.0;
    if (do_sea) {
        sea_flag = (cls_c == 3) ? 1.25 : 1.0;
        for (int i = 0; i < 8; ++i) {
            ivec2 o = NB[i];
            int ny = c.y + o.y;
            if (ny < 0 || ny >= size.y) continue;
            int nx = c.x + o.x;
            if (nx < 0) nx += size.x; else if (nx >= size.x) nx -= size.x;
            float wg = (i < 2) ? w_ew : ((i < 4) ? w_ns : w_dg);
            sk[i] = wg * sqrt(sea_c * sea_d(fetch_cls(ivec2(nx, ny))));
        }
    }

    o_land_k03 = vec4(lk[0], lk[1], lk[2], lk[3]);
    o_land_k47 = vec4(lk[4], lk[5], lk[6], lk[7]);
    o_sea_k03 = vec4(sk[0], sk[1], sk[2], sk[3]);
    o_sea_k47 = vec4(sk[4], sk[5], sk[6], sk[7]);
    o_cell_flags = vec2(land_flag, sea_flag);
}
"#;

/// Sparse top-4 influence PDE using pre-baked conductance textures. One invocation per 0.25 deg pixel.
const SIM_FRAG_SHADER: &str = r#"#version 330 core
uniform usampler2D u_land_ids;
uniform sampler2D  u_land_vals;
uniform usampler2D u_sea_ids;
uniform sampler2D  u_sea_vals;
uniform usampler2D u_src_land_ids;
uniform sampler2D  u_src_land_vals;
uniform usampler2D u_src_sea_ids;
uniform sampler2D  u_src_sea_vals;
uniform sampler2D  u_land_k03;
uniform sampler2D  u_land_k47;
uniform sampler2D  u_sea_k03;
uniform sampler2D  u_sea_k47;
uniform sampler2D  u_cell_flags;

uniform float u_dt;
// Per-polity (land_diff, land_decay, sea_scale, sea_decay) for up to 64 polities.
uniform vec4 u_polity_params[64];
// Which fields can be non-empty in this tile (bit 0 = land, bit 1 = sea).
flat in uint v_act;
uniform float u_shelf_decay;
uniform float u_compete;
uniform float u_sea_compete;
uniform float u_src_target;

layout(location = 0) out uvec4 o_land_ids;
layout(location = 1) out vec4  o_land_vals;
layout(location = 2) out uvec4 o_sea_ids;
layout(location = 3) out vec4  o_sea_vals;

const int SIM_W = 1440;
const int SIM_H = 720;
const float FIELD_MAX = 1.5;
const float INV_FIELD_MAX = 1.0 / 1.5;
const uint EMPTY_ID = 255u;
const uint NO_ID = 256u;   // free candidate slot; matches no polity

const ivec2 NB[8] = ivec2[8](
    ivec2( 1,  0), ivec2(-1,  0), ivec2( 0,  1), ivec2( 0, -1),
    ivec2( 1,  1), ivec2(-1,  1), ivec2( 1, -1), ivec2(-1, -1)
);

void top4_insert(inout uvec4 ids, inout vec4 vals, uint id, float v) {
    if (v <= 1e-6 || id >= EMPTY_ID) return;
    if (v > vals.x) {
        ids = uvec4(id, ids.xyz);
        vals = vec4(v, vals.xyz);
    } else if (v > vals.y) {
        ids = uvec4(ids.x, id, ids.yz);
        vals = vec4(vals.x, v, vals.yz);
    } else if (v > vals.z) {
        ids = uvec4(ids.xy, id, ids.z);
        vals = vec4(vals.xy, v, vals.z);
    } else if (v > vals.w) {
        ids.w = id;
        vals.w = v;
    }
}

void acc_nb_single(
    ivec2 c,
    ivec2 o,
    float kl,
    usampler2D id_tex,
    sampler2D val_tex,
    inout uint sole_id,
    inout float nb_sum,
    inout bool multi
) {
    if (multi || kl <= 0.0) return;
    int ny = c.y + o.y;
    if (ny < 0 || ny >= SIM_H) return;
    int nx = c.x + o.x;
    if (nx < 0) nx += SIM_W; else if (nx >= SIM_W) nx -= SIM_W;
    ivec2 q = ivec2(nx, ny);
    vec4 nv = texelFetch(val_tex, q, 0);
    if (nv.x <= 0.0) return;
    if (nv.y > 0.0) { multi = true; return; }
    uint nid = texelFetch(id_tex, q, 0).x;
    if (nid >= EMPTY_ID) return;
    if (sole_id == EMPTY_ID) {
        sole_id = nid;
    } else if (nid != sole_id) {
        multi = true;
        return;
    }
    nb_sum += kl * nv.x;
}

// Fold one neighbour into `nb` when every polity it holds is already one of
// the cell's own four; otherwise flag the set as open.
void acc_nb_closed(
    ivec2 c,
    ivec2 o,
    float kl,
    usampler2D id_tex,
    sampler2D val_tex,
    uvec4 ids,
    inout vec4 nb,
    inout bool open_set
) {
    if (open_set || kl <= 0.0) return;
    int ny = c.y + o.y;
    if (ny < 0 || ny >= SIM_H) return;
    int nx = c.x + o.x;
    if (nx < 0) nx += SIM_W; else if (nx >= SIM_W) nx -= SIM_W;
    ivec2 q = ivec2(nx, ny);
    vec4 nv = texelFetch(val_tex, q, 0) * FIELD_MAX;
    if (nv.x <= 0.0) return;
    uvec4 ni = texelFetch(id_tex, q, 0);
    vec4 ma = vec4(equal(ids, ni.xxxx));
    vec4 mb = vec4(equal(ids, ni.yyyy));
    vec4 mc = vec4(equal(ids, ni.zzzz));
    vec4 md = vec4(equal(ids, ni.wwww));
    vec4 held = vec4(greaterThan(nv, vec4(0.0)));
    if (dot(ma + mb + mc + md, vec4(1.0)) < dot(held, vec4(1.0))) {
        open_set = true;
        return;
    }
    vec4 w = kl * nv;
    nb += ma * w.x + mb * w.y + mc * w.z + md * w.w;
}

// Shared cells whose sources and neighbours bring in no polity beyond the
// cell's own top four (most contested land). False when the general path is needed.
bool step_field_closed(
    ivec2 c,
    bool is_land_pass,
    bool is_land_cell,
    float flag_val,
    vec4 cur,
    vec4 s_vals,
    vec4 k03,
    vec4 k47,
    usampler2D id_tex,
    sampler2D val_tex,
    usampler2D src_id_tex,
    out uvec4 out_ids,
    out vec4 out_vals
) {
    out_ids = uvec4(EMPTY_ID);
    out_vals = vec4(0.0);
    if (cur.x <= 0.0) return false;
    // Unused slots must match nothing, not even another empty slot.
    uvec4 ids = texelFetch(id_tex, c, 0);
    ids += uvec4(equal(ids, uvec4(EMPTY_ID)));

    vec4 src = vec4(0.0);
    if (s_vals.x > 0.0) {
        uvec4 si = texelFetch(src_id_tex, c, 0);
        vec4 ma = vec4(equal(ids, si.xxxx));
        vec4 mb = vec4(equal(ids, si.yyyy));
        vec4 mc = vec4(equal(ids, si.zzzz));
        vec4 md = vec4(equal(ids, si.wwww));
        vec4 held = vec4(greaterThan(s_vals, vec4(0.0)));
        if (dot(ma + mb + mc + md, vec4(1.0)) < dot(held, vec4(1.0))) return false;
        src = ma * s_vals.x + mb * s_vals.y + mc * s_vals.z + md * s_vals.w;
    }

    vec4 nb = vec4(0.0);
    bool open_set = false;
    acc_nb_closed(c, NB[0], k03.x, id_tex, val_tex, ids, nb, open_set);
    acc_nb_closed(c, NB[1], k03.y, id_tex, val_tex, ids, nb, open_set);
    acc_nb_closed(c, NB[2], k03.z, id_tex, val_tex, ids, nb, open_set);
    acc_nb_closed(c, NB[3], k03.w, id_tex, val_tex, ids, nb, open_set);
    acc_nb_closed(c, NB[4], k47.x, id_tex, val_tex, ids, nb, open_set);
    acc_nb_closed(c, NB[5], k47.y, id_tex, val_tex, ids, nb, open_set);
    acc_nb_closed(c, NB[6], k47.z, id_tex, val_tex, ids, nb, open_set);
    acc_nb_closed(c, NB[7], k47.w, id_tex, val_tex, ids, nb, open_set);
    if (open_set) return false;

    float sum_k = dot(k03, vec4(1.0)) + dot(k47, vec4(1.0));
    float total = cur.x + cur.y + cur.z + cur.w;
    vec4 p0 = u_polity_params[min(ids.x, 63u)];
    vec4 p1 = u_polity_params[min(ids.y, 63u)];
    vec4 p2 = u_polity_params[min(ids.z, 63u)];
    vec4 p3 = u_polity_params[min(ids.w, 63u)];
    vec4 diff = is_land_pass ? vec4(p0.x, p1.x, p2.x, p3.x) : vec4(p0.z, p1.z, p2.z, p3.z);
    vec4 dec = is_land_pass
        ? (is_land_cell ? vec4(p0.y, p1.y, p2.y, p3.y) * flag_val : vec4(u_shelf_decay))
        : vec4(p0.w, p1.w, p2.w, p3.w) * flag_val;
    float comp = is_land_pass ? u_compete : u_sea_compete;
    vec4 den = 1.0 + u_dt * (diff * sum_k + src + dec + comp * (total - cur));
    vec4 next_v = clamp((cur + u_dt * (diff * nb + src * u_src_target)) / den, 0.0, FIELD_MAX);
    top4_insert(out_ids, out_vals, ids.x, next_v.x);
    top4_insert(out_ids, out_vals, ids.y, next_v.y);
    top4_insert(out_ids, out_vals, ids.z, next_v.z);
    top4_insert(out_ids, out_vals, ids.w, next_v.w);
    return true;
}

void step_field_multi(
    ivec2 c,
    bool is_land_pass,
    bool is_land_cell,
    float flag_val,
    vec4 cur_vals,
    vec4 s_vals,
    vec4 k03,
    vec4 k47,
    usampler2D id_tex,
    sampler2D val_tex,
    usampler2D src_id_tex,
    out uvec4 out_ids,
    out vec4 out_vals
) {
    out_ids = uvec4(EMPTY_ID);
    out_vals = vec4(0.0);

    // Up to eight candidates in two vector halves; the cell's own four come first.
    uvec4 id0 = uvec4(NO_ID), id1 = uvec4(NO_ID);
    vec4 cur0 = vec4(0.0), cur1 = vec4(0.0);
    vec4 nb0 = vec4(0.0), nb1 = vec4(0.0);
    vec4 src0 = vec4(0.0), src1 = vec4(0.0);
    int n = 0;
    if (cur_vals.x > 0.0) {
        id0 = texelFetch(id_tex, c, 0);
        id0 += uvec4(equal(id0, uvec4(EMPTY_ID)));
        cur0 = cur_vals;
        n = int(dot(vec4(greaterThan(cur_vals, vec4(0.0))), vec4(1.0)));
    }

    // i = -1 folds in the cell's sources, 0..7 its neighbours.
    for (int i = (s_vals.x > 0.0 ? -1 : 0); i < 8; ++i) {
        vec4 nv;
        uvec4 ni;
        if (i < 0) {
            nv = s_vals;
            ni = texelFetch(src_id_tex, c, 0);
        } else {
            float kl = i < 4 ? k03[i] : k47[i - 4];
            if (kl <= 0.0) continue;
            ivec2 q = c + NB[i];
            if (q.y < 0 || q.y >= SIM_H) continue;
            if (q.x < 0) q.x += SIM_W; else if (q.x >= SIM_W) q.x -= SIM_W;
            nv = texelFetch(val_tex, q, 0) * FIELD_MAX;
            if (nv.x <= 0.0) continue;
            nv *= kl;
            ni = texelFetch(id_tex, q, 0);
        }
        for (int s = 0; s < 4; ++s) {
            float v = nv.x;
            uint id = ni.x;
            if (v <= 0.0 || id >= EMPTY_ID) break;
            nv = nv.yzwx;
            ni = ni.yzwx;
            bvec4 b0 = equal(id0, uvec4(id));
            bvec4 b1 = equal(id1, uvec4(id));
            if (!any(b0) && !any(b1)) {
                int slot = n;
                if (n < 8) {
                    n += 1;
                } else {
                    vec4 s0 = cur0 + nb0 + src0;
                    vec4 s1 = cur1 + nb1 + src1;
                    vec4 h = min(s0, s1);
                    float lo = min(min(h.x, h.y), min(h.z, h.w));
                    if (v <= lo) continue;
                    slot = s0.x == lo ? 0 : s0.y == lo ? 1 : s0.z == lo ? 2 : s0.w == lo ? 3
                         : s1.x == lo ? 4 : s1.y == lo ? 5 : s1.z == lo ? 6 : 7;
                }
                b0 = equal(ivec4(0, 1, 2, 3), ivec4(slot));
                b1 = equal(ivec4(4, 5, 6, 7), ivec4(slot));
                id0 += uvec4(b0) * (id - id0);
                id1 += uvec4(b1) * (id - id1);
                vec4 k0 = vec4(not(b0));
                vec4 k1 = vec4(not(b1));
                cur0 *= k0; nb0 *= k0; src0 *= k0;
                cur1 *= k1; nb1 *= k1; src1 *= k1;
            }
            if (i < 0) {
                src0 += vec4(b0) * v;
                src1 += vec4(b1) * v;
            } else {
                nb0 += vec4(b0) * v;
                nb1 += vec4(b1) * v;
            }
        }
    }
    if (n == 0) return;

    float sum_k = dot(k03, vec4(1.0)) + dot(k47, vec4(1.0));
    float total = cur0.x + cur0.y + cur0.z + cur0.w + cur1.x + cur1.y + cur1.z + cur1.w;
    float comp = is_land_pass ? u_compete : u_sea_compete;
    for (int k = 0; k < n; ++k) {
        uint id = id0.x;
        vec4 pp = u_polity_params[min(id, 63u)];
        float diff = is_land_pass ? pp.x : pp.z;
        float dec = is_land_pass ? (is_land_cell ? (pp.y * flag_val) : u_shelf_decay) : (pp.w * flag_val);
        float den = 1.0 + u_dt * (diff * sum_k + src0.x + dec + comp * (total - cur0.x));
        float next_v = clamp((cur0.x + u_dt * (diff * nb0.x + src0.x * u_src_target)) / den, 0.0, FIELD_MAX);
        top4_insert(out_ids, out_vals, id, next_v);
        // Rotate the next candidate into the first slot.
        id0 = uvec4(id0.yzw, id1.x); id1 = id1.yzwx;
        cur0 = vec4(cur0.yzw, cur1.x); cur1 = cur1.yzwx;
        nb0 = vec4(nb0.yzw, nb1.x); nb1 = nb1.yzwx;
        src0 = vec4(src0.yzw, src1.x); src1 = src1.yzwx;
    }
}

void step_field(
    ivec2 c,
    bool is_land_pass,
    bool is_land_cell,
    float flag_val,
    usampler2D id_tex,
    sampler2D val_tex,
    usampler2D src_id_tex,
    sampler2D src_val_tex,
    sampler2D k03_tex,
    sampler2D k47_tex,
    out uvec4 out_ids,
    out vec4 out_vals
) {
    out_ids = uvec4(EMPTY_ID);
    out_vals = vec4(0.0);

    vec4 cur_raw = texelFetch(val_tex, c, 0);
    vec4 s_vals = (!is_land_pass || is_land_cell) ? texelFetch(src_val_tex, c, 0) : vec4(0.0);
    bool is_active = (cur_raw.x > 0.0) || (s_vals.x > 0.0);
    if (!is_active) {
        for (int i = 0; i < 8; ++i) {
            ivec2 o = NB[i];
            int ny = c.y + o.y;
            if (ny < 0 || ny >= SIM_H) continue;
            int nx = c.x + o.x;
            if (nx < 0) nx += SIM_W; else if (nx >= SIM_W) nx -= SIM_W;
            if (texelFetch(val_tex, ivec2(nx, ny), 0).x > 0.0) { is_active = true; break; }
        }
    }
    if (!is_active) return;

    vec4 k03 = texelFetch(k03_tex, c, 0);
    vec4 k47 = texelFetch(k47_tex, c, 0);

    // Fast register-only 1-polity interior path (no local array spills; covers ~90% of active cells).
    bool multi = (cur_raw.y > 0.0) || (s_vals.y > 0.0);
    uint sole_id = EMPTY_ID;
    float cur_v = 0.0;
    float src_v = 0.0;
    if (!multi) {
        if (cur_raw.x > 0.0) {
            uint cid0 = texelFetch(id_tex, c, 0).x;
            if (cid0 < EMPTY_ID) {
                sole_id = cid0;
                cur_v = cur_raw.x * FIELD_MAX;
            }
        }
        if (s_vals.x > 0.0) {
            uint sid0 = texelFetch(src_id_tex, c, 0).x;
            if (sid0 < EMPTY_ID) {
                if (sole_id == EMPTY_ID) {
                    sole_id = sid0;
                } else if (sid0 != sole_id) {
                    multi = true;
                }
                src_v = s_vals.x;
            }
        }
    }
    if (!multi) {
        float nb_sum_norm = 0.0;
        acc_nb_single(c, NB[0], k03.x, id_tex, val_tex, sole_id, nb_sum_norm, multi);
        acc_nb_single(c, NB[1], k03.y, id_tex, val_tex, sole_id, nb_sum_norm, multi);
        acc_nb_single(c, NB[2], k03.z, id_tex, val_tex, sole_id, nb_sum_norm, multi);
        acc_nb_single(c, NB[3], k03.w, id_tex, val_tex, sole_id, nb_sum_norm, multi);
        acc_nb_single(c, NB[4], k47.x, id_tex, val_tex, sole_id, nb_sum_norm, multi);
        acc_nb_single(c, NB[5], k47.y, id_tex, val_tex, sole_id, nb_sum_norm, multi);
        acc_nb_single(c, NB[6], k47.z, id_tex, val_tex, sole_id, nb_sum_norm, multi);
        acc_nb_single(c, NB[7], k47.w, id_tex, val_tex, sole_id, nb_sum_norm, multi);
        if (!multi) {
            if (sole_id < EMPTY_ID) {
                float sum_k = dot(k03, vec4(1.0)) + dot(k47, vec4(1.0));
                vec4 pp = u_polity_params[min(sole_id, 63u)];
                float diff = is_land_pass ? pp.x : pp.z;
                float dec = is_land_pass ? (is_land_cell ? (pp.y * flag_val) : u_shelf_decay) : (pp.w * flag_val);
                float den = 1.0 + u_dt * (diff * sum_k + src_v + dec);
                float next_v = clamp((cur_v + u_dt * (diff * (nb_sum_norm * FIELD_MAX) + src_v * u_src_target)) / den, 0.0, FIELD_MAX);
                if (next_v > 1e-5) {
                    out_ids.x = sole_id;
                    out_vals.x = next_v;
                }
            }
            return;
        }
    }

    if (step_field_closed(
        c, is_land_pass, is_land_cell, flag_val,
        cur_raw * FIELD_MAX, s_vals, k03, k47,
        id_tex, val_tex, src_id_tex,
        out_ids, out_vals
    )) return;
    step_field_multi(
        c, is_land_pass, is_land_cell, flag_val,
        cur_raw * FIELD_MAX, s_vals, k03, k47,
        id_tex, val_tex, src_id_tex,
        out_ids, out_vals
    );
}

void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec2 flags = texelFetch(u_cell_flags, c, 0).rg;

    uvec4 out_l_ids = uvec4(EMPTY_ID);
    vec4  out_l_vals = vec4(0.0);
    if (flags.r != 0.0 && (v_act & 1u) != 0u) {
        step_field(
            c, true, flags.r > 0.0, flags.r,
            u_land_ids, u_land_vals, u_src_land_ids, u_src_land_vals, u_land_k03, u_land_k47,
            out_l_ids, out_l_vals
        );
    }

    uvec4 out_s_ids = uvec4(EMPTY_ID);
    vec4  out_s_vals = vec4(0.0);
    if (flags.g > 0.0 && (v_act & 2u) != 0u) {
        step_field(
            c, false, false, flags.g,
            u_sea_ids, u_sea_vals, u_src_sea_ids, u_src_sea_vals, u_sea_k03, u_sea_k47,
            out_s_ids, out_s_vals
        );
    }

    o_land_ids = out_l_ids;
    o_land_vals = out_l_vals * INV_FIELD_MAX;
    o_sea_ids = out_s_ids;
    o_sea_vals = out_s_vals * INV_FIELD_MAX;
}
"#;

/// 6x6 block -> 1 px sparse max-pool keyed by `polity_id`. Output values are
/// `value / FIELD_MAX` in RGBA8 alongside `RGBA8UI` IDs.
const DOWNSAMPLE_FRAG_SHADER: &str = r#"#version 330 core
uniform usampler2D u_land_ids;
uniform sampler2D u_land_vals;
uniform usampler2D u_sea_ids;
uniform sampler2D u_sea_vals;
uniform float u_inv_max;
uniform usampler2D u_act;

layout(location = 0) out uvec4 o_land_ids;
layout(location = 1) out vec4  o_land_vals;
layout(location = 2) out uvec4 o_sea_ids;
layout(location = 3) out vec4  o_sea_vals;

const uint EMPTY_ID = 255u;
const int POOL_MAX = 12;

void top4_insert(inout uvec4 ids, inout vec4 vals, uint id, float v) {
    if (v <= 1e-5 || id >= EMPTY_ID) return;
    if (v > vals.x) {
        ids = uvec4(id, ids.xyz);
        vals = vec4(v, vals.xyz);
    } else if (v > vals.y) {
        ids = uvec4(ids.x, id, ids.yz);
        vals = vec4(vals.x, v, vals.yz);
    } else if (v > vals.z) {
        ids = uvec4(ids.xy, id, ids.z);
        vals = vec4(vals.xy, v, vals.z);
    } else if (v > vals.w) {
        ids.w = id;
        vals.w = v;
    }
}

void max_pool(ivec2 base, usampler2D id_tex, sampler2D val_tex, out uvec4 out_ids, out vec4 out_vals) {
    uint pid[POOL_MAX];
    float pval[POOL_MAX];
    int pn = 0;

    for (int j = 0; j < 6; ++j) {
        for (int i = 0; i < 6; ++i) {
            ivec2 q = base + ivec2(i, j);
            vec4 vs = texelFetch(val_tex, q, 0);
            if (vs.x <= 0.0) continue;
            uvec4 is_ = texelFetch(id_tex, q, 0);
            for (int s = 0; s < 4; ++s) {
                float v = vs[s];
                uint id = is_[s];
                if (v <= 0.0 || id >= EMPTY_ID) break;
                int found = -1;
                for (int k = 0; k < pn; ++k) {
                    if (pid[k] == id) { found = k; break; }
                }
                if (found >= 0) {
                    pval[found] = max(pval[found], v);
                } else if (pn < POOL_MAX) {
                    pid[pn] = id;
                    pval[pn] = v;
                    pn += 1;
                } else {
                    int min_k = 0;
                    for (int k = 1; k < POOL_MAX; ++k) {
                        if (pval[k] < pval[min_k]) min_k = k;
                    }
                    if (v > pval[min_k]) {
                        pid[min_k] = id;
                        pval[min_k] = v;
                    }
                }
            }
        }
    }

    out_ids = uvec4(EMPTY_ID);
    out_vals = vec4(0.0);
    for (int k = 0; k < pn; ++k) {
        top4_insert(out_ids, out_vals, pid[k], pval[k]);
    }
    out_vals = clamp(out_vals * u_inv_max, 0.0, 1.0);
}

void main() {
    ivec2 base = ivec2(floor(gl_FragCoord.xy)) * 6;
    ivec2 t0 = base >> 3;
    ivec2 t1 = (base + 5) >> 3;
    uint act = texelFetch(u_act, t0, 0).r | texelFetch(u_act, ivec2(t1.x, t0.y), 0).r
             | texelFetch(u_act, ivec2(t0.x, t1.y), 0).r | texelFetch(u_act, t1, 0).r;
    o_land_ids = uvec4(EMPTY_ID);
    o_land_vals = vec4(0.0);
    o_sea_ids = uvec4(EMPTY_ID);
    o_sea_vals = vec4(0.0);
    if ((act & 1u) != 0u) max_pool(base, u_land_ids, u_land_vals, o_land_ids, o_land_vals);
    if ((act & 2u) != 0u) max_pool(base, u_sea_ids, u_sea_vals, o_sea_ids, o_sea_vals);
}
"#;

/// Manual sparse 2x2 bilinear upsample of a saved snapshot into the full-res
/// fields, masked to land / navigable water.
const SEED_FRAG_SHADER: &str = r#"#version 330 core
uniform usampler2D u_s_land_ids;
uniform sampler2D u_s_land_vals;
uniform usampler2D u_s_sea_ids;
uniform sampler2D u_s_sea_vals;
uniform sampler2D u_meta;
uniform float u_max;

layout(location = 0) out uvec4 o_land_ids;
layout(location = 1) out vec4  o_land_vals;
layout(location = 2) out uvec4 o_sea_ids;
layout(location = 3) out vec4  o_sea_vals;

const uint EMPTY_ID = 255u;
const int ACC_MAX = 12;

void top4_insert(inout uvec4 ids, inout vec4 vals, uint id, float v) {
    if (v <= 1e-5 || id >= EMPTY_ID) return;
    if (v > vals.x) {
        ids = uvec4(id, ids.xyz);
        vals = vec4(v, vals.xyz);
    } else if (v > vals.y) {
        ids = uvec4(ids.x, id, ids.yz);
        vals = vec4(vals.x, v, vals.yz);
    } else if (v > vals.z) {
        ids = uvec4(ids.xy, id, ids.z);
        vals = vec4(vals.xy, v, vals.z);
    } else if (v > vals.w) {
        ids.w = id;
        vals.w = v;
    }
}

void upsample(vec2 uv, float mask, usampler2D id_tex, sampler2D val_tex, out uvec4 out_ids, out vec4 out_vals) {
    out_ids = uvec4(EMPTY_ID);
    out_vals = vec4(0.0);
    if (mask <= 0.0) return;

    ivec2 sz = textureSize(id_tex, 0);
    vec2 f = uv * vec2(sz) - 0.5;
    vec2 fl = floor(f);
    vec2 t = f - fl;
    ivec2 i0 = ivec2(fl);

    uint aid[ACC_MAX];
    float aval[ACC_MAX];
    int an = 0;

    for (int k = 0; k < 4; ++k) {
        ivec2 o = ivec2(k & 1, k >> 1);
        ivec2 q = ivec2(((i0.x + o.x) % sz.x + sz.x) % sz.x, clamp(i0.y + o.y, 0, sz.y - 1));
        float w = (o.x == 1 ? t.x : 1.0 - t.x) * (o.y == 1 ? t.y : 1.0 - t.y);
        vec4 vs = texelFetch(val_tex, q, 0);
        if (vs.x <= 0.0 || w <= 0.0) continue;
        uvec4 is_ = texelFetch(id_tex, q, 0);
        for (int s = 0; s < 4; ++s) {
            float v = vs[s] * u_max * mask * w;
            uint id = is_[s];
            if (v <= 0.0 || id >= EMPTY_ID) break;
            int found = -1;
            for (int j = 0; j < an; ++j) {
                if (aid[j] == id) { found = j; break; }
            }
            if (found >= 0) {
                aval[found] += v;
            } else if (an < ACC_MAX) {
                aid[an] = id;
                aval[an] = v;
                an += 1;
            }
        }
    }
    for (int j = 0; j < an; ++j) {
        top4_insert(out_ids, out_vals, aid[j], aval[j]);
    }
}

void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(u_meta, 0));
    int wc = int(texelFetch(u_meta, c, 0).r * 255.0 + 0.5);
    float land_ok = (wc == 1 || wc == 3 || wc == 4) ? 0.0 : 1.0;
    float sea_ok = (wc == 0) ? 0.0 : 1.0;
    upsample(uv, land_ok, u_s_land_ids, u_s_land_vals, o_land_ids, o_land_vals);
    upsample(uv, sea_ok, u_s_sea_ids, u_s_sea_vals, o_sea_ids, o_sea_vals);
}
"#;

/// Deadband low-frequency reconciliation pass: pulls full-res `1440x720` client
/// fields gently toward the upsampled `240x120` host snapshot only where
/// disagreement exceeds `u_deadband`, keeping river tendrils and mountain walls sharp.
const NUDGE_FRAG_SHADER: &str = r#"#version 330 core
uniform usampler2D u_cur_land_ids;
uniform sampler2D  u_cur_land_vals;
uniform usampler2D u_cur_sea_ids;
uniform sampler2D  u_cur_sea_vals;
uniform usampler2D u_s_land_ids;
uniform sampler2D  u_s_land_vals;
uniform usampler2D u_s_sea_ids;
uniform sampler2D  u_s_sea_vals;
uniform sampler2D  u_meta;

uniform float u_max;
uniform float u_alpha;
uniform float u_deadband;

layout(location = 0) out uvec4 o_land_ids;
layout(location = 1) out vec4  o_land_vals;
layout(location = 2) out uvec4 o_sea_ids;
layout(location = 3) out vec4  o_sea_vals;

const uint EMPTY_ID = 255u;
const int ACC_MAX = 12;

void top4_insert(inout uvec4 ids, inout vec4 vals, uint id, float v) {
    if (v <= 1e-5 || id >= EMPTY_ID) return;
    if (v > vals.x) {
        ids = uvec4(id, ids.xyz);
        vals = vec4(v, vals.xyz);
    } else if (v > vals.y) {
        ids = uvec4(ids.x, id, ids.yz);
        vals = vec4(vals.x, v, vals.yz);
    } else if (v > vals.z) {
        ids = uvec4(ids.xy, id, ids.z);
        vals = vec4(vals.xy, v, vals.z);
    } else if (v > vals.w) {
        ids.w = id;
        vals.w = v;
    }
}

void reconcile(
    ivec2 c,
    vec2 uv,
    float mask,
    usampler2D cur_id_tex,
    sampler2D cur_val_tex,
    usampler2D s_id_tex,
    sampler2D s_val_tex,
    out uvec4 out_ids,
    out vec4 out_vals
) {
    out_ids = uvec4(EMPTY_ID);
    out_vals = vec4(0.0);
    if (mask <= 0.0) return;

    // 1. Bilinear upsample of the 240x120 host snapshot.
    ivec2 sz = textureSize(s_id_tex, 0);
    vec2 f = uv * vec2(sz) - 0.5;
    vec2 fl = floor(f);
    vec2 t = f - fl;
    ivec2 i0 = ivec2(fl);

    uint cid[ACC_MAX];
    float ccur[ACC_MAX];
    float ctgt[ACC_MAX];
    int cn = 0;

    uvec4 cur_i = texelFetch(cur_id_tex, c, 0);
    vec4 cur_v = texelFetch(cur_val_tex, c, 0);
    for (int s = 0; s < 4; ++s) {
        uint id = cur_i[s];
        float v = cur_v[s];
        if (v <= 0.0 || id >= EMPTY_ID) break;
        cid[cn] = id;
        ccur[cn] = v;
        ctgt[cn] = 0.0;
        cn += 1;
    }

    for (int k = 0; k < 4; ++k) {
        ivec2 o = ivec2(k & 1, k >> 1);
        ivec2 q = ivec2(((i0.x + o.x) % sz.x + sz.x) % sz.x, clamp(i0.y + o.y, 0, sz.y - 1));
        float w = (o.x == 1 ? t.x : 1.0 - t.x) * (o.y == 1 ? t.y : 1.0 - t.y);
        vec4 vs = texelFetch(s_val_tex, q, 0);
        if (vs.x <= 0.0 || w <= 0.0) continue;
        uvec4 is_ = texelFetch(s_id_tex, q, 0);
        for (int s = 0; s < 4; ++s) {
            float v = vs[s] * u_max * mask * w;
            uint id = is_[s];
            if (v <= 0.0 || id >= EMPTY_ID) break;
            int found = -1;
            for (int j = 0; j < cn; ++j) {
                if (cid[j] == id) { found = j; break; }
            }
            if (found >= 0) {
                ctgt[found] += v;
            } else if (cn < ACC_MAX) {
                cid[cn] = id;
                ccur[cn] = 0.0;
                ctgt[cn] = v;
                cn += 1;
            }
        }
    }

    for (int j = 0; j < cn; ++j) {
        float diff = ctgt[j] - ccur[j];
        float v = ccur[j];
        if (abs(diff) > u_deadband) {
            v = clamp(v + u_alpha * diff, 0.0, u_max);
        }
        top4_insert(out_ids, out_vals, cid[j], v);
    }
}

void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(u_meta, 0));
    int wc = int(texelFetch(u_meta, c, 0).r * 255.0 + 0.5);
    float land_ok = (wc == 1 || wc == 3 || wc == 4) ? 0.0 : 1.0;
    float sea_ok = (wc == 0) ? 0.0 : 1.0;
    reconcile(c, uv, land_ok, u_cur_land_ids, u_cur_land_vals, u_s_land_ids, u_s_land_vals, o_land_ids, o_land_vals);
    reconcile(c, uv, sea_ok, u_cur_sea_ids, u_cur_sea_vals, u_s_sea_ids, u_s_sea_vals, o_sea_ids, o_sea_vals);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_snapshot_binary_round_trip() {
        let mut s = FieldSnapshot::new();
        s.sim_days = 123.25;
        for (i, px) in s.land.iter_mut().enumerate() {
            px.set(i % MAX_POLITIES, (i % 97) as f32 / 96.0 * FIELD_MAX);
            px.set((i + 17) % MAX_POLITIES, (i % 41) as f32 / 40.0 * 0.6);
        }
        for (i, px) in s.sea.iter_mut().enumerate() {
            px.set((i + 3) % MAX_POLITIES, (i % 53) as f32 / 52.0);
        }
        let bytes = s.to_bytes();
        assert_eq!(&bytes[..8], FIELD_SNAPSHOT_MAGIC);
        assert_eq!(bytes.len(), 24 + SNAP_W * SNAP_H * 8 * 2);
        assert!(bytes.len() < 470_000);
        let r = FieldSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!((r.width, r.height, r.sim_days), (SNAP_W, SNAP_H, 123.25));
        let tol = FIELD_MAX / 255.0 * 0.51;
        for (a, b) in s.land.iter().zip(&r.land).chain(s.sea.iter().zip(&r.sea)) {
            for (pid, va) in a.iter() {
                let vb = b.get(pid);
                assert!((va - vb).abs() <= tol, "pid {pid}: {va} vs {vb}");
            }
        }
        // Legacy NFRS0001 dense 8-polity format still decodes cleanly.
        let mut legacy = Vec::with_capacity(24 + SNAP_W * SNAP_H * 8 * 2);
        legacy.extend_from_slice(FIELD_SNAPSHOT_MAGIC_V1);
        legacy.extend_from_slice(&(SNAP_W as u32).to_le_bytes());
        legacy.extend_from_slice(&(SNAP_H as u32).to_le_bytes());
        legacy.extend_from_slice(&42.5f64.to_le_bytes());
        let mut body = vec![0u8; SNAP_W * SNAP_H * 8 * 2];
        body[5 * 8 + 6] = 255;
        body[SNAP_W * SNAP_H * 8 + 7 * 8 + 2] = 128;
        legacy.extend_from_slice(&body);
        let dec = FieldSnapshot::from_bytes(&legacy).unwrap();
        assert_eq!(dec.sim_days, 42.5);
        assert!((dec.land[5][6] - FIELD_MAX).abs() < 0.01);
        assert!((dec.sea[7][2] - FIELD_MAX * 0.5).abs() < 0.01);

        // Corruption is rejected, not mis-read.
        assert!(FieldSnapshot::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(FieldSnapshot::from_bytes(b"NFRC0001xxxxxxxxxxxxxxxx").is_err());
    }

    #[test]
    fn seed_attachment_planes_pack_sparse_polities() {
        let mut s = FieldSnapshot::new();
        s.land[5].set(42, FIELD_MAX);
        s.sea[7].set(61, FIELD_MAX * 0.5);
        let planes = s.attachment_bytes();
        assert!(planes.iter().all(|p| p.len() == SNAP_W * SNAP_H * 4));
        assert_eq!(planes[0][5 * 4], 42);
        assert_eq!(planes[1][5 * 4], 255);
        assert_eq!(planes[2][7 * 4], 61);
        assert_eq!(planes[3][7 * 4], 128);
    }

    #[test]
    fn params_follow_era_rules() {
        let a = GpuSimParams::from_era(Era::Ancient, 0.25);
        let n = GpuSimParams::from_era(Era::Napoleonic, 0.25);
        let r = GpuSimParams::from_era(Era::Rail, 0.25);
        let m = GpuSimParams::from_era(Era::Modern, 0.25);
        assert!(a.sea_ocean_diff < 0.25 * n.sea_ocean_diff);
        assert!(a.mountain_barrier_m < r.mountain_barrier_m);
        assert!(!n.suez_open && r.suez_open && m.suez_open);
        assert!(!r.panama_open && m.panama_open);
        assert_eq!(r.sea_ice_diff, 0.0);
        assert!(m.sea_ice_diff > 0.0 && m.sea_ice_diff < m.sea_ocean_diff);
        assert!(a.source_target < FIELD_MAX);
    }

    #[test]
    fn snapshot_sampling_and_dominance() {
        let mut s = FieldSnapshot::new();
        // Uniform polity 52 everywhere, polity 5 weaker.
        for px in s.land.iter_mut() {
            px.set(52, 0.9);
            px.set(5, 0.5);
        }
        let v = s.sample_land(0.3, -2.0);
        assert!((v[52] - 0.9).abs() < 1e-6 && (v[5] - 0.5).abs() < 1e-6);
        let (w, wv, ru) = s.dominant_land(0.3, -2.0).unwrap();
        assert_eq!(w, 52);
        assert!((wv - 0.9).abs() < 1e-6 && (ru - 0.5).abs() < 1e-6);
        assert!(s.dominant_sea(0.3, -2.0).is_none());

        // Bilinear interpolation wraps across the antimeridian.
        let mut s = FieldSnapshot::new();
        let y = SNAP_H / 2;
        s.sea[y * SNAP_W + SNAP_W - 1].set(0, 1.0);
        let (lat, _) = crate::continuum::uv_to_latlon(0.5, (y as f32 + 0.5) / SNAP_H as f32);
        let east_edge = s.sample_sea(lat, std::f32::consts::PI - 1e-4)[0];
        let west_edge = s.sample_sea(lat, -std::f32::consts::PI + 1e-4)[0];
        assert!((east_edge - 0.5).abs() < 0.01, "{east_edge}");
        assert!((west_edge - 0.5).abs() < 0.01, "{west_edge}");
    }

    #[test]
    fn dominant_handles_ties_and_absence() {
        assert!(FieldSnapshot::dominant(&FieldCell::EMPTY).is_none());
        let cell = FieldCell::from_dense(&[0.1, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.2]);
        let (w, a, b) = FieldSnapshot::dominant(&cell).unwrap();
        assert_eq!(w, 1);
        assert_eq!((a, b), (0.3, 0.3));
    }
}
