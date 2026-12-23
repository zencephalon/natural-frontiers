//! Real-GPU smoke test for the continuum modules: compiles every shader, runs
//! the influence PDE, reads the fields back, checks geographic sanity and the
//! tuned spread lengths, times the substeps, screenshots the globe and exits.
//!
//!     cargo run --release --example continuum_smoke [-- out.ppm]
//!
//! Phase A: isolated calibration sources measure how far influence reaches on
//! open plains, down great rivers, into deserts and against mountains.
//! Phase B: the real "Europe & Med" campaign sources (cities, ports with live
//! shipping lanes, armies, fleets) after 200 simulated days.

use natural_frontiers::{campaign, continuum, continuum_globe, gpu_sim};
use campaign::{Campaign, City};
use continuum::{great_circle_km, latlon_to_unit, ContinuumWorld, Era, VisualAtlas};
use continuum_globe::{Camera, ContinuumGlobeRenderer, GlobePaintOptions, GlobeView, RibbonPath};
use eframe::egui;
use eframe::glow::{self, HasContext};
use gpu_sim::{FieldSnapshot, GpuFieldSim, GpuSimParams};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const ERA: Era = Era::Napoleonic;
/// Napoleonic runtime substep (see `GpuSimParams::max_substep_days`).
const DT: f32 = 0.125;
const DAYS: f32 = 200.0;

/// `(width, height, rgba)` of a captured frame.
type Shot = Option<(usize, usize, Vec<u8>)>;

struct Gpu {
    sim: GpuFieldSim,
    globe: ContinuumGlobeRenderer,
}

struct Smoke {
    world: ContinuumWorld,
    /// Optional 4K relief atlas (`data/visual_4k.bin`); dropped after upload.
    visual: Option<VisualAtlas>,
    campaign: Campaign,
    gpu: Option<Arc<Mutex<Gpu>>>,
    frame: u32,
    start: Instant,
    shot: Arc<Mutex<Shot>>,
    out_path: String,
    failures: u32,
}

fn rad(lat: f32, lon: f32) -> (f32, f32) {
    (lat.to_radians(), lon.to_radians())
}

fn calib_city(owner: usize, lat: f32, lon: f32, world: &ContinuumWorld) -> City {
    let (la, lo) = world.nearest_land_near(lat.to_radians(), lon.to_radians(), ERA, 2).unwrap();
    City {
        id: 0,
        owner,
        name: String::new(),
        lat: la,
        lon: lo,
        is_capital: true,
        arability: world.arability_at(la, lo).max(0.15),
        size: 1.7,
        local_influence: 0.0,
        siege: 0.0,
        siege_by: None,
        buildings: Vec::new(),
        build_remaining: 0.0,
        build_total: 0.0,
        building_in_progress: None,
        building_queue: Vec::new(),
        harbour: None,
        basin_wealth: 2.5,
        target_size: 1.7,
        road_trade: 0.0,
        road_transit: 0.0,
        unrest: 0.0,
        native_owner: None,
        revolt_days: 0.0,
        upgrade_paid: Vec::new(),
    }
}

/// Walk from `from` along `bearing_deg` until polity `pid`'s land field drops
/// below `thr`; returns the distance in km.
fn reach_km(snap: &FieldSnapshot, from: (f32, f32), bearing_deg: f32, pid: usize, thr: f32) -> f32 {
    let mut km = 0.0;
    while km < 2500.0 {
        let (la, lo) = campaign::destination(from.0, from.1, bearing_deg.to_radians(), km + 10.0);
        if snap.sample_land(la, lo)[pid] < thr {
            break;
        }
        km += 10.0;
    }
    km
}

/// Walk a list of `(lat, lon)` checkpoints (a river course) and return the
/// distance covered before the field drops below `thr`.
fn reach_along(snap: &FieldSnapshot, course: &[(f32, f32)], pid: usize, thr: f32) -> f32 {
    let mut km = 0.0;
    for w in course.windows(2) {
        let (a, b) = (rad(w[0].0, w[0].1), rad(w[1].0, w[1].1));
        let seg = great_circle_km(a.0, a.1, b.0, b.1);
        let n = (seg / 10.0).ceil() as usize;
        let (ua, ub) = (latlon_to_unit(a.0, a.1), latlon_to_unit(b.0, b.1));
        for k in 1..=n {
            let (la, lo) = continuum::unit_to_latlon(ua.lerp(ub, k as f32 / n as f32));
            if snap.sample_land(la, lo)[pid] < thr {
                return km + seg * (k - 1) as f32 / n as f32;
            }
        }
        km += seg;
    }
    km
}

impl Smoke {
    fn check(&mut self, ok: bool, msg: String) {
        println!("  [{}] {msg}", if ok { " ok " } else { "FAIL" });
        if !ok {
            self.failures += 1;
        }
    }

    fn run_days(&self, gl: &glow::Context, g: &mut Gpu, days: f32) {
        let params = GpuSimParams::from_era(ERA, DT);
        g.sim.step(gl, &params, (days / DT).round() as u32);
    }

    fn phase_a(&mut self, gl: &glow::Context, g: &mut Gpu) {
        println!("== Phase A: calibration ({DAYS:.0} days, isolated capitals) ==");
        let w = &self.world;
        let cities = [
            calib_city(0, 48.86, 2.35, w),   // Paris: open plains
            calib_city(1, 30.04, 31.24, w),  // Cairo: Nile vs Sahara
            calib_city(2, 48.21, 16.37, w),  // Vienna: Danube
            calib_city(3, 38.63, -90.20, w), // St. Louis: Mississippi
            calib_city(4, 45.76, 4.84, w),   // Lyon: Alps barrier
            calib_city(5, 28.61, 77.21, w),  // Delhi: Himalaya barrier
        ];
        let land: Vec<_> = cities.iter().map(campaign::city_source).collect();
        g.sim.reset(gl);
        g.sim.set_sources(gl, &land, &[]);
        self.run_days(gl, g, DAYS);
        let snap = g.sim.readback_full(gl);

        let pos = |c: &City| (c.lat, c.lon);
        let p = &cities;
        let thr = 0.15;
        let plains: Vec<f32> = [0.0f32, 90.0, 180.0, 270.0, 225.0].iter().map(|&b| reach_km(&snap, pos(&p[0]), b, 0, thr)).collect();
        let plains_mean = plains.iter().sum::<f32>() / plains.len() as f32;
        println!("  Paris reach @{thr} by bearing N/E/S/W/SW: {plains:?} km (mean {plains_mean:.0})");
        let nile = reach_along(&snap, &[(30.04, 31.24), (29.0, 31.1), (27.18, 31.18), (26.1, 32.2), (25.7, 32.65), (24.1, 32.9)], 1, thr);
        let sahara = reach_km(&snap, pos(&p[1]), 270.0, 1, thr);
        println!("  Cairo reach up the Nile {nile:.0} km vs west into the Sahara {sahara:.0} km");
        // Field at equal distances: along the Nile course vs due west into the desert.
        let nile_course = [(30.04f32, 31.24f32), (29.0, 31.1), (27.18, 31.18), (26.1, 32.2), (25.7, 32.65), (24.1, 32.9)];
        let along = |km: f32| -> f32 {
            let mut left = km;
            for w in nile_course.windows(2) {
                let (a, b) = (rad(w[0].0, w[0].1), rad(w[1].0, w[1].1));
                let seg = great_circle_km(a.0, a.1, b.0, b.1);
                if left <= seg {
                    let (ua, ub) = (latlon_to_unit(a.0, a.1), latlon_to_unit(b.0, b.1));
                    let (la, lo) = continuum::unit_to_latlon(ua.lerp(ub, left / seg));
                    return snap.sample_land(la, lo)[1];
                }
                left -= seg;
            }
            0.0
        };
        let west = |km: f32| {
            let (la, lo) = campaign::destination(p[1].lat, p[1].lon, 270f32.to_radians(), km);
            snap.sample_land(la, lo)[1]
        };
        let nile_vals: Vec<String> = [200.0f32, 300.0, 400.0, 500.0, 600.0].iter().map(|&k| format!("{:.2}/{:.2}", along(k), west(k))).collect();
        println!("  Nile vs Sahara field at 200..600 km: {}", nile_vals.join("  "));
        let (n400, w400) = (along(400.0), west(400.0));
        let danube = reach_along(&snap, &[(48.21, 16.37), (48.0, 17.5), (47.75, 18.8), (47.5, 19.05), (46.5, 18.9), (45.6, 18.9), (45.25, 19.85), (44.8, 20.45)], 2, thr);
        let bohemia = reach_km(&snap, pos(&p[2]), 330.0, 2, thr);
        println!("  Vienna reach down the Danube {danube:.0} km vs NNW into Bohemia {bohemia:.0} km");
        let miss = reach_along(&snap, &[(38.63, -90.2), (37.0, -89.2), (35.15, -90.05), (33.4, -91.05), (32.3, -90.9), (31.0, -91.6), (30.45, -91.2)], 3, thr);
        let east = reach_km(&snap, pos(&p[3]), 90.0, 3, thr);
        println!("  St. Louis reach down the Mississippi {miss:.0} km vs east {east:.0} km");
        let lyon = pos(&p[4]);
        let at = |b: f32, km: f32| {
            let (la, lo) = campaign::destination(lyon.0, lyon.1, b.to_radians(), km);
            snap.sample_land(la, lo)[4]
        };
        let (alps, lyon_w) = (at(95.0, 200.0), at(275.0, 200.0));
        println!("  Lyon field 200 km east in the Alps {alps:.2} vs 200 km west {lyon_w:.2}");
        let himalaya = reach_km(&snap, pos(&p[5]), 35.0, 5, thr);
        let ganges = reach_km(&snap, pos(&p[5]), 120.0, 5, thr);
        println!("  Delhi reach NNE into the Himalaya {himalaya:.0} km vs ESE down the Gangetic plain {ganges:.0} km");
        let po = snap.sample_land(45.1f32.to_radians(), 9.5f32.to_radians())[4];
        println!("  Lyon's field on the Po plain (beyond the Alps): {po:.3}");

        self.check(
            n400 > 2.0 * w400 && nile >= sahara,
            format!("Nile corridor outlasts the Sahara (400 km: {n400:.3} vs {w400:.3}; reach {nile:.0} vs {sahara:.0} km)"),
        );
        self.check(danube > bohemia, format!("Danube carries influence further than the hills ({danube:.0} vs {bohemia:.0})"));
        self.check(miss > east, format!("Mississippi carries influence further ({miss:.0} vs {east:.0})"));
        self.check(alps < 0.6 * lyon_w, format!("Alps stall Lyon ({alps:.2} vs {lyon_w:.2})"));
        self.check(himalaya < 0.6 * ganges, format!("Himalaya stall Delhi ({himalaya:.0} vs {ganges:.0})"));
        self.check(po < 0.15, format!("Po plain mostly beyond Lyon's reach ({po:.3})"));
    }

    /// Open-plain bloom (mean reach around Paris) for every era.
    fn era_sweep(&mut self, gl: &glow::Context, g: &mut Gpu) {
        println!("== Era sweep: open-steppe bloom around Voronezh after {DAYS:.0} days ==");
        let c = calib_city(0, 51.67, 39.20, &self.world);
        let mut means = Vec::new();
        for era in Era::ALL {
            g.sim.reset(gl);
            g.sim.set_sources(gl, &[campaign::city_source(&c)], &[]);
            let dt = GpuSimParams::max_substep_days(era);
            g.sim.step(gl, &GpuSimParams::from_era(era, dt), (DAYS / dt).ceil() as u32);
            let snap = g.sim.readback_full(gl);
            let r: Vec<f32> = [0.0f32, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
                .iter()
                .map(|&b| reach_km(&snap, (c.lat, c.lon), b, 0, 0.15))
                .collect();
            let mean = r.iter().sum::<f32>() / r.len() as f32;
            println!("  {:12} mean reach {mean:.0} km  {r:?}", era.label());
            means.push(mean);
        }
        self.check((350.0..=650.0).contains(&means[1]), format!("Napoleonic open-plain bloom {:.0} km in 350..650", means[1]));
        self.check(
            means[0] < means[1] && means[1] < means[2] && means[2] < means[3],
            format!("bloom widens with the era (Ancient {:.0} < Napoleonic {:.0} < Rail {:.0} < Modern {:.0})", means[0], means[1], means[2], means[3]),
        );
    }

    /// The state a player sees when the window opens: campaign warmup only.
    fn phase_c(&mut self, gl: &glow::Context, g: &mut Gpu) {
        // What the player sees once the map has unfurled (sync glow + bloom frames).
        let steps = campaign::warmup_substeps(ERA);
        println!("== Phase C: app warmup ({steps} substeps at dt {}) ==", campaign::WARMUP_DT);
        let (land, sea) = self.campaign.build_gpu_sources();
        g.sim.reset(gl);
        g.sim.set_sources(gl, &land, &sea);
        let t = Instant::now();
        g.sim.seed_burst(gl, &GpuSimParams::from_era(ERA, campaign::WARMUP_DT), steps);
        unsafe { gl.finish() };
        println!("  warmup GPU time {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
        let mut snap = FieldSnapshot::new();
        g.sim.readback_snapshot(gl, &mut snap);
        let mut ok = 0;
        for &(lat, lon, want) in &[(48.86f32, 2.35f32, 0usize), (51.51, -0.13, 1), (48.21, 16.37, 2), (41.02, 28.95, 3), (40.42, -3.7, 4), (55.76, 37.62, 5), (30.04, 31.24, 6)] {
            if snap.dominant_land(lat.to_radians(), lon.to_radians()).map(|d| d.0) == Some(want) {
                ok += 1;
            }
        }
        self.check(ok == 7, format!("all 7 capitals glow in their own colour after warmup ({ok}/7)"));
        let paris = |km: f32| {
            let (la, lo) = campaign::destination(48.86f32.to_radians(), 2.35f32.to_radians(), 200f32.to_radians(), km);
            snap.sample_land(la, lo)[0]
        };
        println!("  France field SSW of Paris at 100/200/300 km: {:.2} {:.2} {:.2}", paris(100.0), paris(200.0), paris(300.0));
        self.campaign.on_snapshot(&snap);
        let healthy = self.campaign.lanes.iter().filter(|l| l.throughput > 0.5).count();
        println!("  lanes healthy at start: {healthy}/{}", self.campaign.lanes.len());
    }

    /// Save / load fluid restore: readback -> `.field` bytes -> seed both
    /// ping-pong targets -> readback again must reproduce the territories.
    fn phase_d(&mut self, gl: &glow::Context, g: &mut Gpu) {
        println!("== Phase D: save/load fluid seed round trip ==");
        let mut before = FieldSnapshot::new();
        g.sim.readback_snapshot(gl, &mut before);
        let bytes = before.to_bytes();
        let loaded = FieldSnapshot::from_bytes(&bytes).expect("sidecar decodes");
        println!("  .field sidecar {} KB", bytes.len() / 1024);
        g.sim.reset(gl);
        unsafe { gl.finish() };
        let t = Instant::now();
        let seeded = g.sim.seed_from_snapshot(gl, &loaded);
        unsafe { gl.finish() };
        let seed_ms = t.elapsed().as_secs_f64() * 1000.0;
        self.check(seeded.is_ok(), format!("seed_from_snapshot {seeded:?}"));
        // The very first run on a machine may add a one-off driver shader compile.
        self.check(seed_ms < 100.0, format!("seed upload + draw {seed_ms:.1} ms (target < 30 ms warm)"));
        let compare = |a: &FieldSnapshot, b: &FieldSnapshot| -> (f32, f32) {
            let (mut sum, mut n, mut max) = (0.0f32, 0u32, 0.0f32);
            for (x, y) in a.land.iter().zip(&b.land).chain(a.sea.iter().zip(&b.sea)) {
                for (pid, vx) in x.iter() {
                    let vy = y.get(pid);
                    if vx > 0.01 || vy > 0.01 {
                        let d = (vx - vy).abs();
                        sum += d;
                        n += 1;
                        max = max.max(d);
                    }
                }
                for (pid, vy) in y.iter() {
                    if x.get(pid) == 0.0 && vy > 0.01 {
                        sum += vy;
                        n += 1;
                        max = max.max(vy);
                    }
                }
            }
            (sum / n.max(1) as f32, max)
        };
        let capitals = [(48.86f32, 2.35f32, 0usize), (51.51, -0.13, 1), (48.21, 16.37, 2), (41.02, 28.95, 3), (40.42, -3.7, 4), (55.76, 37.62, 5), (30.04, 31.24, 6)];
        let owned = |s: &FieldSnapshot| {
            capitals
                .iter()
                .filter(|&&(la, lo, want)| s.dominant_land(la.to_radians(), lo.to_radians()).map(|d| d.0) == Some(want))
                .count()
        };
        let mut after = FieldSnapshot::new();
        g.sim.readback_snapshot(gl, &mut after);
        let (mean, max) = compare(&before, &after);
        // The 240x120 readback is max-pooled, so a bilinear re-seed reads slightly
        // high at block edges until the settle pass relaxes it.
        self.check(mean < 0.1, format!("seeded fields match the save: mean |d| {mean:.3}, max {max:.3}"));
        self.check(owned(&after) == 7, format!("all 7 capitals keep their colour after seeding ({}/7)", owned(&after)));
        let t = Instant::now();
        g.sim.seed_burst(gl, &GpuSimParams::from_era(ERA, campaign::WARMUP_DT), 20);
        unsafe { gl.finish() };
        let settle_ms = t.elapsed().as_secs_f64() * 1000.0;
        g.sim.readback_snapshot(gl, &mut after);
        let (mean, max) = compare(&before, &after);
        self.check(
            mean < 0.08 && owned(&after) == 7,
            format!("after 20-step settle ({settle_ms:.0} ms): mean |d| {mean:.3}, max {max:.3}, capitals {}/7", owned(&after)),
        );
        // F9 inspector probe agrees with a full-resolution readback.
        let full = g.sim.readback_full(gl);
        let (px, py) = self.world.latlon_to_px(48.86f32.to_radians(), 2.35f32.to_radians());
        let (pl, ps) = g.sim.read_pixel(gl, px, py);
        let i = py * full.width + px;
        let same = pl == full.land[i] && ps == full.sea[i];
        self.check(same && pl[0] > 0.3, format!("read_pixel({px},{py}) == readback_full (France land {:.3})", pl[0]));
        // Multiplayer client reconciliation: `nudge_from_snapshot` pulls a drifted client field back toward host truth.
        g.sim.reset(gl);
        let t = Instant::now();
        for _ in 0..8 {
            g.sim.nudge_from_snapshot(gl, &before, 0.30, 0.06).expect("nudge_from_snapshot");
        }
        unsafe { gl.finish() };
        let nudge_ms = t.elapsed().as_secs_f64() * 1000.0 / 8.0;
        let mut nudged = FieldSnapshot::new();
        g.sim.readback_snapshot(gl, &mut nudged);
        let (nmean, nmax) = compare(&before, &nudged);
        self.check(
            nmean < 0.12 && owned(&nudged) == 7 && nudge_ms < 20.0,
            format!("nudge_from_snapshot converges ({nudge_ms:.2} ms/pass): mean |d| {nmean:.3}, max {nmax:.3}, capitals {}/7", owned(&nudged)),
        );
    }

    fn phase_b(&mut self, gl: &glow::Context, g: &mut Gpu) {
        println!("== Phase B: Europe & Med campaign sources ({DAYS:.0} days) ==");
        self.campaign.rebuild_lanes(&self.world);
        println!("  {} shipping lanes", self.campaign.lanes.len());
        let (land, sea) = self.campaign.build_gpu_sources();
        g.sim.reset(gl);
        g.sim.set_sources(gl, &land, &sea);
        unsafe { gl.finish() };
        let params = GpuSimParams::from_era(ERA, DT);
        let t = Instant::now();
        g.sim.step(gl, &params, 40);
        unsafe { gl.finish() };
        let per = t.elapsed().as_secs_f64() * 1000.0 / 40.0;
        println!("PDE substep (1440x720, 4 MRT): {per:.3} ms");
        self.run_days(gl, g, DAYS - 40.0 * DT);

        let t = Instant::now();
        let mut snap = FieldSnapshot::new();
        g.sim.readback_snapshot(gl, &mut snap);
        println!("readback 240x120 x4: {:.3} ms", t.elapsed().as_secs_f64() * 1000.0);
        self.campaign.on_snapshot(&snap);

        let finite = snap
            .land
            .iter()
            .chain(snap.sea.iter())
            .all(|p| p.vals.iter().all(|v| v.is_finite() && (0.0..=1.5).contains(v)));
        self.check(finite, "all fields finite and within [0, 1.5]".into());

        let names: Vec<String> = self.campaign.polities.iter().map(|p| p.name.clone()).collect();
        let name = |i: usize| names.get(i).cloned().unwrap_or_else(|| "-".into());
        for &(place, lat, lon, want) in &[
            ("Paris", 48.86f32, 2.35f32, 0usize),
            ("Lyon", 45.76, 4.84, 0),
            ("London", 51.51, -0.13, 1),
            ("Vienna", 48.21, 16.37, 2),
            ("Istanbul (Europe)", 41.02, 28.95, 3),
            ("Madrid", 40.42, -3.70, 4),
            ("Moscow", 55.76, 37.62, 5),
            ("Cairo", 30.04, 31.24, 6),
        ] {
            let d = snap.dominant_land(lat.to_radians(), lon.to_radians());
            let ok = d.map(|(w, _, _)| w) == Some(want);
            self.check(
                ok,
                format!(
                    "{place:18} land winner {:?} (want {})",
                    d.map(|(w, v, r)| format!("{} {:.2} vs {:.2}", name(w), v, r)),
                    name(want)
                ),
            );
        }
        for &(place, lat, lon) in &[("Mid-Atlantic", 30.0f32, -40.0f32), ("Central Med", 35.5, 18.0)] {
            let l = snap.sample_land(lat.to_radians(), lon.to_radians());
            let m = l.vals[0];
            self.check(m < 0.01, format!("{place:18} land influence {m:.3} (open sea must be ~0)"));
        }
        let s = snap.sample_sea(47.0f32.to_radians(), 10.0f32.to_radians());
        let m = s.vals[0];
        self.check(m < 0.01, format!("{:18} sea control {m:.3} (inland must be 0)", "Bavaria"));
        for &(place, lat, lon, want) in &[
            ("English Channel", 50.2f32, -1.0f32, 1usize),
            ("Gulf of Lion", 42.6, 5.0, 0),
            ("Aegean", 38.5, 25.0, 3),
            ("Black Sea (Crimea)", 43.8, 33.5, 5),
            ("Strait of Gibraltar", 35.95, -5.6, 1),
            ("Bosporus", 41.1, 29.05, 3),
            ("Levant coast", 32.6, 34.6, 6),
        ] {
            let d = snap.dominant_sea(lat.to_radians(), lon.to_radians());
            let ok = d.map(|(w, _, _)| w) == Some(want);
            self.check(
                ok,
                format!(
                    "{place:18} sea winner {:?} (want {})",
                    d.map(|(w, v, r)| format!("{} {:.2} vs {:.2}", name(w), v, r)),
                    name(want)
                ),
            );
        }
        // Enclosed seas fill with naval control.
        for &(place, lat, lon) in &[("Tyrrhenian", 40.0f32, 12.0f32), ("Black Sea (central)", 43.0, 34.5), ("Red Sea (north)", 27.0, 34.5)] {
            let s = snap.sample_sea(lat.to_radians(), lon.to_radians());
            let m = s.vals[0];
            println!("  [info] {place:18} strongest sea control {m:.2}");
        }
        // Soft marchlands: two powers overlap between neighbouring capitals.
        for &(place, lat, lon, a, b) in &[
            ("Rhineland march", 49.4f32, 7.6f32, 0usize, 2usize),
            ("Pyrenees march", 42.6, 0.5, 0, 4),
            ("Balkan march", 44.5, 21.5, 2, 3),
        ] {
            let l = snap.sample_land(lat.to_radians(), lon.to_radians());
            println!("  [info] {place:16} {} {:.2} / {} {:.2}", name(a), l[a], name(b), l[b]);
        }
        let la = snap.sample_land(48.5f32.to_radians(), 10.5f32.to_radians());
        let mut v: Vec<f32> = la.vals.to_vec();
        v.sort_by(|x, y| y.total_cmp(x));
        self.check(v[1] > 0.05, format!("Swabia is a contested marchland (top two {:.2} / {:.2})", v[0], v[1]));
        for p in &self.campaign.polities {
            println!(
                "  [econ] {:14} harvest {:5.2}/d  trade {:5.2}/d  land {:6.0}k km2  sea {:6.0}k km2",
                p.name, p.harvest_income, p.trade_income, p.land_mass, p.sea_mass
            );
        }
        for l in &self.campaign.lanes {
            let port = |id: u32| self.campaign.cities.iter().find(|c| c.id == id).map_or("?", |c| c.name.as_str());
            let choke = l
                .min_security_pos
                .map(|(la, lo)| {
                    let s = snap.sample_sea(la, lo);
                    let (w, v, _) = FieldSnapshot::dominant(&s).unwrap_or((0, 0.0, 0.0));
                    format!(" choke ({:.1},{:.1}) {} {:.2} vs own {:.2}", la.to_degrees(), lo.to_degrees(), name(w), v, s[l.owner])
                })
                .unwrap_or_default();
            println!(
                "  [lane] {:10} {:>12} -> {:<12} {:6.0} km  throughput {:.2}{choke}",
                name(l.owner),
                port(l.from_port_id),
                port(l.to_port_id),
                l.sea_km,
                l.throughput
            );
        }
    }

    fn phase_e_global64(&mut self, gl: &glow::Context, g: &mut Gpu) {
        println!("== Phase E: Global 64 sparse top-4 GPU stress check ==");
        let mut c64 = Campaign::new_global_64(&self.world, ERA, false);
        c64.rebuild_lanes(&self.world);
        let (land, sea) = c64.build_gpu_sources();
        g.sim.reset(gl);
        unsafe { gl.finish() };
        let t_src = Instant::now();
        g.sim.set_sources(gl, &land, &sea);
        unsafe { gl.finish() };
        let src_ms = t_src.elapsed().as_secs_f64() * 1000.0;

        let params = GpuSimParams::from_era(ERA, DT);
        let t_step = Instant::now();
        g.sim.step(gl, &params, 40);
        unsafe { gl.finish() };
        let per = t_step.elapsed().as_secs_f64() * 1000.0 / 40.0;
        println!(
            "  Global 64: {} polities, {}L/{}S sources, tile-bake {src_ms:.2} ms, PDE {per:.3} ms/substep",
            c64.polities.len(),
            land.len(),
            sea.len()
        );
        g.sim.seed_burst(gl, &GpuSimParams::from_era(ERA, campaign::WARMUP_DT), 180);
        unsafe { gl.finish() };

        let mut snap = FieldSnapshot::new();
        g.sim.readback_snapshot(gl, &mut snap);
        let mut owned = 0usize;
        for cap in c64.cities.iter().filter(|ci| ci.is_capital) {
            if snap.dominant_land(cap.lat, cap.lon).map(|d| d.0) == Some(cap.owner) {
                owned += 1;
            }
        }
        let finite = snap
            .land
            .iter()
            .chain(snap.sea.iter())
            .all(|p| p.vals.iter().all(|v| v.is_finite() && (0.0..=1.5).contains(v)));
        self.check(finite, "Global 64 fields finite and bounded".into());
        self.check(
            owned >= 62,
            format!("Global 64 capitals keep their own polity ID ({owned}/64, incl. high IDs 32..63)"),
        );
        self.check(per < 8.0, format!("Global 64 PDE substep {per:.3} ms (< 8 ms budget)"));
    }
}

impl eframe::App for Smoke {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let gl = frame.gl().expect("glow backend").clone();
        if self.gpu.is_none() {
            let t = Instant::now();
            let sim = GpuFieldSim::new(&gl, &self.world).unwrap_or_else(|e| panic!("sim: {e}"));
            let globe = ContinuumGlobeRenderer::new(&gl, &self.world, self.visual.as_ref())
                .unwrap_or_else(|e| panic!("globe: {e}"));
            println!("4K visual atlas: {}", if globe.has_visual_4k() { "live" } else { "absent (0.25 deg fallback)" });
            self.visual = None;
            println!("GPU init (textures + FBOs + shaders): {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
            let mut g = Gpu { sim, globe };
            self.phase_a(&gl, &mut g);
            self.era_sweep(&gl, &mut g);
            self.phase_b(&gl, &mut g);
            self.phase_c(&gl, &mut g);
            self.phase_d(&gl, &mut g);
            self.phase_e_global64(&gl, &mut g);
            // Restore Europe & Med fields for the screenshot render.
            let (land, sea) = self.campaign.build_gpu_sources();
            g.sim.reset(&gl);
            g.sim.set_sources(&gl, &land, &sea);
            g.sim.seed_burst(&gl, &GpuSimParams::from_era(ERA, campaign::WARMUP_DT), 180);
            let lanes: Vec<RibbonPath> = self
                .campaign
                .lanes
                .iter()
                .map(|l| {
                    let c = self.campaign.polities[l.owner].color;
                    RibbonPath::new(
                        l.waypoints.iter().map(|&(a, b)| latlon_to_unit(a, b)).collect(),
                        [c[0] * 0.6 + 0.4, c[1] * 0.6 + 0.4, c[2] * 0.6 + 0.4, 0.95],
                        l.throughput,
                        true,
                    )
                })
                .collect();
            g.globe.update_shipping_lanes(&gl, &lanes);
            self.gpu = Some(Arc::new(Mutex::new(g)));
        }
        self.frame += 1;

        egui::CentralPanel::default().frame(egui::Frame::none()).show(ctx, |ui| {
            let rect = ui.max_rect();
            let gpu = self.gpu.clone().unwrap();
            let shot = Arc::clone(&self.shot);
            let want_shot = self.frame == 6;
            let time = self.start.elapsed().as_secs_f32();
            let camera = Camera {
                lat: 44.0f32.to_radians(),
                lon: 14.0f32.to_radians(),
                distance: 1.85,
                ..Camera::default()
            };
            let opts = GlobePaintOptions { time, ..GlobePaintOptions::default() };
            let view = GlobeView::new(camera, rect, ctx.pixels_per_point(), opts);
            {
                let g = &mut *gpu.lock().unwrap();
                g.globe.set_samples(4);
                g.globe.render(&gl, &mut g.sim, &self.campaign.polity_colors(), &view);
            }
            ui.painter().add(egui::PaintCallback {
                rect,
                callback: Arc::new(eframe::egui_glow::CallbackFn::new(move |info, painter| {
                    gpu.lock().unwrap().globe.composite(painter.gl());
                    if want_shot {
                        let vp = info.viewport_in_pixels();
                        let (w, h) = (vp.width_px as usize, vp.height_px as usize);
                        let mut buf = vec![0u8; w * h * 4];
                        unsafe {
                            painter.gl().read_pixels(
                                vp.left_px,
                                vp.from_bottom_px,
                                w as i32,
                                h as i32,
                                glow::RGBA,
                                glow::UNSIGNED_BYTE,
                                glow::PixelPackData::Slice(&mut buf),
                            );
                        }
                        *shot.lock().unwrap() = Some((w, h, buf));
                    }
                })),
            });
        });

        if self.frame == 8 {
            if let Some((w, h, buf)) = self.shot.lock().unwrap().take() {
                let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                for y in (0..h).rev() {
                    for x in 0..w {
                        let i = (y * w + x) * 4;
                        ppm.extend_from_slice(&buf[i..i + 3]);
                    }
                }
                std::fs::write(&self.out_path, ppm).expect("write screenshot");
                println!("screenshot: {} ({w}x{h})", self.out_path);
            }
            let err = unsafe { gl.get_error() };
            self.check(err == glow::NO_ERROR, format!("glGetError = 0x{err:04X}"));
            println!("RESULT: {} failure(s)", self.failures);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        ctx.request_repaint();
    }
}

fn main() -> eframe::Result<()> {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "continuum_smoke.ppm".into());
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let world = ContinuumWorld::load_dir(&data).expect("load continuum");
    let campaign = Campaign::new(&world, ERA, "Europe & Med");
    let visual = VisualAtlas::load(&data.join("visual_4k.bin")).ok();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1100.0, 760.0]),
        depth_buffer: 0,
        multisampling: 0,
        ..Default::default()
    };
    eframe::run_native(
        "continuum smoke",
        options,
        Box::new(move |_cc| {
            Ok(Box::new(Smoke {
                world,
                visual,
                campaign,
                gpu: None,
                frame: 0,
                start: Instant::now(),
                shot: Arc::new(Mutex::new(None)),
                out_path,
                failures: 0,
            }))
        }),
    )
}
