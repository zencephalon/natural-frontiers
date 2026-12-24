//! Headless AI-vs-AI balance soak: runs a campaign for hundreds of simulated
//! days without an OpenGL window and prints a compact balance scorecard.
//!
//!     cargo run --release --example soak_sim -- --days 500
//!     cargo run --release --example soak_sim -- --theater Eurasia --era Rail --days 300 --out /tmp/soak.json
//!
//! Args: `--theater <name>` (default "Europe & Med"), `--era <Ancient|Napoleonic|Rail|Modern>`
//! (default Napoleonic), `--days <f32>` (500), `--dt <f32>` (0.5), `--out <path.json>`
//! (final `SaveState` + `.field` sidecar, loadable with `natural-frontiers --load`),
//! `--with-player` (keep polity 0 as an idle human player instead of an AI).
//!
//! The GPU fluid is replaced by a terrain-aware CPU approximation rebuilt every
//! 5 sim-days on the 240x120 snapshot grid: per polity, a multi-source Dijkstra
//! over land cells (step cost scaled by overland conductance) and navigable-sea
//! cells (step cost scaled by the era's coastal / ocean diffusion), turned into
//! `A * exp(-path / L)` blooms and then mutually inhibited like the PDE's
//! Lotka-Volterra term. Shipping-lane security, blockades, supply, the economy
//! and the AI all read it exactly as they read the real GPU readback.

use natural_frontiers::campaign::{army_power, fmt_men, Campaign};
use natural_frontiers::continuum::{
    latlon_to_uv, uv_to_latlon, ContinuumWorld, Era, MAX_POLITIES, WATER_COASTAL,
};
use natural_frontiers::gpu_sim::{FieldSnapshot, FIELD_MAX, SNAP_H, SNAP_W};
use natural_frontiers::tech::{CityBuilding, RoadTier, TechId};
use natural_frontiers::telemetry::{self, SaveState, SavedCamera};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SNAPSHOT_PERIOD_DAYS: f64 = 5.0;
/// Napoleonic overland e-folding length (km) of a bloom on average farmland.
const LAND_LEN_KM: f32 = 250.0;
/// Napoleonic coastal-sea e-folding length (km).
const SEA_LEN_KM: f32 = 300.0;
/// Strength of rival suppression in contested cells.
const COMPETE: f32 = 2.0;

struct Args {
    theater: String,
    era: Era,
    days: f32,
    dt: f32,
    out: Option<PathBuf>,
    with_player: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        theater: "Europe & Med".into(),
        era: Era::Napoleonic,
        days: 500.0,
        dt: 0.5,
        out: None,
        with_player: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match flag.as_str() {
            "--theater" => a.theater = val("--theater")?,
            "--era" => {
                let v = val("--era")?;
                a.era = Era::ALL
                    .into_iter()
                    .find(|e| format!("{e:?}").eq_ignore_ascii_case(&v) || e.label().eq_ignore_ascii_case(&v))
                    .ok_or_else(|| format!("unknown era {v:?} (Ancient|Napoleonic|Rail|Modern)"))?;
            }
            "--days" => a.days = val("--days")?.parse().map_err(|e| format!("--days: {e}"))?,
            "--dt" => a.dt = val("--dt")?.parse().map_err(|e| format!("--dt: {e}"))?,
            "--out" => a.out = Some(PathBuf::from(val("--out")?)),
            "--with-player" => a.with_player = true,
            "-h" | "--help" => {
                println!("soak_sim [--theater NAME] [--era ERA] [--days N] [--dt D] [--out PATH.json] [--with-player]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if !(a.days > 0.0 && a.days.is_finite()) {
        return Err("--days must be > 0".into());
    }
    if !(a.dt > 0.0 && a.dt <= 2.0) {
        return Err("--dt must be in (0, 2] (Campaign::tick caps steps at 2 days)".into());
    }
    Ok(a)
}

fn data_dir() -> PathBuf {
    let local = Path::new("data");
    if local.join("continuum.bin").exists() {
        return local.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data")
}

// ---------------------------------------------------------------------------
// CPU field approximation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Cell {
    lat: f32,
    has_land: bool,
    land_cond: f32,
    has_sea: bool,
    /// Sea step-cost multiplier (1 = Napoleonic coastal shelf).
    sea_cost: f32,
}

struct CpuField {
    cells: Vec<Cell>,
    land_len: f32,
}

#[derive(Copy, Clone, PartialEq)]
struct Node(f32, usize);
impl Eq for Node {}
impl Ord for Node {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then_with(|| o.1.cmp(&self.1))
    }
}
impl PartialOrd for Node {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Diffusion length ~ sqrt(D / decay).
fn diff_len(diff: f32, decay: f32) -> f32 {
    (diff.max(1e-4) / decay.max(1e-4)).sqrt()
}

impl CpuField {
    fn new(world: &ContinuumWorld, era: Era) -> Self {
        let p = era.params();
        let nap = Era::Napoleonic.params();
        let land_len = LAND_LEN_KM * diff_len(p.land_diff_rate, p.land_decay) / diff_len(nap.land_diff_rate, nap.land_decay);
        let coast_ref = diff_len(nap.sea_coastal_diff, nap.sea_decay);
        let coast_len = diff_len(p.sea_coastal_diff, p.sea_decay);
        let ocean_len = diff_len(p.sea_ocean_diff, p.sea_decay * 1.25);
        let (bx, by) = (world.width / SNAP_W, world.height / SNAP_H);
        let mut cells = vec![Cell::default(); SNAP_W * SNAP_H];
        for cy in 0..SNAP_H {
            for cx in 0..SNAP_W {
                let (lat, _) = uv_to_latlon((cx as f32 + 0.5) / SNAP_W as f32, (cy as f32 + 0.5) / SNAP_H as f32);
                let (mut land, mut cond, mut nav, mut coastal) = (0u32, 0.0f32, 0u32, 0u32);
                for y in cy * by..(cy + 1) * by {
                    for x in cx * bx..(cx + 1) * bx {
                        if world.is_land_px(x, y, era) {
                            land += 1;
                            cond += world.land_cond[world.idx(x, y)] as f32 / 255.0;
                        } else if world.is_navigable_water_px(x, y, era) {
                            nav += 1;
                            if world.water_class[world.idx(x, y)] == WATER_COASTAL {
                                coastal += 1;
                            }
                        }
                    }
                }
                let coastal_frac = if nav > 0 { coastal as f32 / nav as f32 } else { 0.0 };
                let len = coast_len * coastal_frac + ocean_len * (1.0 - coastal_frac);
                cells[cy * SNAP_W + cx] = Cell {
                    lat,
                    has_land: land > 0,
                    land_cond: if land > 0 { cond / land as f32 } else { 0.0 },
                    has_sea: nav > 0,
                    sea_cost: coast_ref / len.max(0.05),
                };
            }
        }
        Self { cells, land_len }
    }

    fn cell_of(lat: f32, lon: f32) -> usize {
        let (u, v) = latlon_to_uv(lat, lon);
        let x = ((u * SNAP_W as f32) as usize).min(SNAP_W - 1);
        let y = ((v * SNAP_H as f32) as usize).min(SNAP_H - 1);
        y * SNAP_W + x
    }

    /// Multi-source Dijkstra; `seeds` are `(cell, amplitude)`, returns
    /// `A * exp(-path / len)` per cell (0 where unreachable).
    fn bloom(&self, seeds: &[(usize, f32)], sea: bool, len: f32) -> Vec<f32> {
        let n = SNAP_W * SNAP_H;
        let mut dist = vec![f32::INFINITY; n];
        let mut heap = BinaryHeap::new();
        let ok = |i: usize| if sea { self.cells[i].has_sea } else { self.cells[i].has_land };
        for &(c, a) in seeds {
            if !ok(c) || a <= 0.0 {
                continue;
            }
            // Encode amplitude as a head start: A * e^{-d/L} == FIELD_MAX * e^{-(d + d0)/L}.
            let d0 = len * (FIELD_MAX / a.min(FIELD_MAX)).ln();
            if d0 < dist[c] {
                dist[c] = d0;
                heap.push(Node(d0, c));
            }
        }
        let max_d = len * 6.0;
        let ns_km = 180.0 / SNAP_H as f32 * 111.2;
        while let Some(Node(d, i)) = heap.pop() {
            if d > dist[i] || d > max_d {
                continue;
            }
            let (x, y) = ((i % SNAP_W) as i32, (i / SNAP_W) as i32);
            let ci = self.cells[i];
            for dy in -1i32..=1 {
                let ny = y + dy;
                if !(0..SNAP_H as i32).contains(&ny) {
                    continue;
                }
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = (x + dx).rem_euclid(SNAP_W as i32);
                    let j = ny as usize * SNAP_W + nx as usize;
                    if !ok(j) {
                        continue;
                    }
                    let cj = self.cells[j];
                    let ew = ns_km * (0.5 * (ci.lat + cj.lat)).cos().max(0.05) * dx.abs() as f32;
                    let step_km = (ew * ew + (ns_km * dy.abs() as f32).powi(2)).sqrt();
                    let mult = if sea {
                        0.5 * (ci.sea_cost + cj.sea_cost)
                    } else {
                        1.0 / (0.25 + 0.75 * 0.5 * (ci.land_cond + cj.land_cond))
                    };
                    let nd = d + step_km * mult;
                    if nd < dist[j] {
                        dist[j] = nd;
                        heap.push(Node(nd, j));
                    }
                }
            }
        }
        dist.iter()
            .map(|&d| if d.is_finite() { FIELD_MAX * (-d / len).exp() } else { 0.0 })
            .collect()
    }

    fn snapshot(&self, c: &Campaign) -> FieldSnapshot {
        let mut snap = FieldSnapshot::new();
        snap.sim_days = c.sim_days;
        let n = c.polities.len().min(MAX_POLITIES);
        let mut land: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut sea: Vec<Vec<f32>> = vec![Vec::new(); n];
        for (pid, (land_out, sea_out)) in land.iter_mut().zip(sea.iter_mut()).enumerate() {
            if !c.polities[pid].alive {
                continue;
            }
            let mut ls: Vec<(usize, f32)> = Vec::new();
            for city in c.cities.iter().filter(|x| x.owner == pid && !x.is_under_construction()) {
                let feed = city.harbour.as_ref().map_or(0.0, |h| h.incoming_lane_feed.clamp(0.0, 2.0));
                ls.push((Self::cell_of(city.lat, city.lon), (0.75 + 0.25 * city.power() + 0.18 * feed).min(1.5)));
            }
            for a in c.armies.iter().filter(|a| a.owner == pid && !a.embarked && a.men_k > 0.5) {
                ls.push((Self::cell_of(a.lat, a.lon), 1.25 * army_power(a).min(1.3)));
            }
            let mut ss: Vec<(usize, f32)> = Vec::new();
            for city in c.cities.iter().filter(|x| x.owner == pid && !x.is_under_construction()) {
                if let Some(h) = &city.harbour {
                    ss.push((Self::cell_of(h.water_lat, h.water_lon), 0.9 * (1.0 - 0.6 * h.blockade.clamp(0.0, 1.0))));
                }
            }
            for f in c.fleets.iter().filter(|f| f.owner == pid && f.strength > 0.5) {
                ss.push((Self::cell_of(f.lat, f.lon), 1.35 * (f.strength / 100.0).clamp(0.0, 1.0)));
            }
            *land_out = self.bloom(&ls, false, self.land_len);
            *sea_out = self.bloom(&ss, true, SEA_LEN_KM);
        }
        for i in 0..SNAP_W * SNAP_H {
            let cell = self.cells[i];
            let lt: f32 = land.iter().filter(|v| !v.is_empty()).map(|v| v[i]).sum();
            let st: f32 = sea.iter().filter(|v| !v.is_empty()).map(|v| v[i]).sum();
            for p in 0..n {
                if let Some(&v) = land[p].get(i) {
                    if v > 1e-4 {
                        // Fertile, conductive land sustains authority; barren rock does not.
                        let terrain = 0.55 + 0.45 * cell.land_cond;
                        let val = (v * terrain / (1.0 + COMPETE * (lt - v))).clamp(0.0, FIELD_MAX);
                        if val > 1e-4 {
                            snap.land[i].set(p, val);
                        }
                    }
                }
                if let Some(&v) = sea[p].get(i) {
                    if v > 1e-4 {
                        let val = (v / (1.0 + COMPETE * (st - v))).clamp(0.0, FIELD_MAX);
                        if val > 1e-4 {
                            snap.sea[i].set(p, val);
                        }
                    }
                }
            }
        }
        snap
    }
}

// ---------------------------------------------------------------------------
// Scorecard
// ---------------------------------------------------------------------------

/// One line per coastal port city: owner, export wealth, own trade, transit cargo, feed.
fn port_lines(c: &Campaign) -> Vec<String> {
    let mut ports: Vec<_> = c.cities.iter().filter(|ci| ci.is_port()).collect();
    ports.sort_by_key(|p| p.owner);
    ports
        .iter()
        .map(|p| {
            let h = p.harbour.as_ref().unwrap();
            format!(
                "{:<10} {:<18} W {:>5.2}  own {:>5.2}  transit {:>5.2}  feed {:>4.2}",
                c.polities[p.owner].name.chars().take(10).collect::<String>(),
                p.name.chars().take(18).collect::<String>(),
                h.export_wealth,
                h.own_trade,
                h.transit_cargo,
                h.incoming_lane_feed
            )
        })
        .collect()
}

#[derive(Clone, Default)]
struct Track {
    treasury_marks: [Option<f32>; 3],
    lane_thr_sum: f64,
    lane_samples: u32,
    days_with_lanes: f64,
    eliminated_day: Option<f64>,
    peak_treasury: f32,
    /// Lowest realm-wide levy health seen (after day 30).
    min_levy: f32,
    peak_men_k: f32,
    /// Days alive with an empty treasury and a negative net income.
    broke_days: f64,
    min_treasury: f32,
    full_tree_day: Option<f64>,
}

/// Tallies of wars, routs, revolts, treaties and supremacy bids, read from the log.
#[derive(Default)]
struct Stakes {
    war_days: Vec<f64>,
    routs: u32,
    surrenders: u32,
    revolts: u32,
    riots: u32,
    white_peaces: u32,
    treaties: u32,
    cessions: u32,
    supremacy: Vec<String>,
}

impl Stakes {
    fn note(&mut self, text: &str, day: f64) {
        let has = |s: &str| text.contains(s);
        if has(" declares war on ") {
            self.war_days.push(day);
        } else if has(" routs ") {
            self.routs += 1;
        } else if has(" surrenders to ") {
            self.surrenders += 1;
        } else if has(" revolts against ") || has(" throws out ") {
            self.revolts += 1;
        } else if has("Riots shake ") {
            self.riots += 1;
        } else if has(" sign peace. White peace") {
            self.white_peaces += 1;
        } else if has(" sign peace. ") {
            self.treaties += 1;
            // Gold-only terms name no city: every item handed over ends in "g".
            let terms = text.split(" sign peace. ").nth(1).unwrap_or("");
            let gives_city = terms.split(" (").next().unwrap_or("").split("; ").any(|side| {
                side.split(" gives ").nth(1).is_some_and(|l| {
                    l.trim_end_matches('.').split(", ").any(|x| !x.trim_end_matches('g').bytes().all(|b| b.is_ascii_digit()))
                })
            });
            self.cessions += u32::from(gives_city);
        } else if has("upremacy") {
            self.supremacy.push(format!("d{day:.0} {text}"));
        }
    }
}

fn main() {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("soak_sim: {e}");
        std::process::exit(2);
    });
    let t0 = Instant::now();
    let dir = data_dir();
    let world = ContinuumWorld::load_dir(&dir).unwrap_or_else(|e| {
        eprintln!("Could not load Earth data from {}: {e}", dir.display());
        std::process::exit(1);
    });
    let load_s = t0.elapsed().as_secs_f32();

    let mut c = Campaign::new(&world, args.era, &args.theater);
    if c.awaiting_capital {
        // Custom Start / Global 64: found the anchor capital so rivals seed around it or globally.
        let (la, lo) = if args.theater == "Global 64" {
            (48.86_f32.to_radians(), 2.35_f32.to_radians())
        } else {
            (50.45_f32.to_radians(), 30.52_f32.to_radians())
        };
        c.found_custom_capital(&world, la, lo).expect("custom capital");
    }
    if !args.with_player {
        for p in &mut c.polities {
            p.is_player = false;
        }
    }
    c.rebuild_lanes(&world);
    let field = CpuField::new(&world, args.era);
    let mut snap = field.snapshot(&c);
    c.on_snapshot(&snap);
    let mut last_snap_day = c.sim_days;
    let start_trade: Vec<(String, f32, f32)> =
        c.polities.iter().map(|p| (p.name.clone(), p.trade_income, p.harvest_income)).collect();
    let start_ports = port_lines(&c);

    let n = c.polities.len();
    let mut track = vec![
        Track {
            min_levy: 1.0,
            ..Track::default()
        };
        n
    ];
    let marks = [0.25 * args.days, 0.5 * args.days, args.days];
    let mut captures_total = 0u32;
    let mut captures_second_half = 0u32;
    let mut log_seq = c.log_seq();
    let mut stakes = Stakes::default();
    let sim_t0 = Instant::now();
    let mut snap_ms = 0.0f32;
    let mut snapshots = 0u32;

    while c.sim_days < args.days as f64 - 1e-6 {
        let dt = args.dt.min((args.days as f64 - c.sim_days) as f32).max(1e-4);
        c.tick(dt, &world, &snap);
        if c.sim_days - last_snap_day >= SNAPSHOT_PERIOD_DAYS - 1e-6 {
            let t = Instant::now();
            snap = field.snapshot(&c);
            snap_ms += t.elapsed().as_secs_f32() * 1000.0;
            snapshots += 1;
            last_snap_day = c.sim_days;
        }
        c.on_snapshot(&snap);

        for e in c.log_since(log_seq) {
            stakes.note(e.text.as_str(), c.sim_days);
            if e.text.contains(" captures ") || e.text.contains(" seizes the port") {
                captures_total += 1;
                if c.sim_days >= 0.5 * args.days as f64 {
                    captures_second_half += 1;
                }
            }
        }
        log_seq = c.log_seq();

        for (pid, t) in track.iter_mut().enumerate() {
            let p = &c.polities[pid];
            if !p.alive && t.eliminated_day.is_none() {
                t.eliminated_day = Some(c.sim_days);
            }
            t.peak_treasury = t.peak_treasury.max(p.treasury);
            if t.full_tree_day.is_none() && p.tech.unlocked.len() >= TechId::ALL.len() {
                t.full_tree_day = Some(c.sim_days);
            }
            t.min_treasury = t.min_treasury.min(p.treasury);
            if p.alive && p.treasury <= 0.0 && p.net_income < 0.0 {
                t.broke_days += dt as f64;
            }
            t.peak_men_k = t.peak_men_k.max(p.soldiers_in_arms_k);
            if p.alive && c.sim_days > 30.0 && p.manpower_max_k > 1.0 {
                t.min_levy = t.min_levy.min(p.manpower_health());
            }
            let lanes: Vec<f32> = c.lanes.iter().filter(|l| l.owner == pid).map(|l| l.throughput).collect();
            if !lanes.is_empty() {
                t.lane_thr_sum += (lanes.iter().sum::<f32>() / lanes.len() as f32) as f64;
                t.lane_samples += 1;
                t.days_with_lanes += dt as f64;
            }
            for (k, &m) in marks.iter().enumerate() {
                if t.treasury_marks[k].is_none() && c.sim_days >= m as f64 - 1e-4 {
                    t.treasury_marks[k] = Some(p.treasury);
                }
            }
        }
        if c.polities.iter().filter(|p| p.alive).count() <= 1 {
            break;
        }
    }
    let sim_s = sim_t0.elapsed().as_secs_f32();

    // ---- Scorecard ----
    println!("== Natural Frontiers balance soak ==");
    println!(
        "theater {:?}  era {}  dt {}  {} AI realms{}",
        args.theater,
        args.era.label(),
        args.dt,
        c.polities.iter().filter(|p| !p.is_player).count(),
        if args.with_player { " + idle player" } else { "" }
    );
    println!(
        "simulated {:.1} days in {:.2} s  ({:.0} days/s; world load {:.2} s; {} CPU field rebuilds, avg {:.1} ms)",
        c.sim_days,
        sim_s,
        c.sim_days as f32 / sim_s.max(1e-3),
        load_s,
        snapshots,
        snap_ms / snapshots.max(1) as f32
    );
    println!(
        "entities: {} cities  {} ports  {} lanes  {} armies  {} fleets  {} scouts ({} raised)  |  captures {} ({} in 2nd half)",
        c.cities.len(),
        c.cities.iter().filter(|x| x.is_port()).count(),
        c.lanes.len(),
        c.armies.len(),
        c.fleets.len(),
        c.scouts.len(),
        c.polities.iter().map(|p| p.scouts_raised()).sum::<u32>(),
        captures_total,
        captures_second_half
    );
    println!(
        "manpower: {} in arms  {} sailors  {} war dead  |  {} disbanded/decommissioned  {} merges",
        fmt_men(c.polities.iter().map(|p| p.soldiers_in_arms_k).sum()),
        fmt_men(c.polities.iter().map(|p| p.sailors_at_sea_k).sum()),
        fmt_men(c.polities.iter().map(|p| p.casualties_k).sum()),
        c.polities.iter().map(|p| p.units_disbanded()).sum::<u32>(),
        c.polities.iter().map(|p| p.armies_merged()).sum::<u32>()
    );
    let last_war = stakes.war_days.last().map_or("-".into(), |d| format!("d{d:.0}"));
    println!(
        "stakes: {} wars declared (first {}, last {last_war})  {} routs  {} surrenders  {} revolts  {} riots  |  peace: {} white, {} with terms ({} cede cities)",
        stakes.war_days.len(),
        stakes.war_days.first().map_or("-".into(), |d| format!("d{d:.0}")),
        stakes.routs,
        stakes.surrenders,
        stakes.revolts,
        stakes.riots,
        stakes.white_peaces,
        stakes.treaties,
        stakes.cessions
    );
    for l in &stakes.supremacy {
        println!("  {l}");
    }
    println!();
    let pct = |f: f32| (f * 100.0).round() as i32;
    println!(
        "{:<16} {:>5} {:>6} {:>5} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>6} {:>8} {:>6} {:>6} {:>13} {:>6}",
        "polity",
        "alive",
        "cities",
        "ports",
        "armies",
        "fleets",
        "tr@25%",
        "tr@50%",
        "tr@100",
        "land_k",
        "sea_k",
        "lane_thr",
        "men_k",
        "peak",
        "levy avail/max",
        "dead_k"
    );
    let mut warns: Vec<String> = Vec::new();
    let total_land: f32 = c.polities.iter().map(|p| p.land_mass).sum::<f32>().max(1e-3);
    for (pid, p) in c.polities.iter().enumerate() {
        let t = &track[pid];
        let armies = c.armies.iter().filter(|a| a.owner == pid).count();
        let fleets = c.fleets.iter().filter(|f| f.owner == pid).count();
        let tr = |k: usize| t.treasury_marks[k].map_or_else(|| "-".to_string(), |v| format!("{v:.0}"));
        let lane = if t.lane_samples > 0 {
            format!("{}%", pct((t.lane_thr_sum / t.lane_samples as f64) as f32))
        } else {
            "-".into()
        };
        let alive = match t.eliminated_day {
            Some(d) => format!("d{d:.0}"),
            None => "yes".into(),
        };
        let levy = format!(
            "{:.0}/{:.0} {:>3}%",
            p.manpower_avail_k,
            p.manpower_max_k,
            pct(p.manpower_health())
        );
        println!(
            "{:<16} {:>5} {:>6} {:>5} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7.0} {:>6.0} {:>8} {:>6.0} {:>6.0} {:>13} {:>6.0}",
            p.name.chars().take(16).collect::<String>(),
            alive,
            c.cities.iter().filter(|x| x.owner == pid).count(),
            c.cities.iter().filter(|x| x.owner == pid && x.is_port()).count(),
            format!("{armies}/{}", p.armies_raised()),
            format!("{fleets}/{}", p.fleets_launched()),
            tr(0),
            tr(1),
            tr(2),
            p.land_mass,
            p.sea_mass,
            lane,
            p.soldiers_in_arms_k,
            t.peak_men_k,
            levy,
            p.casualties_k
        );
        if p.alive && t.min_levy < 0.15 {
            warns.push(format!("{}: manpower exhausted — levy health fell to {}%", p.name, pct(t.min_levy)));
        }

        if p.armies_raised() > 15 {
            warns.push(format!("{}: army churn — {} armies raised ({} alive)", p.name, p.armies_raised(), armies));
        }
        if p.fleets_launched() > 15 {
            warns.push(format!("{}: fleet churn — {} fleets launched ({} alive)", p.name, p.fleets_launched(), fleets));
        }
        if t.broke_days > 60.0 {
            warns.push(format!(
                "{}: deficit spiral — {:.0} days broke with negative net (min treasury {:.0})",
                p.name, t.broke_days, t.min_treasury
            ));
        }
        if t.peak_treasury > 5000.0 {
            warns.push(format!("{}: runaway treasury — peak {:.0}, final {:.0}", p.name, t.peak_treasury, p.treasury));
        }
        if let Some(d) = t.eliminated_day.filter(|&d| d < 60.0) {
            warns.push(format!("{}: early elimination on day {d:.0}", p.name));
        }
        if t.lane_samples > 0 && t.lane_thr_sum / (t.lane_samples as f64) < 0.005 {
            warns.push(format!("{}: 0% shipping lane throughput over {:.0} days with lanes", p.name, t.days_with_lanes));
        }
        if p.alive && p.land_mass / total_land > 0.5 && n > 2 {
            warns.push(format!("{}: snowball — holds {}% of all controlled land", p.name, pct(p.land_mass / total_land)));
        }
    }
    println!();
    println!(
        "{:<16} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8}   (final economy, gold/day)",
        "polity", "harvest", "sea_tr", "ovl_tr", "mkt_tx", "upkeep", "admin", "graft", "net", "peak_g"
    );
    for (pid, p) in c.polities.iter().enumerate() {
        let sea_tr = (p.trade_income - p.overland_trade_income).max(0.0);
        let mkt_tx: f32 = c
            .cities
            .iter()
            .filter(|x| x.owner == pid)
            .map(|x| x.market_tax())
            .sum();
        println!(
            "{:<16} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>+7.2} {:>8.0}",
            p.name.chars().take(16).collect::<String>(),
            p.harvest_income,
            sea_tr,
            p.overland_trade_income,
            mkt_tx,
            p.upkeep,
            p.admin_cost,
            p.graft,
            p.net_income,
            track[pid].peak_treasury
        );
    }
    println!();
    println!(
        "{:<16} {:<10} {:>5} {:>5} {:>6} {:>4} {:>4} {:>4} {:>4} {:>4} {:>7} {:>9}   (development & tech)",
        "polity", "era", "techs", "rp/d", "fund", "uni", "mkt", "grn", "frt", "exg", "rd/rl", "all_techs"
    );
    for (pid, p) in c.polities.iter().enumerate() {
        let (base_rp, uni_rp, pat_rp) = c.polity_research_rate(pid);
        let cnt_c = |b: CityBuilding| {
            c.cities
                .iter()
                .filter(|x| x.owner == pid && x.has_building(b))
                .count()
        };
        let exg = cnt_c(CityBuilding::CustomHouse);
        let rds = c
            .roads
            .iter()
            .filter(|r| r.owner == pid && r.tier == RoadTier::Road)
            .count();
        let rls = c
            .roads
            .iter()
            .filter(|r| r.owner == pid && r.tier == RoadTier::Rail)
            .count();
        println!(
            "{:<16} {:<10} {:>5} {:>5.2} {:>6} {:>4} {:>4} {:>4} {:>4} {:>4} {:>7} {:>9}",
            p.name.chars().take(16).collect::<String>(),
            format!("{:?}", p.tech.derived_era()),
            p.tech.unlocked.len(),
            base_rp + uni_rp + pat_rp,
            p.tech.funding.label(),
            cnt_c(CityBuilding::University),
            cnt_c(CityBuilding::Market),
            cnt_c(CityBuilding::Granary),
            cnt_c(CityBuilding::Fortress),
            exg,
            format!("{rds}/{rls}"),
            track[pid].full_tree_day.map_or("-".into(), |d| format!("d{d:.0}"))
        );
    }
    println!();
    println!(
        "day-0 trade (harvest): {}",
        start_trade
            .iter()
            .map(|(n, t, h)| format!("{} {t:.2} ({h:.2})", n.chars().take(10).collect::<String>()))
            .collect::<Vec<_>>()
            .join("  ")
    );
    println!("day-0 ports  (export wealth / own trade / transit):");
    for l in &start_ports {
        println!("  {l}");
    }
    println!("final ports:");
    for l in port_lines(&c) {
        println!("  {l}");
    }
    println!("top trunks:");
    let pname = |id: u32| c.cities.iter().find(|p| p.id == id).map_or("?".to_string(), |p| p.name.clone());
    for t in c.trunks.iter().take(8) {
        let mut chain = vec![pname(t.from_port_id)];
        chain.extend(t.via_port_ids.iter().map(|&v| pname(v)));
        chain.push(pname(t.to_port_id));
        println!(
            "  {:<10} {:<48} {:>6.0} km  thr {:>3.0}%  +{:.2}/d",
            c.polities[t.owner].name.chars().take(10).collect::<String>(),
            chain.join(" → "),
            t.total_km,
            t.throughput * 100.0,
            t.value
        );
    }
    if c.sim_days >= 200.0 && captures_second_half == 0 {
        warns.push("stalemate — no city or port changed hands in the second half".into());
    }
    if let Some(g) = &c.game_over {
        println!("\ngame over: {g}");
    }
    println!();
    if warns.is_empty() {
        println!("OK: no balance warnings");
    }
    for w in &warns {
        println!("WARN: {w}");
    }

    if let Some(out) = args.out {
        // Hand polity 0 back to the human so the save is playable with --load.
        if let Some(p) = c.polities.first_mut() {
            p.is_player = true;
        }
        // A spot that frames the theater's first capital.
        let (lat, lon) = c.cities.iter().find(|x| x.is_capital).map_or((0.6, 0.3), |x| (x.lat, x.lon));
        let state = SaveState {
            version: telemetry::SAVE_VERSION,
            saved_at_unix: telemetry::unix_now(),
            theater: c.theater.clone(),
            era: c.era,
            camera: SavedCamera { lat_rad: lat.clamp(-1.2, 1.2), lon_rad: lon, distance: 2.2 },
            paused: true,
            speed: 1.0,
            selection: "None".into(),
            hover_deg: None,
            fps: 0.0,
            last_substeps: 0,
            player_slots: Vec::new(),
            guided_tutorial: None,
            tactics_drill: None,
            campaign: c,
        };
        match telemetry::save_game(&out, &state, Some(&snap)) {
            Ok(()) => println!("\nwrote {} (+ .field sidecar)", out.display()),
            Err(e) => {
                eprintln!("--out {}: {e}", out.display());
                std::process::exit(1);
            }
        }
    }
}
