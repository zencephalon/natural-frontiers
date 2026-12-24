//! Headless Warfighting Tactics drill playtester & interactive scenario runner.
//!
//! Runs the real [`Campaign`] simulation + [`CommandAction`] pipeline + terrain-aware
//! fluid approximation so agents and developers can *actually play* each drill from
//! the player's seat (honoring fog of war) or run automated policy matrices
//! (`passive`, `naive`, `tactical`) to verify balance, AI behavior, and objectives.
//!
//! Examples:
//!   cargo run --release --example play_drill -- --all
//!   cargo run --release --example play_drill -- --drill defense --policy passive --verbose
//!   cargo run --release --example play_drill -- --drill flank --policy tactical --verbose
//!   cargo run --release --example play_drill -- --drill river --script "status; order army 1 48.65 8.45; step 10; status"
//!   cargo run --release --example play_drill -- --drill defense --interactive

use natural_frontiers::campaign::{army_power, fmt_men, Campaign, PursuitTarget, UnitPosture};
use natural_frontiers::command::{CommandAction, PlayerCommand};
use natural_frontiers::continuum::{
    latlon_to_uv, uv_to_latlon, ContinuumWorld, Era, EARTH_RADIUS_KM, MAX_POLITIES, WATER_COASTAL,
};

fn destination(lat: f32, lon: f32, bearing_rad: f32, dist_km: f32) -> (f32, f32) {
    let d = dist_km / EARTH_RADIUS_KM;
    let (sl, cl) = lat.sin_cos();
    let (sd, cd) = d.sin_cos();
    let (sb, cb) = bearing_rad.sin_cos();
    let lat2 = (sl * cd + cl * sd * cb).clamp(-1.0, 1.0).asin();
    let lon2 = lon + (sb * sd * cl).atan2(cd - sl * lat2.sin());
    (lat2, lon2)
}
use natural_frontiers::gpu_sim::{FieldSnapshot, FIELD_MAX, SNAP_H, SNAP_W};
use natural_frontiers::telemetry::{self, SaveState, SavedCamera};
use natural_frontiers::tutorial::{TacticsDrill, TacticsDrillState};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

const SNAPSHOT_PERIOD_DAYS: f64 = 1.0;
const LAND_LEN_KM: f32 = 250.0;
const SEA_LEN_KM: f32 = 300.0;
const COMPETE: f32 = 2.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Policy {
    Passive,
    Naive,
    Tactical,
}

impl Policy {
    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "passive" | "idle" | "none" => Some(Self::Passive),
            "naive" | "charge" | "frontal" => Some(Self::Naive),
            "tactical" | "intended" | "playbook" => Some(Self::Tactical),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Passive => "passive",
            Self::Naive => "naive",
            Self::Tactical => "tactical",
        }
    }
}

struct Args {
    all: bool,
    drill: TacticsDrill,
    policy: Policy,
    days: f32,
    dt: f32,
    verbose: bool,
    interactive: bool,
    script: Option<String>,
    save: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        all: false,
        drill: TacticsDrill::FlankAndPocket,
        policy: Policy::Tactical,
        days: 80.0,
        dt: 0.25,
        verbose: false,
        interactive: false,
        script: None,
        save: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match flag.as_str() {
            "--all" => a.all = true,
            "--drill" => {
                let s = val("--drill")?;
                a.drill = TacticsDrill::from_slug_or_num(&s)
                    .ok_or_else(|| format!("unknown drill {s:?} (flank|river|siege|amphib|defense|1..5)"))?;
            }
            "--policy" => {
                let s = val("--policy")?;
                a.policy = Policy::parse(&s)
                    .ok_or_else(|| format!("unknown policy {s:?} (passive|naive|tactical)"))?;
            }
            "--days" => a.days = val("--days")?.parse().map_err(|e| format!("--days: {e}"))?,
            "--dt" => a.dt = val("--dt")?.parse().map_err(|e| format!("--dt: {e}"))?,
            "--verbose" | "-v" => a.verbose = true,
            "--interactive" | "-i" => a.interactive = true,
            "--script" => a.script = Some(val("--script")?),
            "--save" => a.save = Some(PathBuf::from(val("--save")?)),
            "-h" | "--help" => {
                println!(
                    "play_drill [--all] [--drill flank|river|siege|amphib|defense] [--policy passive|naive|tactical]\n           [--days 80] [--dt 0.25] [--verbose] [--script \"cmd; ...\"] [--interactive] [--save out.json]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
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
// CPU fluid approximation (shared physics with soak_sim)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Cell {
    lat: f32,
    has_land: bool,
    land_cond: f32,
    has_sea: bool,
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

fn diff_len(diff: f32, decay: f32) -> f32 {
    (diff.max(1e-4) / decay.max(1e-4)).sqrt()
}

impl CpuField {
    fn new(world: &ContinuumWorld, era: Era) -> Self {
        let p = era.params();
        let nap = Era::Napoleonic.params();
        let land_len =
            LAND_LEN_KM * diff_len(p.land_diff_rate, p.land_decay) / diff_len(nap.land_diff_rate, nap.land_decay);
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

    fn bloom(&self, seeds: &[(usize, f32)], sea: bool, len: f32) -> Vec<f32> {
        let n = SNAP_W * SNAP_H;
        let mut dist = vec![f32::INFINITY; n];
        let mut heap = BinaryHeap::new();
        let ok = |i: usize| if sea { self.cells[i].has_sea } else { self.cells[i].has_land };
        for &(c, a) in seeds {
            if !ok(c) || a <= 0.0 {
                continue;
            }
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
// Drill session wrapper (shared by interactive/script mode & automated policies)
// ---------------------------------------------------------------------------

struct DrillSession<'a> {
    world: &'a ContinuumWorld,
    field: CpuField,
    campaign: Campaign,
    snap: FieldSnapshot,
    guide: TacticsDrillState,
    cmd_seq: u32,
    last_snap_day: f64,
    start_day: f64,
    dt: f32,
    verbose: bool,
    ever_flanked: bool,
    ever_downhill: bool,
    ever_ford_under_fire: bool,
    enemy_musters_seen: usize,
}

impl<'a> DrillSession<'a> {
    fn new(world: &'a ContinuumWorld, drill: TacticsDrill, dt: f32, verbose: bool) -> Self {
        let field = CpuField::new(world, Era::Napoleonic);
        let mut campaign = Campaign::new_for_player(world, Era::Napoleonic, drill.theater_id(), 0);
        let snap = field.snapshot(&campaign);
        campaign.on_snapshot(&snap);
        let start_day = campaign.sim_days;
        let mut guide = TacticsDrillState::start(drill);
        guide.sync_from_campaign(&campaign, world, 0);
        Self {
            world,
            field,
            campaign,
            snap,
            guide,
            cmd_seq: 1,
            last_snap_day: start_day,
            start_day,
            dt,
            verbose,
            ever_flanked: false,
            ever_downhill: false,
            ever_ford_under_fire: false,
            enemy_musters_seen: 0,
        }
    }

    fn elapsed_days(&self) -> f64 {
        self.campaign.sim_days - self.start_day
    }

    fn exec(&mut self, action: CommandAction) -> Result<String, String> {
        let cmd = PlayerCommand::new(0, self.cmd_seq, action);
        self.cmd_seq += 1;
        let res = self.campaign.apply_command(self.world, &self.snap, cmd);
        let flipped = self.guide.sync_from_campaign(&self.campaign, self.world, 0);
        if self.verbose {
            match &res {
                Ok(ack) => println!("  [d{:.1}] CMD OK: {}", self.elapsed_days(), ack.message),
                Err(e) => println!("  [d{:.1}] CMD ERR: {e}", self.elapsed_days()),
            }
            for ev in flipped {
                println!("  [d{:.1}] OBJECTIVE DONE: {ev:?}", self.elapsed_days());
            }
        }
        res.map(|a| a.message)
    }

    fn step_days(&mut self, days: f32) {
        let mut rem = days;
        while rem > 1e-4 {
            let h = rem.min(self.dt);
            self.campaign.tick(h, self.world, &self.snap);
            if self.campaign.sim_days - self.last_snap_day >= SNAPSHOT_PERIOD_DAYS {
                self.snap = self.field.snapshot(&self.campaign);
                self.campaign.on_snapshot(&self.snap);
                self.last_snap_day = self.campaign.sim_days;
            }
            for a in &self.campaign.armies {
                if a.owner == 1 && a.in_combat && a.flanked {
                    self.ever_flanked = true;
                }
                if a.owner == 0 && a.in_combat && a.combat_elev_diff_m >= 180.0 {
                    self.ever_downhill = true;
                }
                if a.owner == 0 && a.in_combat && a.is_fording() {
                    self.ever_ford_under_fire = true;
                }
                if a.owner == 1 && a.is_mustering() {
                    self.enemy_musters_seen += 1;
                }
            }
            let flipped = self.guide.sync_from_campaign(&self.campaign, self.world, 0);
            if self.verbose {
                for ev in flipped {
                    println!("  [d{:.1}] OBJECTIVE DONE: {ev:?}", self.elapsed_days());
                }
            }
            rem -= h;
        }
    }

    fn print_status(&self, omniscient: bool) {
        let c = &self.campaign;
        let (done, total) = self.guide.counts();
        println!(
            "=== {} | day +{:.1} (sim {:.1}) | objectives {done}/{total} | fog={} ===",
            self.guide.drill.spec().title,
            self.elapsed_days(),
            c.sim_days,
            if omniscient { "OFF (debug)" } else { "ON (player)" }
        );
        if let Some(sp) = self.guide.spec() {
            for (i, obj) in sp.objectives.iter().enumerate() {
                let mark = if self.guide.objective_done(i) { "x" } else { " " };
                println!("  [{mark}] {}", obj.label);
            }
        }
        println!("-- Cities --");
        for ci in &c.cities {
            let owner = c.polities[ci.owner].name.as_str();
            let siege = if ci.siege > 0.0 {
                format!(" SIEGE {:.0}%", ci.siege * 100.0)
            } else {
                String::new()
            };
            let fort = if ci.has_building(natural_frontiers::tech::CityBuilding::Fortress) {
                " [Fort]"
            } else {
                ""
            };
            println!(
                "  #{:<2} {:<14} ({:.2}, {:.2}) owner={:<8}{fort}{siege} unrest={:.0}%",
                ci.id,
                ci.name,
                ci.lat.to_degrees(),
                ci.lon.to_degrees(),
                owner,
                ci.unrest * 100.0
            );
        }
        println!("-- Armies --");
        for a in &c.armies {
            let visible = a.owner == 0 || omniscient || c.target_visible(PursuitTarget::Army(a.id));
            if !visible {
                continue;
            }
            let owner = c.polities[a.owner].name.as_str();
            let fire = c.army_fire_max_km(a.owner, a.lat, a.lon);
            let vis = c.unit_vision_km(PursuitTarget::Army(a.id), a.lat, a.lon);
            let eta = c
                .estimate_route_days(self.world, PursuitTarget::Army(a.id))
                .map_or_else(|| "idle".to_string(), |(km, d)| format!("{km:.0}km/~{d:.1}d"));
            let flags = format!(
                "{}{}{}{}{}{}",
                if a.in_combat { " COMBAT" } else { "" },
                if a.flanked { " FLANKED" } else { "" },
                if a.outranged { " OUTRANGED" } else { "" },
                if a.is_routing() { " ROUTING" } else { "" },
                if a.is_fording() { " FORDING" } else { "" },
                if a.is_mustering() { " MUSTERING" } else { "" },
            );
            let dest = a
                .waypoints
                .last()
                .map_or_else(String::new, |w| format!(" -> ({:.2},{:.2})", w.0.to_degrees(), w.1.to_degrees()));
            println!(
                "  A#{:<2} {:<18} [{:<7}] ({:5.2},{:6.2}) {} mor={:.0}% ent={:.0}% {:?} fire={:.0}km vis={:.0}km {eta}{dest}{flags}",
                a.id,
                a.name,
                owner,
                a.lat.to_degrees(),
                a.lon.to_degrees(),
                fmt_men(a.men_k),
                a.morale * 100.0,
                a.entrenchment * 100.0,
                a.posture,
                fire,
                vis,
            );
        }
        if !c.fleets.is_empty() {
            println!("-- Fleets --");
            for f in &c.fleets {
                let visible = f.owner == 0 || omniscient || c.target_visible(PursuitTarget::Fleet(f.id));
                if !visible {
                    continue;
                }
                let owner = c.polities[f.owner].name.as_str();
                println!(
                    "  F#{:<2} {:<18} [{:<7}] ({:5.2},{:6.2}) hull={:.0}% {:?} fire={:.0}km{}",
                    f.id,
                    f.name,
                    owner,
                    f.lat.to_degrees(),
                    f.lon.to_degrees(),
                    f.strength,
                    f.posture,
                    c.fleet_engage_km(f.owner),
                    if f.in_combat { " COMBAT" } else { "" }
                );
            }
        }
        if !c.scouts.is_empty() {
            println!("-- Scouts --");
            for s in &c.scouts {
                let visible = s.owner == 0 || omniscient || c.target_visible(PursuitTarget::Scout(s.id));
                if !visible {
                    continue;
                }
                let owner = c.polities[s.owner].name.as_str();
                println!(
                    "  S#{:<2} {:<18} [{:<7}] ({:5.2},{:6.2}) hp={:.0}% vis={:.0}km",
                    s.id,
                    s.name,
                    owner,
                    s.lat.to_degrees(),
                    s.lon.to_degrees(),
                    s.health,
                    c.unit_vision_km(PursuitTarget::Scout(s.id), s.lat, s.lon)
                );
            }
        }
        if omniscient {
            for p in &c.polities {
                println!(
                    "  Polity {:<8}: alive={} gold={:.0} armies={} lost={} killed={:.1}k",
                    p.name,
                    p.alive,
                    p.treasury,
                    c.armies.iter().filter(|a| a.owner == p.id).count(),
                    p.stats.armies_lost,
                    p.stats.kills_k
                );
            }
        }
    }

    fn save_state(&self, path: &Path) -> Result<(), String> {
        let (lat, lon) = self
            .campaign
            .cities
            .iter()
            .find(|x| x.owner == 0)
            .map_or((0.8, 0.1), |x| (x.lat, x.lon));
        let save = SaveState {
            version: telemetry::SAVE_VERSION,
            saved_at_unix: telemetry::unix_now(),
            theater: self.campaign.theater.clone(),
            era: self.campaign.era,
            camera: SavedCamera { lat_rad: lat.clamp(-1.2, 1.2), lon_rad: lon, distance: 1.55 },
            paused: true,
            speed: 1.0,
            selection: "None".into(),
            hover_deg: None,
            fps: 0.0,
            last_substeps: 0,
            player_slots: Vec::new(),
            guided_tutorial: None,
            tactics_drill: Some(self.guide.clone()),
            campaign: self.campaign.clone(),
        };
        telemetry::save_game(path, &save, Some(&self.snap))
    }

    fn find_army(&self, key: &str, owner: Option<usize>) -> Option<u32> {
        if let Ok(id) = key.parse::<u32>() {
            return self.campaign.armies.iter().find(|a| a.id == id).map(|a| a.id);
        }
        let low = key.to_ascii_lowercase();
        self.campaign
            .armies
            .iter()
            .find(|a| owner.map_or(true, |o| a.owner == o) && a.name.to_ascii_lowercase().contains(&low))
            .map(|a| a.id)
    }

    fn find_fleet(&self, key: &str, owner: Option<usize>) -> Option<u32> {
        if let Ok(id) = key.parse::<u32>() {
            return self.campaign.fleets.iter().find(|f| f.id == id).map(|f| f.id);
        }
        let low = key.to_ascii_lowercase();
        self.campaign
            .fleets
            .iter()
            .find(|f| owner.map_or(true, |o| f.owner == o) && f.name.to_ascii_lowercase().contains(&low))
            .map(|f| f.id)
    }

    fn find_scout(&self, key: &str, owner: Option<usize>) -> Option<u32> {
        if let Ok(id) = key.parse::<u32>() {
            return self.campaign.scouts.iter().find(|s| s.id == id).map(|s| s.id);
        }
        let low = key.to_ascii_lowercase();
        self.campaign
            .scouts
            .iter()
            .find(|s| owner.map_or(true, |o| s.owner == o) && s.name.to_ascii_lowercase().contains(&low))
            .map(|s| s.id)
    }

    fn run_command_line(&mut self, raw: &str) -> Result<bool, String> {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            return Ok(true);
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0].to_ascii_lowercase().as_str() {
            "quit" | "exit" | "q" => return Ok(false),
            "status" | "s" => self.print_status(false),
            "debug" | "d" => self.print_status(true),
            "step" | "t" => {
                let days: f32 = parts
                    .get(1)
                    .ok_or("step <days>")?
                    .parse()
                    .map_err(|e| format!("bad days: {e}"))?;
                self.step_days(days);
            }
            "order" => {
                if parts.len() < 5 {
                    return Err("order <army|fleet|scout> <id|name> <lat_deg> <lon_deg> [overland] [append]".into());
                }
                let kind = parts[1].to_ascii_lowercase();
                let lat = parts[3].parse::<f32>().map_err(|e| format!("lat: {e}"))?.to_radians();
                let lon = parts[4].parse::<f32>().map_err(|e| format!("lon: {e}"))?.to_radians();
                let overland = parts[5..].iter().any(|p| p.eq_ignore_ascii_case("overland"));
                let append = parts[5..].iter().any(|p| p.eq_ignore_ascii_case("append"));
                let act = match kind.as_str() {
                    "army" | "a" => CommandAction::OrderArmy {
                        army_id: self.find_army(parts[2], Some(0)).ok_or("own army not found")?,
                        lat,
                        lon,
                        overland,
                        append,
                    },
                    "fleet" | "f" => CommandAction::OrderFleet {
                        fleet_id: self.find_fleet(parts[2], Some(0)).ok_or("own fleet not found")?,
                        lat,
                        lon,
                        append,
                    },
                    "scout" | "sc" => CommandAction::OrderScout {
                        scout_id: self.find_scout(parts[2], Some(0)).ok_or("own scout not found")?,
                        lat,
                        lon,
                        overland,
                        append,
                    },
                    _ => return Err("kind must be army|fleet|scout".into()),
                };
                let msg = self.exec(act)?;
                if !self.verbose {
                    println!("OK: {msg}");
                }
            }
            "pursue" => {
                if parts.len() < 5 {
                    return Err("pursue <army|fleet|scout> <id> <army|fleet|scout> <target_id> [overland]".into());
                }
                let unit = match parts[1] {
                    "army" | "a" => PursuitTarget::Army(self.find_army(parts[2], Some(0)).ok_or("army not found")?),
                    "fleet" | "f" => PursuitTarget::Fleet(self.find_fleet(parts[2], Some(0)).ok_or("fleet not found")?),
                    "scout" | "sc" => PursuitTarget::Scout(self.find_scout(parts[2], Some(0)).ok_or("scout not found")?),
                    _ => return Err("bad unit kind".into()),
                };
                let target = match parts[3] {
                    "army" | "a" => PursuitTarget::Army(self.find_army(parts[4], Some(1)).ok_or("enemy army not found")?),
                    "fleet" | "f" => PursuitTarget::Fleet(self.find_fleet(parts[4], Some(1)).ok_or("enemy fleet not found")?),
                    "scout" | "sc" => PursuitTarget::Scout(self.find_scout(parts[4], Some(1)).ok_or("enemy scout not found")?),
                    _ => return Err("bad target kind".into()),
                };
                let overland = parts[5..].iter().any(|p| p.eq_ignore_ascii_case("overland"));
                let msg = self.exec(CommandAction::OrderPursue { unit, target, overland })?;
                if !self.verbose {
                    println!("OK: {msg}");
                }
            }
            "posture" => {
                if parts.len() < 4 {
                    return Err("posture <army|fleet> <id> <hold|engage>".into());
                }
                let unit = match parts[1] {
                    "army" | "a" => PursuitTarget::Army(self.find_army(parts[2], Some(0)).ok_or("army not found")?),
                    "fleet" | "f" => PursuitTarget::Fleet(self.find_fleet(parts[2], Some(0)).ok_or("fleet not found")?),
                    _ => return Err("bad unit kind".into()),
                };
                let posture = match parts[3].to_ascii_lowercase().as_str() {
                    "hold" => UnitPosture::Hold,
                    "engage" => UnitPosture::Engage,
                    _ => return Err("posture must be hold|engage".into()),
                };
                let msg = self.exec(CommandAction::SetUnitPosture { unit, posture })?;
                if !self.verbose {
                    println!("OK: {msg}");
                }
            }
            "halt" => {
                if parts.len() < 3 {
                    return Err("halt <army|fleet|scout> <id>".into());
                }
                let unit = match parts[1] {
                    "army" | "a" => PursuitTarget::Army(self.find_army(parts[2], Some(0)).ok_or("army not found")?),
                    "fleet" | "f" => PursuitTarget::Fleet(self.find_fleet(parts[2], Some(0)).ok_or("fleet not found")?),
                    "scout" | "sc" => PursuitTarget::Scout(self.find_scout(parts[2], Some(0)).ok_or("scout not found")?),
                    _ => return Err("bad unit kind".into()),
                };
                let msg = self.exec(CommandAction::HaltUnit { unit })?;
                if !self.verbose {
                    println!("OK: {msg}");
                }
            }
            "save" => {
                let p = parts.get(1).ok_or("save <path.json>")?;
                self.save_state(Path::new(p))?;
                println!("Saved {p}");
            }
            _ => return Err(format!("unknown command {:?} (status|debug|step|order|pursue|posture|halt|save|quit)", parts[0])),
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// Automated policy players (Passive / Naive / Tactical) for all 5 drills
// ---------------------------------------------------------------------------

struct PolicyReport {
    drill: TacticsDrill,
    policy: Policy,
    days: f64,
    done: usize,
    total: usize,
    complete: bool,
    player_men_start: f32,
    player_men_end: f32,
    enemy_men_start: f32,
    enemy_men_end: f32,
    flanked: bool,
    downhill: bool,
    ford_under_fire: bool,
    enemy_musters: usize,
    note: String,
}

fn total_men(c: &Campaign, owner: usize) -> f32 {
    c.armies.iter().filter(|a| a.owner == owner).map(|a| a.men_k).sum()
}

fn city_ll(c: &Campaign, name: &str) -> Option<(f32, f32)> {
    c.cities.iter().find(|ci| ci.name == name).map(|ci| (ci.lat, ci.lon))
}

fn run_policy(world: &ContinuumWorld, drill: TacticsDrill, policy: Policy, max_days: f32, dt: f32, verbose: bool, save: Option<&Path>) -> PolicyReport {
    let mut s = DrillSession::new(world, drill, dt, verbose);
    let p_start = total_men(&s.campaign, 0);
    let e_start = total_men(&s.campaign, 1);

    if verbose {
        println!("\n>>> Running {} [{:?}] for up to {max_days}d <<<", drill.spec().title, policy);
        s.print_status(true);
    }

    let mut stage = 0u8;
    let step_chunk = 1.0f32;
    let mut elapsed = 0.0f32;

    while elapsed < max_days && !s.guide.all_done() {
        match (drill, policy) {
            (_, Policy::Passive) => {}

            // --- 1. Flank & Pocket ---
            (TacticsDrill::FlankAndPocket, Policy::Naive) => {
                if stage == 0 {
                    if let Some((la, lo)) = city_ll(&s.campaign, "Lodz") {
                        for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::OrderArmy { army_id: id, lat: la, lon: lo, overland: true, append: false });
                        }
                    }
                    stage = 1;
                }
            }
            (TacticsDrill::FlankAndPocket, Policy::Tactical) => {
                // Pin Vistula Corps from the west with I Corps while II Corps chains a curved east-flank hook!
                if stage == 0 {
                    if let Some(vc) = s.campaign.armies.iter().find(|a| a.owner == 1).map(|a| (a.lat, a.lon)) {
                        let i_id = s.find_army("I Corps", Some(0));
                        let ii_id = s.find_army("II Corps", Some(0));
                        if let Some(id) = i_id {
                            let pin_pt = destination(vc.0, vc.1, 270.0_f32.to_radians(), 18.0);
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: id,
                                lat: pin_pt.0,
                                lon: pin_pt.1,
                                overland: true,
                                append: false,
                            });
                        }
                        if let Some(id) = ii_id {
                            // Wide southeast hook outside Vistula's 35 km ring, then into their eastern flank (>=100° from I Corps!).
                            let hook1 = destination(vc.0, vc.1, 130.0_f32.to_radians(), 62.0);
                            let hook2 = destination(vc.0, vc.1, 75.0_f32.to_radians(), 18.0);
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: id,
                                lat: hook1.0,
                                lon: hook1.1,
                                overland: true,
                                append: false,
                            });
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: id,
                                lat: hook2.0,
                                lon: hook2.1,
                                overland: true,
                                append: true,
                            });
                        }
                        stage = 1;
                    }
                } else if stage == 1 {
                    let enemy_broke = s.campaign.armies.iter().filter(|a| a.owner == 1).all(|a| a.is_routing())
                        || s.campaign.armies.iter().all(|a| a.owner != 1);
                    if enemy_broke {
                        if let Some((la, lo)) = city_ll(&s.campaign, "Lodz") {
                            for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                                let _ = s.exec(CommandAction::OrderArmy { army_id: id, lat: la, lon: lo, overland: true, append: false });
                            }
                            stage = 2;
                        }
                    }
                }
            }

            // --- 2. River Crossing ---
            (TacticsDrill::RiverCrossing, Policy::Naive) => {
                if stage == 0 {
                    if let Some((la, lo)) = city_ll(&s.campaign, "Stuttgart") {
                        for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::OrderArmy { army_id: id, lat: la, lon: lo, overland: true, append: false });
                        }
                    }
                    stage = 1;
                }
            }
            (TacticsDrill::RiverCrossing, Policy::Tactical) => {
                if stage == 0 {
                    // Send BOTH corps safely across the Mannheim city bridge (zero fording under fire), then sweep south onto Rhine Guard!
                    let mann = city_ll(&s.campaign, "Mannheim");
                    let stutt = city_ll(&s.campaign, "Stuttgart");
                    if let (Some(m), Some(st)) = (mann, stutt) {
                        let east_bridge = destination(m.0, m.1, 85.0_f32.to_radians(), 22.0);
                        for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: id,
                                lat: east_bridge.0,
                                lon: east_bridge.1,
                                overland: true,
                                append: false,
                            });
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: id,
                                lat: st.0,
                                lon: st.1,
                                overland: true,
                                append: true,
                            });
                        }
                    }
                    stage = 1;
                } else if stage == 1 {
                    // Once both corps are across on the east bank, converge onto Rhine Guard from north & east!
                    if let (Some(rg), Some(st)) = (
                        s.campaign.armies.iter().find(|a| a.owner == 1).map(|a| (a.id, a.lat, a.lon, a.is_routing())),
                        city_ll(&s.campaign, "Stuttgart"),
                    ) {
                        let own_east: Vec<u32> = s
                            .campaign
                            .armies
                            .iter()
                            .filter(|a| {
                                a.owner == 0
                                    && !a.is_fording()
                                    && !world.has_river_crossing_at_least((a.lat, a.lon), st, 1)
                            })
                            .map(|a| a.id)
                            .collect();
                        if own_east.len() >= 2 {
                            let n_pt = destination(rg.1, rg.2, 10.0_f32.to_radians(), 18.0);
                            let e_pt = destination(rg.1, rg.2, 115.0_f32.to_radians(), 18.0);
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: own_east[0],
                                lat: n_pt.0,
                                lon: n_pt.1,
                                overland: true,
                                append: false,
                            });
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: own_east[1],
                                lat: e_pt.0,
                                lon: e_pt.1,
                                overland: true,
                                append: false,
                            });
                            stage = 2;
                        }
                    }
                } else if stage == 2 {
                    let enemy_broke = s.campaign.armies.iter().filter(|a| a.owner == 1).all(|a| a.is_routing())
                        || s.campaign.armies.iter().all(|a| a.owner != 1);
                    if enemy_broke {
                        if let Some((la, lo)) = city_ll(&s.campaign, "Stuttgart") {
                            for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                                let _ = s.exec(CommandAction::OrderArmy { army_id: id, lat: la, lon: lo, overland: true, append: false });
                            }
                            stage = 3;
                        }
                    }
                }
            }

            // --- 3. Fortress Siege ---
            (TacticsDrill::FortressSiege, Policy::Naive) => {
                if stage == 0 {
                    if let Some((la, lo)) = city_ll(&s.campaign, "Milan") {
                        for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::OrderArmy { army_id: id, lat: la, lon: lo, overland: true, append: false });
                        }
                    }
                    stage = 1;
                }
            }
            (TacticsDrill::FortressSiege, Policy::Tactical) => {
                if stage == 0 {
                    // Bring Reserve Corps safely onto the north bank of the Po via Turin first so BOTH corps strike together!
                    if let Some(rid) = s.find_army("Reserve", Some(0)) {
                        let _ = s.exec(CommandAction::OrderArmy {
                            army_id: rid,
                            lat: 45.45_f32.to_radians(),
                            lon: 8.15_f32.to_radians(),
                            overland: true,
                            append: false,
                        });
                    }
                    stage = 1;
                } else if stage == 1 {
                    // Once Reserve Corps is across the Po on the north bank, launch both corps together onto Army of Lombardy!
                    if let (Some(lomb), Some(milan)) = (
                        s.campaign.armies.iter().find(|a| a.owner == 1).map(|a| (a.lat, a.lon)),
                        city_ll(&s.campaign, "Milan"),
                    ) {
                        let reserve_ready = s
                            .find_army("Reserve", Some(0))
                            .and_then(|id| s.campaign.army(id))
                            .is_some_and(|a| {
                                !a.is_fording()
                                    && a.order_cooldown <= 0.0
                                    && !world.has_river_crossing_at_least((a.lat, a.lon), milan, 1)
                            });
                        if reserve_ready {
                            // Strike Army of Lombardy together from the west & north-west (staying outside Milan's fortress fire until the relief army breaks!).
                            let w_pt = destination(lomb.0, lomb.1, 270.0_f32.to_radians(), 16.0);
                            let nw_pt = destination(lomb.0, lomb.1, 335.0_f32.to_radians(), 16.0);
                            if let Some(iid) = s.find_army("Italie", Some(0)) {
                                let _ = s.exec(CommandAction::OrderArmy {
                                    army_id: iid,
                                    lat: w_pt.0,
                                    lon: w_pt.1,
                                    overland: true,
                                    append: false,
                                });
                            }
                            if let Some(rid) = s.find_army("Reserve", Some(0)) {
                                let _ = s.exec(CommandAction::OrderArmy {
                                    army_id: rid,
                                    lat: nw_pt.0,
                                    lon: nw_pt.1,
                                    overland: true,
                                    append: false,
                                });
                            }
                            stage = 2;
                        }
                    }
                } else if stage == 2 {
                    let enemy_broke = s.campaign.armies.iter().filter(|a| a.owner == 1).all(|a| a.is_routing())
                        || s.campaign.armies.iter().all(|a| a.owner != 1);
                    if enemy_broke {
                        if let Some((la, lo)) = city_ll(&s.campaign, "Milan") {
                            for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                                let _ = s.exec(CommandAction::OrderArmy { army_id: id, lat: la, lon: lo, overland: true, append: false });
                            }
                            stage = 3;
                        }
                    }
                }
            }

            // --- 4. Amphibious Assault ---
            (TacticsDrill::AmphibiousAssault, Policy::Naive) => {
                // Rush armies straight at Portsmouth without clearing fleets first!
                if stage == 0 {
                    if let Some((la, lo)) = city_ll(&s.campaign, "Portsmouth") {
                        for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::OrderArmy { army_id: id, lat: la, lon: lo, overland: false, append: false });
                        }
                    }
                    stage = 1;
                }
            }
            (TacticsDrill::AmphibiousAssault, Policy::Tactical) => {
                if stage == 0 {
                    // Mass both fleets to crush Channel Patrol & Plymouth Flotilla first.
                    let ef = s.campaign.fleets.iter().find(|f| f.owner == 1).map(|f| (f.lat, f.lon));
                    if let Some((la, lo)) = ef {
                        for id in s.campaign.fleets.iter().filter(|f| f.owner == 0).map(|f| f.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::SetUnitPosture {
                                unit: PursuitTarget::Fleet(id),
                                posture: UnitPosture::Engage,
                            });
                            let _ = s.exec(CommandAction::OrderFleet { fleet_id: id, lat: la, lon: lo, append: false });
                        }
                    }
                    stage = 1;
                } else if stage == 1 {
                    let sea_won = s.guide.objective_done(0);
                    if sea_won {
                        // Sail fleets off Devon and land armies on unopposed Devon coast, then march to Plymouth.
                        let devon = (50.65_f32.to_radians(), (-3.40_f32).to_radians());
                        let plym = city_ll(&s.campaign, "Plymouth").unwrap_or(devon);
                        for id in s.campaign.fleets.iter().filter(|f| f.owner == 0).map(|f| f.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::OrderFleet {
                                fleet_id: id,
                                lat: 50.15_f32.to_radians(),
                                lon: (-3.60_f32).to_radians(),
                                append: false,
                            });
                        }
                        for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: id,
                                lat: devon.0,
                                lon: devon.1,
                                overland: false,
                                append: false,
                            });
                            let _ = s.exec(CommandAction::OrderArmy {
                                army_id: id,
                                lat: plym.0,
                                lon: plym.1,
                                overland: true,
                                append: true,
                            });
                        }
                        stage = 2;
                    }
                }
            }

            // --- 5. Defensive Line ---
            (TacticsDrill::DefensiveLine, Policy::Naive) => {
                // Pull Pyrenees Line back to Zaragoza (abandoning the mountain pass!).
                if stage == 0 {
                    if let Some((la, lo)) = city_ll(&s.campaign, "Zaragoza") {
                        for id in s.campaign.armies.iter().filter(|a| a.owner == 0).map(|a| a.id).collect::<Vec<_>>() {
                            let _ = s.exec(CommandAction::OrderArmy { army_id: id, lat: la, lon: lo, overland: true, append: false });
                        }
                    }
                    stage = 1;
                }
            }
            (TacticsDrill::DefensiveLine, Policy::Tactical) => {
                if stage == 0 {
                    // Send Scout north toward Bordeaux/pass approach to spot the invaders early.
                    if let Some(sid) = s.campaign.scouts.iter().find(|sc| sc.owner == 0).map(|sc| sc.id) {
                        let _ = s.exec(CommandAction::OrderScout {
                            scout_id: sid,
                            lat: 43.95_f32.to_radians(),
                            lon: (-1.00_f32).to_radians(),
                            overland: true,
                            append: false,
                        });
                    }
                    // Keep Pyrenees Line entrenched on the pass (Hold); dig Ebro Reserve into the eastern
                    // high-ground shoulder right beside the pass so BOTH corps fire downhill into the valley together!
                    if let Some(rid) = s.find_army("Reserve", Some(0)) {
                        let _ = s.exec(CommandAction::OrderArmy {
                            army_id: rid,
                            lat: 42.65_f32.to_radians(),
                            lon: (-1.18_f32).to_radians(),
                            overland: true,
                            append: false,
                        });
                    }
                    stage = 1;
                } else if stage == 1 {
                    // Hold both dug-in mountain corps in place (do NOT wipe trenches!) while France climbs uphill into their fire!
                }
            }
        }

        s.step_days(step_chunk);
        elapsed += step_chunk;
        if verbose && (elapsed as i32) % 10 == 0 {
            s.print_status(true);
        }
    }

    if let Some(p) = save {
        let _ = s.save_state(p);
    }

    if verbose {
        s.print_status(true);
    }

    let (done, total) = s.guide.counts();
    let p_end = total_men(&s.campaign, 0);
    let e_end = total_men(&s.campaign, 1);
    let mut notes = Vec::new();
    if s.ever_flanked {
        notes.push("flank");
    }
    if s.ever_downhill {
        notes.push("downhill");
    }
    if s.ever_ford_under_fire {
        notes.push("ford-fire!");
    }
    if s.enemy_musters_seen > 0 {
        notes.push("ai-mustered");
    }
    if s.campaign.cities.iter().any(|ci| ci.name == "Zaragoza" && ci.owner != 0) {
        notes.push("lost-Zaragoza");
    }

    PolicyReport {
        drill,
        policy,
        days: s.elapsed_days(),
        done,
        total,
        complete: s.guide.all_done(),
        player_men_start: p_start,
        player_men_end: p_end,
        enemy_men_start: e_start,
        enemy_men_end: e_end,
        flanked: s.ever_flanked,
        downhill: s.ever_downhill,
        ford_under_fire: s.ever_ford_under_fire,
        enemy_musters: s.enemy_musters_seen,
        note: notes.join(","),
    }
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let dir = data_dir();
    let world = ContinuumWorld::load_dir(&dir).unwrap_or_else(|e| {
        eprintln!("failed to load continuum.bin from {}: {e}", dir.display());
        std::process::exit(1);
    });

    if args.all {
        println!(
            "{:<18} {:<9} {:>5} {:>5} {:<6} {:>11} {:>11}  {}",
            "DRILL", "POLICY", "DAYS", "OBJ", "RESULT", "PLAYER MEN", "ENEMY MEN", "NOTES"
        );
        println!("{}", "-".repeat(86));
        for drill in TacticsDrill::ALL {
            for policy in [Policy::Passive, Policy::Naive, Policy::Tactical] {
                let r = run_policy(&world, drill, policy, args.days, args.dt, args.verbose, None);
                println!(
                    "{:<18} {:<9} {:>5.1} {:>2}/{:<2} {:<6} {:>4.1}->{:<4.1}k {:>4.1}->{:<4.1}k  {}",
                    drill.spec().short_title,
                    policy.label(),
                    r.days,
                    r.done,
                    r.total,
                    if r.complete { "PASS" } else { "FAIL" },
                    r.player_men_start,
                    r.player_men_end,
                    r.enemy_men_start,
                    r.enemy_men_end,
                    r.note
                );
            }
            println!();
        }
        return;
    }

    if args.interactive || args.script.is_some() {
        let mut sess = DrillSession::new(&world, args.drill, args.dt, args.verbose);
        if let Some(script) = args.script {
            for raw in script.split(';') {
                match sess.run_command_line(raw) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => eprintln!("ERR ({raw}): {e}"),
                }
            }
        }
        if args.interactive {
            sess.print_status(false);
            let stdin = io::stdin();
            let mut stdout = io::stdout();
            loop {
                print!("drill> ");
                let _ = stdout.flush();
                let mut buf = String::new();
                if stdin.lock().read_line(&mut buf).unwrap_or(0) == 0 {
                    break;
                }
                match sess.run_command_line(&buf) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => println!("ERR: {e}"),
                }
            }
        }
        if let Some(save) = args.save.as_deref() {
            let _ = sess.save_state(save);
        }
        return;
    }

    let r = run_policy(
        &world,
        args.drill,
        args.policy,
        args.days,
        args.dt,
        args.verbose,
        args.save.as_deref(),
    );
    println!(
        "{} [{}]: {} ({}/{} in {:.1}d) | player {:.1}k->{:.1}k | enemy {:.1}k->{:.1}k | flank={} downhill={} ford_fire={} ai_musters={} [{}]",
        r.drill.spec().title,
        r.policy.label(),
        if r.complete { "PASS" } else { "FAIL" },
        r.done,
        r.total,
        r.days,
        r.player_men_start,
        r.player_men_end,
        r.enemy_men_start,
        r.enemy_men_end,
        r.flanked,
        r.downhill,
        r.ford_under_fire,
        r.enemy_musters,
        r.note
    );
}
