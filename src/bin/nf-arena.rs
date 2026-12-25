//! Multi-agent arena bridge for Natural Frontiers.
//!
//! Connects one fog-honest [`ClientSession`] per LLM-controlled nation to a
//! running desktop spectator host (`NF_ARENA_BIND=127.0.0.1:7879`) and exposes
//! a local HTTP/JSON control API (`--listen 127.0.0.1:7880`) that dumps
//! per-nation fog-filtered briefings + 2D tactical PNG maps and submits
//! structured orders, diplomatic chat/DMs, and ready votes.

use natural_frontiers::brain::{
    build_observation, compile_rust_brain, default_sdk_path, find_brain_wasm, BrainManager,
};
use natural_frontiers::campaign::stakes::{
    SUPREMACY_DAYS, SUPREMACY_MIN_DAY, SUPREMACY_RATIO, TRADE_HEGEMONY_DAYS,
    TRADE_HEGEMONY_MIN_WORLD_GOLD, TRADE_HEGEMONY_RATIO,
};
use natural_frontiers::campaign::{
    city_tier_label, fmt_men, scenario_info, Campaign, ContactKind, DipState, PeaceTerms, PlayerId,
    ProposalKind, PursuitTarget, SupplyStatus, UnitPosture,
};
use natural_frontiers::command::{CommandAck, CommandAction};
use natural_frontiers::continuum::{great_circle_km, latlon_to_uv, ContinuumWorld, Era};
use natural_frontiers::gpu_sim::{FieldSnapshot, EMPTY_POLITY, SNAP_H, SNAP_W};
use natural_frontiers::net::client::ClientSession;
use natural_frontiers::net::protocol::{ChatChannel, ChatMessage, SessionPhase};
use natural_frontiers::tech::{CityBuilding, ResearchFunding, RoadTier, SiteRef, TechId};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct Args {
    host: String,
    listen: String,
    theater: String,
    era: Era,
    players: Vec<String>,
    out_dir: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut host = "127.0.0.1:7879".to_string();
    let mut listen = "127.0.0.1:7880".to_string();
    let mut theater = "Europe & Med".to_string();
    let mut era = Era::Napoleonic;
    let mut players: Vec<String> = Vec::new();
    let mut out_dir = PathBuf::from("runs/arena");

    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} requires a value"));
        match flag.as_str() {
            "--host" => host = val("--host")?,
            "--listen" => listen = val("--listen")?,
            "--theater" => theater = val("--theater")?,
            "--era" => {
                let s = val("--era")?;
                era = Era::ALL
                    .into_iter()
                    .find(|e| format!("{e:?}").eq_ignore_ascii_case(&s))
                    .ok_or_else(|| format!("unknown era {s:?}"))?;
            }
            "--players" => {
                let s = val("--players")?;
                players = s
                    .split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect();
            }
            "--out-dir" => out_dir = PathBuf::from(val("--out-dir")?),
            "-h" | "--help" => {
                println!(
                    "nf-arena [--host 127.0.0.1:7879] [--listen 127.0.0.1:7880] [--theater \"Europe & Med\"] [--era Napoleonic] [--players France,Britain,...] [--out-dir runs/arena]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(Args {
        host,
        listen,
        theater,
        era,
        players,
        out_dir,
    })
}

fn data_dir() -> PathBuf {
    let local = Path::new("data");
    if local.join("continuum.bin").exists() {
        return local.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GeneralDirective {
    unit_kind: String, // "army" | "fleet"
    unit_id: u32,
    name: String,
    intent: String,
    autonomy: String, // "active" | "reactive" | "off"
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GeneralDispatch {
    sim_days: f64,
    nation: String,
    unit_kind: String,
    unit_id: u32,
    general_name: String,
    chosen: String,
    description: String,
    confidence: f64,
    ok: bool,
    note: String,
}

#[derive(Clone, Debug, Deserialize)]
struct GeneralAssignReq {
    #[serde(default)]
    unit_kind: Option<String>,
    #[serde(default)]
    unit_id: Option<u32>,
    #[serde(default)]
    army_id: Option<u32>,
    #[serde(default)]
    fleet_id: Option<u32>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    intent: Option<String>,
    #[serde(default)]
    autonomy: Option<String>,
}

struct AgentSeat {
    polity_idx: usize,
    name: String,
    slug: String,
    client: ClientSession,
    campaign: Campaign,
    claimed_sent: bool,
    last_seen_chat_id: u64,
    last_seen_log_seq: u64,
    cmd_results: HashMap<u32, Result<CommandAck, String>>,
    last_action_feedback: Vec<String>,
    generals: HashMap<(String, u32), GeneralDirective>,
    default_doctrine: Option<String>,
    general_dispatches: Vec<GeneralDispatch>,
    last_seen_dispatch_idx: usize,
    last_briefing_day: f64,
    brain_mgr: BrainManager,
    brain_cadence_days: f64,
    last_brain_tick_day: f64,
    brain_source: Option<String>,
    brain_rev: u32,
    brain_pending_seqs: Vec<(u32, String)>,
    brain_recent_results: Vec<String>,
}

struct ArenaState {
    world: ContinuumWorld,
    out_dir: PathBuf,
    theater: String,
    seats: Vec<AgentSeat>,
    /// Deduplicated omniscient chat log across seats for the coordinator's spectator summary only.
    spectator_chat_seen: HashSet<u64>,
    spectator_chat_log: Vec<ChatMessage>,
    last_spectator_chat_id: u64,
    spectator_dispatches: Vec<GeneralDispatch>,
    last_spectator_dispatch_idx: usize,
}

fn slugify(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let ddir = data_dir();
    let world = ContinuumWorld::load(&ddir.join("continuum.bin"), &ddir.join("overlays.bin"))
        .unwrap_or_else(|e| {
            eprintln!("Failed to load world data: {e}");
            std::process::exit(1);
        });

    let scen = scenario_info(&args.theater);
    let wanted_nations: Vec<(usize, String)> = if args.players.is_empty() {
        scen.nations.iter().map(|n| (n.index, n.name.to_string())).collect()
    } else {
        let mut out = Vec::new();
        for p in &args.players {
            let Some(n) = scen.nations.iter().find(|n| n.name.eq_ignore_ascii_case(p)) else {
                eprintln!(
                    "Unknown nation {p:?} in theater {:?}. Valid: {:?}",
                    args.theater,
                    scen.nations.iter().map(|n| n.name).collect::<Vec<_>>()
                );
                std::process::exit(2);
            };
            out.push((n.index, n.name.to_string()));
        }
        out
    };

    fs::create_dir_all(&args.out_dir).expect("create out_dir");

    // Connect each nation with retry so the desktop GUI has time to bind its port.
    let mut seats = Vec::with_capacity(wanted_nations.len());
    for (polity_idx, name) in wanted_nations {
        let mut attempts = 0u32;
        let client = loop {
            match ClientSession::connect(&args.host, name.clone(), None) {
                Ok(c) => break c,
                Err(e) => {
                    attempts += 1;
                    if attempts > 60 {
                        eprintln!("Failed connecting {name} to {}: {e}", args.host);
                        std::process::exit(1);
                    }
                    thread::sleep(Duration::from_millis(250));
                }
            }
        };
        let campaign = Campaign::new_for_player(&world, args.era, &args.theater, polity_idx);
        eprintln!("[nf-arena] Connected {name} (polity {polity_idx}) to {}", args.host);
        seats.push(AgentSeat {
            polity_idx,
            slug: slugify(&name),
            name,
            client,
            campaign,
            claimed_sent: false,
            last_seen_chat_id: 0,
            last_seen_log_seq: 0,
            cmd_results: HashMap::new(),
            last_action_feedback: Vec::new(),
            generals: HashMap::new(),
            default_doctrine: None,
            general_dispatches: Vec::new(),
            last_seen_dispatch_idx: 0,
            last_briefing_day: -1.0,
            brain_mgr: BrainManager::default(),
            brain_cadence_days: 2.5,
            last_brain_tick_day: -10.0,
            brain_source: None,
            brain_rev: 0,
            brain_pending_seqs: Vec::new(),
            brain_recent_results: Vec::new(),
        });
    }

    let state = Arc::new(Mutex::new(ArenaState {
        world,
        out_dir: args.out_dir,
        theater: args.theater,
        seats,
        spectator_chat_seen: HashSet::new(),
        spectator_chat_log: Vec::new(),
        last_spectator_chat_id: 0,
        spectator_dispatches: Vec::new(),
        last_spectator_dispatch_idx: 0,
    }));

    // Background polling thread: keeps every ClientSession drained and claims polities on Welcome.
    let poll_state = Arc::clone(&state);
    thread::spawn(move || loop {
        {
            let mut st = poll_state.lock().unwrap();
            let ArenaState {
                world,
                seats,
                spectator_chat_seen,
                spectator_chat_log,
                ..
            } = &mut *st;
            for seat in seats.iter_mut() {
                let res = seat.client.poll(&mut seat.campaign, world, 0.025);
                for (seq, r) in res.command_results {
                    seat.cmd_results.insert(seq, r);
                }
                // Drain acks/rejects for commands emitted by this seat's active WASM brain.
                if !seat.brain_pending_seqs.is_empty() {
                    let sim_d = seat.campaign.sim_days;
                    let mut still_pending = Vec::new();
                    for (seq, label) in seat.brain_pending_seqs.drain(..) {
                        if let Some(res) = seat.cmd_results.remove(&seq) {
                            let line = match res {
                                Ok(ack) => format!("D{sim_d:.1} [OK] {label}: {}", ack.message),
                                Err(e) => format!("D{sim_d:.1} [ERR] {label}: {e}"),
                            };
                            seat.brain_recent_results.push(line);
                            if seat.brain_recent_results.len() > 20 {
                                let drop_n = seat.brain_recent_results.len() - 20;
                                seat.brain_recent_results.drain(0..drop_n);
                            }
                        } else {
                            still_pending.push((seq, label));
                        }
                    }
                    seat.brain_pending_seqs = still_pending;
                }
                // Tick live WASM brain while unpaused (at seat.brain_cadence_days interval).
                let seat_alive = seat
                    .campaign
                    .polities
                    .get(seat.polity_idx)
                    .is_some_and(|p| p.alive);
                if seat_alive
                    && seat.client.phase() == SessionPhase::Playing
                    && !seat.client.pause.paused
                    && seat.campaign.game_over.is_none()
                    && seat.brain_mgr.has_brain(seat.polity_idx)
                    && seat.campaign.sim_days - seat.last_brain_tick_day >= seat.brain_cadence_days
                {
                    seat.last_brain_tick_day = seat.campaign.sim_days;
                    match seat.brain_mgr.step_brain(
                        seat.polity_idx,
                        &seat.campaign,
                        world,
                        &seat.client.host_snapshot,
                    ) {
                        Some(Ok(rep)) => {
                            for cmd in rep.commands {
                                let label = format!("{cmd:?}");
                                let short: String = label.chars().take(60).collect();
                                if let Some(action) = cmd.into_command_action() {
                                    if let Ok(seq) = seat.client.send_command(action) {
                                        seat.brain_pending_seqs.push((seq, short));
                                    }
                                }
                            }
                        }
                        Some(Err(e)) => {
                            let sim_d = seat.campaign.sim_days;
                            eprintln!("[nf-arena] {} WASM brain trap on D{sim_d:.1}: {e}", seat.name);
                            seat.brain_recent_results
                                .push(format!("D{sim_d:.1} [TRAP] {e}"));
                            if seat.brain_recent_results.len() > 20 {
                                let drop_n = seat.brain_recent_results.len() - 20;
                                seat.brain_recent_results.drain(0..drop_n);
                            }
                        }
                        None => {}
                    }
                }
                if !seat.claimed_sent && seat.client.my_player_id.is_some() {
                    if seat.client.claim_polity(Some(seat.polity_idx)).is_ok()
                        && seat.client.set_ready(true).is_ok()
                    {
                        seat.claimed_sent = true;
                        eprintln!(
                            "[nf-arena] {} claimed polity {} and marked ready",
                            seat.name, seat.polity_idx
                        );
                    }
                }
                for m in &seat.client.chat_log {
                    if spectator_chat_seen.insert(m.id) {
                        spectator_chat_log.push(m.clone());
                    }
                }
            }
            spectator_chat_log.sort_by_key(|m| m.id);
        }
        thread::sleep(Duration::from_millis(25));
    });

    let listener = TcpListener::bind(&args.listen).unwrap_or_else(|e| {
        eprintln!("Failed to bind control server on {}: {e}", args.listen);
        std::process::exit(1);
    });
    eprintln!("[nf-arena] Control API listening on http://{}", args.listen);

    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let st = Arc::clone(&state);
        thread::spawn(move || handle_http(stream, st));
    }
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 JSON control server (zero external crates)
// ---------------------------------------------------------------------------

fn handle_http(mut stream: TcpStream, state: Arc<Mutex<ArenaState>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path_full = parts[1];
    let (path, query) = path_full.split_once('?').unwrap_or((path_full, ""));

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() {
            return;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_len.min(4 * 1024 * 1024)];
    if !body.is_empty() && reader.read_exact(&mut body).is_err() {
        return;
    }
    let body_str = String::from_utf8_lossy(&body).to_string();

    let (code, resp_json) = route_request(method, path, query, &body_str, &state);
    let payload = serde_json::to_string_pretty(&resp_json).unwrap_or_else(|_| "{}".into());
    let status_text = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    let header = format!(
        "HTTP/1.1 {code} {status_text}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(payload.as_bytes());
    let _ = stream.flush();
}

fn route_request(
    method: &str,
    path: &str,
    query: &str,
    body: &str,
    state: &Arc<Mutex<ArenaState>>,
) -> (u16, Value) {
    match (method, path) {
        ("GET", "/status") => {
            let st = state.lock().unwrap();
            (200, build_status_json(&st))
        }
        ("GET", "/events") => {
            let st = state.lock().unwrap();
            (200, build_events_json(&st))
        }
        ("GET", p) if p.starts_with("/briefing/") => {
            let nation = &p["/briefing/".len()..];
            handle_briefing(nation, query, state)
        }
        ("GET", p) if p.starts_with("/state/") => {
            let nation = &p["/state/".len()..];
            handle_state(nation, state)
        }
        ("POST", p) if p.starts_with("/brain/") => {
            let nation = &p["/brain/".len()..];
            handle_brain(nation, body, state)
        }
        ("POST", "/dump_pulse") => {
            #[derive(Deserialize, Default)]
            struct DumpReq {
                #[serde(default)]
                pulse: u32,
                #[serde(default = "default_true")]
                mark_read: bool,
                #[serde(default = "default_true")]
                render_maps: bool,
            }
            let req: DumpReq = if body.trim().is_empty() {
                DumpReq {
                    pulse: 0,
                    mark_read: true,
                    render_maps: true,
                }
            } else {
                match serde_json::from_str(body) {
                    Ok(r) => r,
                    Err(e) => return (400, json!({ "error": format!("bad json: {e}") })),
                }
            };
            let mut st = state.lock().unwrap();
            match dump_pulse(&mut st, req.pulse, req.mark_read, req.render_maps) {
                Ok(v) => (200, v),
                Err(e) => (500, json!({ "error": e })),
            }
        }
        ("POST", "/ready_all") => {
            let mut st = state.lock().unwrap();
            let mut voted = Vec::new();
            for seat in &mut st.seats {
                let alive = seat
                    .campaign
                    .polities
                    .get(seat.polity_idx)
                    .map_or(false, |p| p.alive);
                if !alive || !seat.client.pause.paused {
                    continue;
                }
                if let Some(pid) = seat.client.my_player_id {
                    if !seat.client.pause.has_voted(pid) {
                        if seat.client.toggle_pause_vote().is_ok() {
                            voted.push(seat.name.clone());
                        }
                    }
                }
            }
            (200, json!({ "ok": true, "voted_ready": voted }))
        }
        ("POST", "/wait_pause") => {
            #[derive(Deserialize, Default)]
            struct WaitReq {
                #[serde(default)]
                after_day: f64,
                #[serde(default = "default_wait_timeout")]
                timeout_secs: f64,
            }
            let req: WaitReq = if body.trim().is_empty() {
                WaitReq {
                    after_day: -1.0,
                    timeout_secs: 120.0,
                }
            } else {
                serde_json::from_str(body).unwrap_or(WaitReq {
                    after_day: -1.0,
                    timeout_secs: 120.0,
                })
            };
            let start = Instant::now();
            let timeout = Duration::from_secs_f64(req.timeout_secs.clamp(1.0, 600.0));
            loop {
                let done = {
                    let st = state.lock().unwrap();
                    if let Some(s0) = st.seats.first() {
                        let playing = s0.client.phase() == SessionPhase::Playing && s0.client.view.is_some();
                        let game_over = s0.campaign.game_over.is_some();
                        let advanced = s0.campaign.sim_days > req.after_day + 0.25 || req.after_day < 0.0;
                        playing && (game_over || (s0.client.pause.paused && advanced))
                    } else {
                        false
                    }
                };
                if done {
                    // Brief settle so trailing TickDelta/FieldDelta packets arrive across all seats.
                    thread::sleep(Duration::from_millis(350));
                    let st = state.lock().unwrap();
                    return (200, build_status_json(&st));
                }
                if start.elapsed() >= timeout {
                    let st = state.lock().unwrap();
                    return (
                        200,
                        json!({ "timed_out": true, "status": build_status_json(&st) }),
                    );
                }
                thread::sleep(Duration::from_millis(100));
            }
        }
        ("GET", "/spectator_log") => {
            let st = state.lock().unwrap();
            let summary = build_spectator_summary(&st);
            (200, json!({ "summary": summary }))
        }
        ("GET", p) if p.starts_with("/tactical/") => {
            let nation = &p["/tactical/".len()..];
            handle_tactical(nation, query, state)
        }
        ("POST", p) if p.starts_with("/generals/") => {
            let nation = &p["/generals/".len()..];
            handle_generals(nation, body, state)
        }
        ("POST", p) if p.starts_with("/dispatch/") => {
            let nation = &p["/dispatch/".len()..];
            handle_dispatch(nation, body, state)
        }
        ("POST", p) if p.starts_with("/act/") => {
            let nation = &p["/act/".len()..];
            handle_act(nation, body, state)
        }
        _ => (404, json!({ "error": format!("unknown route {method} {path}") })),
    }
}

fn default_true() -> bool {
    true
}

fn default_wait_timeout() -> f64 {
    120.0
}

fn build_status_json(st: &ArenaState) -> Value {
    let phase = st
        .seats
        .first()
        .map(|s| format!("{:?}", s.client.phase()))
        .unwrap_or_else(|| "Unknown".into());
    let sim_days = st.seats.first().map_or(0.0, |s| s.campaign.sim_days);
    let paused = st.seats.first().map_or(true, |s| s.client.pause.paused);
    let pause_reason = st.seats.first().and_then(|s| s.client.pause.reason.clone());
    let game_over = st.seats.first().and_then(|s| s.campaign.game_over.clone());
    let winner = st
        .seats
        .first()
        .and_then(|s| s.campaign.winner)
        .and_then(|w| st.seats.first()?.campaign.polities.get(w).map(|p| p.name.clone()));
    let power_shares = st
        .seats
        .first()
        .map(|s| s.campaign.polity_power_shares())
        .unwrap_or_default();
    let (trade_shares, world_trade) = st
        .seats
        .first()
        .map(|s| s.campaign.polity_trade_shares())
        .unwrap_or_else(|| (Vec::new(), 0.0));
    let supremacy_json = st.seats.first().and_then(|s| s.campaign.supremacy).map(|cl| {
        json!({
            "polity": cl.polity,
            "name": st.seats.first().map(|s| s.campaign.polity_name(cl.polity)).unwrap_or("?"),
            "progress_days": (cl.progress_days * 10.0).round() / 10.0,
            "days_left": (cl.days_left() * 10.0).round() / 10.0,
        })
    });
    let trade_hegemony_json = st.seats.first().and_then(|s| s.campaign.trade_hegemony).map(|cl| {
        json!({
            "polity": cl.polity,
            "name": st.seats.first().map(|s| s.campaign.polity_name(cl.polity)).unwrap_or("?"),
            "progress_days": (cl.progress_days * 10.0).round() / 10.0,
            "days_left": (cl.days_left() * 10.0).round() / 10.0,
        })
    });
    let nuclear_json: Vec<Value> = st
        .seats
        .first()
        .map(|s| {
            s.campaign
                .nuclear_programs()
                .into_iter()
                .map(|(pid, frac)| {
                    json!({
                        "polity": pid,
                        "name": s.campaign.polity_name(pid),
                        "progress_pct": (frac * 1000.0).round() / 10.0,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let seats_json: Vec<Value> = st
        .seats
        .iter()
        .map(|s| {
            let p = s.campaign.polities.get(s.polity_idx);
            let alive = p.map_or(false, |x| x.alive);
            let treasury = p.map_or(0.0, |x| x.treasury);
            let net_income = p.map_or(0.0, |x| x.net_income);
            let trade_income = p.map_or(0.0, |x| x.trade_income);
            let p_share = power_shares.get(s.polity_idx).copied().unwrap_or(0.0);
            let t_share = trade_shares.get(s.polity_idx).copied().unwrap_or(0.0);
            let cities = s.campaign.cities.iter().filter(|c| c.owner == s.polity_idx).count();
            let armies = s.campaign.armies.iter().filter(|a| a.owner == s.polity_idx).count();
            let fleets = s.campaign.fleets.iter().filter(|f| f.owner == s.polity_idx).count();
            let scouts = s.campaign.scouts.iter().filter(|sc| sc.owner == s.polity_idx).count();
            let voted_ready = s
                .client
                .my_player_id
                .is_some_and(|pid| s.client.pause.has_voted(pid));
            let unread_chat = s
                .client
                .chat_log
                .iter()
                .filter(|m| m.id > s.last_seen_chat_id)
                .count();
            json!({
                "name": s.name,
                "slug": s.slug,
                "polity": s.polity_idx,
                "player_id": s.client.my_player_id.map(|p| p.0),
                "alive": alive,
                "voted_ready": voted_ready,
                "cities": cities,
                "armies": armies,
                "fleets": fleets,
                "scouts": scouts,
                "generals_assigned": s.generals.len(),
                "has_doctrine": s.default_doctrine.is_some(),
                "treasury": (treasury * 10.0).round() / 10.0,
                "net_income": (net_income * 100.0).round() / 100.0,
                "trade_income": (trade_income * 100.0).round() / 100.0,
                "power_share_pct": (p_share * 1000.0).round() / 10.0,
                "trade_share_pct": (t_share * 1000.0).round() / 10.0,
                "unread_chat": unread_chat,
                "has_view": s.client.view.is_some(),
                "disconnected": s.client.disconnected,
                "brain": s.brain_mgr.brain_info(s.polity_idx).map(|b| json!({
                    "name": b.name,
                    "rev": s.brain_rev,
                    "ticks": b.ticks,
                    "total_cmds": b.total_cmds,
                    "last_fuel_used": b.last_fuel_used,
                    "last_error": b.last_error,
                })),
            })
        })
        .collect();

    json!({
        "phase": phase,
        "sim_days": (sim_days * 10.0).round() / 10.0,
        "paused": paused,
        "pause_reason": pause_reason,
        "game_over": game_over,
        "winner": winner,
        "world_trade_gold": (world_trade * 100.0).round() / 100.0,
        "supremacy": supremacy_json,
        "trade_hegemony": trade_hegemony_json,
        "nuclear_programs": nuclear_json,
        "seats": seats_json,
    })
}

fn build_events_json(st: &ArenaState) -> Value {
    let phase = st
        .seats
        .first()
        .map(|s| format!("{:?}", s.client.phase()))
        .unwrap_or_else(|| "Unknown".into());
    let sim_days = st.seats.first().map_or(0.0, |s| s.campaign.sim_days);
    let paused = st.seats.first().map_or(true, |s| s.client.pause.paused);
    let game_over = st.seats.first().and_then(|s| s.campaign.game_over.clone());
    let winner = st
        .seats
        .first()
        .and_then(|s| s.campaign.winner)
        .and_then(|w| st.seats.first()?.campaign.polities.get(w).map(|p| p.name.clone()));
    let power_shares = st
        .seats
        .first()
        .map(|s| s.campaign.polity_power_shares())
        .unwrap_or_default();
    let (trade_shares, world_trade) = st
        .seats
        .first()
        .map(|s| s.campaign.polity_trade_shares())
        .unwrap_or_else(|| (Vec::new(), 0.0));
    let supremacy_json = st.seats.first().and_then(|s| s.campaign.supremacy).map(|cl| {
        json!({
            "polity": cl.polity,
            "name": st.seats.first().map(|s| s.campaign.polity_name(cl.polity)).unwrap_or("?"),
            "days_left": (cl.days_left() * 10.0).round() / 10.0,
        })
    });
    let trade_hegemony_json = st.seats.first().and_then(|s| s.campaign.trade_hegemony).map(|cl| {
        json!({
            "polity": cl.polity,
            "name": st.seats.first().map(|s| s.campaign.polity_name(cl.polity)).unwrap_or("?"),
            "days_left": (cl.days_left() * 10.0).round() / 10.0,
        })
    });
    let nuclear_json: Vec<Value> = st
        .seats
        .first()
        .map(|s| {
            s.campaign
                .nuclear_programs()
                .into_iter()
                .map(|(pid, frac)| {
                    json!({
                        "polity": pid,
                        "name": s.campaign.polity_name(pid),
                        "progress_pct": (frac * 1000.0).round() / 10.0,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let seats_json: Vec<Value> = st
        .seats
        .iter()
        .map(|s| {
            let c = &s.campaign;
            let me = s.polity_idx;
            let p = c.polities.get(me);
            let alive = p.map_or(false, |x| x.alive);
            let treasury = p.map_or(0.0, |x| x.treasury);
            let net_income = p.map_or(0.0, |x| x.net_income);
            let tech_idle = p.map_or(false, |x| x.tech.active.is_none());
            let active_tech = p.and_then(|x| x.tech.active).map(|t| format!("{t:?}"));
            let my_pid = s.client.my_player_id;

            let mut unread_dms = 0usize;
            let mut unread_public = 0usize;
            for m in s.client.chat_log.iter().filter(|m| m.id > s.last_seen_chat_id) {
                if Some(m.from) == my_pid {
                    continue;
                }
                match m.channel {
                    ChatChannel::Private(_) => unread_dms += 1,
                    ChatChannel::Table => unread_public += 1,
                }
            }

            let incoming_proposals = c.proposals.iter().filter(|pr| pr.to == me).count();
            let at_war_with: Vec<String> = c
                .polities
                .iter()
                .enumerate()
                .filter(|&(i, q)| i != me && q.alive && c.are_at_war(me, i))
                .map(|(_, q)| q.name.clone())
                .collect();
            let armies_in_combat = c.armies.iter().filter(|a| a.owner == me && a.in_combat).count();
            let armies_routing = c.armies.iter().filter(|a| a.owner == me && a.is_routing()).count();
            let armies_cutoff = c
                .armies
                .iter()
                .filter(|a| a.owner == me && matches!(a.supply, SupplyStatus::CutOff))
                .count();
            let fleets_in_combat = c.fleets.iter().filter(|f| f.owner == me && f.in_combat).count();
            let cities_under_siege = c.cities.iter().filter(|ci| ci.owner == me && ci.siege > 0.01).count();
            let extra_slots = c.polity_effects(me).extra_slots;
            let idle_cities = c
                .cities
                .iter()
                .filter(|ci| {
                    ci.owner == me
                        && !ci.is_under_construction()
                        && ci.building_in_progress.is_none()
                        && ci.has_free_slot(extra_slots)
                })
                .count();
            let cities = c.cities.iter().filter(|ci| ci.owner == me).count();
            let armies = c.armies.iter().filter(|a| a.owner == me).count();
            let fleets = c.fleets.iter().filter(|f| f.owner == me).count();
            let new_dispatches = s.general_dispatches.len().saturating_sub(s.last_seen_dispatch_idx);

            json!({
                "name": s.name,
                "slug": s.slug,
                "polity": me,
                "alive": alive,
                "disconnected": s.client.disconnected,
                "has_view": s.client.view.is_some(),
                "needs_opening": s.last_briefing_day < 0.0,
                "last_briefing_day": (s.last_briefing_day * 10.0).round() / 10.0,
                "days_since_briefing": if s.last_briefing_day < 0.0 { 999.0 } else { ((c.sim_days - s.last_briefing_day) * 10.0).round() / 10.0 },
                "treasury": (treasury * 10.0).round() / 10.0,
                "net_income": (net_income * 100.0).round() / 100.0,
                "power_share_pct": (power_shares.get(me).copied().unwrap_or(0.0) * 1000.0).round() / 10.0,
                "trade_share_pct": (trade_shares.get(me).copied().unwrap_or(0.0) * 1000.0).round() / 10.0,
                "unread_dms": unread_dms,
                "unread_public": unread_public,
                "incoming_proposals": incoming_proposals,
                "at_war_with": at_war_with,
                "armies_in_combat": armies_in_combat,
                "armies_routing": armies_routing,
                "armies_cutoff": armies_cutoff,
                "fleets_in_combat": fleets_in_combat,
                "cities_under_siege": cities_under_siege,
                "tech_idle": tech_idle,
                "active_tech": active_tech,
                "cities": cities,
                "idle_cities": idle_cities,
                "armies": armies,
                "fleets": fleets,
                "generals_assigned": s.generals.len(),
                "has_doctrine": s.default_doctrine.is_some(),
                "new_dispatches": new_dispatches,
                "brain_name": s.brain_mgr.brain_info(me).map(|b| b.name.clone()),
                "brain_rev": s.brain_rev,
                "brain_ticks": s.brain_mgr.brain_info(me).map_or(0, |b| b.ticks),
                "brain_error": s.brain_mgr.brain_info(me).and_then(|b| b.last_error.clone()),
            })
        })
        .collect();

    json!({
        "phase": phase,
        "sim_days": (sim_days * 10.0).round() / 10.0,
        "paused": paused,
        "game_over": game_over,
        "winner": winner,
        "world_trade_gold": (world_trade * 100.0).round() / 100.0,
        "supremacy": supremacy_json,
        "trade_hegemony": trade_hegemony_json,
        "nuclear_programs": nuclear_json,
        "seats": seats_json,
    })
}

fn handle_state(nation_key: &str, state: &Arc<Mutex<ArenaState>>) -> (u16, Value) {
    let st = state.lock().unwrap();
    let Some(seat) = st
        .seats
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(nation_key) || s.slug.eq_ignore_ascii_case(nation_key))
    else {
        return (404, json!({ "error": format!("unknown nation {nation_key:?}") }));
    };
    let obs = build_observation(
        &seat.campaign,
        &st.world,
        &seat.client.host_snapshot,
        seat.polity_idx,
    );
    let brain_info = seat.brain_mgr.brain_info(seat.polity_idx).map(|b| {
        json!({
            "active": true,
            "name": b.name,
            "rev": seat.brain_rev,
            "wasm_bytes": b.wasm_bytes,
            "ticks": b.ticks,
            "total_cmds": b.total_cmds,
            "last_fuel_used": b.last_fuel_used,
            "cadence_days": seat.brain_cadence_days,
            "last_logs": b.last_logs,
            "last_error": b.last_error,
            "recent_results": seat.brain_recent_results,
            "has_source": seat.brain_source.is_some(),
        })
    });
    (
        200,
        json!({
            "nation": seat.name,
            "slug": seat.slug,
            "polity": seat.polity_idx,
            "sim_days": (seat.campaign.sim_days * 10.0).round() / 10.0,
            "paused": seat.client.pause.paused,
            "game_over": seat.campaign.game_over,
            "brain": brain_info.unwrap_or_else(|| json!({ "active": false, "rev": seat.brain_rev })),
            "observation": obs,
        }),
    )
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn handle_brain(nation_key: &str, body: &str, state: &Arc<Mutex<ArenaState>>) -> (u16, Value) {
    #[derive(Deserialize)]
    struct BrainSwapReq {
        #[serde(default)]
        disable: bool,
        #[serde(default)]
        personality: Option<String>,
        #[serde(default)]
        rust_source: Option<String>,
        #[serde(default)]
        wasm_base64: Option<String>,
        #[serde(default)]
        cadence_days: Option<f64>,
    }

    let req: BrainSwapReq = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(e) => return (400, json!({ "ok": false, "stage": "parse", "error": format!("bad json: {e}") })),
    };

    // Quick nation existence check before spending time compiling.
    let seat_idx = {
        let st = state.lock().unwrap();
        match st
            .seats
            .iter()
            .position(|s| s.name.eq_ignore_ascii_case(nation_key) || s.slug.eq_ignore_ascii_case(nation_key))
        {
            Some(i) => i,
            None => return (404, json!({ "ok": false, "error": format!("unknown nation {nation_key:?}") })),
        }
    };

    if req.disable {
        let mut st = state.lock().unwrap();
        let seat = &mut st.seats[seat_idx];
        seat.brain_mgr.remove_brain(seat.polity_idx);
        seat.brain_source = None;
        eprintln!("[nf-arena] {} disabled WASM brain", seat.name);
        return (200, json!({ "ok": true, "disabled": true, "nation": seat.name }));
    }

    // Compile or load WASM bytes OUTSIDE the mutex so `rustc` never stalls the polling loop.
    let (wasm_bytes, saved_source): (Vec<u8>, Option<String>) = if let Some(src) = req.rust_source {
        let sdk = default_sdk_path();
        match compile_rust_brain(&src, &sdk) {
            Ok(bytes) => (bytes, Some(src)),
            Err(e) => {
                return (
                    400,
                    json!({
                        "ok": false,
                        "stage": "compile",
                        "error": e,
                    }),
                );
            }
        }
    } else if let Some(b64) = req.wasm_base64 {
        match decode_base64(&b64) {
            Ok(bytes) => (bytes, None),
            Err(e) => {
                return (
                    400,
                    json!({ "ok": false, "stage": "decode", "error": e }),
                );
            }
        }
    } else if let Some(pers) = req.personality {
        let Some(path) = find_brain_wasm(&pers) else {
            return (
                404,
                json!({
                    "ok": false,
                    "stage": "load",
                    "error": format!("unknown personality {pers:?} (expected napoleon, nelson, bismarck, or .wasm path)")
                }),
            );
        };
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                return (
                    500,
                    json!({ "ok": false, "stage": "load", "error": format!("read {}: {e}", path.display()) }),
                );
            }
        };
        // Also attach matching brains/<stem>.rs source if present so coder agents can inspect/evolve it.
        let stem = pers.trim().trim_end_matches(".wasm");
        let rs_src = [
            PathBuf::from(format!("brains/{stem}.rs")),
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("brains/{stem}.rs")),
        ]
        .into_iter()
        .find_map(|p| fs::read_to_string(p).ok());
        (bytes, rs_src)
    } else {
        return (
            400,
            json!({
                "ok": false,
                "stage": "parse",
                "error": "specify one of 'rust_source', 'wasm_base64', 'personality', or 'disable': true"
            }),
        );
    };

    // Dry-run validate against live fog-honest state and atomically hot-swap.
    let mut st = state.lock().unwrap();
    let ArenaState { world, seats, .. } = &mut *st;
    let seat = &mut seats[seat_idx];
    match seat.brain_mgr.swap_brain(
        seat.polity_idx,
        wasm_bytes,
        &seat.campaign,
        world,
        &seat.client.host_snapshot,
    ) {
        Ok(rep) => {
            seat.brain_rev += 1;
            seat.brain_source = saved_source;
            if let Some(cad) = req.cadence_days {
                seat.brain_cadence_days = cad.clamp(1.0, 15.0);
            }
            // Schedule an immediate first tick once unpaused.
            seat.last_brain_tick_day = seat.campaign.sim_days - seat.brain_cadence_days;
            eprintln!(
                "[nf-arena] {} hot-swapped brain rev {} '{}' ({} B, {} fuel, {} dry-run cmds)",
                seat.name, seat.brain_rev, rep.brain_name, rep.wasm_bytes_len, rep.dry_run_fuel, rep.dry_run_cmds
            );
            (
                200,
                json!({
                    "ok": true,
                    "nation": seat.name,
                    "rev": seat.brain_rev,
                    "cadence_days": seat.brain_cadence_days,
                    "report": rep,
                }),
            )
        }
        Err(e) => (
            400,
            json!({
                "ok": false,
                "stage": "dry_run",
                "error": e,
            }),
        ),
    }
}

fn handle_briefing(nation_key: &str, query: &str, state: &Arc<Mutex<ArenaState>>) -> (u16, Value) {
    let mut mark_read = true;
    let mut render_map = true;
    for pair in query.split('&').filter(|s| !s.is_empty()) {
        let mut it = pair.splitn(2, '=');
        let k = it.next().unwrap_or("");
        let v = it.next().unwrap_or("1");
        let b = v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes");
        match k {
            "mark_read" => mark_read = b,
            "render_map" => render_map = b,
            _ => {}
        }
    }

    let mut st = state.lock().unwrap();
    let Some(idx) = st
        .seats
        .iter()
        .position(|s| s.name.eq_ignore_ascii_case(nation_key) || s.slug.eq_ignore_ascii_case(nation_key))
    else {
        return (404, json!({ "error": format!("unknown nation {nation_key:?}") }));
    };

    let live_dir = st.out_dir.join("live");
    let _ = fs::create_dir_all(&live_dir);
    let abs_dir = fs::canonicalize(&live_dir).unwrap_or(live_dir);

    let ArenaState {
        world,
        theater,
        seats,
        ..
    } = &mut *st;
    let seat = &mut seats[idx];
    let alive = seat.campaign.polities.get(seat.polity_idx).map_or(false, |p| p.alive);
    let sim_days = seat.campaign.sim_days;
    let paused = seat.client.pause.paused;
    let game_over = seat.campaign.game_over.clone();
    let briefing = render_briefing(seat, world);

    let map_path = if render_map && alive {
        let mp = abs_dir.join(format!("{}_map.png", seat.slug));
        if render_tactical_map_png(
            &mp,
            world,
            theater,
            &seat.campaign,
            &seat.client.host_snapshot,
            seat.polity_idx,
        )
        .is_ok()
        {
            Some(mp.to_string_lossy().to_string())
        } else {
            None
        }
    } else {
        None
    };

    if mark_read {
        if let Some(last_m) = seat.client.chat_log.last() {
            seat.last_seen_chat_id = seat.last_seen_chat_id.max(last_m.id);
        }
        seat.last_seen_log_seq = seat.last_seen_log_seq.max(seat.campaign.log_seq());
        seat.last_seen_dispatch_idx = seat.general_dispatches.len();
        seat.last_briefing_day = sim_days;
    }

    (
        200,
        json!({
            "nation": seat.name,
            "slug": seat.slug,
            "sim_days": (sim_days * 10.0).round() / 10.0,
            "paused": paused,
            "alive": alive,
            "game_over": game_over,
            "briefing": briefing,
            "map_path": map_path,
        }),
    )
}

// ---------------------------------------------------------------------------
// Action parsing & submission (`POST /act/<nation>`)
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct ActPayload {
    #[serde(default)]
    chat: Vec<ChatIntent>,
    #[serde(default)]
    commands: Vec<Value>,
    #[serde(default)]
    generals: Vec<GeneralAssignReq>,
    #[serde(default)]
    doctrine: Option<String>,
    #[serde(default)]
    ready: bool,
}

fn apply_general_assignment(seat: &mut AgentSeat, req: &GeneralAssignReq) -> Result<String, String> {
    let (kind, id) = if let Some(aid) = req.army_id {
        ("army".to_string(), aid)
    } else if let Some(fid) = req.fleet_id {
        ("fleet".to_string(), fid)
    } else {
        let uk = req
            .unit_kind
            .as_deref()
            .unwrap_or("army")
            .trim()
            .to_ascii_lowercase();
        let norm = match uk.as_str() {
            "army" | "a" => "army".to_string(),
            "fleet" | "f" => "fleet".to_string(),
            other => return Err(format!("assign_general: unsupported unit_kind {other:?} (army|fleet)")),
        };
        let uid = req
            .unit_id
            .ok_or_else(|| "assign_general: missing unit_id / army_id / fleet_id".to_string())?;
        (norm, uid)
    };

    let exists = match kind.as_str() {
        "army" => seat
            .campaign
            .armies
            .iter()
            .any(|a| a.owner == seat.polity_idx && a.id == id),
        "fleet" => seat
            .campaign
            .fleets
            .iter()
            .any(|f| f.owner == seat.polity_idx && f.id == id),
        _ => false,
    };
    if !exists {
        return Err(format!("assign_general: you do not own {kind} #{id}"));
    }

    let key = (kind.clone(), id);
    let prev = seat.generals.get(&key).cloned();
    let autonomy_raw = req
        .autonomy
        .as_deref()
        .or_else(|| prev.as_ref().map(|p| p.autonomy.as_str()))
        .unwrap_or("active")
        .trim()
        .to_ascii_lowercase();
    let autonomy = match autonomy_raw.as_str() {
        "active" | "full" | "aggressive" => "active".to_string(),
        "reactive" | "defensive" | "cautious" => "reactive".to_string(),
        "off" | "none" | "disabled" => "off".to_string(),
        other => return Err(format!("assign_general: unknown autonomy {other:?} (active|reactive|off)")),
    };
    let default_name = if kind == "fleet" {
        format!("Admiral #{id}")
    } else {
        format!("General #{id}")
    };
    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| prev.as_ref().map(|p| p.name.clone()))
        .unwrap_or(default_name);
    let intent = req
        .intent
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| prev.as_ref().map(|p| p.intent.clone()))
        .or_else(|| seat.default_doctrine.clone())
        .unwrap_or_else(|| "Follow standing orders, protect supply lines, and exploit local tactical advantage.".to_string());

    let msg = format!(
        "Assigned {} ({}) to {} #{}: {}",
        name,
        autonomy,
        kind,
        id,
        intent.chars().take(80).collect::<String>()
    );
    seat.generals.insert(
        key,
        GeneralDirective {
            unit_kind: kind,
            unit_id: id,
            name,
            intent,
            autonomy,
        },
    );
    Ok(msg)
}

#[derive(Deserialize)]
struct ChatIntent {
    to: Value,
    text: String,
}

#[derive(Serialize)]
struct CmdOutcome {
    cmd: String,
    ok: bool,
    message: String,
}

fn handle_act(nation_key: &str, body: &str, state: &Arc<Mutex<ArenaState>>) -> (u16, Value) {
    let payload: ActPayload = match serde_json::from_str(body) {
        Ok(p) => p,
        Err(e) => return (400, json!({ "error": format!("invalid act JSON: {e}") })),
    };

    let mut sent_seqs: Vec<(u32, String)> = Vec::new();
    let mut immediate_outcomes: Vec<CmdOutcome> = Vec::new();
    let mut chat_sent = 0usize;
    let mut chat_errors: Vec<String> = Vec::new();
    let seat_idx: usize;

    {
        let mut st = state.lock().unwrap();
        let Some(idx) = st
            .seats
            .iter()
            .position(|s| s.name.eq_ignore_ascii_case(nation_key) || s.slug.eq_ignore_ascii_case(nation_key))
        else {
            return (404, json!({ "error": format!("unknown nation {nation_key:?}") }));
        };
        seat_idx = idx;

        // Build lobby player lookup from this seat's own lobby view.
        let lobby_players: Vec<(PlayerId, String)> = st.seats[idx]
            .client
            .lobby
            .as_ref()
            .map(|l| l.players.iter().map(|p| (p.player_id, p.name.clone())).collect())
            .unwrap_or_default();
        let my_pid = st.seats[idx].client.my_player_id;

        // 1. Send chat / DM messages.
        for msg in payload.chat {
            let trimmed = msg.text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let channel = resolve_chat_channel(&msg.to, my_pid, &lobby_players);
            match channel {
                Ok(ch) => {
                    if let Err(e) = st.seats[idx].client.send_chat(ch, trimmed.to_string()) {
                        chat_errors.push(e);
                    } else {
                        chat_sent += 1;
                    }
                }
                Err(e) => chat_errors.push(e),
            }
        }

        // 2. Apply national doctrine & general directives if supplied.
        let seat = &mut st.seats[idx];
        if let Some(doc) = payload.doctrine.as_deref().map(str::trim) {
            if doc.is_empty() {
                seat.default_doctrine = None;
                immediate_outcomes.push(CmdOutcome {
                    cmd: "doctrine".into(),
                    ok: true,
                    message: "Cleared national tactical doctrine".into(),
                });
            } else {
                seat.default_doctrine = Some(doc.to_string());
                immediate_outcomes.push(CmdOutcome {
                    cmd: "doctrine".into(),
                    ok: true,
                    message: format!("Updated national doctrine ({} chars)", doc.len()),
                });
            }
        }
        for g in &payload.generals {
            match apply_general_assignment(seat, g) {
                Ok(msg) => immediate_outcomes.push(CmdOutcome {
                    cmd: "assign_general".into(),
                    ok: true,
                    message: msg,
                }),
                Err(e) => immediate_outcomes.push(CmdOutcome {
                    cmd: "assign_general".into(),
                    ok: false,
                    message: e,
                }),
            }
        }

        // 3. Translate & send commands.
        for raw_cmd in &payload.commands {
            let label = raw_cmd
                .get("cmd")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            if label.eq_ignore_ascii_case("assign_general") {
                match serde_json::from_value::<GeneralAssignReq>(raw_cmd.clone()) {
                    Ok(g) => match apply_general_assignment(seat, &g) {
                        Ok(msg) => immediate_outcomes.push(CmdOutcome {
                            cmd: label,
                            ok: true,
                            message: msg,
                        }),
                        Err(e) => immediate_outcomes.push(CmdOutcome {
                            cmd: label,
                            ok: false,
                            message: e,
                        }),
                    },
                    Err(e) => immediate_outcomes.push(CmdOutcome {
                        cmd: label,
                        ok: false,
                        message: format!("assign_general: bad args: {e}"),
                    }),
                }
                continue;
            }
            if label.eq_ignore_ascii_case("set_doctrine") {
                if let Some(doc) = raw_cmd.get("doctrine").or_else(|| raw_cmd.get("text")).and_then(|v| v.as_str()) {
                    let t = doc.trim();
                    seat.default_doctrine = if t.is_empty() { None } else { Some(t.to_string()) };
                    immediate_outcomes.push(CmdOutcome {
                        cmd: label,
                        ok: true,
                        message: "Updated national tactical doctrine".into(),
                    });
                } else {
                    immediate_outcomes.push(CmdOutcome {
                        cmd: label,
                        ok: false,
                        message: "set_doctrine: missing 'doctrine' string".into(),
                    });
                }
                continue;
            }
            match parse_command_action(raw_cmd, &seat.campaign, seat.polity_idx) {
                Ok(action) => match seat.client.send_command(action) {
                    Ok(seq) => sent_seqs.push((seq, label)),
                    Err(e) => immediate_outcomes.push(CmdOutcome {
                        cmd: label,
                        ok: false,
                        message: format!("send failed: {e}"),
                    }),
                },
                Err(e) => immediate_outcomes.push(CmdOutcome {
                    cmd: label,
                    ok: false,
                    message: e,
                }),
            }
        }
    }

    // Wait up to 2.0s for host CommandResult acks for every sent command.
    if !sent_seqs.is_empty() {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let all_done = {
                let st = state.lock().unwrap();
                let res_map = &st.seats[seat_idx].cmd_results;
                sent_seqs.iter().all(|(seq, _)| res_map.contains_key(seq))
            };
            if all_done {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
    }

    let mut ready_voted = false;
    let mut final_outcomes = immediate_outcomes;
    {
        let mut st = state.lock().unwrap();
        let seat = &mut st.seats[seat_idx];
        for (seq, label) in sent_seqs {
            match seat.cmd_results.remove(&seq) {
                Some(Ok(ack)) => final_outcomes.push(CmdOutcome {
                    cmd: label,
                    ok: true,
                    message: ack.message,
                }),
                Some(Err(e)) => final_outcomes.push(CmdOutcome {
                    cmd: label,
                    ok: false,
                    message: e,
                }),
                None => final_outcomes.push(CmdOutcome {
                    cmd: label,
                    ok: false,
                    message: "timed out waiting for host ack".into(),
                }),
            }
        }
        seat.last_action_feedback = final_outcomes
            .iter()
            .map(|o| format!("[{}] {}: {}", if o.ok { "OK" } else { "ERR" }, o.cmd, o.message))
            .collect();

        if payload.ready && seat.client.pause.paused {
            if let Some(pid) = seat.client.my_player_id {
                if !seat.client.pause.has_voted(pid) {
                    if seat.client.toggle_pause_vote().is_ok() {
                        ready_voted = true;
                    }
                } else {
                    ready_voted = true;
                }
            }
        }
    }

    (
        200,
        json!({
            "ok": true,
            "chat_sent": chat_sent,
            "chat_errors": chat_errors,
            "results": final_outcomes,
            "ready_voted": ready_voted,
        }),
    )
}

// ---------------------------------------------------------------------------
// Live Field Generals: directives, fog-honest tactical menu, dispatches
// ---------------------------------------------------------------------------

fn handle_generals(nation_key: &str, body: &str, state: &Arc<Mutex<ArenaState>>) -> (u16, Value) {
    #[derive(Deserialize, Default)]
    struct GeneralsPayload {
        #[serde(default)]
        doctrine: Option<String>,
        #[serde(default)]
        generals: Vec<GeneralAssignReq>,
    }
    let payload: GeneralsPayload = match serde_json::from_str(body) {
        Ok(p) => p,
        Err(e) => return (400, json!({ "error": format!("invalid generals JSON: {e}") })),
    };
    let mut st = state.lock().unwrap();
    let Some(idx) = st
        .seats
        .iter()
        .position(|s| s.name.eq_ignore_ascii_case(nation_key) || s.slug.eq_ignore_ascii_case(nation_key))
    else {
        return (404, json!({ "error": format!("unknown nation {nation_key:?}") }));
    };
    let seat = &mut st.seats[idx];
    let mut outcomes = Vec::new();
    if let Some(doc) = payload.doctrine.as_deref().map(str::trim) {
        seat.default_doctrine = if doc.is_empty() { None } else { Some(doc.to_string()) };
        outcomes.push(CmdOutcome {
            cmd: "doctrine".into(),
            ok: true,
            message: if seat.default_doctrine.is_some() {
                "Updated national tactical doctrine".into()
            } else {
                "Cleared national tactical doctrine".into()
            },
        });
    }
    for g in &payload.generals {
        match apply_general_assignment(seat, g) {
            Ok(msg) => outcomes.push(CmdOutcome {
                cmd: "assign_general".into(),
                ok: true,
                message: msg,
            }),
            Err(e) => outcomes.push(CmdOutcome {
                cmd: "assign_general".into(),
                ok: false,
                message: e,
            }),
        }
    }
    let active: Vec<&GeneralDirective> = seat.generals.values().collect();
    (
        200,
        json!({
            "ok": true,
            "doctrine": seat.default_doctrine,
            "generals": active,
            "results": outcomes,
        }),
    )
}

fn handle_dispatch(nation_key: &str, body: &str, state: &Arc<Mutex<ArenaState>>) -> (u16, Value) {
    #[derive(Deserialize)]
    struct DispatchReq {
        unit_kind: String,
        unit_id: u32,
        general_name: String,
        chosen: String,
        description: String,
        #[serde(default)]
        confidence: f64,
        #[serde(default = "default_true")]
        ok: bool,
        #[serde(default)]
        note: String,
    }
    let req: DispatchReq = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(e) => return (400, json!({ "error": format!("invalid dispatch JSON: {e}") })),
    };
    let mut st = state.lock().unwrap();
    let Some(idx) = st
        .seats
        .iter()
        .position(|s| s.name.eq_ignore_ascii_case(nation_key) || s.slug.eq_ignore_ascii_case(nation_key))
    else {
        return (404, json!({ "error": format!("unknown nation {nation_key:?}") }));
    };
    let sim_days = st.seats[idx].campaign.sim_days;
    let nation = st.seats[idx].name.clone();
    let entry = GeneralDispatch {
        sim_days,
        nation,
        unit_kind: req.unit_kind,
        unit_id: req.unit_id,
        general_name: req.general_name,
        chosen: req.chosen,
        description: req.description,
        confidence: req.confidence,
        ok: req.ok,
        note: req.note,
    };
    st.seats[idx].general_dispatches.push(entry.clone());
    st.spectator_dispatches.push(entry);
    (200, json!({ "ok": true }))
}

fn bearing_deg(lat1: f32, lon1: f32, lat2: f32, lon2: f32) -> f32 {
    let dlon = lon2 - lon1;
    let y = dlon.sin() * lat2.cos();
    let x = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos();
    let deg = y.atan2(x).to_degrees();
    (deg + 360.0) % 360.0
}

fn compass_dir(deg: f32) -> &'static str {
    const DIRS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    let idx = (((deg + 22.5) % 360.0) / 45.0) as usize;
    DIRS[idx.min(7)]
}

fn offset_latlon(lat: f32, lon: f32, bearing_rad: f32, dist_km: f32) -> (f32, f32) {
    let ang = dist_km / 6371.0;
    let sin_lat2 = (lat.sin() * ang.cos() + lat.cos() * ang.sin() * bearing_rad.cos()).clamp(-1.0, 1.0);
    let lat2 = sin_lat2.asin();
    let lon2 = lon
        + (bearing_rad.sin() * ang.sin() * lat.cos())
            .atan2(ang.cos() - lat.sin() * sin_lat2);
    (lat2, lon2)
}

/// Compute a genuine 2-leg curved flanking / siege-envelopment route onto the clear river bank
/// inside firing & capture range (`22..=29 km`) at `115..=160 deg` from the pinning axis.
/// Returns `(optional_outer_swing_pt, final_attack_pt)`.
fn find_curved_flank_route(
    world: &ContinuumWorld,
    era: Era,
    army_lcomp: u32,
    pin_lat: f32,
    pin_lon: f32,
    tgt_lat: f32,
    tgt_lon: f32,
    engage_km: f32,
    sign: f32,
) -> Option<(Option<(f32, f32)>, (f32, f32))> {
    let pin_brg = bearing_deg(tgt_lat, tgt_lon, pin_lat, pin_lon).to_radians();
    let attack_dist = (engage_km * 0.70).clamp(22.0, 29.0);
    let same_lc = |la: f32, lo: f32| -> bool {
        if !world.is_land(la, lo, era) {
            return false;
        }
        if army_lcomp == 0 {
            return true;
        }
        let (x, y) = world.latlon_to_px(la, lo);
        let tc = world.land_component(x, y, era);
        tc != 0 && tc == army_lcomp
    };

    // Pass 1: strictly require clear river bank (`!has_river_crossing_at_least`) so we avoid
    // fording penalties and count toward siege encirclement. Pass 2: fallback without river filter.
    let mut final_pt: Option<(f32, f32)> = None;
    for require_clear_bank in [true, false] {
        for &(angle_deg, dist_km) in &[
            (150.0f32, attack_dist),
            (130.0, attack_dist),
            (165.0, attack_dist),
            (112.0, attack_dist),
            (140.0, 22.0),
        ] {
            let att_brg = pin_brg + sign * angle_deg.to_radians();
            let (la, lo) = offset_latlon(tgt_lat, tgt_lon, att_brg, dist_km);
            if !same_lc(la, lo) {
                continue;
            }
            if require_clear_bank && world.has_river_crossing_at_least((la, lo), (tgt_lat, tgt_lon), 1) {
                continue;
            }
            final_pt = Some((la, lo));
            break;
        }
        if final_pt.is_some() {
            break;
        }
    }
    let att_pt = final_pt?;

    // Outer swing point (~80km off-axis) so the flanking corps curves wide outside enemy fire
    // before closing in on Leg 2 (`append: true`).
    let mut swing_pt: Option<(f32, f32)> = None;
    for &(angle_deg, dist_km) in &[(82.0f32, 82.0f32), (95.0, 78.0), (68.0, 75.0)] {
        let sw_brg = pin_brg + sign * angle_deg.to_radians();
        let (sla, slo) = offset_latlon(tgt_lat, tgt_lon, sw_brg, dist_km);
        if same_lc(sla, slo) {
            swing_pt = Some((sla, slo));
            break;
        }
    }
    Some((swing_pt, att_pt))
}

fn query_has_flag(query: &str, key: &str) -> bool {
    query.split('&').any(|pair| {
        let (k, v) = pair.split_once('=').unwrap_or((pair, "1"));
        k == key && (v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

fn handle_tactical(nation_key: &str, query: &str, state: &Arc<Mutex<ArenaState>>) -> (u16, Value) {
    let render_map = query_has_flag(query, "render_map");
    let include_all = query_has_flag(query, "include_all");

    let st = state.lock().unwrap();
    let Some(seat) = st
        .seats
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(nation_key) || s.slug.eq_ignore_ascii_case(nation_key))
    else {
        return (404, json!({ "error": format!("unknown nation {nation_key:?}") }));
    };

    let c = &seat.campaign;
    let me = seat.polity_idx;
    let p = &c.polities[me];
    let alive = p.alive;

    let map_path = if render_map && alive {
        let live_dir = st.out_dir.join("live");
        let _ = fs::create_dir_all(&live_dir);
        let mp = live_dir.join(format!("{}_tactical.png", seat.slug));
        if render_tactical_map_png(
            &mp,
            &st.world,
            &st.theater,
            c,
            &seat.client.host_snapshot,
            me,
        )
        .is_ok()
        {
            fs::canonicalize(&mp)
                .unwrap_or(mp)
                .to_string_lossy()
                .to_string()
                .into()
        } else {
            None
        }
    } else {
        None::<String>
    };

    if !alive {
        return (
            200,
            json!({
                "nation": seat.name,
                "slug": seat.slug,
                "alive": false,
                "sim_days": (c.sim_days * 10.0).round() / 10.0,
                "paused": seat.client.pause.paused,
                "game_over": c.game_over,
                "units": [],
            }),
        );
    }

    let at_war_polities: HashSet<usize> = c
        .polities
        .iter()
        .enumerate()
        .filter(|&(i, other)| i != me && other.alive && c.relations[me][i].state == DipState::War)
        .map(|(i, _)| i)
        .collect();
    let at_war_names: Vec<String> = at_war_polities.iter().map(|&i| c.polity_name(i).to_string()).collect();
    let ally_names: Vec<String> = c
        .polities
        .iter()
        .enumerate()
        .filter(|&(i, other)| i != me && other.alive && c.relations[me][i].state == DipState::Alliance)
        .map(|(_, other)| other.name.clone())
        .collect();

    let mut units_json: Vec<Value> = Vec::new();
    let mut skipped_cooldown = 0usize;

    // --- Ready Armies ---
    for a in c.armies.iter().filter(|a| a.owner == me) {
        if a.is_routing() || a.is_mustering() {
            continue;
        }
        let directive = seat.generals.get(&("army".to_string(), a.id));
        let (gen_name, autonomy, intent) = if let Some(d) = directive {
            if d.autonomy == "off" {
                continue;
            }
            (d.name.clone(), d.autonomy.clone(), d.intent.clone())
        } else if let Some(doc) = &seat.default_doctrine {
            (format!("Field Cmdr A#{}", a.id), "reactive".to_string(), doc.clone())
        } else if include_all {
            (
                format!("Field Cmdr A#{}", a.id),
                "reactive".to_string(),
                "Defend friendly territory, preserve army cohesion, and engage isolated hostile forces at favorable odds.".to_string(),
            )
        } else {
            continue;
        };

        if a.order_cooldown > 0.05 {
            skipped_cooldown += 1;
            continue;
        }

        let is_active = autonomy == "active";
        let max_pursue_km = if is_active { 650.0 } else { 260.0 };

        // Current order summary
        let current_order = if let Some(pt) = a.pursue {
            format!("Pursuing {:?} ({:?})", pt, a.posture)
        } else if let Some((km, days)) = c.estimate_route_days(&st.world, PursuitTarget::Army(a.id)) {
            let dest_desc = a.waypoints.last().map_or_else(String::new, |w| {
                let near_city = c
                    .cities
                    .iter()
                    .min_by(|x, y| {
                        great_circle_km(w.0, w.1, x.lat, x.lon)
                            .total_cmp(&great_circle_km(w.0, w.1, y.lat, y.lon))
                    })
                    .filter(|ci| great_circle_km(w.0, w.1, ci.lat, ci.lon) < 55.0)
                    .map(|ci| ci.name.clone())
                    .unwrap_or_else(|| format!("({:.1}N,{:.1}E)", w.0.to_degrees(), w.1.to_degrees()));
                format!(" toward {near_city}")
            });
            format!("Marching{dest_desc} ({km:.0}km / ~{days:.1}d left, {:?})", a.posture)
        } else {
            let near_city = c
                .cities
                .iter()
                .min_by(|x, y| {
                    great_circle_km(a.lat, a.lon, x.lat, x.lon)
                        .total_cmp(&great_circle_km(a.lat, a.lon, y.lat, y.lon))
                })
                .filter(|ci| great_circle_km(a.lat, a.lon, ci.lat, ci.lon) < 60.0)
                .map(|ci| format!(" near {} ({})", ci.name, c.polity_name(ci.owner)))
                .unwrap_or_default();
            format!("Stationary{near_city} (ent={:.0}%, {:?})", a.entrenchment * 100.0, a.posture)
        };

        // Gather fog-honest nearby situation
        let mut hostile_armies: Vec<(&natural_frontiers::campaign::Army, f32, &'static str)> = c
            .armies
            .iter()
            .filter(|e| e.owner != me && at_war_polities.contains(&e.owner))
            .map(|e| {
                let d = great_circle_km(a.lat, a.lon, e.lat, e.lon);
                let dir = compass_dir(bearing_deg(a.lat, a.lon, e.lat, e.lon));
                (e, d, dir)
            })
            .filter(|(_, d, _)| *d <= 800.0)
            .collect();
        hostile_armies.sort_by(|x, y| x.1.total_cmp(&y.1));

        let mut friendly_armies: Vec<(&natural_frontiers::campaign::Army, f32, &'static str)> = c
            .armies
            .iter()
            .filter(|f| f.owner == me && f.id != a.id)
            .map(|f| {
                let d = great_circle_km(a.lat, a.lon, f.lat, f.lon);
                let dir = compass_dir(bearing_deg(a.lat, a.lon, f.lat, f.lon));
                (f, d, dir)
            })
            .filter(|(_, d, _)| *d <= 600.0)
            .collect();
        friendly_armies.sort_by(|x, y| x.1.total_cmp(&y.1));

        let mut own_cities: Vec<(&natural_frontiers::campaign::City, f32, &'static str, bool)> = c
            .cities
            .iter()
            .filter(|ci| ci.owner == me)
            .map(|ci| {
                let d = great_circle_km(a.lat, a.lon, ci.lat, ci.lon);
                let dir = compass_dir(bearing_deg(a.lat, a.lon, ci.lat, ci.lon));
                let threatened = ci.siege > 0.05
                    || hostile_armies
                        .iter()
                        .any(|(e, _, _)| great_circle_km(ci.lat, ci.lon, e.lat, e.lon) < 230.0);
                (ci, d, dir, threatened)
            })
            .collect();
        own_cities.sort_by(|x, y| x.1.total_cmp(&y.1));

        let mut enemy_cities: Vec<(&natural_frontiers::campaign::City, f32, &'static str)> = c
            .cities
            .iter()
            .filter(|ci| at_war_polities.contains(&ci.owner))
            .map(|ci| {
                let d = great_circle_km(a.lat, a.lon, ci.lat, ci.lon);
                let dir = compass_dir(bearing_deg(a.lat, a.lon, ci.lat, ci.lon));
                (ci, d, dir)
            })
            .filter(|(_, d, _)| *d <= 650.0)
            .collect();
        enemy_cities.sort_by(|x, y| x.1.total_cmp(&y.1));

        // Build concise local situation text
        let mut sit_lines: Vec<String> = Vec::new();
        for (e, d, dir) in hostile_armies.iter().take(4) {
            let flags = format!(
                "{}{}{}",
                if e.in_combat { " IN_COMBAT" } else { "" },
                if e.embarked { " EMBARKED" } else { "" },
                if e.is_routing() { " ROUTING" } else { "" }
            );
            sit_lines.push(format!(
                "Hostile A#{} [{} {}] {d:.0}km {dir}: ~{}, mor={:.0}%{flags}",
                e.id,
                c.polity_name(e.owner),
                e.name,
                fmt_men(e.men_k),
                e.morale * 100.0
            ));
        }
        for (f, d, dir) in friendly_armies.iter().take(3) {
            let comb = if f.in_combat { " IN_COMBAT" } else { "" };
            sit_lines.push(format!(
                "Friendly A#{} [{}] {d:.0}km {dir}: {}, mor={:.0}%{comb}",
                f.id,
                f.name,
                fmt_men(f.men_k),
                f.morale * 100.0
            ));
        }
        for (ci, d, dir, threatened) in own_cities.iter().take(3) {
            let tag = if ci.siege > 0.05 {
                format!(" UNDER_SIEGE({:.0}%)", ci.siege * 100.0)
            } else if *threatened {
                " THREATENED".to_string()
            } else {
                String::new()
            };
            sit_lines.push(format!("Own city {} {d:.0}km {dir}{tag}", ci.name));
        }
        for (ci, d, dir) in enemy_cities.iter().take(3) {
            let siege = if ci.siege > 0.05 {
                format!(" SIEGE({:.0}%)", ci.siege * 100.0)
            } else {
                String::new()
            };
            sit_lines.push(format!(
                "Enemy city {} [{}] {d:.0}km {dir}{siege}",
                ci.name,
                c.polity_name(ci.owner)
            ));
        }
        if sit_lines.is_empty() {
            sit_lines.push("No hostile armies or enemy cities spotted within 650km.".into());
        }

        // Build guaranteed-legal candidate menu (capped at 7 distinct options)
        let mut candidates: Vec<Value> = Vec::new();
        let mut used_keys: HashSet<String> = HashSet::new();
        let mut push_cand = |key: String, desc: String, cmds: Vec<Value>| {
            if candidates.len() < 7 && used_keys.insert(key.clone()) {
                candidates.push(json!({
                    "key": key,
                    "description": desc,
                    "commands": cmds,
                }));
            }
        };

        // 1. Always: keep_order
        push_cand(
            "keep_order".into(),
            format!("Keep current order: {current_order}"),
            vec![],
        );

        // 2. Hold / dig in right here (if currently moving or in Engage posture)
        let is_moving = !a.waypoints.is_empty() || a.pursue.is_some();
        if is_moving {
            push_cand(
                "halt_and_hold".into(),
                "Halt immediately, set posture to Hold, and entrench at current position".into(),
                vec![
                    json!({"cmd": "halt", "unit_kind": "army", "unit_id": a.id}),
                    json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "hold"}),
                ],
            );
        } else if a.posture == UnitPosture::Engage {
            push_cand(
                "switch_hold".into(),
                "Switch posture to Hold to dig in and preserve defensive entrenchment".into(),
                vec![json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "hold"})],
            );
        } else if !hostile_armies.is_empty() && hostile_armies[0].1 <= 260.0 {
            push_cand(
                "switch_engage".into(),
                "Switch posture to Engage to auto-intercept hostile armies entering sector".into(),
                vec![json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "engage"})],
            );
        }

        let (ax, ay) = st.world.latlon_to_px(a.lat, a.lon);
        let army_lcomp = st.world.land_component(ax, ay, c.era);
        let same_land = |la: f32, lo: f32| -> bool {
            if a.embarked {
                return false;
            }
            if army_lcomp == 0 {
                return true;
            }
            let (tx, ty) = st.world.latlon_to_px(la, lo);
            let tc = st.world.land_component(tx, ty, c.era);
            tc != 0 && tc == army_lcomp
        };
        let already_headed_to = |la: f32, lo: f32| -> bool {
            a.waypoints
                .last()
                .is_some_and(|&(wla, wlo, _)| great_circle_km(wla, wlo, la, lo) <= 38.0)
        };

        // 3. Defend threatened / besieged own city
        for (ci, d, dir, threatened) in &own_cities {
            if *threatened && *d > 35.0 && *d <= 520.0 && same_land(ci.lat, ci.lon) {
                let cslug = slugify(&ci.name);
                push_cand(
                    format!("defend_{cslug}"),
                    format!(
                        "March overland {d:.0}km {dir} to defend/relieve own city {} (Engage)",
                        ci.name
                    ),
                    vec![
                        json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "engage"}),
                        json!({"cmd": "order_army", "army_id": a.id, "target": ci.name, "overland": true}),
                    ],
                );
                break;
            }
        }

        // 4. Reinforce friendly army in combat or threatened
        for (f, d, dir) in &friendly_armies {
            let needs_help = f.in_combat
                || hostile_armies
                    .iter()
                    .any(|(e, _, _)| great_circle_km(f.lat, f.lon, e.lat, e.lon) < 180.0);
            if needs_help && *d > 45.0 && *d <= 450.0 && same_land(f.lat, f.lon) {
                push_cand(
                    format!("reinforce_a{}", f.id),
                    format!(
                        "March overland {d:.0}km {dir} to reinforce friendly A#{} ({}, {})",
                        f.id,
                        f.name,
                        fmt_men(f.men_k)
                    ),
                    vec![
                        json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "engage"}),
                        json!({
                            "cmd": "order_army",
                            "army_id": a.id,
                            "lat": (f.lat.to_degrees() * 100.0).round() / 100.0,
                            "lon": (f.lon.to_degrees() * 100.0).round() / 100.0,
                            "overland": true
                        }),
                    ],
                );
                break;
            }
        }

        // 5. Pursue / intercept up to 2 closest visible hostile armies (truce-safe: strictly at_war_polities)
        let mut pursued_count = 0usize;
        for (e, d, dir) in &hostile_armies {
            if *d > max_pursue_km || e.embarked || !same_land(e.lat, e.lon) {
                continue;
            }
            if a.pursue == Some(PursuitTarget::Army(e.id)) {
                continue;
            }
            push_cand(
                format!("pursue_a{}", e.id),
                format!(
                    "Pursue & engage hostile A#{} [{} {}, ~{}, mor={:.0}%] {d:.0}km {dir}",
                    e.id,
                    c.polity_name(e.owner),
                    e.name,
                    fmt_men(e.men_k),
                    e.morale * 100.0
                ),
                vec![
                    json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "engage"}),
                    json!({
                        "cmd": "pursue",
                        "unit_kind": "army",
                        "unit_id": a.id,
                        "target_kind": "army",
                        "target_id": e.id,
                        "overland": true
                    }),
                ],
            );
            pursued_count += 1;
            if pursued_count >= 2 {
                break;
            }
        }

        // 6. Curved 2-leg pincer flank around closest hostile army within 450km (active autonomy only)
        let engage_km = c.polity_effects(me).army_engage_km;
        if is_active && !a.embarked {
            if let Some((e, _d, _)) = hostile_armies
                .iter()
                .find(|(e, d, _)| !e.embarked && *d >= 45.0 && *d <= 450.0 && same_land(e.lat, e.lon) && !already_headed_to(e.lat, e.lon))
            {
                // Anchor the flank angle off the closest friendly corps already engaging/approaching `e`,
                // so our corps closes from >=115 deg opposite them for guaranteed FLANKED bonus.
                let (pin_lat, pin_lon) = friendly_armies
                    .iter()
                    .filter(|(f, _, _)| great_circle_km(f.lat, f.lon, e.lat, e.lon) <= 180.0)
                    .min_by(|x, y| {
                        great_circle_km(x.0.lat, x.0.lon, e.lat, e.lon)
                            .total_cmp(&great_circle_km(y.0.lat, y.0.lon, e.lat, e.lon))
                    })
                    .map_or((a.lat, a.lon), |(f, _, _)| (f.lat, f.lon));
                for &(sign, side) in &[(-1.0f32, "left"), (1.0f32, "right")] {
                    if let Some((swing_opt, (ala, alo))) = find_curved_flank_route(
                        &st.world,
                        c.era,
                        army_lcomp,
                        pin_lat,
                        pin_lon,
                        e.lat,
                        e.lon,
                        engage_km,
                        sign,
                    ) {
                        let mut cmds = vec![json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "engage"})];
                        if let Some((sla, slo)) = swing_opt {
                            cmds.push(json!({
                                "cmd": "order_army",
                                "army_id": a.id,
                                "lat": (sla.to_degrees() * 100.0).round() / 100.0,
                                "lon": (slo.to_degrees() * 100.0).round() / 100.0,
                                "overland": true,
                                "append": false
                            }));
                            cmds.push(json!({
                                "cmd": "order_army",
                                "army_id": a.id,
                                "lat": (ala.to_degrees() * 100.0).round() / 100.0,
                                "lon": (alo.to_degrees() * 100.0).round() / 100.0,
                                "overland": true,
                                "append": true
                            }));
                        } else {
                            cmds.push(json!({
                                "cmd": "order_army",
                                "army_id": a.id,
                                "lat": (ala.to_degrees() * 100.0).round() / 100.0,
                                "lon": (alo.to_degrees() * 100.0).round() / 100.0,
                                "overland": true
                            }));
                        }
                        push_cand(
                            format!("flank_{side}_a{}", e.id),
                            format!(
                                "2-leg curved {side} pincer into firing range ({:.1}N,{:.1}E, clear bank) behind hostile A#{} [{}] to trigger FLANKED",
                                ala.to_degrees(),
                                alo.to_degrees(),
                                e.id,
                                c.polity_name(e.owner),
                            ),
                            cmds,
                        );
                        break;
                    }
                }
            }
        }

        // 7. Siege warfare against closest enemy cities on the same landmass:
        //    provide clear-bank curved envelopment, staging rally against defended forts, and direct assault.
        if is_active && !a.embarked {
            for (ci, d, dir) in enemy_cities.iter().filter(|(ci, _, _)| same_land(ci.lat, ci.lon)).take(2) {
                if *d < 32.0 || *d > 550.0 || already_headed_to(ci.lat, ci.lon) {
                    continue;
                }
                let cslug = slugify(&ci.name);
                let garrison_k: f32 = hostile_armies
                    .iter()
                    .filter(|(e, _, _)| !e.embarked && great_circle_km(e.lat, e.lon, ci.lat, ci.lon) <= 65.0)
                    .map(|(e, _, _)| e.men_k)
                    .sum();
                let fort_lbl = match ci.fort_level() {
                    2 => "Bastion",
                    1 => "Fort",
                    _ => "",
                };
                let river_warn = st.world.has_river_crossing_at_least((a.lat, a.lon), (ci.lat, ci.lon), 1);
                let mut tags: Vec<String> = Vec::new();
                if garrison_k > 1.0 {
                    tags.push(format!("~{:.0}k garrison", garrison_k));
                }
                if !fort_lbl.is_empty() {
                    tags.push(fort_lbl.to_string());
                }
                if river_warn {
                    tags.push("RIVER CROSSING".to_string());
                }
                let intel = if tags.is_empty() {
                    "UNDEFENDED".to_string()
                } else {
                    tags.join(", ")
                };

                // Offer curved clear-bank siege envelopment when the city is defended, fortified,
                // across a river, or already being approached by another friendly corps.
                let ally_near_city = friendly_armies
                    .iter()
                    .filter(|(f, _, _)| great_circle_km(f.lat, f.lon, ci.lat, ci.lon) <= 220.0)
                    .min_by(|x, y| {
                        great_circle_km(x.0.lat, x.0.lon, ci.lat, ci.lon)
                            .total_cmp(&great_circle_km(y.0.lat, y.0.lon, ci.lat, ci.lon))
                    });
                if garrison_k > 1.0 || ci.fort_level() > 0 || river_warn || ally_near_city.is_some() {
                    let (pin_lat, pin_lon) = ally_near_city.map_or((a.lat, a.lon), |(f, _, _)| (f.lat, f.lon));
                    if let Some((swing_opt, (ala, alo))) = find_curved_flank_route(
                        &st.world,
                        c.era,
                        army_lcomp,
                        pin_lat,
                        pin_lon,
                        ci.lat,
                        ci.lon,
                        engage_km,
                        1.0,
                    )
                    .or_else(|| {
                        find_curved_flank_route(
                            &st.world,
                            c.era,
                            army_lcomp,
                            pin_lat,
                            pin_lon,
                            ci.lat,
                            ci.lon,
                            engage_km,
                            -1.0,
                        )
                    }) {
                        let mut cmds = vec![json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "engage"})];
                        // Only take the 82km outer swing leg when an enemy army is actually garrisoning
                        // the city; against an undefended fortress, march directly onto the clear bank.
                        if let (true, Some((sla, slo))) = (garrison_k > 1.0, swing_opt) {
                            cmds.push(json!({
                                "cmd": "order_army",
                                "army_id": a.id,
                                "lat": (sla.to_degrees() * 100.0).round() / 100.0,
                                "lon": (slo.to_degrees() * 100.0).round() / 100.0,
                                "overland": true,
                                "append": false
                            }));
                            cmds.push(json!({
                                "cmd": "order_army",
                                "army_id": a.id,
                                "lat": (ala.to_degrees() * 100.0).round() / 100.0,
                                "lon": (alo.to_degrees() * 100.0).round() / 100.0,
                                "overland": true,
                                "append": true
                            }));
                        } else {
                            cmds.push(json!({
                                "cmd": "order_army",
                                "army_id": a.id,
                                "lat": (ala.to_degrees() * 100.0).round() / 100.0,
                                "lon": (alo.to_degrees() * 100.0).round() / 100.0,
                                "overland": true
                            }));
                        }
                        let mode_lbl = if garrison_k > 1.0 {
                            "2-leg curved siege envelopment"
                        } else {
                            "Clear-bank siege approach"
                        };
                        push_cand(
                            format!("envelop_{cslug}"),
                            format!(
                                "{mode_lbl} of {} [{} | {intel}] onto clear river bank ({:.1}N,{:.1}E) for FLANKED & +35% encircled siege",
                                ci.name,
                                c.polity_name(ci.owner),
                                ala.to_degrees(),
                                alo.to_degrees(),
                            ),
                            cmds,
                        );
                    }
                }

                // Offer staging rally outside firing range when facing a strong defended city
                // and a friendly corps is marching up behind us (avoid piecemeal feeding!).
                let trailing_ally = friendly_armies.iter().any(|(f, df, _)| {
                    *df >= 55.0
                        && *df <= 300.0
                        && great_circle_km(f.lat, f.lon, ci.lat, ci.lon) > *d + 25.0
                });
                if (garrison_k >= a.men_k * 0.65 || ci.fort_level() >= 1) && *d <= 160.0 && *d >= 50.0 && trailing_ally {
                    let brg_back = bearing_deg(ci.lat, ci.lon, a.lat, a.lon).to_radians();
                    let (rla, rlo) = offset_latlon(ci.lat, ci.lon, brg_back, 75.0);
                    if same_land(rla, rlo) {
                        push_cand(
                            format!("stage_{cslug}"),
                            format!(
                                "Hold & stage 75km outside {} [{intel}] to await trailing friendly corps before joint assault",
                                ci.name
                            ),
                            vec![
                                json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "hold"}),
                                json!({
                                    "cmd": "order_army",
                                    "army_id": a.id,
                                    "lat": (rla.to_degrees() * 100.0).round() / 100.0,
                                    "lon": (rlo.to_degrees() * 100.0).round() / 100.0,
                                    "overland": true
                                }),
                            ],
                        );
                    }
                }

                push_cand(
                    format!("seize_{cslug}"),
                    format!(
                        "Advance directly overland {d:.0}km {dir} to seize {} [{} | {intel}]",
                        ci.name,
                        c.polity_name(ci.owner)
                    ),
                    vec![
                        json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "engage"}),
                        json!({"cmd": "order_army", "army_id": a.id, "target": ci.name, "overland": true}),
                    ],
                );
            }
        }

        // 8. Tactical withdrawal to nearest safe own city on the same landmass
        //    (skip if already retreating toward a friendly city to prevent Prague/Vienna oscillation).
        let already_retreating_home = a.posture == UnitPosture::Hold
            && a.waypoints.last().is_some_and(|&(wla, wlo, _)| {
                own_cities
                    .iter()
                    .any(|(ci, _, _, _)| great_circle_km(wla, wlo, ci.lat, ci.lon) < 60.0)
            });
        if !already_retreating_home {
            if let Some((ci, d, dir, _)) = own_cities
                .iter()
                .find(|(ci, d, _, thr)| *d > 65.0 && !*thr && same_land(ci.lat, ci.lon))
                .or_else(|| own_cities.iter().find(|(ci, d, _, _)| *d > 65.0 && same_land(ci.lat, ci.lon)))
            {
                let cslug = slugify(&ci.name);
                push_cand(
                    format!("retreat_{cslug}"),
                    format!(
                        "Withdraw overland {d:.0}km {dir} toward friendly {} to recover supply & morale (Hold)",
                        ci.name
                    ),
                    vec![
                        json!({"cmd": "posture", "unit_kind": "army", "unit_id": a.id, "posture": "hold"}),
                        json!({"cmd": "order_army", "army_id": a.id, "target": ci.name, "overland": true}),
                    ],
                );
            }
        }

        let sup_str = match a.supply {
            SupplyStatus::Supplied(_) => "Supplied",
            SupplyStatus::Strained(_) => "STRAINED",
            SupplyStatus::CutOff => "CUT OFF",
        };
        units_json.push(json!({
            "question_id": format!("army_{}", a.id),
            "unit_kind": "army",
            "unit_id": a.id,
            "unit_name": a.name,
            "general_name": gen_name,
            "autonomy": autonomy,
            "intent": intent,
            "lat": (a.lat.to_degrees() * 100.0).round() / 100.0,
            "lon": (a.lon.to_degrees() * 100.0).round() / 100.0,
            "men_k": (a.men_k * 10.0).round() / 10.0,
            "target_men_k": (a.target_men_k * 10.0).round() / 10.0,
            "morale": (a.morale * 100.0).round(),
            "entrenchment": (a.entrenchment * 100.0).round(),
            "posture": format!("{:?}", a.posture),
            "supply": sup_str,
            "in_combat": a.in_combat,
            "flanked": a.flanked,
            "embarked": a.embarked,
            "current_order": current_order,
            "local_situation": sit_lines,
            "candidates": candidates,
        }));
    }

    // --- Ready Fleets ---
    for f in c.fleets.iter().filter(|f| f.owner == me) {
        let directive = seat.generals.get(&("fleet".to_string(), f.id));
        let (gen_name, autonomy, intent) = if let Some(d) = directive {
            if d.autonomy == "off" {
                continue;
            }
            (d.name.clone(), d.autonomy.clone(), d.intent.clone())
        } else if let Some(doc) = &seat.default_doctrine {
            (format!("Admiral F#{}", f.id), "reactive".to_string(), doc.clone())
        } else if include_all {
            (
                format!("Admiral F#{}", f.id),
                "reactive".to_string(),
                "Protect home ports and sea lanes; engage weaker hostile squadrons and retire to port if heavily damaged.".to_string(),
            )
        } else {
            continue;
        };

        if f.order_cooldown > 0.05 {
            skipped_cooldown += 1;
            continue;
        }

        let is_active = autonomy == "active";
        let current_order = if let Some(pt) = f.pursue {
            format!("Pursuing {:?} ({:?})", pt, f.posture)
        } else if let Some((km, days)) = c.estimate_route_days(&st.world, PursuitTarget::Fleet(f.id)) {
            format!("Sailing ({km:.0}km / ~{days:.1}d left, {:?})", f.posture)
        } else {
            format!("On station at ({:.1}N,{:.1}E) ({:?})", f.lat.to_degrees(), f.lon.to_degrees(), f.posture)
        };

        let mut hostile_fleets: Vec<(&natural_frontiers::campaign::Fleet, f32, &'static str)> = c
            .fleets
            .iter()
            .filter(|e| e.owner != me && at_war_polities.contains(&e.owner))
            .map(|e| {
                let d = great_circle_km(f.lat, f.lon, e.lat, e.lon);
                let dir = compass_dir(bearing_deg(f.lat, f.lon, e.lat, e.lon));
                (e, d, dir)
            })
            .filter(|(_, d, _)| *d <= 1200.0)
            .collect();
        hostile_fleets.sort_by(|x, y| x.1.total_cmp(&y.1));

        let mut own_ports: Vec<(&natural_frontiers::campaign::City, f32, &'static str)> = c
            .cities
            .iter()
            .filter(|ci| ci.owner == me && ci.harbour.is_some())
            .map(|ci| {
                let d = great_circle_km(f.lat, f.lon, ci.lat, ci.lon);
                let dir = compass_dir(bearing_deg(f.lat, f.lon, ci.lat, ci.lon));
                (ci, d, dir)
            })
            .collect();
        own_ports.sort_by(|x, y| x.1.total_cmp(&y.1));

        let mut enemy_ports: Vec<(&natural_frontiers::campaign::City, f32, &'static str)> = c
            .cities
            .iter()
            .filter(|ci| at_war_polities.contains(&ci.owner) && ci.harbour.is_some())
            .map(|ci| {
                let d = great_circle_km(f.lat, f.lon, ci.lat, ci.lon);
                let dir = compass_dir(bearing_deg(f.lat, f.lon, ci.lat, ci.lon));
                (ci, d, dir)
            })
            .filter(|(_, d, _)| *d <= 1300.0)
            .collect();
        enemy_ports.sort_by(|x, y| x.1.total_cmp(&y.1));

        let mut sit_lines: Vec<String> = Vec::new();
        for (e, d, dir) in hostile_fleets.iter().take(3) {
            sit_lines.push(format!(
                "Hostile Fleet F#{} [{} {}] {d:.0}km {dir}: hull={:.0}%{}",
                e.id,
                c.polity_name(e.owner),
                e.name,
                e.strength,
                if e.in_combat { " IN_COMBAT" } else { "" }
            ));
        }
        for (ci, d, dir) in own_ports.iter().take(2) {
            let blk = ci.harbour.as_ref().map_or(0.0, |h| h.blockade);
            sit_lines.push(format!(
                "Own port {} {d:.0}km {dir}{}",
                ci.name,
                if blk > 0.05 { format!(" BLOCKADED({:.0}%)", blk * 100.0) } else { String::new() }
            ));
        }
        for (ci, d, dir) in enemy_ports.iter().take(2) {
            sit_lines.push(format!(
                "Enemy port {} [{}] {d:.0}km {dir}",
                ci.name,
                c.polity_name(ci.owner)
            ));
        }
        if sit_lines.is_empty() {
            sit_lines.push("No hostile fleets or enemy ports within 1200km.".into());
        }

        let mut candidates: Vec<Value> = Vec::new();
        let mut used_keys: HashSet<String> = HashSet::new();
        let mut push_cand = |key: String, desc: String, cmds: Vec<Value>| {
            if candidates.len() < 6 && used_keys.insert(key.clone()) {
                candidates.push(json!({
                    "key": key,
                    "description": desc,
                    "commands": cmds,
                }));
            }
        };

        push_cand(
            "keep_order".into(),
            format!("Keep current naval order: {current_order}"),
            vec![],
        );
        if !f.waypoints.is_empty() || f.pursue.is_some() {
            push_cand(
                "hold_station".into(),
                "Halt and hold current maritime station".into(),
                vec![json!({"cmd": "halt", "unit_kind": "fleet", "unit_id": f.id})],
            );
        }
        for (e, d, dir) in hostile_fleets.iter().take(2) {
            if f.pursue == Some(PursuitTarget::Fleet(e.id)) {
                continue;
            }
            if !is_active && *d > 500.0 {
                continue;
            }
            push_cand(
                format!("pursue_f{}", e.id),
                format!(
                    "Intercept hostile Fleet F#{} [{} {}, hull={:.0}%] {d:.0}km {dir}",
                    e.id,
                    c.polity_name(e.owner),
                    e.name,
                    e.strength
                ),
                vec![
                    json!({"cmd": "posture", "unit_kind": "fleet", "unit_id": f.id, "posture": "engage"}),
                    json!({
                        "cmd": "pursue",
                        "unit_kind": "fleet",
                        "unit_id": f.id,
                        "target_kind": "fleet",
                        "target_id": e.id
                    }),
                ],
            );
        }
        if is_active {
            for (ci, d, dir) in enemy_ports.iter().take(2) {
                if *d < 45.0 {
                    continue;
                }
                let cslug = slugify(&ci.name);
                push_cand(
                    format!("blockade_{cslug}"),
                    format!(
                        "Sail {d:.0}km {dir} to blockade enemy port {} [{}]",
                        ci.name,
                        c.polity_name(ci.owner)
                    ),
                    vec![json!({"cmd": "order_fleet", "fleet_id": f.id, "target": ci.name})],
                );
            }
        }
        if let Some((ci, d, dir)) = own_ports.first() {
            if *d > 55.0 {
                let cslug = slugify(&ci.name);
                push_cand(
                    format!("return_{cslug}"),
                    format!(
                        "Return {d:.0}km {dir} to friendly port {} to repair/protect home waters",
                        ci.name
                    ),
                    vec![json!({"cmd": "order_fleet", "fleet_id": f.id, "target": ci.name})],
                );
            }
        }

        units_json.push(json!({
            "question_id": format!("fleet_{}", f.id),
            "unit_kind": "fleet",
            "unit_id": f.id,
            "unit_name": f.name,
            "general_name": gen_name,
            "autonomy": autonomy,
            "intent": intent,
            "lat": (f.lat.to_degrees() * 100.0).round() / 100.0,
            "lon": (f.lon.to_degrees() * 100.0).round() / 100.0,
            "hull": f.strength.round(),
            "posture": format!("{:?}", f.posture),
            "in_combat": f.in_combat,
            "current_order": current_order,
            "local_situation": sit_lines,
            "candidates": candidates,
        }));
    }

    (
        200,
        json!({
            "nation": seat.name,
            "slug": seat.slug,
            "alive": true,
            "sim_days": (c.sim_days * 10.0).round() / 10.0,
            "paused": seat.client.pause.paused,
            "game_over": c.game_over,
            "order_cooldown_days": p.tech.effects().order_cooldown_days,
            "at_war_with": at_war_names,
            "allies": ally_names,
            "treasury": (p.treasury * 10.0).round() / 10.0,
            "manpower_avail_k": (p.manpower_avail_k * 10.0).round() / 10.0,
            "manpower_health": (p.manpower_health() * 100.0).round(),
            "default_doctrine": seat.default_doctrine,
            "map_path": map_path,
            "skipped_cooldown": skipped_cooldown,
            "units": units_json,
        }),
    )
}

fn resolve_chat_channel(
    to: &Value,
    my_pid: Option<PlayerId>,
    lobby_players: &[(PlayerId, String)],
) -> Result<ChatChannel, String> {
    let find_player = |name: &str| -> Result<PlayerId, String> {
        lobby_players
            .iter()
            .find(|(_, n)| n.eq_ignore_ascii_case(name.trim()))
            .map(|(id, _)| *id)
            .ok_or_else(|| format!("unknown chat recipient {name:?}"))
    };
    match to {
        Value::String(s) => {
            let t = s.trim();
            if t.eq_ignore_ascii_case("all") || t.eq_ignore_ascii_case("table") || t.eq_ignore_ascii_case("everyone") {
                Ok(ChatChannel::Table)
            } else {
                let mut members = vec![find_player(t)?];
                if let Some(me) = my_pid {
                    members.push(me);
                }
                Ok(ChatChannel::private_with(members))
            }
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Ok(ChatChannel::Table);
            }
            let mut members = Vec::new();
            for item in arr {
                let name = item.as_str().ok_or("chat 'to' array must contain strings")?;
                if name.eq_ignore_ascii_case("all") || name.eq_ignore_ascii_case("table") {
                    return Ok(ChatChannel::Table);
                }
                members.push(find_player(name)?);
            }
            if let Some(me) = my_pid {
                members.push(me);
            }
            Ok(ChatChannel::private_with(members))
        }
        _ => Err("chat 'to' must be \"all\", a nation name, or an array of nation names".into()),
    }
}

fn resolve_polity(v: &Value, c: &Campaign) -> Result<usize, String> {
    if let Some(n) = v.as_u64() {
        let idx = n as usize;
        if idx < c.polities.len() {
            return Ok(idx);
        }
    }
    if let Some(s) = v.as_str() {
        let q = s.trim();
        if let Some((i, _)) = c
            .polities
            .iter()
            .enumerate()
            .find(|(_, p)| p.name.eq_ignore_ascii_case(q))
        {
            return Ok(i);
        }
    }
    Err(format!("unknown polity {v}"))
}

fn resolve_city_id(v: &Value, c: &Campaign, prefer_owner: Option<usize>) -> Result<u32, String> {
    if let Some(id) = v.as_u64() {
        if c.cities.iter().any(|ci| ci.id == id as u32) {
            return Ok(id as u32);
        }
    }
    if let Some(s) = v.as_str() {
        let q = s.trim();
        if let Some(o) = prefer_owner {
            if let Some(ci) = c.cities.iter().find(|ci| ci.owner == o && ci.name.eq_ignore_ascii_case(q)) {
                return Ok(ci.id);
            }
        }
        if let Some(ci) = c.cities.iter().find(|ci| ci.name.eq_ignore_ascii_case(q)) {
            return Ok(ci.id);
        }
    }
    Err(format!("unknown city {v}"))
}

fn resolve_lat_lon(obj: &Value, c: &Campaign, prefer_owner: Option<usize>) -> Result<(f32, f32), String> {
    if let (Some(la), Some(lo)) = (
        obj.get("lat").and_then(|v| v.as_f64()),
        obj.get("lon").and_then(|v| v.as_f64()),
    ) {
        return Ok(((la as f32).to_radians(), (lo as f32).to_radians()));
    }
    for key in ["target", "city", "at"] {
        if let Some(v) = obj.get(key) {
            let cid = resolve_city_id(v, c, prefer_owner)?;
            if let Some(ci) = c.city(cid) {
                return Ok((ci.lat, ci.lon));
            }
        }
    }
    Err("expected 'lat'+'lon' (degrees) or 'target'/'city' name".into())
}

fn parse_unit_ref(kind: &str, id: u32) -> Result<PursuitTarget, String> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "army" | "a" => Ok(PursuitTarget::Army(id)),
        "fleet" | "f" => Ok(PursuitTarget::Fleet(id)),
        "scout" | "sc" | "s" => Ok(PursuitTarget::Scout(id)),
        other => Err(format!("unknown unit_kind {other:?} (army|fleet|scout)")),
    }
}

fn parse_building(s: &str) -> Result<CityBuilding, String> {
    let k = s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "");
    for b in CityBuilding::ALL {
        let dbg = format!("{b:?}").to_ascii_lowercase();
        let lbl = b.label().to_ascii_lowercase().replace([' ', '_', '-'], "");
        if k == dbg || k == lbl || k == b.short_tag().to_ascii_lowercase() {
            return Ok(b);
        }
    }
    Err(format!("unknown building {s:?}"))
}

fn parse_tech(s: &str) -> Result<TechId, String> {
    let k = s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "");
    for t in TechId::ALL {
        let dbg = format!("{t:?}").to_ascii_lowercase();
        let lbl = t.label().to_ascii_lowercase().replace([' ', '_', '-'], "");
        if k == dbg || k == lbl {
            return Ok(t);
        }
    }
    Err(format!("unknown tech {s:?}"))
}

fn parse_funding(s: &str) -> Result<ResearchFunding, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "0" | "off" => Ok(ResearchFunding::None),
        "modest" | "low" => Ok(ResearchFunding::Modest),
        "generous" | "med" | "medium" => Ok(ResearchFunding::Generous),
        "crash" | "high" => Ok(ResearchFunding::Crash),
        "national" | "max" => Ok(ResearchFunding::National),
        other => Err(format!("unknown funding {other:?} (None|Modest|Generous|Crash|National)")),
    }
}

fn parse_command_action(v: &Value, c: &Campaign, me: usize) -> Result<CommandAction, String> {
    let cmd = v
        .get("cmd")
        .and_then(|x| x.as_str())
        .ok_or("command object missing 'cmd' string")?
        .trim()
        .to_ascii_lowercase();
    let req_u32 = |k: &str| -> Result<u32, String> {
        v.get(k)
            .and_then(|x| x.as_u64())
            .map(|n| n as u32)
            .ok_or_else(|| format!("{cmd}: missing integer '{k}'"))
    };
    let opt_bool = |k: &str| -> bool { v.get(k).and_then(|x| x.as_bool()).unwrap_or(false) };

    match cmd.as_str() {
        "order_army" => {
            let army_id = req_u32("army_id")?;
            let (lat, lon) = resolve_lat_lon(v, c, None)?;
            Ok(CommandAction::OrderArmy {
                army_id,
                lat,
                lon,
                overland: opt_bool("overland"),
                append: opt_bool("append"),
            })
        }
        "order_fleet" => {
            let fleet_id = req_u32("fleet_id")?;
            let (lat, lon) = if let (Some(la), Some(lo)) = (
                v.get("lat").and_then(|x| x.as_f64()),
                v.get("lon").and_then(|x| x.as_f64()),
            ) {
                ((la as f32).to_radians(), (lo as f32).to_radians())
            } else if let Some(tgt) = v.get("target").or_else(|| v.get("city")) {
                let cid = resolve_city_id(tgt, c, None)?;
                let ci = c.city(cid).ok_or("city not found")?;
                if let Some(h) = &ci.harbour {
                    (h.water_lat, h.water_lon)
                } else {
                    (ci.lat, ci.lon)
                }
            } else {
                return Err("order_fleet: provide lat/lon or coastal target city".into());
            };
            Ok(CommandAction::OrderFleet {
                fleet_id,
                lat,
                lon,
                append: opt_bool("append"),
            })
        }
        "order_scout" => {
            let scout_id = req_u32("scout_id")?;
            let (lat, lon) = resolve_lat_lon(v, c, None)?;
            Ok(CommandAction::OrderScout {
                scout_id,
                lat,
                lon,
                overland: opt_bool("overland"),
                append: opt_bool("append"),
            })
        }
        "pursue" => {
            let uk = v.get("unit_kind").and_then(|x| x.as_str()).ok_or("pursue: missing unit_kind")?;
            let uid = req_u32("unit_id")?;
            let tk = v.get("target_kind").and_then(|x| x.as_str()).ok_or("pursue: missing target_kind")?;
            let tid = req_u32("target_id")?;
            Ok(CommandAction::OrderPursue {
                unit: parse_unit_ref(uk, uid)?,
                target: parse_unit_ref(tk, tid)?,
                overland: opt_bool("overland"),
            })
        }
        "halt" => {
            let uk = v.get("unit_kind").and_then(|x| x.as_str()).ok_or("halt: missing unit_kind")?;
            let uid = req_u32("unit_id")?;
            Ok(CommandAction::HaltUnit {
                unit: parse_unit_ref(uk, uid)?,
            })
        }
        "posture" => {
            let uk = v.get("unit_kind").and_then(|x| x.as_str()).ok_or("posture: missing unit_kind")?;
            let uid = req_u32("unit_id")?;
            let ps = v.get("posture").and_then(|x| x.as_str()).ok_or("posture: missing posture")?;
            let posture = match ps.trim().to_ascii_lowercase().as_str() {
                "hold" => UnitPosture::Hold,
                "engage" => UnitPosture::Engage,
                other => return Err(format!("unknown posture {other:?} (hold|engage)")),
            };
            Ok(CommandAction::SetUnitPosture {
                unit: parse_unit_ref(uk, uid)?,
                posture,
            })
        }
        "split_army" => {
            let army_id = req_u32("army_id")?;
            let frac = v.get("frac").and_then(|x| x.as_f64()).unwrap_or(0.5) as f32;
            Ok(CommandAction::SplitArmy { army_id, frac })
        }
        "merge_army" => {
            let into = req_u32("into")?;
            let other = req_u32("other")?;
            Ok(CommandAction::MergeArmy { into, other })
        }
        "combine_armies" => {
            let arr = v
                .get("army_ids")
                .and_then(|x| x.as_array())
                .ok_or("combine_armies: missing army_ids array")?;
            let army_ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect();
            Ok(CommandAction::CombineArmies { army_ids })
        }
        "disband" => {
            let uk = v.get("unit_kind").and_then(|x| x.as_str()).ok_or("disband: missing unit_kind")?;
            let uid = req_u32("unit_id")?;
            match uk.trim().to_ascii_lowercase().as_str() {
                "army" | "a" => Ok(CommandAction::DisbandArmy { army_id: uid }),
                "fleet" | "f" => Ok(CommandAction::DisbandFleet { fleet_id: uid }),
                "scout" | "s" | "sc" => Ok(CommandAction::DisbandScout { scout_id: uid }),
                other => Err(format!("disband: unknown unit_kind {other:?}")),
            }
        }
        "found_city" => {
            let (lat, lon) = resolve_lat_lon(v, c, Some(me))?;
            Ok(CommandAction::FoundCity { lat, lon })
        }
        "raise_army" => {
            let (lat, lon) = resolve_lat_lon(v, c, Some(me))?;
            Ok(CommandAction::RaiseArmy { lat, lon })
        }
        "deploy_muster" => Ok(CommandAction::DeployMusteringArmy {
            army_id: req_u32("army_id")?,
        }),
        "build_fleet" => {
            let (lat, lon) = resolve_lat_lon(v, c, Some(me))?;
            Ok(CommandAction::BuildFleet { lat, lon })
        }
        "raise_scout" => {
            let (lat, lon) = resolve_lat_lon(v, c, Some(me))?;
            Ok(CommandAction::RaiseScout { lat, lon })
        }
        "build_upgrade" => {
            let cv = v.get("city").or_else(|| v.get("city_id")).ok_or("build_upgrade: missing city")?;
            let city_id = resolve_city_id(cv, c, Some(me))?;
            let bs = v.get("building").and_then(|x| x.as_str()).ok_or("build_upgrade: missing building")?;
            let building = parse_building(bs)?;
            Ok(CommandAction::BuildCityUpgrade { city_id, building })
        }
        "build_road" => {
            let fv = v.get("from").ok_or("build_road: missing from")?;
            let tv = v.get("to").ok_or("build_road: missing to")?;
            let from = SiteRef::City(resolve_city_id(fv, c, Some(me))?);
            let to = SiteRef::City(resolve_city_id(tv, c, None)?);
            let tier = match v.get("tier").and_then(|x| x.as_str()).unwrap_or("Road").to_ascii_lowercase().as_str() {
                "rail" | "railway" => RoadTier::Rail,
                _ => RoadTier::Road,
            };
            Ok(CommandAction::BuildRoad { from, to, tier })
        }
        "set_tech" => {
            let ts = v.get("tech").and_then(|x| x.as_str()).ok_or("set_tech: missing tech")?;
            Ok(CommandAction::SetActiveTech { tech: parse_tech(ts)? })
        }
        "set_research_funding" => {
            let fs = v.get("funding").and_then(|x| x.as_str()).ok_or("set_research_funding: missing funding")?;
            Ok(CommandAction::SetResearchFunding {
                funding: parse_funding(fs)?,
            })
        }
        "declare_war" => {
            let tv = v.get("target").ok_or("declare_war: missing target")?;
            Ok(CommandAction::DeclareWar {
                target: resolve_polity(tv, c)?,
            })
        }
        "propose_alliance" => {
            let tv = v.get("target").ok_or("propose_alliance: missing target")?;
            Ok(CommandAction::ProposeAlliance {
                target: resolve_polity(tv, c)?,
            })
        }
        "propose_coalition" => {
            let tv = v.get("target").ok_or("propose_coalition: missing target")?;
            let hv = v.get("hegemon").ok_or("propose_coalition: missing hegemon")?;
            Ok(CommandAction::ProposeCoalition {
                target: resolve_polity(tv, c)?,
                hegemon: resolve_polity(hv, c)?,
            })
        }
        "offer_peace" => {
            let tv = v.get("target").ok_or("offer_peace: missing target")?;
            Ok(CommandAction::OfferPeace {
                target: resolve_polity(tv, c)?,
            })
        }
        "offer_treaty" => {
            let tv = v.get("target").ok_or("offer_treaty: missing target")?;
            let target = resolve_polity(tv, c)?;
            let mut terms = PeaceTerms::default();
            if let Some(arr) = v.get("take_cities").or_else(|| v.get("demand_cities")).and_then(|x| x.as_array()) {
                for cv in arr {
                    terms.take_cities.push(resolve_city_id(cv, c, Some(target))?);
                }
            }
            if let Some(arr) = v.get("give_cities").or_else(|| v.get("offer_cities")).and_then(|x| x.as_array()) {
                for cv in arr {
                    terms.give_cities.push(resolve_city_id(cv, c, Some(me))?);
                }
            }
            terms.take_gold = v.get("take_gold").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            terms.give_gold = v.get("give_gold").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            Ok(CommandAction::OfferTreaty { target, terms })
        }
        "break_alliance" => {
            let tv = v.get("target").ok_or("break_alliance: missing target")?;
            Ok(CommandAction::BreakAlliance {
                target: resolve_polity(tv, c)?,
            })
        }
        "send_subsidy" => {
            let tv = v.get("target").ok_or("send_subsidy: missing target")?;
            Ok(CommandAction::SendSubsidy {
                target: resolve_polity(tv, c)?,
            })
        }
        "accept_proposal" => Ok(CommandAction::AcceptProposal {
            proposal_id: req_u32("proposal_id")?,
        }),
        "decline_proposal" => Ok(CommandAction::DeclineProposal {
            proposal_id: req_u32("proposal_id")?,
        }),
        "cancel_proposal" => Ok(CommandAction::CancelProposal {
            proposal_id: req_u32("proposal_id")?,
        }),
        "set_war_target" => {
            let (lat, lon) = resolve_lat_lon(v, c, None)?;
            let label = v
                .get("label")
                .and_then(|x| x.as_str())
                .unwrap_or("War Target")
                .to_string();
            Ok(CommandAction::SetWarTarget { lat, lon, label })
        }
        "clear_war_target" => Ok(CommandAction::ClearWarTarget),
        other => Err(format!("unknown cmd {other:?}")),
    }
}

// ---------------------------------------------------------------------------
// Per-nation fog-honest briefings & 2D tactical PNG maps
// ---------------------------------------------------------------------------

fn dump_pulse(st: &mut ArenaState, pulse: u32, mark_read: bool, render_maps: bool) -> Result<Value, String> {
    let dir = st.out_dir.join(format!("pulse_{pulse:03}"));
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let abs_dir = fs::canonicalize(&dir).unwrap_or(dir);

    let sim_days = st.seats.first().map_or(0.0, |s| s.campaign.sim_days);
    let mut files = serde_json::Map::new();

    let ArenaState {
        world,
        theater,
        seats,
        ..
    } = st;

    for seat in seats.iter_mut() {
        let alive = seat.campaign.polities.get(seat.polity_idx).map_or(false, |p| p.alive);
        let brief_md = render_briefing(seat, world);
        let brief_path = abs_dir.join(format!("{}_brief.md", seat.slug));
        fs::write(&brief_path, &brief_md).map_err(|e| format!("write {}: {e}", brief_path.display()))?;

        let map_path_opt = if render_maps && alive {
            let mp = abs_dir.join(format!("{}_map.png", seat.slug));
            render_tactical_map_png(
                &mp,
                world,
                theater,
                &seat.campaign,
                &seat.client.host_snapshot,
                seat.polity_idx,
            )?;
            Some(mp.to_string_lossy().to_string())
        } else {
            None
        };

        if mark_read {
            if let Some(last_m) = seat.client.chat_log.last() {
                seat.last_seen_chat_id = seat.last_seen_chat_id.max(last_m.id);
            }
            seat.last_seen_log_seq = seat.last_seen_log_seq.max(seat.campaign.log_seq());
            seat.last_seen_dispatch_idx = seat.general_dispatches.len();
        }

        files.insert(
            seat.name.clone(),
            json!({
                "alive": alive,
                "brief": brief_path.to_string_lossy().to_string(),
                "map": map_path_opt,
            }),
        );
    }

    let spec_summary = build_spectator_summary(st);
    if mark_read {
        if let Some(last_m) = st.spectator_chat_log.last() {
            st.last_spectator_chat_id = st.last_spectator_chat_id.max(last_m.id);
        }
        st.last_spectator_dispatch_idx = st.spectator_dispatches.len();
    }
    let spec_path = abs_dir.join("spectator_summary.md");
    let _ = fs::write(&spec_path, &spec_summary);

    Ok(json!({
        "pulse": pulse,
        "sim_days": (sim_days * 10.0).round() / 10.0,
        "dir": abs_dir.to_string_lossy().to_string(),
        "spectator_summary": spec_path.to_string_lossy().to_string(),
        "files": files,
    }))
}

fn format_channel_label(
    m: &ChatMessage,
    my_pid: Option<PlayerId>,
    lobby_players: &[(PlayerId, String)],
) -> String {
    match &m.channel {
        ChatChannel::Table => "[PUBLIC]".to_string(),
        ChatChannel::Private(members) => {
            let names: Vec<String> = members
                .iter()
                .filter(|&&id| Some(id) != my_pid)
                .map(|&id| {
                    lobby_players
                        .iter()
                        .find(|(pid, _)| *pid == id)
                        .map_or_else(|| format!("P{}", id.0), |(_, n)| n.clone())
                })
                .collect();
            if names.is_empty() {
                "[PRIVATE DM]".to_string()
            } else {
                format!("[PRIVATE DM w/ {}]", names.join(", "))
            }
        }
    }
}

fn render_briefing(seat: &AgentSeat, world: &ContinuumWorld) -> String {
    use std::fmt::Write as _;
    let c = &seat.campaign;
    let me = seat.polity_idx;
    let mut out = String::with_capacity(8192);

    let p = &c.polities[me];
    let lobby_players: Vec<(PlayerId, String)> = seat
        .client
        .lobby
        .as_ref()
        .map(|l| l.players.iter().map(|pl| (pl.player_id, pl.name.clone())).collect())
        .unwrap_or_default();
    let my_pid = seat.client.my_player_id;

    let _ = writeln!(
        out,
        "# {} — Situation Briefing (Day {:.1} | Era: {:?} | Theater: {})",
        p.name, c.sim_days, c.era, c.theater
    );
    if !p.alive {
        let _ = writeln!(out, "\n**YOUR REALM HAS FALLEN.**");
        return out;
    }
    if let Some(go) = &c.game_over {
        let _ = writeln!(out, "\n**CAMPAIGN CONCLUDED:** {go}");
    }
    let mut race_entries: Vec<(f32, String)> = Vec::new();
    if let Some(sup) = &c.supremacy {
        let holder = c.polity_name(sup.polity);
        let left = sup.days_left();
        race_entries.push((
            left,
            format!(
                "**{holder}** — Power Supremacy: **{left:.0}d left** ({:.1}/{SUPREMACY_DAYS:.0}d held)",
                sup.progress_days
            ),
        ));
    }
    if let Some(tr) = &c.trade_hegemony {
        let holder = c.polity_name(tr.polity);
        let left = tr.days_left();
        race_entries.push((
            left,
            format!(
                "**{holder}** — Trade Hegemony: **{left:.0}d left** ({:.1}/{TRADE_HEGEMONY_DAYS:.0}d held)",
                tr.progress_days
            ),
        ));
    }
    let nukes = c.nuclear_programs();
    for &(pid, frac) in &nukes {
        let holder = c.polity_name(pid);
        let rem_rp = (TechId::NuclearWeapons.cost_rp() * (1.0 - frac)).max(0.0);
        let (rb, ru, rf) = c.polity_research_rate(pid);
        let rate = (rb + ru + rf).max(0.1);
        let left = rem_rp / rate;
        let uni_cities: Vec<String> = c
            .cities
            .iter()
            .filter(|ci| ci.owner == pid && ci.has_building(CityBuilding::University))
            .map(|ci| {
                if ci.siege > 0.01 {
                    format!("{}[BESIEGED:0 RP]", ci.name)
                } else if let Some(h) = &ci.harbour {
                    if h.blockade > 0.05 {
                        format!("{}[BLOCKADED -{:.0}%]", ci.name, h.blockade * 50.0)
                    } else {
                        format!("{}[port]", ci.name)
                    }
                } else {
                    ci.name.clone()
                }
            })
            .collect();
        let uni_note = if uni_cities.is_empty() {
            String::new()
        } else {
            format!(" | Unis: {}", uni_cities.join(", "))
        };
        race_entries.push((
            left,
            format!(
                "**{holder}** — Nuclear Weapons: **~{left:.0}d left** ({:.0}% complete | {rate:.1} RP/d = {rb:.1} base + {ru:.1} unis + {rf:.1} patronage{uni_note})",
                frac * 100.0
            ),
        ));
    }
    if !race_entries.is_empty() {
        race_entries.sort_by(|a, b| a.0.total_cmp(&b.0));
        let _ = writeln!(out, "\n## VICTORY RACE (Projected Days to Win — Soonest First)");
        for (rank, (_, line)) in race_entries.iter().enumerate() {
            let _ = writeln!(out, "- #{} {line}", rank + 1);
        }
        if race_entries.len() >= 2 {
            let delta = (race_entries[1].0 - race_entries[0].0).max(0.0);
            let _ = writeln!(out, "- *Margin between #1 and #2: ~{delta:.0} days!*");
        }
    }

    // 0. Victory Conditions & Global Power/Trade Standings
    let power_shares = c.polity_power_shares();
    let (trade_shares, world_trade) = c.polity_trade_shares();
    let sup_bar = c.supremacy_bar() * 100.0;
    let trade_bar = c.trade_hegemony_bar() * 100.0;
    let _ = writeln!(out, "\n## Victory Conditions & Global Standings");
    let _ = writeln!(
        out,
        "- **Power Supremacy** (after D{SUPREMACY_MIN_DAY:.0}): Hold >={sup_bar:.0}% World Power (Cities 35%, Econ 30%, Military 20%, Land 15%, +2%/tech lead) and >={SUPREMACY_RATIO:.2}x runner-up for {SUPREMACY_DAYS:.0}d. (Empty ocean area does NOT count toward power.)"
    );
    let _ = writeln!(
        out,
        "- **Trade Hegemony** (after D{SUPREMACY_MIN_DAY:.0}, world trade >={TRADE_HEGEMONY_MIN_WORLD_GOLD:.0}g/d): Hold >={trade_bar:.0}% Global Trade revenue (sea lanes + overland trade; now {world_trade:.1}g/d total) and >={TRADE_HEGEMONY_RATIO:.2}x runner-up for {TRADE_HEGEMONY_DAYS:.0}d."
    );
    let _ = writeln!(
        out,
        "- **Nuclear Weapons**: Complete `NuclearWeapons` ({:.0} RP; requires Modern era + CombinedArms + Radio) for immediate victory (alerts all rivals on start).",
        TechId::NuclearWeapons.cost_rp()
    );
    let _ = writeln!(out, "- **Conquest**: Eliminate all rival realms.");
    let mut standings: Vec<usize> = (0..c.polities.len()).filter(|&i| c.polities[i].alive).collect();
    standings.sort_by(|&a, &b| {
        power_shares
            .get(b)
            .copied()
            .unwrap_or(0.0)
            .total_cmp(&power_shares.get(a).copied().unwrap_or(0.0))
    });
    for (rank, pid) in standings.into_iter().enumerate() {
        let pol = &c.polities[pid];
        let ps = power_shares.get(pid).copied().unwrap_or(0.0) * 100.0;
        let ts = trade_shares.get(pid).copied().unwrap_or(0.0) * 100.0;
        let cities = c.cities.iter().filter(|ci| ci.owner == pid).count();
        let ports = c.cities.iter().filter(|ci| ci.owner == pid && ci.is_port()).count();
        let you = if pid == me { " [YOU]" } else { "" };
        let _ = writeln!(
            out,
            "- #{rank_num} **{}**{you}: power={ps:.1}%, trade={ts:.1}% ({:.1}g/d) | land={:.0}k km², cities={cities} ({ports} ports), techs={}/{} ({})",
            pol.name,
            pol.trade_income,
            pol.land_mass,
            pol.tech.unlocked.len(),
            TechId::ALL.len(),
            c.polity_era(pid).short_label(),
            rank_num = rank + 1
        );
    }

    // Previous turn command acks/errors.
    if !seat.last_action_feedback.is_empty() {
        let _ = writeln!(out, "\n## Last Turn Order Results");
        for line in &seat.last_action_feedback {
            let _ = writeln!(out, "- {line}");
        }
    }

    // Live Field General Dispatches since last diplomatic pulse.
    if seat.general_dispatches.len() > seat.last_seen_dispatch_idx {
        let _ = writeln!(out, "\n## Field General Dispatches (Since Last Pulse)");
        for d in &seat.general_dispatches[seat.last_seen_dispatch_idx..] {
            let status = if d.ok { "EXEC" } else { "FAILED" };
            let tag = if d.unit_kind == "fleet" { "F" } else { "A" };
            let note = if d.note.is_empty() { String::new() } else { format!(" — {}", d.note) };
            let _ = writeln!(
                out,
                "- D{:.1} **{}** ({tag}#{}) [{status} {:.0}%]: `{}` — {}{note}",
                d.sim_days,
                d.general_name,
                d.unit_id,
                d.confidence * 100.0,
                d.chosen,
                d.description
            );
        }
    }
    if let Some(doc) = &seat.default_doctrine {
        let _ = writeln!(out, "\n## National Tactical Doctrine\n- {doc}");
    }

    // 1. Economy, Manpower & Tech
    let active_tech = p
        .tech
        .active
        .map(|t| format!("{} ({:.0}/{:.0} RP)", t.label(), p.tech.progress_rp, t.cost_rp()))
        .unwrap_or_else(|| "None".into());
    let researchable: Vec<String> = TechId::ALL
        .iter()
        .copied()
        .filter(|&t| p.tech.can_research(t))
        .map(|t| format!("{t:?} ({:.0} RP)", t.cost_rp()))
        .collect();
    let allied_sea_trade: f32 = c
        .lanes
        .iter()
        .filter(|l| l.partner_owner.is_some() && (l.owner == me || l.partner_owner == Some(me)))
        .map(|l| 0.5 * l.cargo_value)
        .sum::<f32>()
        * c.polity_effects(me).trade_mult;
    let sea_trade = (p.trade_income - p.overland_trade_income).max(0.0);
    let (my_rb, my_ru, my_rf) = c.polity_research_rate(me);
    let my_rp_rate = my_rb + my_ru + my_rf;
    let _ = writeln!(out, "\n## Treasury, Manpower & Research");
    let _ = writeln!(
        out,
        "- Treasury: **{:.1}g** | Net: **{:+.2}g/d** (gross {:.2}: harvest {:.2}, trade {:.2} [sea {:.2}, allied_sea {:.2}, overland {:.2}]; upkeep {:.2}, admin {:.2}, graft {:.2})",
        p.treasury,
        p.net_income,
        p.gross_income,
        p.harvest_income,
        p.trade_income,
        sea_trade,
        allied_sea_trade,
        p.overland_trade_income,
        p.upkeep,
        p.admin_cost,
        p.graft
    );
    let _ = writeln!(
        out,
        "- Manpower: **{:.1}k / {:.1}k** available ({:.0}% basin health) | In arms: {:.1}k soldiers, {:.1}k sailors | War dead: {:.1}k",
        p.manpower_avail_k,
        p.manpower_max_k,
        p.manpower_health() * 100.0,
        p.soldiers_in_arms_k,
        p.sailors_at_sea_k,
        p.casualties_k
    );
    let my_power_pct = power_shares.get(me).copied().unwrap_or(0.0) * 100.0;
    let my_trade_pct = trade_shares.get(me).copied().unwrap_or(0.0) * 100.0;
    let _ = writeln!(
        out,
        "- Territory & Standing: {:.0}k km² land | Power Share: **{my_power_pct:.1}%** | Trade Share: **{my_trade_pct:.1}%** ({:.2}g/d) | Active Tech: {} (+{my_rp_rate:.2} RP/d, patronage: {:?})",
        p.land_mass, p.trade_income, active_tech, p.tech.funding
    );
    if !researchable.is_empty() {
        let _ = writeln!(out, "- Researchable now: {}", researchable.join(", "));
    }

    // 2. Diplomatic Inbox (NEW messages first, then recent context)
    let new_msgs: Vec<&ChatMessage> = seat
        .client
        .chat_log
        .iter()
        .filter(|m| m.id > seat.last_seen_chat_id)
        .collect();
    let _ = writeln!(out, "\n## Diplomatic Messages");
    if new_msgs.is_empty() {
        let _ = writeln!(out, "- (No new messages since last briefing.)");
    } else {
        let _ = writeln!(out, "### NEW since last pulse:");
        for m in &new_msgs {
            let tag = format_channel_label(m, my_pid, &lobby_players);
            let _ = writeln!(out, "- D{:.0} {tag} **{}**: {}", m.sim_day, m.from_name, m.text);
        }
    }
    let old_msgs: Vec<&ChatMessage> = seat
        .client
        .chat_log
        .iter()
        .filter(|m| m.id <= seat.last_seen_chat_id)
        .rev()
        .take(8)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if !old_msgs.is_empty() {
        let _ = writeln!(out, "### Recent earlier messages:");
        for m in old_msgs {
            let tag = format_channel_label(m, my_pid, &lobby_players);
            let _ = writeln!(out, "- D{:.0} {tag} **{}**: {}", m.sim_day, m.from_name, m.text);
        }
    }

    // 3. Diplomatic Relations & Proposals
    let _ = writeln!(out, "\n## Diplomacy & Relations");
    for (i, other) in c.polities.iter().enumerate() {
        if i == me {
            continue;
        }
        if !other.alive {
            let _ = writeln!(out, "- **{}**: FALLEN", other.name);
            continue;
        }
        let rel = &c.relations[me][i];
        let truce = if rel.truce_until > c.sim_days {
            format!(", truce {:.0}d left", rel.truce_until - c.sim_days)
        } else {
            String::new()
        };
        let war_sc = if rel.state == DipState::War {
            let their_pts = c.relations[i][me].war_points;
            format!(", war_score={:+.0}", rel.war_points - their_pts)
        } else {
            String::new()
        };
        let city_cnt = c.cities.iter().filter(|ci| ci.owner == i).count();
        let p_pct = power_shares.get(i).copied().unwrap_or(0.0) * 100.0;
        let t_pct = trade_shares.get(i).copied().unwrap_or(0.0) * 100.0;
        let _ = writeln!(
            out,
            "- **{}** (id={i}): **{:?}** | power={p_pct:.1}%, trade={t_pct:.1}% ({:.1}g/d) | cities={city_cnt}, land={:.0}k km² | friction={:.0}, opinion={:+.0}{truce}{war_sc}",
            other.name, rel.state, other.trade_income, other.land_mass, rel.friction, rel.opinion
        );
    }
    if !c.proposals.is_empty() {
        let _ = writeln!(out, "### Active Formal Proposals:");
        for prop in &c.proposals {
            let dir = if prop.to == me { "INCOMING" } else { "OUTGOING" };
            let kind = match prop.kind {
                ProposalKind::Alliance => "Alliance".to_string(),
                ProposalKind::Peace => {
                    if prop.terms.is_white() {
                        "White Peace".to_string()
                    } else {
                        format!(
                            "Peace Treaty (take_cities={:?}, give_cities={:?}, take_gold={}, give_gold={})",
                            prop.terms.take_cities, prop.terms.give_cities, prop.terms.take_gold, prop.terms.give_gold
                        )
                    }
                }
                ProposalKind::Coalition(h) => format!("Coalition vs {}", c.polity_name(h)),
                ProposalKind::SubsidyDemand(g) => format!("Subsidy Demand ({g}g)"),
            };
            let _ = writeln!(
                out,
                "- #{id} [{dir}] {} -> {}: {kind} (expires D{:.0})",
                c.polity_name(prop.from),
                c.polity_name(prop.to),
                prop.expires_day,
                id = prop.id
            );
        }
    }

    // 4. Own Cities & Ports
    let _ = writeln!(out, "\n## Your Cities & Ports");
    for ci in c.cities.iter().filter(|x| x.owner == me) {
        let cap = if ci.is_capital { " [CAPITAL]" } else { "" };
        let tier = city_tier_label(ci.size);
        let port = match &ci.harbour {
            Some(h) => {
                let blk = if h.blockade > 0.05 {
                    format!(" BLOCKADED {:.0}%", h.blockade * 100.0)
                } else {
                    String::new()
                };
                let cd = if h.shipyard_cooldown > 0.1 {
                    format!(" shipyard_cd={:.0}d", h.shipyard_cooldown)
                } else {
                    " shipyard=ready".to_string()
                };
                format!(" [PORT{cd}{blk}]")
            }
            None => String::new(),
        };
        let blds: Vec<&str> = ci.buildings.iter().map(|b| b.short_tag()).collect();
        let bstr = if blds.is_empty() { "-".to_string() } else { blds.join(",") };
        let prog = ci
            .building_in_progress
            .map(|bp| format!(" building={:?}({:.0}d)", bp.item, bp.remaining_days))
            .unwrap_or_default();
        let siege = if ci.siege > 0.05 {
            format!(
                " **UNDER SIEGE {:.0}% by {}**",
                ci.siege * 100.0,
                ci.siege_by.map_or("?", |o| c.polity_name(o))
            )
        } else {
            String::new()
        };
        let unrest = if ci.unrest > 0.05 {
            format!(" unrest={:.0}%", ci.unrest * 100.0)
        } else {
            String::new()
        };
        let under_const = if ci.build_remaining > 0.1 {
            format!(" FOUNDING({:.0}d)", ci.build_remaining)
        } else {
            String::new()
        };
        let can_build: Vec<String> = CityBuilding::ALL
            .iter()
            .copied()
            .filter_map(|b| c.can_build_city_upgrade(me, ci.id, b).ok().map(|cost| format!("{b:?}({cost:.0}g)")))
            .collect();
        let cb_str = if can_build.is_empty() {
            String::new()
        } else {
            format!(" | can_build=[{}]", can_build.join(", "))
        };
        let rails: Vec<&str> = c
            .roads
            .iter()
            .filter(|r| r.tier == RoadTier::Rail)
            .filter_map(|r| match (r.from, r.to) {
                (SiteRef::City(a), SiteRef::City(b)) if a == ci.id => c.city(b).map(|x| x.name.as_str()),
                (SiteRef::City(a), SiteRef::City(b)) if b == ci.id => c.city(a).map(|x| x.name.as_str()),
                _ => None,
            })
            .collect();
        let rail_str = if rails.is_empty() {
            String::new()
        } else {
            format!(" | rails=[{}]", rails.join(", "))
        };
        let _ = writeln!(
            out,
            "- C#{:<2} **{}**{cap}{port} ({:.2}N, {:.2}E) | {tier}({:.2}) hold={:.0}% | blds=[{bstr}]{prog}{cb_str}{rail_str}{unrest}{siege}{under_const}",
            ci.id,
            ci.name,
            ci.lat.to_degrees(),
            ci.lon.to_degrees(),
            ci.size,
            ci.local_influence * 100.0
        );
    }

    // 5. Own Armies
    let _ = writeln!(out, "\n## Your Armies");
    let mut own_armies = 0;
    for a in c.armies.iter().filter(|a| a.owner == me) {
        own_armies += 1;
        let eta = c
            .estimate_route_days(world, PursuitTarget::Army(a.id))
            .map_or_else(|| "idle".to_string(), |(km, d)| format!("marching {km:.0}km/~{d:.1}d"));
        let dest = a
            .waypoints
            .last()
            .map_or_else(String::new, |w| format!(" -> ({:.2},{:.2})", w.0.to_degrees(), w.1.to_degrees()));
        let sup = match a.supply {
            SupplyStatus::Supplied(_) => "Supplied",
            SupplyStatus::Strained(_) => "STRAINED",
            SupplyStatus::CutOff => "CUT OFF",
        };
        let mut flags = Vec::new();
        if a.embarked { flags.push("EMBARKED"); }
        if a.in_combat { flags.push("COMBAT"); }
        if a.flanked { flags.push("FLANKED"); }
        if a.is_routing() { flags.push("ROUTING"); }
        if a.is_fording() { flags.push("FORDING"); }
        if a.is_mustering() { flags.push("MUSTERING"); }
        let fstr = if flags.is_empty() { String::new() } else { format!(" [{}]", flags.join(" ")) };
        let cd = if a.order_cooldown > 0.1 {
            format!(" cmd_cd={:.1}d", a.order_cooldown)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "- A#{:<2} **{}** ({:.2}N, {:.2}E) | {}/{} | mor={:.0}% ent={:.0}% {sup} {:?} | {eta}{dest}{cd}{fstr}",
            a.id,
            a.name,
            a.lat.to_degrees(),
            a.lon.to_degrees(),
            fmt_men(a.men_k),
            fmt_men(a.target_men_k),
            a.morale * 100.0,
            a.entrenchment * 100.0,
            a.posture,
        );
        if let Some(g) = seat.generals.get(&("army".to_string(), a.id)) {
            let _ = writeln!(
                out,
                "  - Commander: **{}** (`{}`) — \"{}\"",
                g.name, g.autonomy, g.intent
            );
        }
    }
    if own_armies == 0 {
        let _ = writeln!(out, "- (No armies currently fielded.)");
    }

    // 6. Own Fleets & Scouts
    let _ = writeln!(out, "\n## Your Fleets & Scouts");
    let mut naval_cnt = 0;
    for f in c.fleets.iter().filter(|f| f.owner == me) {
        naval_cnt += 1;
        let eta = c
            .estimate_route_days(world, PursuitTarget::Fleet(f.id))
            .map_or_else(|| "stationed".to_string(), |(km, d)| format!("sailing {km:.0}km/~{d:.1}d"));
        let dest = f
            .waypoints
            .last()
            .map_or_else(String::new, |w| format!(" -> ({:.2},{:.2})", w.0.to_degrees(), w.1.to_degrees()));
        let comb = if f.in_combat { " [COMBAT]" } else { "" };
        let _ = writeln!(
            out,
            "- F#{:<2} **{}** ({:.2}N, {:.2}E) | hull={:.0}% {:?} | {eta}{dest}{comb}",
            f.id,
            f.name,
            f.lat.to_degrees(),
            f.lon.to_degrees(),
            f.strength,
            f.posture
        );
        if let Some(g) = seat.generals.get(&("fleet".to_string(), f.id)) {
            let _ = writeln!(
                out,
                "  - Commander: **{}** (`{}`) — \"{}\"",
                g.name, g.autonomy, g.intent
            );
        }
    }
    for s in c.scouts.iter().filter(|s| s.owner == me) {
        naval_cnt += 1;
        let eta = c
            .estimate_route_days(world, PursuitTarget::Scout(s.id))
            .map_or_else(|| "idle".to_string(), |(km, d)| format!("moving {km:.0}km/~{d:.1}d"));
        let _ = writeln!(
            out,
            "- S#{:<2} **{}** ({:.2}N, {:.2}E) | hp={:.0}% | {eta}",
            s.id,
            s.name,
            s.lat.to_degrees(),
            s.lon.to_degrees(),
            s.health
        );
    }
    if naval_cnt == 0 {
        let _ = writeln!(out, "- (No fleets or scouts.)");
    }

    // 7. Spotted Rival Forces & Intel Ghosts (strictly from this seat's fog-filtered PolityView!)
    let _ = writeln!(out, "\n## Spotted Foreign Forces (Live Vision & Recent Ghosts)");
    let mut spotted = 0;
    for a in c.armies.iter().filter(|a| a.owner != me) {
        spotted += 1;
        let emb = if a.embarked { " [EMBARKED]" } else { "" };
        let comb = if a.in_combat { " [COMBAT]" } else { "" };
        let _ = writeln!(
            out,
            "- LIVE Army A#{} [{}] {} ({:.2}N, {:.2}E) ~{} mor={:.0}%{emb}{comb}",
            a.id,
            c.polity_name(a.owner),
            a.name,
            a.lat.to_degrees(),
            a.lon.to_degrees(),
            fmt_men(a.men_k),
            a.morale * 100.0
        );
    }
    for f in c.fleets.iter().filter(|f| f.owner != me) {
        spotted += 1;
        let comb = if f.in_combat { " [COMBAT]" } else { "" };
        let _ = writeln!(
            out,
            "- LIVE Fleet F#{} [{}] {} ({:.2}N, {:.2}E) hull={:.0}%{comb}",
            f.id,
            c.polity_name(f.owner),
            f.name,
            f.lat.to_degrees(),
            f.lon.to_degrees(),
            f.strength
        );
    }
    for s in c.scouts.iter().filter(|s| s.owner != me) {
        spotted += 1;
        let _ = writeln!(
            out,
            "- LIVE Scout S#{} [{}] {} ({:.2}N, {:.2}E)",
            s.id,
            c.polity_name(s.owner),
            s.name,
            s.lat.to_degrees(),
            s.lon.to_degrees()
        );
    }
    for g in c.intel.iter().filter(|g| !g.live_visible && g.owner != me) {
        spotted += 1;
        let kind = match g.kind {
            ContactKind::Army => format!("Army ~{}", fmt_men(g.size_val)),
            ContactKind::Fleet => format!("Fleet {:.0}%", g.size_val),
            ContactKind::Scout => "Scout".to_string(),
        };
        let _ = writeln!(
            out,
            "- GHOST {kind} [{}] {} last seen ({:.2}N, {:.2}E) {:.0}d ago",
            c.polity_name(g.owner),
            g.name,
            g.lat.to_degrees(),
            g.lon.to_degrees(),
            g.age_days(c.sim_days)
        );
    }
    if spotted == 0 {
        let _ = writeln!(out, "- (No foreign forces currently visible or in recent intel memory.)");
    }

    // 8. Foreign Cities Directory (geographic reference)
    let cap_ll = c
        .cities
        .iter()
        .find(|x| x.owner == me && x.is_capital)
        .or_else(|| c.cities.iter().find(|x| x.owner == me))
        .map(|x| (x.lat, x.lon));
    let _ = writeln!(out, "\n## Foreign Cities Reference");
    for (i, other) in c.polities.iter().enumerate() {
        if i == me || !other.alive {
            continue;
        }
        let mut list: Vec<String> = Vec::new();
        for ci in c.cities.iter().filter(|x| x.owner == i) {
            let port = if ci.harbour.is_some() { "*" } else { "" };
            let cap = if ci.is_capital { "(Cap)" } else { "" };
            let dist = cap_ll.map_or(String::new(), |(la, lo)| {
                format!(" {:.0}km", great_circle_km(la, lo, ci.lat, ci.lon))
            });
            let siege = if ci.siege > 0.05 {
                format!(" SIEGE:{:.0}%", ci.siege * 100.0)
            } else {
                String::new()
            };
            list.push(format!(
                "{}{port}{cap}({:.1},{:.1}{dist}{siege})",
                ci.name,
                ci.lat.to_degrees(),
                ci.lon.to_degrees()
            ));
        }
        if !list.is_empty() {
            let _ = writeln!(out, "- **{}**: {}", other.name, list.join(", "));
        }
    }

    // 9. Recent Chronicle Events
    let new_events: Vec<&natural_frontiers::campaign::LogEntry> = c
        .log
        .iter()
        .filter(|e| e.seq > seat.last_seen_log_seq)
        .collect();
    if !new_events.is_empty() {
        let _ = writeln!(out, "\n## New Chronicle Events");
        for e in new_events.iter().rev().take(15).rev() {
            let _ = writeln!(out, "- D{:.0}: {}", e.day, e.text);
        }
    }

    out
}

fn build_spectator_summary(st: &ArenaState) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let sim_days = st.seats.first().map_or(0.0, |s| s.campaign.sim_days);
    let _ = writeln!(out, "# Spectator Summary — Day {:.1}", sim_days);

    if let Some(s0) = st.seats.first() {
        let c = &s0.campaign;
        if let Some(go) = &c.game_over {
            let _ = writeln!(out, "\n**GAME OVER:** {go}");
        }
        let _ = writeln!(out, "\n## Standings");
        let mut rows: Vec<(usize, &str, usize, f32, f32, f32, f32)> = c
            .polities
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let cities = c.cities.iter().filter(|ci| ci.owner == i).count();
                (i, p.name.as_str(), cities, p.land_mass, p.treasury, p.net_income, p.casualties_k)
            })
            .collect();
        rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.3.total_cmp(&a.3)));
        for (i, name, cities, land, gold, net, dead) in rows {
            let alive = c.polities[i].alive;
            let status = if alive { "" } else { " [FALLEN]" };
            let _ = writeln!(
                out,
                "- **{name}**{status}: {cities} cities, {land:.0}k km², {gold:.0}g ({net:+.1}/d), {dead:.1}k war dead"
            );
        }

        let mut wars = Vec::new();
        let mut alliances = Vec::new();
        for i in 0..c.polities.len() {
            for j in (i + 1)..c.polities.len() {
                if !c.polities[i].alive || !c.polities[j].alive {
                    continue;
                }
                match c.relations[i][j].state {
                    DipState::War => wars.push(format!("{} vs {}", c.polities[i].name, c.polities[j].name)),
                    DipState::Alliance => alliances.push(format!("{} + {}", c.polities[i].name, c.polities[j].name)),
                    DipState::Peace => {}
                }
            }
        }
        let _ = writeln!(
            out,
            "\n- **Active Wars**: {}",
            if wars.is_empty() { "None".into() } else { wars.join(", ") }
        );
        let _ = writeln!(
            out,
            "- **Alliances**: {}",
            if alliances.is_empty() { "None".into() } else { alliances.join(", ") }
        );
    }

    let lobby_players: Vec<(PlayerId, String)> = st
        .seats
        .first()
        .and_then(|s| s.client.lobby.as_ref())
        .map(|l| l.players.iter().map(|p| (p.player_id, p.name.clone())).collect())
        .unwrap_or_default();

    let new_chat: Vec<&ChatMessage> = st
        .spectator_chat_log
        .iter()
        .filter(|m| m.id > st.last_spectator_chat_id)
        .collect();
    if !new_chat.is_empty() {
        let _ = writeln!(out, "\n## New Diplomatic Transcript (Public + All DMs)");
        for m in &new_chat {
            let tag = match &m.channel {
                ChatChannel::Table => "[PUBLIC]".to_string(),
                ChatChannel::Private(ms) => {
                    let names: Vec<String> = ms
                        .iter()
                        .filter(|&&id| id != m.from)
                        .map(|&id| {
                            lobby_players
                                .iter()
                                .find(|(pid, _)| *pid == id)
                                .map_or_else(|| format!("P{}", id.0), |(_, n)| n.clone())
                        })
                        .collect();
                    format!("[DM -> {}]", names.join(", "))
                }
            };
            let _ = writeln!(out, "- D{:.0} {tag} **{}**: {}", m.sim_day, m.from_name, m.text);
        }
    }
    if st.spectator_dispatches.len() > st.last_spectator_dispatch_idx {
        let _ = writeln!(out, "\n## Live Field General Actions");
        for d in &st.spectator_dispatches[st.last_spectator_dispatch_idx..] {
            let tag = if d.unit_kind == "fleet" { "F" } else { "A" };
            let status = if d.ok { "OK" } else { "ERR" };
            let _ = writeln!(
                out,
                "- D{:.1} [{}] **{}** ({tag}#{}) [{status} {:.0}%]: `{}` — {}",
                d.sim_days,
                d.nation,
                d.general_name,
                d.unit_id,
                d.confidence * 100.0,
                d.chosen,
                d.description
            );
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Crisp 2D Fog-Honest Tactical PNG Renderer (720x420)
// ---------------------------------------------------------------------------

fn theater_bounds_deg(theater: &str) -> (f32, f32, f32, f32) {
    // (lat_min, lat_max, lon_min, lon_max)
    match theater {
        "Europe & Med" => (24.0, 63.0, -11.0, 44.0),
        "Ancient Med" => (24.0, 52.0, -10.0, 46.0),
        "Warring States" => (22.0, 45.0, 100.0, 128.0),
        "Eurasia" => (8.0, 66.0, 18.0, 145.0),
        "Americas" => (-56.0, 62.0, -135.0, -32.0),
        _ => (-55.0, 72.0, -180.0, 180.0),
    }
}

fn render_tactical_map_png(
    path: &Path,
    world: &ContinuumWorld,
    theater: &str,
    c: &Campaign,
    snap: &FieldSnapshot,
    me: usize,
) -> Result<(), String> {
    const W: usize = 720;
    const H: usize = 420;
    let (lat_min, lat_max, lon_min, lon_max) = theater_bounds_deg(theater);
    let vision_grid = c.vision_grid_for(snap, me);

    let mut rgb = vec![0u8; W * H * 3];

    let px_to_latlon = |px: usize, py: usize| -> (f32, f32) {
        let fx = (px as f32 + 0.5) / W as f32;
        let fy = (py as f32 + 0.5) / H as f32;
        let lat_deg = lat_max - fy * (lat_max - lat_min);
        let lon_deg = lon_min + fx * (lon_max - lon_min);
        (lat_deg.to_radians(), lon_deg.to_radians())
    };
    let latlon_to_px = |lat_rad: f32, lon_rad: f32| -> Option<(i32, i32)> {
        let lat_d = lat_rad.to_degrees();
        let lon_d = lon_rad.to_degrees();
        let fx = (lon_d - lon_min) / (lon_max - lon_min);
        let fy = (lat_max - lat_d) / (lat_max - lat_min);
        if (-0.02..=1.02).contains(&fx) && (-0.02..=1.02).contains(&fy) {
            Some(((fx * W as f32) as i32, (fy * H as f32) as i32))
        } else {
            None
        }
    };

    // 1. Base geography + fog-masked influence fluid.
    for py in 0..H {
        for px in 0..W {
            let (lat, lon) = px_to_latlon(px, py);
            let (u, v) = latlon_to_uv(lat, lon);
            let wx = ((u * world.width as f32) as usize).min(world.width - 1);
            let wy = ((v * world.height as f32) as usize).min(world.height - 1);
            let wi = wy * world.width + wx;
            let is_land = world.is_land_px(wx, wy, c.era);

            let sx = ((u * SNAP_W as f32) as usize).min(SNAP_W - 1);
            let sy = ((v * SNAP_H as f32) as usize).min(SNAP_H - 1);
            let si = sy * SNAP_W + sx;
            let vis = vision_grid.get(si).copied().unwrap_or(1.0);
            let in_fog = c.fog_enabled && vis < 0.35;

            let (mut r, mut g, mut b) = if is_land {
                let alb = world.albedo_rgb[wi];
                let elev = (world.elev_m[wi] / 3000.0).clamp(0.0, 1.0);
                let shade = 0.85 - 0.32 * elev;
                (
                    alb[0] as f32 * shade,
                    alb[1] as f32 * shade,
                    alb[2] as f32 * shade,
                )
            } else {
                (26.0, 42.0, 62.0)
            };

            if is_land && world.river_rank[wi] >= 2 {
                r = r * 0.45 + 55.0 * 0.55;
                g = g * 0.45 + 105.0 * 0.55;
                b = b * 0.45 + 150.0 * 0.55;
            }

            // Blend influence fluid from this seat's own fog-masked FieldSnapshot.
            let cell = if is_land { &snap.land[si] } else { &snap.sea[si] };
            let mut best_p = EMPTY_POLITY;
            let mut best_v = 0.0f32;
            for k in 0..4 {
                if cell.ids[k] != EMPTY_POLITY && cell.vals[k] > best_v {
                    best_v = cell.vals[k];
                    best_p = cell.ids[k];
                }
            }
            if best_p != EMPTY_POLITY && best_v > 0.04 {
                if let Some(pol) = c.polities.get(best_p as usize) {
                    let alpha = if is_land {
                        (best_v * 0.72).clamp(0.0, 0.58)
                    } else {
                        (best_v * 0.42).clamp(0.0, 0.34)
                    };
                    r = r * (1.0 - alpha) + pol.color[0] * 255.0 * alpha;
                    g = g * (1.0 - alpha) + pol.color[1] * 255.0 * alpha;
                    b = b * (1.0 - alpha) + pol.color[2] * 255.0 * alpha;
                }
            }

            if in_fog {
                r *= 0.62;
                g *= 0.64;
                b *= 0.70;
            }

            let o = (py * W + px) * 3;
            rgb[o] = r.clamp(0.0, 255.0) as u8;
            rgb[o + 1] = g.clamp(0.0, 255.0) as u8;
            rgb[o + 2] = b.clamp(0.0, 255.0) as u8;
        }
    }

    // 2. Subtle 10-degree lat/lon graticule.
    let mut lat_g = (lat_min / 10.0).ceil() * 10.0;
    while lat_g < lat_max {
        if let Some((_, py)) = latlon_to_px(lat_g.to_radians(), lon_min.to_radians()) {
            if (0..H as i32).contains(&py) {
                for px in 0..W {
                    blend_px(&mut rgb, W, H, px as i32, py, [220, 225, 235], 0.22);
                }
                draw_text(&mut rgb, W, H, 4, py - 8, &format!("{lat_g:.0}N"), [220, 230, 240]);
            }
        }
        lat_g += 10.0;
    }
    let mut lon_g = (lon_min / 10.0).ceil() * 10.0;
    while lon_g < lon_max {
        if let Some((px, _)) = latlon_to_px(lat_max.to_radians(), lon_g.to_radians()) {
            if (0..W as i32).contains(&px) {
                for py in 0..H {
                    blend_px(&mut rgb, W, H, px, py as i32, [220, 225, 235], 0.22);
                }
                let lbl = if lon_g < 0.0 {
                    format!("{:.0}W", -lon_g)
                } else {
                    format!("{:.0}E", lon_g)
                };
                draw_text(&mut rgb, W, H, px + 3, 4, &lbl, [220, 230, 240]);
            }
        }
        lon_g += 10.0;
    }

    // 3. Draw cities.
    for ci in &c.cities {
        let Some((px, py)) = latlon_to_px(ci.lat, ci.lon) else { continue };
        let col = c
            .polities
            .get(ci.owner)
            .map_or([220, 220, 220], |p| [
                (p.color[0] * 255.0) as u8,
                (p.color[1] * 255.0) as u8,
                (p.color[2] * 255.0) as u8,
            ]);
        let rad = if ci.is_capital { 4 } else { 3 };
        fill_rect(&mut rgb, W, H, px - rad - 1, py - rad - 1, 2 * rad + 3, 2 * rad + 3, [15, 15, 18]);
        fill_rect(&mut rgb, W, H, px - rad, py - rad, 2 * rad + 1, 2 * rad + 1, col);
        if ci.is_capital || ci.owner == me {
            let lbl_col = if ci.owner == me { [255, 250, 220] } else { [225, 225, 225] };
            draw_text(&mut rgb, W, H, px + rad + 3, py - 3, &ci.name, lbl_col);
        }
    }

    // 4. Draw ghosts (faded ? markers).
    for g in c.intel.iter().filter(|g| !g.live_visible && g.owner != me) {
        let Some((px, py)) = latlon_to_px(g.lat, g.lon) else { continue };
        draw_circle(&mut rgb, W, H, px, py, 4, [180, 175, 155]);
        draw_text(&mut rgb, W, H, px + 6, py - 3, "?", [210, 200, 165]);
    }

    // 5. Draw live visible armies, fleets, scouts.
    for a in &c.armies {
        let Some((px, py)) = latlon_to_px(a.lat, a.lon) else { continue };
        let mine = a.owner == me;
        let fill = if mine { [255, 255, 255] } else { [255, 95, 85] };
        draw_circle(&mut rgb, W, H, px, py, 5, [10, 10, 14]);
        draw_circle(&mut rgb, W, H, px, py, 4, fill);
        let tag = if mine { format!("A{}", a.id) } else { format!("!A{}", a.id) };
        draw_text(&mut rgb, W, H, px + 6, py - 7, &tag, fill);
    }
    for f in &c.fleets {
        let Some((px, py)) = latlon_to_px(f.lat, f.lon) else { continue };
        let mine = f.owner == me;
        let fill = if mine { [120, 235, 255] } else { [255, 150, 90] };
        draw_diamond(&mut rgb, W, H, px, py, 5, [10, 10, 14]);
        draw_diamond(&mut rgb, W, H, px, py, 4, fill);
        let tag = if mine { format!("F{}", f.id) } else { format!("!F{}", f.id) };
        draw_text(&mut rgb, W, H, px + 6, py - 7, &tag, fill);
    }
    for s in &c.scouts {
        let Some((px, py)) = latlon_to_px(s.lat, s.lon) else { continue };
        let mine = s.owner == me;
        let fill = if mine { [255, 235, 110] } else { [255, 130, 170] };
        draw_circle(&mut rgb, W, H, px, py, 3, fill);
        let tag = if mine { format!("S{}", s.id) } else { format!("!S{}", s.id) };
        draw_text(&mut rgb, W, H, px + 5, py - 6, &tag, fill);
    }

    // Banner at bottom-left.
    fill_rect(&mut rgb, W, H, 0, H as i32 - 16, W as i32, 16, [12, 16, 22]);
    let banner = format!(
        "{} | DAY {:.0} | WHITE=YOUR ARMIES  CYAN=FLEETS  RED!=SPOTTED ENEMIES  DIM=FOG",
        c.polity_name(me).to_ascii_uppercase(),
        c.sim_days
    );
    draw_text(&mut rgb, W, H, 6, H as i32 - 12, &banner, [230, 235, 240]);

    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(file, W as u32, H as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| format!("png header: {e}"))?;
    writer.write_image_data(&rgb).map_err(|e| format!("png write: {e}"))?;
    Ok(())
}

fn set_px(rgb: &mut [u8], w: usize, h: usize, x: i32, y: i32, col: [u8; 3]) {
    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
        let o = (y as usize * w + x as usize) * 3;
        rgb[o] = col[0];
        rgb[o + 1] = col[1];
        rgb[o + 2] = col[2];
    }
}

fn blend_px(rgb: &mut [u8], w: usize, h: usize, x: i32, y: i32, col: [u8; 3], a: f32) {
    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
        let o = (y as usize * w + x as usize) * 3;
        rgb[o] = (rgb[o] as f32 * (1.0 - a) + col[0] as f32 * a) as u8;
        rgb[o + 1] = (rgb[o + 1] as f32 * (1.0 - a) + col[1] as f32 * a) as u8;
        rgb[o + 2] = (rgb[o + 2] as f32 * (1.0 - a) + col[2] as f32 * a) as u8;
    }
}

fn fill_rect(rgb: &mut [u8], w: usize, h: usize, x: i32, y: i32, rw: i32, rh: i32, col: [u8; 3]) {
    for dy in 0..rh {
        for dx in 0..rw {
            set_px(rgb, w, h, x + dx, y + dy, col);
        }
    }
}

fn draw_circle(rgb: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, r: i32, col: [u8; 3]) {
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                set_px(rgb, w, h, cx + dx, cy + dy, col);
            }
        }
    }
}

fn draw_diamond(rgb: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, r: i32, col: [u8; 3]) {
    for dy in -r..=r {
        for dx in -r..=r {
            if dx.abs() + dy.abs() <= r {
                set_px(rgb, w, h, cx + dx, cy + dy, col);
            }
        }
    }
}

/// Tiny 5x7 uppercase ASCII bitmap font with 1px dark drop shadow.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04],
        _ => [0; 7],
    }
}

fn draw_text(rgb: &mut [u8], w: usize, h: usize, x: i32, y: i32, text: &str, col: [u8; 3]) {
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph_5x7(ch);
        for (row, &bits) in g.iter().enumerate() {
            for col_i in 0..5 {
                if (bits >> (4 - col_i)) & 1 != 0 {
                    set_px(rgb, w, h, cx + col_i + 1, y + row as i32 + 1, [8, 10, 14]);
                    set_px(rgb, w, h, cx + col_i, y + row as i32, col);
                }
            }
        }
        cx += 6;
    }
}
