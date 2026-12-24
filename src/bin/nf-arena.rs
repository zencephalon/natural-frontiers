//! Multi-agent arena bridge for Natural Frontiers.
//!
//! Connects one fog-honest [`ClientSession`] per LLM-controlled nation to a
//! running desktop spectator host (`NF_ARENA_BIND=127.0.0.1:7879`) and exposes
//! a local HTTP/JSON control API (`--listen 127.0.0.1:7880`) that dumps
//! per-nation fog-filtered briefings + 2D tactical PNG maps and submits
//! structured orders, diplomatic chat/DMs, and ready votes.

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
    let (path, _query) = path_full.split_once('?').unwrap_or((path_full, ""));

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

    let (code, resp_json) = route_request(method, path, &body_str, &state);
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

fn route_request(method: &str, path: &str, body: &str, state: &Arc<Mutex<ArenaState>>) -> (u16, Value) {
    match (method, path) {
        ("GET", "/status") => {
            let st = state.lock().unwrap();
            (200, build_status_json(&st))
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

    let seats_json: Vec<Value> = st
        .seats
        .iter()
        .map(|s| {
            let p = s.campaign.polities.get(s.polity_idx);
            let alive = p.map_or(false, |x| x.alive);
            let treasury = p.map_or(0.0, |x| x.treasury);
            let net_income = p.map_or(0.0, |x| x.net_income);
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
                "treasury": (treasury * 10.0).round() / 10.0,
                "net_income": (net_income * 100.0).round() / 100.0,
                "unread_chat": unread_chat,
                "has_view": s.client.view.is_some(),
                "disconnected": s.client.disconnected,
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
        "seats": seats_json,
    })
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
    ready: bool,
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

        // 2. Translate & send commands.
        let seat = &mut st.seats[idx];
        for raw_cmd in &payload.commands {
            let label = raw_cmd
                .get("cmd")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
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
    if let Some(sup) = &c.supremacy {
        let holder = c.polity_name(sup.polity);
        let _ = writeln!(
            out,
            "\n**SUPREMACY CLAIM:** {holder} holds supremacy ({:.1} / 240 days held)!",
            sup.progress_days
        );
    }

    // Previous turn command acks/errors.
    if !seat.last_action_feedback.is_empty() {
        let _ = writeln!(out, "\n## Last Turn Order Results");
        for line in &seat.last_action_feedback {
            let _ = writeln!(out, "- {line}");
        }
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
    let _ = writeln!(out, "\n## Treasury, Manpower & Research");
    let _ = writeln!(
        out,
        "- Treasury: **{:.1}g** | Net: **{:+.2}g/d** (gross {:.2}: harvest {:.2}, trade {:.2}; upkeep {:.2}, admin {:.2}, graft {:.2})",
        p.treasury, p.net_income, p.gross_income, p.harvest_income, p.trade_income, p.upkeep, p.admin_cost, p.graft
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
    let _ = writeln!(
        out,
        "- Territory: {:.0}k km² land, {:.0}k km² sea | Active Tech: {} (+{:.2} RP/d, patronage: {:?})",
        p.land_mass, p.sea_mass, active_tech, p.tech.rp_per_day, p.tech.funding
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
        let _ = writeln!(
            out,
            "- **{}** (id={i}): **{:?}** | cities={city_cnt}, land={:.0}k km², sea={:.0}k km² | friction={:.0}, opinion={:+.0}{truce}{war_sc}",
            other.name, rel.state, other.land_mass, other.sea_mass, rel.friction, rel.opinion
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
        let _ = writeln!(
            out,
            "- C#{:<2} **{}**{cap}{port} ({:.2}N, {:.2}E) | {tier}({:.2}) hold={:.0}% | blds=[{bstr}]{prog}{unrest}{siege}{under_const}",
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
