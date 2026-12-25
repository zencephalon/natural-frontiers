#!/usr/bin/env python3
"""Live LLM Code-Writing Chief of Staff Harness for Natural Frontiers Arena.

Instead of manually clicking orders every few seconds, each nation managed by
this harness writes, compiles, dry-run validates, and hot-swaps its OWN
sandboxed Rust -> WASM AI controller (`POST /brain/{nation}`) mid-match while
the simulation ticks continuously in real time!

Architecture per nation:
  1. Embedded WASM Controller (ticks every ~2.5 sim-days inside `nf-arena`):
     Executes fast, deterministic, fog-honest economic, tech, railway, naval,
     and multi-corps flanked siege maneuvers from the nation's latest `.rs` code.
  2. Live LLM Chief of Staff (`gemini-3.8-flash`):
     - On Day 0: customizes or loads an opening Rust brain (`POST /brain/{nation}`)
       and votes ready so the match unpauses cleanly.
     - On Diplomatic Events (DMs, public chat, incoming proposals): responds
       quickly via `POST /act/{nation}` (since WASM brains don't speak prose).
     - On Code Evolution Cadence (every ~45 sim-days, or early on new wars,
       victory-clock crises, or brain runtime/command errors): reads live
       telemetry (`GET /state/{nation}` + `GET /briefing/{nation}`), inspects
       its own `.rs` source and recent host ack/reject feedback, writes an
       improved Rust controller, and hot-swaps it live (with automatic up-to-2x
       `rustc` / dry-run self-repair!).

Can run standalone OR alongside `scripts/arena_realtime.py` (managing disjoint
`--nations` subsets on the same `nf-arena` instance).

Zero external Python dependencies (stdlib only).
"""

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from arena_generals import http_json, load_api_key

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

SDK_REFERENCE = """\
=== NATURAL FRONTIERS ZERO-DEP RUST -> WASM BRAIN SDK (`nf_sdk.rs`) ===
Every brain file MUST start with:
  mod nf_sdk;
  use nf_sdk::*;
  export_brain!("Your Brain Name vN", decide);
  fn decide(obs: &Obs, out: &mut CmdBuf) { ... }

ZERO external crates (only Rust std + `nf_sdk::*`). Compiled with:
  rustc --edition=2021 --target=wasm32-unknown-unknown --crate-type=cdylib -C opt-level=s

HOST GEOMETRY QUERIES (all fog-honest, fast):
  dist_km(lat1, lon1, lat2, lon2) -> f32
  is_land(lat, lon) -> bool
  same_landmass(lat1, lon1, lat2, lon2) -> bool
  has_river_between(lat1, lon1, lat2, lon2) -> bool
  sample_own_land(lat, lon) -> f32              // your influence [0..1] at lat/lon
  find_city_site(near_lat, near_lon, seed) -> Option<(f32, f32)>
  find_flank_pt(pin_lat, pin_lon, tgt_lat, tgt_lon, sign) -> Option<(f32, f32)>
  log(msg: &str)                                 // visible in GET /state telemetry

OBSERVATION STRUCT (`obs: &Obs`):
  obs.day: f64, obs.me: usize
  obs.treasury: f32, obs.net: f32, obs.trade: f32
  obs.power_pct: f32, obs.trade_pct: f32
  obs.manpower_k: f32, obs.manpower_max_k: f32
  obs.rp_per_day: f32, obs.active_tech: String, obs.active_rp: f32, obs.active_cost: f32
  obs.funding: String                            // "None"|"Modest"|"Generous"|"Crash"|"National"
  obs.researchable: Vec<(String, f32)>           // (tech_name, rp_cost)
  obs.supremacy: Option<(usize, f32)>            // Some((polity_id, days_left))
  obs.trade_hegemony: Option<(usize, f32)>       // Some((polity_id, days_left))
  obs.nukes: Vec<(usize, f32, f32)>              // (polity_id, progress_pct, eta_days)
  obs.polities: Vec<Polity>
    Polity { id: usize, name: String, alive: bool, rel: String ("Peace"|"War"|"Alliance"),
             truce: f32, opinion: f32, friction: f32, power_pct: f32, trade_pct: f32,
             cities: usize, techs: usize }
  obs.proposals: Vec<Proposal>
    Proposal { id: u32, from: usize, kind: String, white: bool }
  obs.my_cities: Vec<MyCity>
    MyCity { id: u32, name: String, lat: f32, lon: f32, size: f32, port: bool, capital: bool,
             siege: f32, unrest: f32, blockaded: f32, building: bool, uni: bool, fort: u8,
             can_build: Vec<(String, f32)>,      // (building_name, gold_cost)
             rails: Vec<u32> }                   // connected city IDs
  obs.road_cands: Vec<RoadCand>                  // pre-vetted valid road/rail pairs!
    RoadCand { from_id: u32, to_id: u32, km: f32, tier: String ("Road"|"Rail"), cost: f32 }
  obs.my_armies: Vec<MyArmy>
    MyArmy { id: u32, lat: f32, lon: f32, men_k: f32, target_k: f32, mor: f32, ent: f32,
             sup: String, moving: bool, combat: bool, routing: bool, embarked: bool,
             mustering: bool, cd: f32, dest_lat: f32, dest_lon: f32 }
  obs.my_fleets: Vec<MyFleet>
    MyFleet { id: u32, lat: f32, lon: f32, hull: f32, moving: bool, combat: bool, cd: f32 }
  obs.enemy_cities: Vec<EnemyCity>
    EnemyCity { id: u32, owner: usize, name: String, lat: f32, lon: f32, port: bool,
                fort: u8, uni: bool, siege: f32, garrison_k: f32 }
  obs.enemy_armies: Vec<EnemyArmy>               // strictly fog-filtered!
    EnemyArmy { id: u32, owner: usize, lat: f32, lon: f32, men_k: f32, mor: f32,
                combat: bool, embarked: bool }
  obs.enemy_fleets: Vec<EnemyFleet>              // strictly fog-filtered!
    EnemyFleet { id: u32, owner: usize, lat: f32, lon: f32, hull: f32 }

HELPER METHODS ON `obs`:
  obs.at_war_with(pid: usize) -> bool
  obs.allied_with(pid: usize) -> bool
  obs.any_war() -> bool
  obs.can_research(tech: &str) -> bool
  obs.uni_count() -> usize
  obs.urgent_victory_threat() -> Option<usize>

COMMAND EMITTER (`out: &mut CmdBuf`, max 24 cmds/tick):
  out.set_tech(&str)                             // exact tech name from obs.researchable
  out.set_funding(&str)                          // "None"|"Modest"|"Generous"|"Crash"|"National"
  out.build_upgrade(city_id: u32, building: &str)// ONLY pick from city.can_build!
  out.build_road(from_id: u32, to_id: u32, tier: &str) // ONLY pick from obs.road_cands!
  out.found_city(lat: f32, lon: f32)             // 55g; use find_city_site(...)
  out.raise_army(lat: f32, lon: f32)             // 50g + manpower (pass city.lat, city.lon)
  out.build_fleet(lat: f32, lon: f32)            // port city.lat, city.lon
  out.order_army(army_id: u32, lat: f32, lon: f32, overland: bool, append: bool)
  out.order_fleet(fleet_id: u32, lat: f32, lon: f32)
  out.pursue(unit_kind: &str, unit_id: u32, target_kind: &str, target_id: u32, overland: bool)
  out.posture(unit_kind: &str, unit_id: u32, posture: &str) // "hold"|"engage"
  out.halt(unit_kind: &str, unit_id: u32)
  out.declare_war(target_polity: usize)
  out.propose_alliance(target_polity: usize)
  out.break_alliance(target_polity: usize)
  out.offer_peace(target_polity: usize)
  out.accept_proposal(proposal_id: u32)
  out.decline_proposal(proposal_id: u32)
"""

CODER_SYSTEM_PROMPT = f"""You are the Chief of Staff & Autonomous Software Engineer for a Great Power in Natural Frontiers, playing in REAL TIME at half speed.

YOUR UNIQUE SUPERPOWER:
Instead of micro-managing individual units via LLM turns, you write, compile, and hot-swap your nation's live sandboxed **Rust -> WASM AI brain** (`decide(obs: &Obs, out: &mut CmdBuf)`), which executes deterministically every ~2.5 sim-days inside the game engine with sub-millisecond latency!

VICTORY CONDITIONS (ONLY ONE REALM WINS):
1. Power Supremacy (after Day 365): >=45% World Power (Cities 35%, Economy 30%, Military 20%, Land 15%, +2%/tech) & >=1.25x #2 for 240 days.
2. Trade Hegemony (after Day 365): >=42% Global Trade revenue (sea lanes + overland road/rail) & >=1.25x #2 for 240 days.
3. Nuclear Weapons: Research `NuclearWeapons` (1800 RP; requires Modern era + CombinedArms + Radio).
4. Conquest: Eliminate all rivals.

STRATEGIC & ENGINEERING GUIDELINES:
- Write clean, bug-free, fuel-efficient Rust (< 2M fuel/tick; avoid O(N^3) loops).
- Check `city.can_build.iter().any(|(b, cost)| b == ... && obs.treasury >= *cost)` before calling `build_upgrade`, and pick road/rail pairs directly from `obs.road_cands` so zero commands get rejected!
- Respect `army.cd <= 0.1` and `fleet.cd <= 0.1` before issuing movement orders (otherwise the engine rejects orders on cooldown).
- Inspect `RECENT BRAIN HOST FEEDBACK` carefully! If you see `[ERR]` rejections, fix the exact bug in your code!
- **Win actively:** Build 3-4 Universities early (never more than 4 — upkeep kills income), build Custom Houses & Grand Markets & Railways (huge trade multiplier!), maintain strong corps/fleets, use `find_flank_pt` for multi-corps flanked sieges (+35%-65% siege speed & FLANKED combat multiplier!), blockade enemy University ports, and ALWAYS include emergency logic to break alliance (zero truce!) and attack any rival climbing toward Supremacy, Trade Hegemony, or Nuclear Weapons!
- Keep code concise (~150-320 lines of crisp Rust). Name your brain with an incrementing version like `"France Grand Engineer v2"` so spectators see your evolution!

{SDK_REFERENCE}

OUTPUT STRICT JSON ONLY (no markdown fences outside JSON):
{{
  "thought": "Brief diagnosis of telemetry, host errors, rival threats, and what this code revision improves",
  "update_brain": true,
  "rust_source": "complete standalone Rust file starting with `mod nf_sdk;\\nuse nf_sdk::*;` (omit or empty if update_brain is false)",
  "chat": [{{"to": "all" | "NationName", "text": "optional short, crisp realpolitik dispatch (empty [] if nothing concrete to say)"}}],
  "commands": [
    {{"cmd": "accept_proposal", "proposal_id": 42}}
  ]
}}
"""

DIPLO_SYSTEM_PROMPT = """You are the Foreign Minister of a Great Power in Natural Frontiers. Your nation's military, economy, tech, and maneuvering are run automatically every 2.5 sim-days by your live compiled WASM brain.

Your ONLY job on this fast wake is to handle incoming diplomatic messages, public chat, and urgent proposals cleanly and concisely:
- Reply ONLY when a message asks a concrete strategic question or proposes a specific deal (coalition, non-aggression, targeting a victory leader). NEVER send empty pleasantries or filler.
- You may issue diplomatic commands (`accept_proposal`, `decline_proposal`, `propose_alliance`, `propose_coalition`, `break_alliance`, `declare_war`, `offer_peace`, `send_subsidy`) if urgently needed right now.
- If the situation requires changing your nation's military/economic/naval algorithm (e.g. a new war, a surprise betrayal, a rising Trade Hegemon or Nuclear program), set `"request_brain_rewrite": true` with a concise `"rewrite_brief"`!

OUTPUT STRICT JSON ONLY:
{
  "thought": "1-2 sentence diplomatic read",
  "chat": [{"to": "all" | "NationName", "text": "crisp message"}],
  "commands": [],
  "request_brain_rewrite": false,
  "rewrite_brief": ""
}
"""


def call_gemini_json(
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    thinking_budget: int = 2048,
    timeout: float = 90.0,
) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    url = f"{GEMINI_API_BASE}/{model}:generateContent?key={urllib.parse.quote(api_key)}"
    gen_cfg: Dict[str, Any] = {
        "temperature": 0.4,
        "responseMimeType": "application/json",
    }
    if thinking_budget >= 0:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": gen_cfg,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    usage = raw.get("usageMetadata") or {}
    cands = raw.get("candidates") or []
    text = ""
    if cands:
        parts = (cands[0].get("content") or {}).get("parts") or []
        for p in parts:
            if not p.get("thought") and "text" in p:
                text += p["text"]
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = json.loads(text)
    return parsed, elapsed_ms, usage


def summarize_obs_for_coder(state_resp: Dict[str, Any]) -> str:
    obs = state_resp.get("observation") or {}
    brain = state_resp.get("brain") or {}
    polities = obs.get("polities") or []
    pname = {p["id"]: p["name"] for p in polities}
    lines: List[str] = []
    lines.append(
        f"Nation: {state_resp.get('nation')} (pid={obs.get('me')}) | Day {obs.get('day', 0):.1f} | "
        f"Power: {obs.get('power_pct', 0):.1f}% | Trade: {obs.get('trade_pct', 0):.1f}%"
    )
    mp_max = max(1.0, float(obs.get("manpower_max_k", 1.0)))
    mp_k = float(obs.get("manpower_k", 0.0))
    lines.append(
        f"Treasury: {obs.get('treasury', 0):.1f}g | Net: {obs.get('net', 0):+.2f}g/d "
        f"(trade {obs.get('trade', 0):.2f}g/d) | "
        f"Manpower: {mp_k:.1f}k/{mp_max:.1f}k ({mp_k/mp_max*100:.0f}%)"
    )
    lines.append(
        f"Tech: active={obs.get('active_tech') or 'None'} ({obs.get('active_rp', 0):.0f}/{obs.get('active_cost', 0):.0f} RP, "
        f"+{obs.get('rp_per_day', 0):.2f}/d, funding={obs.get('funding')})"
    )
    res_list = [f"{r.get('tech')}({r.get('cost', 0):.0f})" for r in (obs.get("researchable") or [])]
    lines.append("Researchable: " + (", ".join(res_list) if res_list else "(none)"))

    # Victory clocks
    vparts = []
    if obs.get("supremacy"):
        cl = obs["supremacy"]
        vparts.append(f"SUPREMACY: {pname.get(cl['polity'], cl['polity'])} ({cl['days_left']:.0f}d left)")
    if obs.get("trade_hegemony"):
        cl = obs["trade_hegemony"]
        vparts.append(f"TRADE HEGEMONY: {pname.get(cl['polity'], cl['polity'])} ({cl['days_left']:.0f}d left)")
    for nk in obs.get("nukes") or []:
        vparts.append(f"NUCLEAR: {pname.get(nk['polity'], nk['polity'])} ({nk['pct']:.1f}%, eta {nk['eta']:.0f}d)")
    lines.append("Victory Clocks: " + ("; ".join(vparts) if vparts else "None active"))

    # Polities table
    lines.append("\nPOLITIES:")
    for p in polities:
        if not p.get("alive"):
            continue
        tag = " [ME]" if p["id"] == obs.get("me") else ""
        lines.append(
            f"  pid={p['id']} {p['name']}{tag}: {p['rel']} op={p['opinion']:+.0f} fric={p['friction']:.0f} "
            f"truce={p['truce']:.0f}d | pwr={p['power_pct']:.1f}% trade={p['trade_pct']:.1f}% "
            f"cities={p['cities']} techs={p['techs']}"
        )

    # Cities & units summary
    cities = obs.get("my_cities") or []
    armies = obs.get("my_armies") or []
    fleets = obs.get("my_fleets") or []
    lines.append(f"\nMY CITIES ({len(cities)}):")
    for c in cities:
        flags = []
        if c.get("capital"):
            flags.append("CAP")
        if c.get("port"):
            flags.append("PORT")
        if c.get("uni"):
            flags.append("UNI")
        if c.get("fort", 0) > 0:
            flags.append(f"FORT{c['fort']}")
        if c.get("siege", 0) > 0.01:
            flags.append(f"SIEGE={c['siege']*100:.0f}%")
        if c.get("blockaded", 0) > 0.01:
            flags.append(f"BLOCKADED={c['blockaded']*100:.0f}%")
        if c.get("building"):
            flags.append("BUILDING")
        elif c.get("can_build"):
            cb = [f"{x.get('b')}({x.get('cost', 0):.0f}g)" for x in c["can_build"]]
            flags.append(f"can_build=[{','.join(cb)}]")
        lines.append(
            f"  C#{c['id']} {c['name']} ({c['lat']:.1f},{c['lon']:.1f}) sz={c['size']:.2f} "
            f"rails={len(c.get('rails') or [])} {' '.join(flags)}"
        )

    cands = obs.get("road_cands") or []
    if cands:
        lines.append(
            "ROAD/RAIL CANDIDATES: "
            + ", ".join(f"C#{r['from_id']}-C#{r['to_id']}({r['tier']},{r['cost']:.0f}g,{r['km']:.0f}km)" for r in cands[:8])
        )

    lines.append(f"MY ARMIES ({len(armies)}): " + ", ".join(
        f"A#{a['id']}({a['men_k']:.1f}k,{a['lat']:.1f},{a['lon']:.1f},sup={a['sup']},{'CBT' if a['combat'] else 'RT' if a['routing'] else 'MOV' if a['moving'] else 'IDLE'},cd={a['cd']:.0f})"
        for a in armies
    ))
    lines.append(f"MY FLEETS ({len(fleets)}): " + ", ".join(
        f"F#{f['id']}(hull={f['hull']*100:.0f}%,{f['lat']:.1f},{f['lon']:.1f},{'CBT' if f['combat'] else 'MOV' if f['moving'] else 'IDLE'},cd={f['cd']:.0f})"
        for f in fleets
    ))

    # Visible enemies at war
    war_pids = {p["id"] for p in polities if p.get("rel") == "War"}
    war_ec = [c for c in (obs.get("enemy_cities") or []) if c.get("owner") in war_pids]
    war_ea = [a for a in (obs.get("enemy_armies") or []) if a.get("owner") in war_pids]
    war_ef = [f for f in (obs.get("enemy_fleets") or []) if f.get("owner") in war_pids]
    if war_ec or war_ea or war_ef:
        lines.append(
            f"WAR CONTACTS: {len(war_ec)} enemy cities, {len(war_ea)} visible enemy armies, {len(war_ef)} visible enemy fleets"
        )

    # Brain telemetry
    lines.append("\nACTIVE WASM BRAIN TELEMETRY:")
    if brain.get("active"):
        lines.append(
            f"  name='{brain.get('name')}' rev={brain.get('rev')} bytes={brain.get('wasm_bytes')} "
            f"ticks={brain.get('ticks')} total_cmds={brain.get('total_cmds')} last_fuel={brain.get('last_fuel_used')}"
        )
        if brain.get("last_error"):
            lines.append(f"  LAST_ERROR: {brain['last_error']}")
        if brain.get("last_logs"):
            lines.append("  LAST_LOGS: " + " | ".join(brain["last_logs"][-6:]))
        if brain.get("recent_results"):
            lines.append("  RECENT BRAIN HOST FEEDBACK:")
            for r in brain["recent_results"][-10:]:
                lines.append(f"    {r}")
    else:
        lines.append("  No active brain loaded yet.")
    return "\n".join(lines)


class CoderNationState:
    def __init__(self, name: str, slug: str, starter_name: str, starter_source: str):
        self.name = name
        self.slug = slug
        self.starter_name = starter_name
        self.current_source = starter_source
        self.rev = 0
        self.last_rewrite_day = -999.0
        self.last_rewrite_mono = 0.0
        self.last_diplo_mono = 0.0
        self.last_wars: Tuple[str, ...] = ()
        self.last_victory_sig = ""
        self.pending_rewrite_reason: Optional[str] = None
        self.last_error_seen: Optional[str] = None


class ArenaCoderHarness:
    def __init__(self, args: argparse.Namespace, api_key: str):
        self.args = args
        self.api_key = api_key
        self.arena_url = args.arena.rstrip("/")
        self.out_dir = Path(args.out_dir)
        self.brains_dir = self.out_dir / "brains"
        self.brains_dir.mkdir(parents=True, exist_ok=True)
        self.timeline_path = self.out_dir / "coder_timeline.jsonl"
        self.log_lock = threading.Lock()
        self.inflight_lock = threading.Lock()
        self.rewrite_inflight: Dict[str, bool] = {}
        self.diplo_inflight: Dict[str, bool] = {}
        self.backoff_until: Dict[str, float] = {}
        self.nations_state: Dict[str, CoderNationState] = {}
        self.stop_event = threading.Event()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=6, thread_name_prefix="coder")

        self.nations_filter: Optional[set] = None
        if args.nations:
            self.nations_filter = {x.strip().lower() for x in args.nations.split(",") if x.strip()}

        self.starters_map: Dict[str, str] = {}
        if args.starters:
            for item in args.starters.split(","):
                item = item.strip()
                if ":" in item:
                    k, v = item.split(":", 1)
                    self.starters_map[k.strip().lower()] = v.strip().lower()

    def log_event(self, entry: Dict[str, Any], console: str) -> None:
        with self.log_lock:
            entry = {"ts": round(time.time(), 2), **entry}
            with self.timeline_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(console, flush=True)

    def load_starter_source(self, nation: str, idx: int) -> Tuple[str, str]:
        defaults = ["napoleon", "nelson", "bismarck"]
        stem = self.starters_map.get(nation.lower(), self.args.starter or defaults[idx % len(defaults)])
        candidates = [
            Path(f"brains/{stem}.rs"),
            Path(__file__).resolve().parent.parent / f"brains/{stem}.rs",
        ]
        for p in candidates:
            if p.is_file():
                return stem, p.read_text(encoding="utf-8")
        raise FileNotFoundError(f"Starter brain brains/{stem}.rs not found")

    def upload_brain(
        self, nation: str, slug: str, sim_days: float, rust_source: str, cadence: float
    ) -> Tuple[bool, Dict[str, Any]]:
        url = f"{self.arena_url}/brain/{urllib.parse.quote(nation)}"
        payload = {"rust_source": rust_source, "cadence_days": cadence}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return True, body
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read().decode("utf-8"))
            except Exception:
                body = {"ok": False, "stage": "http", "error": f"HTTP {e.code}: {e.reason}"}
            return False, body

    def initialize_nation(self, name: str, slug: str, idx: int, vote_ready: bool) -> None:
        stem, src = self.load_starter_source(name, idx)
        ns = CoderNationState(name, slug, stem, src)
        self.nations_state[name] = ns

        if self.args.custom_day0:
            # Let the LLM immediately craft a tailored Day 0 brain from the starter!
            self.run_code_evolution(name, "day0_custom_brain", initial=True)
        else:
            ok, resp = self.upload_brain(name, slug, 0.0, src, self.args.brain_cadence)
            if ok:
                rep = resp.get("report") or {}
                ns.rev = int(resp.get("rev", 1))
                ns.last_rewrite_day = 0.0
                ns.last_rewrite_mono = time.monotonic()
                (self.brains_dir / f"{slug}_rev{ns.rev}_d0.rs").write_text(src, encoding="utf-8")
                self.log_event(
                    {"kind": "init_brain", "nation": name, "rev": ns.rev, "starter": stem, "report": rep},
                    f"[D  0.0] [CODER] {name:8s} | Loaded starter '{rep.get('brain_name', stem)}' "
                    f"(rev {ns.rev}, {rep.get('wasm_bytes_len', 0)}B, {rep.get('dry_run_cmds', 0)} dry-run cmds)",
                )
            else:
                self.log_event(
                    {"kind": "init_error", "nation": name, "error": resp},
                    f"[D  0.0] [CODER] {name:8s} | Starter brain FAILED: {resp.get('error')}",
                )

        if vote_ready:
            try:
                http_json(
                    f"{self.arena_url}/act/{urllib.parse.quote(name)}",
                    payload={"commands": [], "chat": [], "ready": True},
                    timeout=10.0,
                )
            except Exception as e:
                print(f"[CODER] {name} ready vote warning: {e}", file=sys.stderr, flush=True)

    def run_code_evolution(self, nation: str, reason: str, initial: bool = False) -> None:
        ns = self.nations_state[nation]
        try:
            state_resp = http_json(f"{self.arena_url}/state/{urllib.parse.quote(nation)}", timeout=10.0)
            sim_days = float(state_resp.get("sim_days", 0.0))
            brief = http_json(
                f"{self.arena_url}/briefing/{urllib.parse.quote(nation)}?mark_read=1&render_map=0",
                timeout=10.0,
            )
            obs_summary = summarize_obs_for_coder(state_resp)
            inbox = brief.get("unread_chat") or []
            inbox_txt = "\n".join(
                f"  - [{m.get('channel')}] {m.get('from')}: {m.get('text')}" for m in inbox[-8:]
            ) or "  (none)"

            base_prompt = (
                f"TRIGGER: {reason} (Day {sim_days:.1f})\n\n"
                f"=== LIVE FOG-HONEST TELEMETRY ===\n{obs_summary}\n\n"
                f"=== RECENT DIPLOMATIC MESSAGES ===\n{inbox_txt}\n\n"
                f"=== YOUR CURRENT WORKING RUST BRAIN (rev {ns.rev}) ===\n```rust\n{ns.current_source}\n```\n\n"
                "Analyze your empire's live situation, host command feedback, rivals, and victory clocks. "
                "Write an improved, complete standalone Rust WASM brain tailored specifically to "
                f"{nation}'s geography, rivals, and current strategic phase. Keep it concise, bug-free, "
                "and fuel-efficient."
            )

            prompt = base_prompt
            max_attempts = 3  # 1 initial + up to 2 compiler/dry-run self-repair retries
            for attempt in range(1, max_attempts + 1):
                out, ms, usage = call_gemini_json(
                    api_key=self.api_key,
                    model=self.args.model,
                    system_prompt=CODER_SYSTEM_PROMPT,
                    user_text=prompt,
                    thinking_budget=self.args.thinking_budget,
                    timeout=110.0,
                )

                # Execute any immediate diplomatic chat/commands only on attempt 1
                if attempt == 1:
                    chats = out.get("chat") or []
                    cmds = out.get("commands") or []
                    if chats or cmds:
                        try:
                            http_json(
                                f"{self.arena_url}/act/{urllib.parse.quote(nation)}",
                                payload={"commands": cmds, "chat": chats, "ready": False},
                                timeout=10.0,
                            )
                        except Exception as e:
                            print(f"[CODER] {nation} act warn: {e}", file=sys.stderr, flush=True)

                if not out.get("update_brain", True) and not initial:
                    ns.last_rewrite_day = sim_days
                    ns.last_rewrite_mono = time.monotonic()
                    self.log_event(
                        {"kind": "keep_brain", "nation": nation, "sim_days": sim_days, "reason": reason, "thought": out.get("thought")},
                        f"[D{sim_days:5.1f}] [CODER] {nation:8s} | Kept rev {ns.rev} ({ms:.0f}ms): {str(out.get('thought', ''))[:110]}",
                    )
                    return

                rust_src = (out.get("rust_source") or "").strip()
                if not rust_src:
                    if initial:
                        # Fall back to starter if initial custom generation was empty
                        ok, resp = self.upload_brain(nation, ns.slug, sim_days, ns.current_source, self.args.brain_cadence)
                        if ok:
                            ns.rev = int(resp.get("rev", 1))
                    return

                ok, resp = self.upload_brain(nation, ns.slug, sim_days, rust_src, self.args.brain_cadence)
                if ok:
                    rep = resp.get("report") or {}
                    ns.rev = int(resp.get("rev", ns.rev + 1))
                    ns.current_source = rust_src
                    ns.last_rewrite_day = sim_days
                    ns.last_rewrite_mono = time.monotonic()
                    ns.pending_rewrite_reason = None
                    save_path = self.brains_dir / f"{ns.slug}_rev{ns.rev}_d{int(sim_days)}.rs"
                    save_path.write_text(rust_src, encoding="utf-8")
                    self.log_event(
                        {
                            "kind": "hot_swap",
                            "nation": nation,
                            "sim_days": sim_days,
                            "reason": reason,
                            "attempt": attempt,
                            "rev": ns.rev,
                            "latency_ms": round(ms),
                            "tokens": usage.get("totalTokenCount", 0),
                            "report": rep,
                            "thought": out.get("thought"),
                            "saved_file": str(save_path),
                        },
                        f"[D{sim_days:5.1f}] [SWAP!] {nation:8s} | HOT-SWAPPED rev {ns.rev} '{rep.get('brain_name')}' "
                        f"(attempt {attempt}, {ms:.0f}ms, {rep.get('wasm_bytes_len', 0)}B, {rep.get('dry_run_fuel', 0)} fuel, "
                        f"{rep.get('dry_run_cmds', 0)} dry-run cmds) | {str(out.get('thought', ''))[:100]}",
                    )
                    return

                # Compile or dry-run failed — feed exact stderr back for self-repair!
                err_msg = str(resp.get("error", "unknown error"))
                stage = str(resp.get("stage", "compile"))
                self.log_event(
                    {
                        "kind": "swap_failed",
                        "nation": nation,
                        "sim_days": sim_days,
                        "reason": reason,
                        "attempt": attempt,
                        "stage": stage,
                        "error": err_msg[:1200],
                    },
                    f"[D{sim_days:5.1f}] [FIX  ] {nation:8s} | Attempt {attempt}/{max_attempts} {stage} failed — self-repairing: "
                    f"{err_msg.splitlines()[0][:110]}",
                )
                prompt = (
                    f"Your Rust brain failed during `{stage}` validation with this EXACT error:\n"
                    f"```\n{err_msg[:2200]}\n```\n\n"
                    f"Here is the failing Rust source you wrote:\n```rust\n{rust_src}\n```\n\n"
                    "Fix ALL compiler/runtime errors while preserving your strategic improvements, and return the complete corrected JSON with `update_brain: true` and `rust_source`."
                )

            # All retries failed — previous working WASM brain stays active!
            ns.last_rewrite_day = sim_days
            ns.last_rewrite_mono = time.monotonic()
            if initial and ns.rev == 0:
                ok, resp = self.upload_brain(nation, ns.slug, sim_days, ns.current_source, self.args.brain_cadence)
                if ok:
                    ns.rev = int(resp.get("rev", 1))
                    self.log_event(
                        {"kind": "fallback_starter", "nation": nation, "rev": ns.rev},
                        f"[D{sim_days:5.1f}] [CODER] {nation:8s} | Fell back to starter rev {ns.rev}",
                    )
        except urllib.error.HTTPError as e:
            wait_s = 30.0 if e.code in (429, 503) else 15.0
            with self.inflight_lock:
                self.backoff_until[nation] = time.monotonic() + wait_s
            print(f"[CODER] {nation} HTTP {e.code} — backing off {wait_s:.0f}s", file=sys.stderr, flush=True)
        except Exception as e:
            with self.inflight_lock:
                self.backoff_until[nation] = time.monotonic() + 20.0
            print(f"[CODER] {nation} evolution error: {e}", file=sys.stderr, flush=True)
        finally:
            with self.inflight_lock:
                self.rewrite_inflight[nation] = False

    def run_diplomacy(self, nation: str, trigger: str) -> None:
        ns = self.nations_state[nation]
        try:
            brief = http_json(
                f"{self.arena_url}/briefing/{urllib.parse.quote(nation)}?mark_read=1&render_map=0",
                timeout=10.0,
            )
            sim_days = float(brief.get("sim_days", 0.0))
            inbox = brief.get("unread_chat") or []
            props = brief.get("incoming_proposals") or []
            if not inbox and not props:
                return
            user_text = (
                f"Nation: {nation} | Day {sim_days:.1f} | Trigger: {trigger}\n"
                f"Active WASM brain: rev {ns.rev}\n\n"
                f"=== BRIEFING EXCERPT ===\n{str(brief.get('briefing_md', ''))[:3200]}\n\n"
                f"=== UNREAD CHAT ===\n{json.dumps(inbox[-10:], indent=2)}\n\n"
                f"=== INCOMING PROPOSALS ===\n{json.dumps(props, indent=2)}"
            )
            out, ms, _ = call_gemini_json(
                api_key=self.api_key,
                model=self.args.model,
                system_prompt=DIPLO_SYSTEM_PROMPT,
                user_text=user_text,
                thinking_budget=512,
                timeout=45.0,
            )
            chats = out.get("chat") or []
            cmds = out.get("commands") or []
            if chats or cmds:
                http_json(
                    f"{self.arena_url}/act/{urllib.parse.quote(nation)}",
                    payload={"commands": cmds, "chat": chats, "ready": False},
                    timeout=10.0,
                )
            if out.get("request_brain_rewrite"):
                ns.pending_rewrite_reason = str(out.get("rewrite_brief") or "diplomatic_shift")
            ns.last_diplo_mono = time.monotonic()
            self.log_event(
                {"kind": "diplo", "nation": nation, "sim_days": sim_days, "chats": len(chats), "cmds": len(cmds), "thought": out.get("thought")},
                f"[D{sim_days:5.1f}] [DIPLO] {nation:8s} | {len(cmds)} cmds, {len(chats)} chat ({ms:.0f}ms): {str(out.get('thought', ''))[:95]}",
            )
        except Exception as e:
            print(f"[DIPLO] {nation} error: {e}", file=sys.stderr, flush=True)
        finally:
            with self.inflight_lock:
                self.diplo_inflight[nation] = False

    def run(self) -> int:
        print(
            f"[coder] Live LLM Code-Writing Harness online | arena={self.arena_url} "
            f"model={self.args.model} rewrite_every={self.args.rewrite_interval}d "
            f"cadence={self.args.brain_cadence}d out={self.out_dir}",
            flush=True,
        )

        # Wait until arena seats are Playing with initial view.
        while True:
            try:
                ev = http_json(f"{self.arena_url}/events", timeout=5.0)
                seats = ev.get("seats") or []
                if ev.get("phase") == "Playing" and seats and all(s.get("has_view") for s in seats):
                    break
            except Exception:
                pass
            time.sleep(0.5)

        ev = http_json(f"{self.arena_url}/events", timeout=5.0)
        managed = [
            s for s in ev.get("seats", [])
            if s.get("alive") and not s.get("disconnected")
            and (not self.nations_filter or s["name"].lower() in self.nations_filter)
        ]
        if not managed:
            print("[coder] No matching alive seats found!", file=sys.stderr)
            return 1

        # Initialize Day 0 WASM brains in parallel & vote ready!
        print(f"[coder] Initializing WASM brains for {[s['name'] for s in managed]}...", flush=True)
        init_futs = [
            self.pool.submit(self.initialize_nation, s["name"], s["slug"], i, bool(ev.get("paused")))
            for i, s in enumerate(managed)
        ]
        for f in concurrent.futures.as_completed(init_futs):
            try:
                f.result()
            except Exception as e:
                print(f"[coder] init error: {e}", file=sys.stderr, flush=True)

        if ev.get("paused") and not self.nations_filter:
            try:
                http_json(f"{self.arena_url}/ready_all", payload={}, timeout=8.0)
            except Exception:
                pass

        try:
            while not self.stop_event.is_set():
                try:
                    ev = http_json(f"{self.arena_url}/events", timeout=5.0)
                except Exception:
                    time.sleep(1.0)
                    continue

                if ev.get("game_over"):
                    print(
                        f"\n[coder] CAMPAIGN CONCLUDED on Day {ev.get('sim_days', 0):.1f}: "
                        f"{ev.get('game_over')} (Winner: {ev.get('winner')})",
                        flush=True,
                    )
                    break

                if ev.get("paused"):
                    time.sleep(0.5)
                    continue

                sim_days = float(ev.get("sim_days", 0.0))
                sup = ev.get("supremacy")
                trh = ev.get("trade_hegemony")
                nukes = ev.get("nuclear_programs") or []
                vsig = "|".join(
                    ([f"sup:{sup['name']}"] if sup else [])
                    + ([f"trade:{trh['name']}"] if trh else [])
                    + [f"nuke:{nk['name']}" for nk in nukes]
                )

                now = time.monotonic()
                for seat in ev.get("seats", []):
                    name = seat["name"]
                    if name not in self.nations_state or not seat.get("alive") or seat.get("disconnected"):
                        continue
                    ns = self.nations_state[name]

                    with self.inflight_lock:
                        if now < self.backoff_until.get(name, 0.0):
                            continue
                        busy_rw = self.rewrite_inflight.get(name, False)
                        busy_dp = self.diplo_inflight.get(name, False)

                    # Check for urgent or scheduled WASM brain evolution!
                    cur_wars = tuple(sorted(seat.get("at_war_with") or []))
                    rw_reason: Optional[str] = None
                    if not busy_rw and (now - ns.last_rewrite_mono) >= self.args.min_rewrite_wall_secs:
                        if seat.get("brain_error") and seat.get("brain_error") != ns.last_error_seen:
                            ns.last_error_seen = seat.get("brain_error")
                            rw_reason = f"brain_trap_recovery: {ns.last_error_seen}"
                        elif ns.pending_rewrite_reason:
                            rw_reason = f"diplo_request: {ns.pending_rewrite_reason}"
                        elif cur_wars != ns.last_wars and (sim_days - ns.last_rewrite_day) >= 8.0:
                            rw_reason = f"war_state_changed: {list(cur_wars)}"
                        elif vsig and vsig != ns.last_victory_sig and (sim_days - ns.last_rewrite_day) >= 12.0:
                            rw_reason = f"victory_clock_alert: {vsig}"
                        elif (sim_days - ns.last_rewrite_day) >= self.args.rewrite_interval:
                            rw_reason = f"scheduled_day_{sim_days:.0f}_evolution"

                    if rw_reason:
                        ns.last_wars = cur_wars
                        ns.last_victory_sig = vsig
                        with self.inflight_lock:
                            self.rewrite_inflight[name] = True
                        self.pool.submit(self.run_code_evolution, name, rw_reason, False)
                        continue

                    # Fast diplomacy wake on unread DMs or incoming proposals
                    if (
                        not busy_dp
                        and (now - ns.last_diplo_mono) >= 10.0
                        and (seat.get("unread_dms", 0) > 0 or seat.get("incoming_proposals", 0) > 0)
                    ):
                        with self.inflight_lock:
                            self.diplo_inflight[name] = True
                        self.pool.submit(
                            self.run_diplomacy,
                            name,
                            f"dm={seat.get('unread_dms', 0)},props={seat.get('incoming_proposals', 0)}",
                        )

                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[coder] Stopping coder harness...", flush=True)
        finally:
            self.pool.shutdown(wait=False)
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Live LLM Code-Writing WASM Brain Harness for Natural Frontiers")
    ap.add_argument("--arena", default="http://127.0.0.1:7880", help="nf-arena control URL")
    ap.add_argument("--nations", default=None, help="Comma-separated subset of nations to control (default: all)")
    ap.add_argument("--starter", default=None, help="Default starter personality (napoleon|nelson|bismarck)")
    ap.add_argument("--starters", default=None, help="Per-nation starters e.g. France:napoleon,Spain:nelson")
    ap.add_argument("--custom-day0", action="store_true", help="Have the LLM write a custom Day 0 brain immediately")
    ap.add_argument("--model", default="gemini-3.8-flash", help="Gemini model for code synthesis & diplomacy")
    ap.add_argument("--thinking-budget", type=int, default=4096, help="Thinking budget for code evolution turns")
    ap.add_argument("--rewrite-interval", type=float, default=45.0, help="Sim-days between scheduled code evolutions")
    ap.add_argument("--min-rewrite-wall-secs", type=float, default=20.0, help="Min wall seconds between code rewrites")
    ap.add_argument("--brain-cadence", type=float, default=2.5, help="WASM brain tick cadence in sim-days")
    ap.add_argument("--out-dir", default="runs/arena_coder", help="Directory for saved .rs revisions & timeline")
    ap.add_argument("--api-key-env-file", default=None, help="Optional .env file with GEMINI_API_KEY")
    args = ap.parse_args()

    api_key = load_api_key(args.api_key_env_file)
    harness = ArenaCoderHarness(args, api_key)
    return harness.run()


if __name__ == "__main__":
    sys.exit(main())
