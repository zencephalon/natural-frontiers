#!/usr/bin/env python3
"""3-Tier Real-Time Unpaused Multi-Agent Harness for Natural Frontiers Arena.

Runs all nations continuously at half speed (NF_SPEED=0.5, NF_ARENA_PULSE_DAYS=0)
without pausing the simulation clock after Day 0:

  Tier 1 — Tactical Reflexes (`gemini-decision-2`, ~300ms):
           Live multimodal Field Generals commanding armies & fleets every ~2 sim-days
           according to each Ruler's National Doctrine and per-unit Commander's Intent.

  Tier 2 — Reactive Executive & Diplomat (`gemini-3.8-flash`, ~2-4s):
           Independent per-nation async loops woken by `GET /events` on crises
           (wars, sieges, DMs, proposals, victory alerts) or routine cadence
           (surplus treasury, idle tech, public chat). Issues economy/tech/diplomacy
           commands, sends chat/DMs, and updates Field Generals' intents live.

  Tier 3 — Async Grand Strategist (`gemini-3.1-pro-preview`, non-blocking):
           Optional background War Cabinet reviewing each nation every ~50 sim-days
           (or on major shifts) to refresh its long-term Grand Strategy Memo & Doctrine
           without ever pausing or blocking Tier 1 or Tier 2.

Zero external Python dependencies (stdlib only).
"""

import argparse
import base64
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

from arena_generals import (
    build_decision_request,
    call_decisions_api,
    http_json,
    load_api_key,
)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

EXECUTIVE_SYSTEM_PROMPT = """You are the live Ruler and Executive Command of a Great Power in Natural Frontiers, playing in REAL TIME at half speed (the simulation clock NEVER pauses while you think).

You have a dedicated live Field General Council (powered by a fast decision model) that maneuvers your armies and fleets every 2 sim-days automatically according to your National Doctrine and per-unit Commander's Intent!
Therefore:
- Delegate tactical micro-maneuvering (flanking, pursuit, retreating cut-off corps, intercepting raiders) to your Field Generals by setting clear `doctrine` and per-unit `generals` intents (`autonomy: "active"` for offensive/maneuver corps, `"reactive"` for border garrisons/defensive fleets).
- Focus YOUR executive decisions on: grand strategy, realpolitik diplomacy, formal proposals (alliances, peace treaties, coalitions, subsidies), war declarations, economy (founding cities, building Universities/Grand Markets/Custom Houses/Forts/Railways), research (`set_tech`, `set_research_funding`), raising armies & fleets, and strategic offensives!

REALPOLITIK & WINNING DRIVE:
- ONLY ONE REALM WINS. Alliances are temporary tools of convenience, NOT eternal friendships.
- You CANNOT climb from ~15-20% to 45% World Power or 42% Global Trade on a 7-player map merely by turtling peacefully while everyone else also builds. To win, you must actively convert gold into leverage: expand cities/ports, build an army/fleet edge, coordinate 2v1 coalitions or opportunistic strikes against isolated or surging rivals, annex their richest cities/ports, blockade trade leaders, or push hard for Modern era & Nuclear Weapons!
- NEVER hoard 130g+ idle! Spend surplus gold every wake on Universities, Custom Houses, Grand Markets, Railways, new cities, `Generous`/`Crash` research patronage, or raising armies & fleets for an active campaign.
- **VICTORY CLOCK EMERGENCY:** If ANY rival (even your ally!) reaches >90/240 days on Power Supremacy or Trade Hegemony, or >40% on Nuclear Weapons, DROP secondary wars immediately (sign peace with third parties), BREAK your alliance with the leader (breaking an alliance with a victory claimant carries ZERO truce — you can declare war immediately!), and coordinate fleets/armies with other powers to blockade their ports and seize their cities BEFORE <60 days remain! Staying allied with a Trade Hegemon actively feeds them allied trade gold!
- **SIEGE & BLOCKADE WARFARE:** Never feed lone corps piecemeal across a river into a garrisoned Fortress/Bastion! Stage 2-3 corps together, pin the garrison from one side, and instruct a second corps (`autonomy: "active"`) to execute a 2-leg curved flank/envelopment from >110° on the clear river bank (`FLANKED` = 1.45x-1.68x damage; encircled sieges capture up to +65% faster!). Besieging a city zeroes its University RP immediately, and blockading a coastal port cuts its University RP by up to 50% — use fleets to blockade a Nuclear rival's coastal ports!

VICTORY CONDITIONS (real engine rules):
1. Power Supremacy (after Day 365): Hold >= supremacy bar % of World Power (Cities 35%, Economy 30%, Military 20%, Land 15%, +2%/tech lead) and >= 1.25x runner-up for 240 days. Empty ocean area does NOT count toward power!
2. Trade Hegemony (after Day 365): Hold >= trade bar % of Global Trade revenue (sea lanes + overland road/rail corridors) and >= 1.25x runner-up for 240 days. Fleets matter for protecting your shipping lanes, blockading rival ports/lanes, and escorting amphibious beachheads — NOT parking in empty ocean!
3. Nuclear Weapons: Research `NuclearWeapons` (1800 RP; requires Modern era + CombinedArms + Radio) for immediate victory. Starting it alerts every rival!
4. Conquest: Eliminate all rival realms.

EXACT COMMAND SCHEMA for `commands` array (use ONLY these exact `cmd` strings and field names):
- {"cmd": "set_tech", "tech": "Railways"}  (use exact enum name from Researchable list, e.g. Railways, Telegraph, Steamships, Rifling, MachineGuns, Industrialization, PublicSchooling, Banking, CharteredCompanies, CombinedArms, Radio, NuclearWeapons)
- {"cmd": "set_research_funding", "funding": "None"|"Modest"|"Generous"|"Crash"|"National"}
- {"cmd": "build_upgrade", "city": "Paris", "building": "Granary"|"University"|"Depot"|"Fortress"|"Bastion"|"Market"|"Drydock"|"HarbourFort"|"CustomHouse"}  (ONLY build items listed in that city's `can_build=[...]` list in your briefing!)
- {"cmd": "build_road", "from": "Paris", "to": "Lyon", "tier": "Road"|"Rail"}  (skip pairs already in `rails=[...]`!)
- {"cmd": "found_city", "lat": 45.2, "lon": 12.1}  (must be on land inside your influence, >=120km from other cities; costs 55g)
- {"cmd": "raise_army", "city": "Paris"}  (costs 50g + manpower)
- {"cmd": "build_fleet", "city": "Brest"}  (coastal port city; costs 65g+ scaling)
- {"cmd": "raise_scout", "city": "Paris"}  (costs 12g)
- {"cmd": "order_army", "army_id": 8, "target": "Lyon", "overland": true}  (or "lat": 48.0, "lon": 5.0)
- {"cmd": "order_fleet", "fleet_id": 12, "target": "Marseille"}  (or "lat": 36.0, "lon": 15.0)
- {"cmd": "order_scout", "scout_id": 4, "lat": 47.0, "lon": 8.0, "overland": true}
- {"cmd": "pursue", "unit_kind": "army"|"fleet", "unit_id": 8, "target_kind": "army"|"fleet", "target_id": 19, "overland": true}
- {"cmd": "halt", "unit_kind": "army"|"fleet", "unit_id": 8}
- {"cmd": "posture", "unit_kind": "army"|"fleet", "unit_id": 8, "posture": "hold"|"engage"}
- {"cmd": "disband", "unit_kind": "army"|"fleet"|"scout", "unit_id": 8}
- {"cmd": "declare_war", "target": "Britain"}
- {"cmd": "propose_alliance", "target": "Russia"}
- {"cmd": "break_alliance", "target": "Russia"}
- {"cmd": "propose_coalition", "target": "Austria", "hegemon": "Russia"}
- {"cmd": "offer_peace", "target": "Britain"}
- {"cmd": "offer_treaty", "target": "Britain", "take_cities": ["Dublin"], "give_cities": [], "take_gold": 0, "give_gold": 0}
- {"cmd": "send_subsidy", "target": "Spain"}
- {"cmd": "accept_proposal", "proposal_id": 42}
- {"cmd": "decline_proposal", "proposal_id": 42}

STRICT DIPLOMACY & CHAT RULES (CRITICAL):
- `chat`: array of `{"to": "all" | "NationName", "text": "blunt, specific 1-2 sentence diplomatic dispatch"}`.
- **DEFAULT TO `chat: []` (EMPTY)!** Most wakes should send ZERO messages.
- **STRICTLY FORBIDDEN:** greetings, congratulations, thanks, "warmly reciprocates", "steadfast friendship", "bedrock of peace", "enduring concord", or polite acknowledgements. If another ruler sends you empty pleasantries, **DO NOT REPLY (`chat: []`)!**
- ONLY send a message when making a **concrete diplomatic move**: plotting a joint war or partition against a named rival ("Attack Austria's eastern flank on Day 210 while I take Milan"), issuing a sharp demand/ultimatum, negotiating exact peace/cession terms, warning the room about a runaway leader, or answering a direct concrete proposal/question.
- `generals`: array of `{"unit_kind": "army"|"fleet", "unit_id": 8, "name": "Marshal Ney", "autonomy": "active"|"reactive"|"off", "intent": "specific tactical mission"}`. Only include when assigning or updating a general's mission.
- `doctrine`: optional string updating your overall National Tactical Doctrine (for all units).

OUTPUT STRICT JSON ONLY matching:
{
  "thought": "Brief 2-4 sentence private strategic assessment for spectators & your memory journal",
  "commands": [...],
  "chat": [...],
  "generals": [...],
  "doctrine": null or "string"
}
"""

STRATEGIST_SYSTEM_PROMPT = """You are the Grand Strategist (War Cabinet) advising the Ruler of a Great Power in Natural Frontiers.
Your Ruler and live Field Generals handle immediate real-time orders. Your job is sharp, unsentimental realpolitik (50-100 sim-day horizon):
1. Pick the clearest realistic Victory Path (Power Supremacy, Trade Hegemony, Nuclear Weapons tech race, or Opportunistic Conquest) — remember you CANNOT hit 42-45% share purely by peaceful turtling while 6 rivals also build!
2. Identify the #1 target to weaken or partition right now (either the runaway leader in Power/Trade/Tech, OR an isolated weak neighbor whose rich cities/ports you can seize in a quick 1v1 or 2v1 war). If ANY rival (even an ally!) is >90/240 days toward Supremacy/Trade Hegemony or >40% toward Nuclear Weapons, stopping them overrides EVERYTHING — recommend immediate peace in secondary wars, breaking alliance with the leader (zero truce!), and full blockade/invasion.
3. Recommend concrete diplomatic schemes (who to conspire with for a joint war, which alliance has outlived its usefulness, who to blockade).
4. Recommend top 2 economic/military investments (spend idle gold on armies/fleets for war, Universities/patronage for tech, or Custom Houses/Railways for trade).
5. Recommend an updated National Tactical Doctrine (1-2 crisp sentences) for the live Field Generals.

OUTPUT STRICT JSON ONLY matching:
{
  "victory_path": "Power Supremacy | Trade Hegemony | Nuclear Weapons | Conquest",
  "memo": "Concise 4-6 bullet Grand Strategy Memo (plain text, <= 900 chars)",
  "recommended_doctrine": "1-2 sentence National Tactical Doctrine for Field Generals"
}
"""


def call_gemini_json(
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    image_path: Optional[str] = None,
    thinking_budget: Optional[int] = 512,
    temperature: float = 0.4,
    max_output_tokens: int = 2048,
    timeout: float = 45.0,
) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    parts: List[Dict[str, Any]] = [{"text": user_text}]
    if image_path:
        p = Path(image_path)
        if p.is_file():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})

    gen_cfg: Dict[str, Any] = {
        "responseMimeType": "application/json",
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}

    payload: Dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    url = f"{GEMINI_API_BASE}/{urllib.parse.quote(model)}:generateContent"
    t0 = time.monotonic()
    resp = http_json(url, payload=payload, headers={"x-goog-api-key": api_key}, timeout=timeout)
    ms = (time.monotonic() - t0) * 1000.0

    cands = resp.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Empty Gemini candidates: {str(resp)[:240]}")
    out_parts = (cands[0].get("content") or {}).get("parts") or []
    raw_text = ""
    for part in out_parts:
        if "text" in part and not part.get("thought", False):
            raw_text += part["text"]
    raw_text = raw_text.strip()
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)
    parsed = json.loads(raw_text)
    usage = resp.get("usageMetadata") or {}
    return parsed, ms, usage


class NationMemory:
    """Thread-safe rolling strategic journal + Grand Strategy memo per nation."""

    def __init__(self, nation: str, slug: str, mem_dir: Path):
        self.nation = nation
        self.slug = slug
        self.path = mem_dir / f"{slug}.json"
        self.lock = threading.Lock()
        self.grand_strategy: str = ""
        self.victory_path: str = ""
        self.journal: List[Dict[str, Any]] = []
        self.last_strategist_day: float = -999.0
        self.last_exec_wall: float = 0.0
        self.last_exec_day: float = -999.0
        self.last_chat_sent_day: float = -999.0
        self.last_wars: Tuple[str, ...] = ()
        self.last_victory_sig: str = ""
        if self.path.is_file():
            try:
                saved = json.loads(self.path.read_text())
                self.grand_strategy = saved.get("grand_strategy", "")
                self.victory_path = saved.get("victory_path", "")
                self.journal = saved.get("journal", [])[-12:]
                self.last_strategist_day = float(saved.get("last_strategist_day", -999.0))
            except Exception:
                pass

    def render_context(self) -> str:
        with self.lock:
            lines: List[str] = []
            if self.grand_strategy:
                vp = f" ({self.victory_path})" if self.victory_path else ""
                lines.append(f"## Your War Cabinet Grand Strategy Memo{vp}\n{self.grand_strategy}")
            if self.journal:
                lines.append("## Your Recent Executive Journal (private memory)")
                for j in self.journal[-8:]:
                    lines.append(f"- D{j['day']:.1f}: {j['thought']}")
            return "\n\n".join(lines)

    def record_exec(self, day: float, thought: str, cmd_count: int, chat_count: int) -> None:
        with self.lock:
            self.last_exec_wall = time.monotonic()
            self.last_exec_day = day
            if chat_count > 0:
                self.last_chat_sent_day = day
            if thought:
                self.journal.append({
                    "day": round(day, 1),
                    "thought": thought[:320],
                    "cmds": cmd_count,
                    "chats": chat_count,
                })
                self.journal = self.journal[-12:]
            self._save_locked()

    def record_strategy(self, day: float, victory_path: str, memo: str) -> None:
        with self.lock:
            self.last_strategist_day = day
            self.victory_path = victory_path
            self.grand_strategy = memo
            self._save_locked()

    def _save_locked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(
                    {
                        "nation": self.nation,
                        "victory_path": self.victory_path,
                        "grand_strategy": self.grand_strategy,
                        "last_strategist_day": self.last_strategist_day,
                        "journal": self.journal,
                    },
                    indent=2,
                )
            )
        except Exception:
            pass


def classify_trigger(
    seat: Dict[str, Any],
    mem: NationMemory,
    sim_days: float,
    victory_sig: str,
    urgent_cooldown_s: float,
    routine_cooldown_s: float,
    cadence_days: float,
    war_cadence_days: float,
) -> Optional[str]:
    """Return a concise trigger reason if this nation's Tier 2 Executive should wake now."""
    now = time.monotonic()
    wall_since = now - mem.last_exec_wall
    day_since = sim_days - mem.last_exec_day
    if day_since < -0.5:
        day_since = 999.0

    if seat.get("needs_opening"):
        return "opening"

    wars = tuple(sorted(seat.get("at_war_with") or []))
    war_changed = wars != mem.last_wars
    victory_changed = bool(victory_sig) and (victory_sig != mem.last_victory_sig)

    # Urgent crises (short cooldown) — real military/diplomatic state changes only (NO DM ping-pong!)
    if wall_since >= urgent_cooldown_s:
        if war_changed:
            return f"war_change({','.join(wars) or 'peace'})"
        if victory_changed:
            return f"victory_alert({victory_sig})"
        if seat.get("incoming_proposals", 0) > 0:
            return f"proposal({seat['incoming_proposals']})"
        if seat.get("cities_under_siege", 0) > 0 and day_since >= 4.0:
            return f"siege({seat['cities_under_siege']})"
        if seat.get("armies_routing", 0) > 0 and day_since >= 5.0:
            return f"rout({seat['armies_routing']})"

    # Routine executive wakes
    if wall_since >= routine_cooldown_s:
        if seat.get("tech_idle") and day_since >= 3.0:
            return "tech_idle"
        if seat.get("unread_dms", 0) > 0 and (sim_days - mem.last_chat_sent_day) >= 12.0 and day_since >= 8.0:
            return f"dm({seat['unread_dms']})"
        if seat.get("unread_public", 0) > 0 and day_since >= 10.0:
            return f"public_chat({seat['unread_public']})"
        if seat.get("treasury", 0.0) >= 120.0 and day_since >= 8.0:
            return f"surplus({seat['treasury']:.0f}g)"
        if seat.get("treasury", 0.0) >= 85.0 and seat.get("idle_cities", 0) > 0 and day_since >= 8.0:
            return f"invest({seat['treasury']:.0f}g)"
        target_cadence = war_cadence_days if wars else cadence_days
        if day_since >= target_cadence:
            return f"cadence({day_since:.0f}d)"

    return None


class RealtimeArenaHarness:
    def __init__(self, args: argparse.Namespace, api_key: str):
        self.args = args
        self.api_key = api_key
        self.arena_url = args.arena.rstrip("/")
        self.out_dir = Path(args.out_dir)
        self.mem_dir = self.out_dir / "memory"
        self.mem_dir.mkdir(parents=True, exist_ok=True)
        self.timeline_path = self.out_dir / "realtime_timeline.jsonl"
        self.log_lock = threading.Lock()
        self.stop_event = threading.Event()

        self.roster: Dict[str, Dict[str, Any]] = {}
        if args.roster_json and Path(args.roster_json).is_file():
            self.roster = json.loads(Path(args.roster_json).read_text())

        self.memories: Dict[str, NationMemory] = {}
        self.exec_inflight: Dict[str, bool] = {}
        self.strat_inflight: Dict[str, bool] = {}
        self.exec_backoff_until: Dict[str, float] = {}
        self.strat_backoff_until: Dict[str, float] = {}
        self.strat_backoff_secs: Dict[str, float] = {}
        self.global_strat_backoff_until: float = 0.0
        self.inflight_lock = threading.Lock()

        self.nations_filter: Optional[set] = None
        if getattr(args, "nations", None):
            self.nations_filter = {x.strip().lower() for x in args.nations.split(",") if x.strip()}
        self.exec_pool = concurrent.futures.ThreadPoolExecutor(max_workers=7, thread_name_prefix="exec")
        self.strat_pool = concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="strat")
        self.gen_pool = concurrent.futures.ThreadPoolExecutor(max_workers=7, thread_name_prefix="gen")

    def model_for(self, nation: str, tier: str) -> str:
        entry = self.roster.get(nation) or self.roster.get(nation.lower()) or {}
        if tier == "exec":
            return entry.get("exec_model") or self.args.exec_model
        if tier == "strat":
            return entry.get("strategist_model") or self.args.strategist_model
        return entry.get("general_model") or self.args.general_model

    def thinking_for(self, nation: str, tier: str) -> Optional[int]:
        entry = self.roster.get(nation) or self.roster.get(nation.lower()) or {}
        if tier == "exec":
            v = entry.get("exec_thinking", self.args.exec_thinking)
            return int(v) if v is not None else None
        if tier == "strat":
            v = entry.get("strategist_thinking", self.args.strategist_thinking)
            return int(v) if v is not None else None
        return None

    def get_memory(self, nation: str, slug: str) -> NationMemory:
        if nation not in self.memories:
            self.memories[nation] = NationMemory(nation, slug, self.mem_dir)
        return self.memories[nation]

    def log_event(self, record: Dict[str, Any], console_line: Optional[str] = None) -> None:
        with self.log_lock:
            with self.timeline_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if console_line:
                print(console_line, flush=True)

    # ---- Tier 1: Live Field Generals (`gemini-decision-2`) ----

    def generals_loop(self) -> None:
        last_eval_day: Dict[str, float] = {}
        nation_step_days: Dict[str, float] = {}
        while not self.stop_event.is_set():
            try:
                status = http_json(f"{self.arena_url}/status", timeout=5.0)
            except Exception:
                time.sleep(1.0)
                continue

            if status.get("game_over"):
                self.stop_event.set()
                return
            if status.get("phase") != "Playing" or status.get("paused"):
                time.sleep(0.5)
                continue

            sim_days = float(status.get("sim_days", 0.0))
            due: List[str] = []
            for seat in status.get("seats", []):
                if not seat.get("alive") or seat.get("disconnected"):
                    continue
                if self.nations_filter and seat["name"].lower() not in self.nations_filter:
                    continue
                if not self.args.generals_include_all and seat.get("generals_assigned", 0) == 0 and not seat.get("has_doctrine"):
                    continue
                name = seat["name"]
                step = nation_step_days.get(name, self.args.general_interval_days)
                prev = last_eval_day.get(name, -999.0)
                if sim_days < prev - 0.5:
                    prev = -999.0
                if sim_days - prev >= step:
                    due.append(name)
                    last_eval_day[name] = sim_days

            if not due:
                time.sleep(0.4)
                continue

            futs = {
                self.gen_pool.submit(
                    self._eval_general_nation,
                    name,
                    self.model_for(name, "general"),
                ): name
                for name in due
            }
            for fut in concurrent.futures.as_completed(futs):
                name = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    print(f"[T1-gen] {name} err: {e}", file=sys.stderr, flush=True)
                    continue
                if not res:
                    continue
                cd = float(res.get("cooldown", 10.0))
                nation_step_days[name] = min(self.args.general_interval_days, max(0.6, cd * 0.65))
                for ex in res.get("executed", []):
                    tag = "F" if ex["unit_kind"] == "fleet" else "A"
                    st_lbl = "OK" if ex["ok"] else f"ERR:{ex.get('note', '')}"
                    self.log_event(
                        {"tier": 1, "kind": "general", "nation": name, **ex, "latency_ms": res["latency_ms"]},
                        f"[D{ex['sim_days']:5.1f}] [T1-GEN] {name:8s} | {ex['general_name']} ({tag}#{ex['unit_id']}) -> "
                        f"{ex['chosen']} ({ex['confidence']*100:.0f}%, {res['latency_ms']}ms): {ex['description']} [{st_lbl}]",
                    )
            time.sleep(0.35)

    def _eval_general_nation(self, nation: str, model: str) -> Optional[Dict[str, Any]]:
        params = []
        if not self.args.no_map:
            params.append("render_map=1")
        if self.args.generals_include_all:
            params.append("include_all=1")
        qs = ("?" + "&".join(params)) if params else ""
        tactical = http_json(f"{self.arena_url}/tactical/{urllib.parse.quote(nation)}{qs}", timeout=10.0)
        if not tactical.get("alive") or tactical.get("game_over") or tactical.get("paused"):
            return None
        if not self.args.generals_during_peace and not tactical.get("at_war_with"):
            return {"cooldown": tactical.get("order_cooldown_days", 10.0), "executed": []}

        payload, unit_lookup = build_decision_request(tactical, model=model, with_map=not self.args.no_map)
        if not payload["questions"]:
            return {"cooldown": tactical.get("order_cooldown_days", 10.0), "executed": []}

        resp, latency_ms = call_decisions_api(self.api_key, payload, timeout=15.0)
        answers = resp.get("answers") or {}
        commands_to_send: List[Dict[str, Any]] = []
        chosen_dispatches: List[Dict[str, Any]] = []
        for qid, ans in answers.items():
            u = unit_lookup.get(qid)
            if not u:
                continue
            chosen = ans.get("choice", "keep_order")
            probs = ans.get("probabilities") or {}
            chosen_prob = float(probs.get(chosen, ans.get("confidence", 0.0)))
            keep_prob = float(probs.get("keep_order", 0.0))
            if chosen == "keep_order":
                continue
            if chosen_prob < self.args.min_confidence or (chosen_prob - keep_prob) < self.args.min_margin:
                continue
            cand = next((c for c in u["candidates"] if c["key"] == chosen), None)
            if not cand or not cand.get("commands"):
                continue
            commands_to_send.extend(cand["commands"])
            chosen_dispatches.append({
                "unit_kind": u["unit_kind"],
                "unit_id": u["unit_id"],
                "general_name": u["general_name"],
                "chosen": chosen,
                "description": cand["description"],
                "confidence": round(chosen_prob, 3),
                "cmd_count": len(cand["commands"]),
            })

        executed = []
        if commands_to_send:
            act_res = http_json(
                f"{self.arena_url}/act/{urllib.parse.quote(nation)}",
                payload={"commands": commands_to_send, "ready": False},
                timeout=10.0,
            )
            results = act_res.get("results") or []
            cursor = 0
            for d in chosen_dispatches:
                slice_res = results[cursor : cursor + d["cmd_count"]]
                cursor += d["cmd_count"]
                ok = all(r.get("ok", False) for r in slice_res) if slice_res else True
                notes = "; ".join(r.get("message", "") for r in slice_res if not r.get("ok", False))
                if not notes and slice_res:
                    notes = slice_res[-1].get("message", "")
                disp = {
                    "unit_kind": d["unit_kind"],
                    "unit_id": d["unit_id"],
                    "general_name": d["general_name"],
                    "chosen": d["chosen"],
                    "description": d["description"],
                    "confidence": d["confidence"],
                    "ok": ok,
                    "note": notes,
                }
                try:
                    http_json(f"{self.arena_url}/dispatch/{urllib.parse.quote(nation)}", payload=disp, timeout=5.0)
                except Exception:
                    pass
                executed.append({**disp, "sim_days": tactical["sim_days"]})

        return {
            "cooldown": tactical.get("order_cooldown_days", 10.0),
            "latency_ms": round(latency_ms),
            "executed": executed,
        }

    # ---- Tier 2: Reactive Executive & Diplomat ----

    def run_executive(self, nation: str, slug: str, trigger: str, opening: bool = False) -> None:
        mem = self.get_memory(nation, slug)
        try:
            qs = "mark_read=1&render_map=" + ("0" if self.args.no_map else "1")
            bdata = http_json(f"{self.arena_url}/briefing/{urllib.parse.quote(nation)}?{qs}", timeout=12.0)
            if not bdata.get("alive") or bdata.get("game_over"):
                return
            sim_days = float(bdata.get("sim_days", 0.0))
            briefing = bdata.get("briefing", "")
            map_path = None if self.args.no_map else bdata.get("map_path")
            ctx = mem.render_context()

            header = f"LIVE TRIGGER: {trigger} (Day {sim_days:.1f}, UNPAUSED REAL-TIME)."
            if opening:
                header += (
                    " This is Day 0 Opening Setup (paused briefly for opening orders only; after this the game runs continuously at 0.5x!). "
                    "Set your initial National Doctrine, assign named Field Generals to your starting armies & fleets, pick your first tech, "
                    "invest starting treasury wisely, and send concise opening diplomacy if useful."
                )
            prompt = f"{header}\n\n{ctx}\n\n{briefing}" if ctx else f"{header}\n\n{briefing}"

            model = self.model_for(nation, "exec")
            think = self.thinking_for(nation, "exec")
            decision, ms, usage = call_gemini_json(
                api_key=self.api_key,
                model=model,
                system_prompt=EXECUTIVE_SYSTEM_PROMPT,
                user_text=prompt,
                image_path=map_path,
                thinking_budget=think,
                temperature=0.4,
                max_output_tokens=2048,
                timeout=45.0,
            )

            thought = str(decision.get("thought") or "").strip()
            commands = decision.get("commands") or []
            chat = decision.get("chat") or []
            generals = decision.get("generals") or []
            doctrine = decision.get("doctrine")

            act_payload: Dict[str, Any] = {
                "commands": commands if isinstance(commands, list) else [],
                "chat": chat if isinstance(chat, list) else [],
                "generals": generals if isinstance(generals, list) else [],
                "ready": False,
            }
            if isinstance(doctrine, str) and doctrine.strip():
                act_payload["doctrine"] = doctrine.strip()

            act_res = http_json(
                f"{self.arena_url}/act/{urllib.parse.quote(nation)}",
                payload=act_payload,
                timeout=12.0,
            )
            results = act_res.get("results") or []
            cmd_results = [r for r in results if r.get("cmd") not in ("assign_general", "doctrine")]
            ok_cnt = sum(1 for r in cmd_results if r.get("ok"))
            err_msgs = [f"{r.get('cmd')}:{r.get('message')}" for r in results if not r.get("ok")]

            mem.record_exec(sim_days, thought, len(act_payload["commands"]), len(act_payload["chat"]))

            chat_preview = ""
            if act_payload["chat"]:
                c0 = act_payload["chat"][0]
                chat_preview = f" | chat->{c0.get('to')}: \"{str(c0.get('text', ''))[:90]}\""
            err_str = f" | ERR: {'; '.join(err_msgs[:2])}" if err_msgs else ""
            self.log_event(
                {
                    "tier": 2,
                    "kind": "executive",
                    "day": sim_days,
                    "nation": nation,
                    "model": model,
                    "trigger": trigger,
                    "latency_ms": round(ms),
                    "thought": thought,
                    "commands_ok": ok_cnt,
                    "commands_total": len(act_payload["commands"]),
                    "chat": act_payload["chat"],
                    "generals_updated": len(act_payload["generals"]),
                    "errors": err_msgs,
                    "tokens": usage.get("totalTokenCount", 0),
                },
                f"[D{sim_days:5.1f}] [T2-EXEC] {nation:8s} ({trigger:18s}, {ms:4.0f}ms) "
                f"cmds={ok_cnt}/{len(act_payload['commands'])} gen={len(act_payload['generals'])}{chat_preview}{err_str}",
            )
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                with self.inflight_lock:
                    self.exec_backoff_until[nation] = time.monotonic() + 20.0
            print(f"[T2-EXEC] {nation} ({trigger}) HTTP {e.code}: {e.reason}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"[T2-EXEC] {nation} ({trigger}) error: {e}", file=sys.stderr, flush=True)
        finally:
            with self.inflight_lock:
                self.exec_inflight[nation] = False

    # ---- Tier 3: Non-Blocking Async Grand Strategist ----

    def run_strategist(self, nation: str, slug: str, reason: str) -> None:
        mem = self.get_memory(nation, slug)
        try:
            qs = "mark_read=0&render_map=" + ("0" if self.args.no_map else "1")
            bdata = http_json(f"{self.arena_url}/briefing/{urllib.parse.quote(nation)}?{qs}", timeout=12.0)
            if not bdata.get("alive") or bdata.get("game_over"):
                return
            sim_days = float(bdata.get("sim_days", 0.0))
            briefing = bdata.get("briefing", "")
            map_path = None if self.args.no_map else bdata.get("map_path")
            ctx = mem.render_context()
            prompt = f"WAR CABINET STRATEGIC REVIEW ({reason}, Day {sim_days:.1f}).\n\n{ctx}\n\n{briefing}"

            model = self.model_for(nation, "strat")
            think = self.thinking_for(nation, "strat")
            out, ms, usage = call_gemini_json(
                api_key=self.api_key,
                model=model,
                system_prompt=STRATEGIST_SYSTEM_PROMPT,
                user_text=prompt,
                image_path=map_path,
                thinking_budget=think,
                temperature=0.35,
                max_output_tokens=1536,
                timeout=75.0,
            )
            vp = str(out.get("victory_path") or "").strip()
            memo = str(out.get("memo") or "").strip()
            doc = str(out.get("recommended_doctrine") or "").strip()
            if memo:
                mem.record_strategy(sim_days, vp, memo)
            if doc:
                try:
                    http_json(
                        f"{self.arena_url}/act/{urllib.parse.quote(nation)}",
                        payload={"doctrine": doc, "ready": False},
                        timeout=8.0,
                    )
                except Exception:
                    pass
            self.log_event(
                {
                    "tier": 3,
                    "kind": "strategist",
                    "day": sim_days,
                    "nation": nation,
                    "model": model,
                    "reason": reason,
                    "latency_ms": round(ms),
                    "victory_path": vp,
                    "memo": memo,
                    "doctrine": doc,
                    "tokens": usage.get("totalTokenCount", 0),
                },
                f"[D{sim_days:5.1f}] [T3-WAR ] {nation:8s} ({model}, {ms/1000:.1f}s) -> Path: {vp} | Doctrine updated",
            )
            with self.inflight_lock:
                self.strat_backoff_secs[nation] = 30.0
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                with self.inflight_lock:
                    prev_s = self.strat_backoff_secs.get(nation, 30.0)
                    wait_s = min(300.0, prev_s)
                    self.strat_backoff_secs[nation] = min(300.0, prev_s * 2.0)
                    now = time.monotonic()
                    self.strat_backoff_until[nation] = now + wait_s
                    self.global_strat_backoff_until = max(self.global_strat_backoff_until, now + min(60.0, wait_s))
                print(f"[T3-WAR] {nation} HTTP {e.code} — backing off {wait_s:.0f}s", file=sys.stderr, flush=True)
            else:
                print(f"[T3-WAR] {nation} HTTP {e.code}: {e.reason}", file=sys.stderr, flush=True)
        except Exception as e:
            with self.inflight_lock:
                self.strat_backoff_until[nation] = time.monotonic() + 30.0
            print(f"[T3-WAR] {nation} error: {e}", file=sys.stderr, flush=True)
        finally:
            with self.inflight_lock:
                self.strat_inflight[nation] = False

    # ---- Main Reactive Orchestrator ----

    def run(self) -> int:
        print(
            f"[realtime] 3-Tier Real-Time Harness online | arena={self.arena_url} "
            f"T1={self.args.general_model} T2={self.args.exec_model} "
            f"T3={self.args.strategist_model if not self.args.no_strategist else 'off'} "
            f"out={self.out_dir}",
            flush=True,
        )

        # Wait until all seats have connected and received their initial view.
        while True:
            try:
                ev = http_json(f"{self.arena_url}/events", timeout=5.0)
                seats = ev.get("seats") or []
                if ev.get("phase") == "Playing" and seats and all(s.get("has_view") for s in seats):
                    break
            except Exception:
                pass
            time.sleep(0.5)

        # Day 0 Opening Setup (all managed alive seats in parallel, then unpause continuously!)
        ev = http_json(f"{self.arena_url}/events", timeout=5.0)
        managed_seats = [
            s for s in ev.get("seats", [])
            if not self.nations_filter or s["name"].lower() in self.nations_filter
        ]
        if ev.get("paused") and any(s.get("needs_opening") for s in managed_seats):
            print(f"[realtime] Running Day {ev['sim_days']:.1f} opening setup across {len(managed_seats)} seats in parallel...", flush=True)
            opening_futs = []
            for s in managed_seats:
                if s.get("alive") and not s.get("disconnected"):
                    with self.inflight_lock:
                        self.exec_inflight[s["name"]] = True
                    opening_futs.append(
                        self.exec_pool.submit(self.run_executive, s["name"], s["slug"], "opening", True)
                    )
            for f in concurrent.futures.as_completed(opening_futs):
                try:
                    f.result()
                except Exception:
                    pass
            if not self.nations_filter:
                try:
                    http_json(f"{self.arena_url}/ready_all", payload={}, timeout=8.0)
                    print("[realtime] All seats ready — simulation UNPAUSED and running live!", flush=True)
                except Exception as e:
                    print(f"[realtime] ready_all warning: {e}", file=sys.stderr, flush=True)
            else:
                print("[realtime] Managed seats voted ready (waiting on peer harnesses if any).", flush=True)

        # Launch Tier 1 Field Generals thread.
        t1_thread = threading.Thread(target=self.generals_loop, name="tier1-generals", daemon=True)
        t1_thread.start()

        try:
            while not self.stop_event.is_set():
                try:
                    ev = http_json(f"{self.arena_url}/events", timeout=5.0)
                except Exception:
                    time.sleep(1.0)
                    continue

                if ev.get("game_over"):
                    print(
                        f"\n[realtime] CAMPAIGN CONCLUDED on Day {ev.get('sim_days', 0):.1f}: "
                        f"{ev.get('game_over')} (Winner: {ev.get('winner')})",
                        flush=True,
                    )
                    self.stop_event.set()
                    break

                if ev.get("paused"):
                    # Keep the clock unpaused if someone accidentally left a pause vote.
                    time.sleep(0.5)
                    continue

                sim_days = float(ev.get("sim_days", 0.0))
                sup = ev.get("supremacy")
                trh = ev.get("trade_hegemony")
                nukes = ev.get("nuclear_programs") or []
                v_parts = []
                if sup:
                    v_parts.append(f"sup:{sup['name']}")
                if trh:
                    v_parts.append(f"trade:{trh['name']}")
                for nk in nukes:
                    v_parts.append(f"nuke:{nk['name']}")
                victory_sig = "|".join(v_parts)

                for seat in ev.get("seats", []):
                    if not seat.get("alive") or seat.get("disconnected"):
                        continue
                    if self.nations_filter and seat["name"].lower() not in self.nations_filter:
                        continue
                    name = seat["name"]
                    slug = seat["slug"]
                    mem = self.get_memory(name, slug)

                    # Tier 2 reactive trigger
                    now_mono = time.monotonic()
                    with self.inflight_lock:
                        busy_exec = self.exec_inflight.get(name, False) or now_mono < self.exec_backoff_until.get(name, 0.0)
                    if not busy_exec:
                        trig = classify_trigger(
                            seat=seat,
                            mem=mem,
                            sim_days=sim_days,
                            victory_sig=victory_sig,
                            urgent_cooldown_s=self.args.urgent_cooldown,
                            routine_cooldown_s=self.args.routine_cooldown,
                            cadence_days=self.args.cadence_days,
                            war_cadence_days=self.args.war_cadence_days,
                        )
                        if trig:
                            mem.last_wars = tuple(sorted(seat.get("at_war_with") or []))
                            mem.last_victory_sig = victory_sig
                            with self.inflight_lock:
                                self.exec_inflight[name] = True
                            self.exec_pool.submit(self.run_executive, name, slug, trig, False)

                    # Tier 3 periodic async Grand Strategist (with 429/503 exponential backoff)
                    if not self.args.no_strategist and sim_days >= 20.0:
                        with self.inflight_lock:
                            busy_strat = (
                                self.strat_inflight.get(name, False)
                                or now_mono < self.global_strat_backoff_until
                                or now_mono < self.strat_backoff_until.get(name, 0.0)
                            )
                        if not busy_strat and (sim_days - mem.last_strategist_day) >= self.args.strategist_interval_days:
                            with self.inflight_lock:
                                self.strat_inflight[name] = True
                            self.strat_pool.submit(self.run_strategist, name, slug, f"day_{sim_days:.0f}_review")

                time.sleep(self.args.poll_secs)
        except KeyboardInterrupt:
            print("\n[realtime] Stopping real-time harness...", flush=True)
            self.stop_event.set()
        finally:
            self.exec_pool.shutdown(wait=False)
            self.strat_pool.shutdown(wait=False)
            self.gen_pool.shutdown(wait=False)
        return 0


def run_smoke_test(args: argparse.Namespace, api_key: str) -> int:
    print(f"[smoke] Testing Tier 2 ({args.exec_model}) JSON executive latency...", flush=True)
    out, ms, usage = call_gemini_json(
        api_key=api_key,
        model=args.exec_model,
        system_prompt=EXECUTIVE_SYSTEM_PROMPT,
        user_text=(
            "LIVE TRIGGER: opening (Day 0.0).\n"
            "# France — Situation Briefing (Day 0.0 | Era: Napoleonic)\n"
            "- Treasury: 120.0g | Net: +2.4g/d | Researchable: Railways (340 RP), Telegraph (330 RP), Rifling (350 RP)\n"
            "- Cities: Paris (id=1, free slots), Lyon (id=2, free slots), Marseille (id=3, coastal)\n"
            "- Armies: A#8 1st Army at Paris (25k)\n"
            "Pick an opening tech, build a University in Paris, and assign Marshal Ney to A#8."
        ),
        thinking_budget=args.exec_thinking,
    )
    cmds = out.get("commands") or []
    gens = out.get("generals") or []
    print(
        f"[smoke] T2 OK in {ms:.0f}ms | cmds={len(cmds)} gens={len(gens)} "
        f"tokens={usage.get('totalTokenCount', 0)} | thought={str(out.get('thought', ''))[:100]}",
        flush=True,
    )
    return 0 if cmds else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="3-Tier Real-Time Unpaused Arena Harness for Natural Frontiers")
    ap.add_argument("--arena", default="http://127.0.0.1:7880", help="nf-arena control URL")
    ap.add_argument("--nations", default=None, help="Comma-separated subset of nations to manage (default: all)")
    ap.add_argument("--out-dir", default="runs/arena_realtime", help="Output directory for memory & timeline")
    ap.add_argument("--api-key-env-file", default=None, help="Optional .env file with GEMINI_API_KEY")
    ap.add_argument("--roster-json", default=None, help="Optional per-nation model roster JSON")

    # Models
    ap.add_argument("--general-model", default="gemini-decision-2", help="Tier 1 tactical decisions model")
    ap.add_argument("--exec-model", default="gemini-3.8-flash", help="Tier 2 reactive executive model")
    ap.add_argument("--exec-thinking", type=int, default=512, help="Tier 2 thinking budget tokens")
    ap.add_argument("--strategist-model", default="gemini-3.8-flash", help="Tier 3 async grand strategist model")
    ap.add_argument("--strategist-thinking", type=int, default=4096, help="Tier 3 thinking budget tokens")
    ap.add_argument("--no-strategist", action="store_true", help="Disable Tier 3 background strategist")

    # Timing & cadence (tuned for NF_SPEED=0.5 -> 0.75 sim-days/sec)
    ap.add_argument("--poll-secs", type=float, default=0.8, help="Event router poll interval (seconds)")
    ap.add_argument("--urgent-cooldown", type=float, default=7.0, help="Min wall seconds between urgent T2 wakes")
    ap.add_argument("--routine-cooldown", type=float, default=16.0, help="Min wall seconds between routine T2 wakes")
    ap.add_argument("--cadence-days", type=float, default=18.0, help="Max sim-days between T2 checks in peace")
    ap.add_argument("--war-cadence-days", type=float, default=10.0, help="Max sim-days between T2 checks in war")
    ap.add_argument("--strategist-interval-days", type=float, default=55.0, help="Sim-days between T3 War Cabinet reviews")

    # Tier 1 Field Generals tuning
    ap.add_argument("--general-interval-days", type=float, default=2.0, help="Max sim-days between T1 evaluations")
    ap.add_argument("--min-confidence", type=float, default=0.48, help="T1 min confidence to override keep_order")
    ap.add_argument("--min-margin", type=float, default=0.12, help="T1 min margin over keep_order")
    ap.add_argument("--generals-during-peace", action="store_true", help="Evaluate T1 generals during peace too")
    ap.add_argument("--generals-include-all", action="store_true", default=True, help="Command all units using doctrine")
    ap.add_argument("--no-map", action="store_true", help="Disable multimodal tactical map PNGs")
    ap.add_argument("--smoke-test", action="store_true", help="Smoke-test Tier 2 JSON latency and exit")
    args = ap.parse_args()

    api_key = load_api_key(args.api_key_env_file)
    if args.smoke_test:
        return run_smoke_test(args, api_key)

    harness = RealtimeArenaHarness(args, api_key)
    return harness.run()


if __name__ == "__main__":
    sys.exit(main())
