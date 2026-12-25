#!/usr/bin/env python3
"""Live Field Generals runner for Natural Frontiers Arena.

Polls the fog-honest tactical API on `nf-arena` while the simulation clock runs
between 15-day diplomatic pulses, queries Google's Gemini Decisions API
(`gemini-decision-2`) in a single multimodal forward pass per active nation,
executes winning tactical orders immediately, and records Field General
Dispatches back to `nf-arena` for the Ruler's next briefing and spectator logs.

Zero external Python dependencies (stdlib only).
"""

import argparse
import base64
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"


def load_api_key(env_file: Optional[str]) -> str:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if env_file:
        p = Path(env_file).expanduser()
        if p.is_file():
            for line in p.read_text(errors="ignore").splitlines():
                m = re.match(r"^\s*(?:export\s+)?(?:GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*['\"]?([^\s'\"#]+)", line)
                if m:
                    return m.group(1)
    raise RuntimeError(
        "No GEMINI_API_KEY found in environment or --api-key-env-file."
    )


def http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    hdrs = {"Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_decision_request(
    tactical: Dict[str, Any],
    model: str,
    with_map: bool,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Build a single gemini-decision-2 request covering all ready units of one nation."""
    nation = tactical["nation"]
    sim_days = tactical["sim_days"]
    at_war = ", ".join(tactical.get("at_war_with") or []) or "None"
    allies = ", ".join(tactical.get("allies") or []) or "None"
    doctrine = tactical.get("default_doctrine") or "(none)"

    lines = [
        f"You are the live Field Command Council for {nation} on Day {sim_days:.1f} of Natural Frontiers.",
        f"Wars: {at_war} | Allies: {allies} | Treasury: {tactical.get('treasury', 0):.1f}g | Manpower: {tactical.get('manpower_avail_k', 0):.1f}k ({tactical.get('manpower_health', 0):.0f}% health).",
        f"National Doctrine: {doctrine}",
        "",
        "Tactical Rules:",
        "- Strictly obey each General's Commander's Intent and Autonomy mode (active = may pursue, flank, or seize war targets; reactive = defensive/opportunistic only).",
        "- Prefer `keep_order` unless immediate battlefield geometry, flanking, relief, pursuit of a weaker/broken enemy, or saving an endangered corps clearly warrants changing orders right now.",
        "- Avoid pointless oscillation or abandoning strong entrenchment (>60%) unless threatened, flanking, relieving a siege, or explicitly directed by the Ruler's Intent.",
        "- Flanking an enemy already pinned in combat deals heavy bonus damage (1.45x-1.68x); retreating beaten/cut-off armies saves them from annihilation.",
        "- Against a garrisoned Fortress/Bastion or across a RIVER CROSSING, prefer `envelop_*` (2-leg curved flank onto the clear river bank for FLANKED + encircled siege speed) or `stage_*` (wait for a trailing friendly corps) over sending one lone corps headlong into `seize_*`!",
    ]
    if with_map and tactical.get("map_path"):
        lines.append(
            "- Attached image is your fog-honest tactical map: WHITE=your armies (A#), CYAN=your fleets (F#), RED!=spotted enemies, DIM=fog of war."
        )
    lines.append("")

    questions: Dict[str, Any] = {}
    unit_lookup: Dict[str, Dict[str, Any]] = {}

    for u in tactical.get("units", []):
        cands = u.get("candidates") or []
        if len(cands) <= 1:
            continue
        qid = u["question_id"]
        unit_lookup[qid] = u

        if u["unit_kind"] == "army":
            status_line = (
                f"### {qid} — {u['general_name']} commanding Army A#{u['unit_id']} ({u['unit_name']}) "
                f"at ({u['lat']:.2f}N, {u['lon']:.2f}E) | {u['men_k']:.1f}k/{u['target_men_k']:.1f}k | "
                f"mor={u['morale']:.0f}% ent={u['entrenchment']:.0f}% {u['supply']} {u['posture']}"
                f"{' [IN_COMBAT]' if u.get('in_combat') else ''}"
                f"{' [FLANKED]' if u.get('flanked') else ''}"
                f"{' [EMBARKED]' if u.get('embarked') else ''}"
            )
        else:
            status_line = (
                f"### {qid} — {u['general_name']} commanding Fleet F#{u['unit_id']} ({u['unit_name']}) "
                f"at ({u['lat']:.2f}N, {u['lon']:.2f}E) | hull={u['hull']:.0f}% {u['posture']}"
                f"{' [IN_COMBAT]' if u.get('in_combat') else ''}"
            )

        lines.append(status_line)
        lines.append(f"- Autonomy: {u['autonomy']} | Commander's Intent: {u['intent']}")
        lines.append(f"- Current Order: {u['current_order']}")
        for s in u.get("local_situation", []):
            lines.append(f"  - {s}")
        lines.append("")

        criteria = {c["key"]: c["description"] for c in cands}
        questions[qid] = {
            "type": "choice",
            "instructions": (
                f"Select the best immediate live tactical order for {u['general_name']} "
                f"({u['unit_name']}) honoring their Commander's Intent."
            ),
            "criteria": criteria,
        }

    input_blocks: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(lines)}]
    if with_map and tactical.get("map_path"):
        mp = Path(tactical["map_path"])
        if mp.is_file():
            b64 = base64.b64encode(mp.read_bytes()).decode("ascii")
            input_blocks.append({"type": "image", "data": b64, "mime_type": "image/png"})

    payload = {
        "model": model,
        "input": input_blocks,
        "questions": questions,
    }
    return payload, unit_lookup


def call_decisions_api(api_key: str, payload: Dict[str, Any], timeout: float = 15.0) -> Tuple[Dict[str, Any], float]:
    t0 = time.monotonic()
    resp = http_json(
        DECISIONS_URL,
        payload=payload,
        headers={"x-goog-api-key": api_key},
        timeout=timeout,
    )
    ms = (time.monotonic() - t0) * 1000.0
    return resp, ms


def evaluate_nation(
    arena_url: str,
    api_key: str,
    nation: str,
    model: str,
    with_map: bool,
    during_peace: bool,
    include_all: bool,
    min_confidence: float,
    min_margin: float,
    dry_run: bool,
) -> Optional[Dict[str, Any]]:
    params = []
    if with_map:
        params.append("render_map=1")
    if include_all:
        params.append("include_all=1")
    qs = ("?" + "&".join(params)) if params else ""
    tact_url = f"{arena_url}/tactical/{urllib.parse.quote(nation)}{qs}"
    tactical = http_json(tact_url, timeout=10.0)

    if not tactical.get("alive") or tactical.get("game_over"):
        return None
    if tactical.get("paused"):
        return None
    if not during_peace and not tactical.get("at_war_with"):
        return {"nation": nation, "cooldown": tactical.get("order_cooldown_days", 10.0), "skipped": "peace"}

    payload, unit_lookup = build_decision_request(tactical, model=model, with_map=with_map)
    if not payload["questions"]:
        return {"nation": nation, "cooldown": tactical.get("order_cooldown_days", 10.0), "skipped": "no_ready_units"}

    resp, latency_ms = call_decisions_api(api_key, payload)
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
        if chosen_prob < min_confidence or (chosen_prob - keep_prob) < min_margin:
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
    if commands_to_send and not dry_run:
        act_url = f"{arena_url}/act/{urllib.parse.quote(nation)}"
        act_res = http_json(act_url, payload={"commands": commands_to_send, "ready": False}, timeout=10.0)
        results = act_res.get("results") or []
        cursor = 0
        for d in chosen_dispatches:
            slice_res = results[cursor : cursor + d["cmd_count"]]
            cursor += d["cmd_count"]
            ok = all(r.get("ok", False) for r in slice_res) if slice_res else True
            notes = "; ".join(r.get("message", "") for r in slice_res if not r.get("ok", False))
            if not notes and slice_res:
                notes = slice_res[-1].get("message", "")
            disp_payload = {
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
                http_json(f"{arena_url}/dispatch/{urllib.parse.quote(nation)}", payload=disp_payload, timeout=5.0)
            except Exception:
                pass
            executed.append({**disp_payload, "sim_days": tactical["sim_days"]})
    elif chosen_dispatches and dry_run:
        for d in chosen_dispatches:
            executed.append({**d, "ok": True, "note": "dry-run", "sim_days": tactical["sim_days"]})

    return {
        "nation": nation,
        "sim_days": tactical["sim_days"],
        "cooldown": tactical.get("order_cooldown_days", 10.0),
        "units_evaluated": len(payload["questions"]),
        "latency_ms": round(latency_ms),
        "tokens": (resp.get("usage") or {}).get("total_tokens", 0),
        "executed": executed,
    }


def run_smoke_test(api_key: str, model: str) -> int:
    mock = {
        "nation": "France",
        "sim_days": 142.5,
        "at_war_with": ["Britain"],
        "allies": ["Russia"],
        "treasury": 54.0,
        "manpower_avail_k": 82.0,
        "manpower_health": 68.0,
        "default_doctrine": "Hold fortified cities; counterattack isolated smaller enemies.",
        "units": [
            {
                "question_id": "army_8",
                "unit_kind": "army",
                "unit_id": 8,
                "unit_name": "Armée du Rhin",
                "general_name": "Marshal Ney",
                "autonomy": "active",
                "intent": "Defend Paris aggressively; crush any isolated smaller British corps advancing west of the Seine.",
                "lat": 48.85,
                "lon": 2.35,
                "men_k": 25.0,
                "target_men_k": 25.0,
                "morale": 100.0,
                "entrenchment": 20.0,
                "posture": "Hold",
                "supply": "Supplied",
                "in_combat": False,
                "flanked": False,
                "embarked": False,
                "current_order": "Stationary near Paris (ent=20%, Hold)",
                "local_situation": [
                    "Hostile A#19 [Britain Home Army] 110km W: ~16k, mor=62%",
                    "Own city Paris 5km N",
                ],
                "candidates": [
                    {"key": "keep_order", "description": "Keep current stationary Hold order at Paris", "commands": []},
                    {
                        "key": "pursue_a19",
                        "description": "Pursue & engage hostile A#19 [Britain Home Army, ~16k, mor=62%] 110km W",
                        "commands": [{"cmd": "pursue", "unit_kind": "army", "unit_id": 8, "target_kind": "army", "target_id": 19, "overland": True}],
                    },
                    {
                        "key": "retreat_lyon",
                        "description": "Withdraw overland 390km SE toward friendly Lyon (Hold)",
                        "commands": [{"cmd": "order_army", "army_id": 8, "target": "Lyon", "overland": True}],
                    },
                ],
            }
        ],
    }
    payload, _ = build_decision_request(mock, model=model, with_map=False)
    resp, ms = call_decisions_api(api_key, payload)
    ans = (resp.get("answers") or {}).get("army_8") or {}
    usage = resp.get("usage") or {}
    print(
        f"[smoke-test] OK in {ms:.0f}ms | model={model} | choice={ans.get('choice')} "
        f"(conf={ans.get('confidence', 0):.3f}) | in_tokens={usage.get('total_input_tokens', 0)} out_tokens={usage.get('total_output_tokens', 0)}",
        flush=True,
    )
    return 0 if ans.get("choice") == "pursue_a19" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Field Generals runner powered by Gemini Decisions API")
    ap.add_argument("--arena", default="http://127.0.0.1:7880", help="nf-arena control server base URL")
    ap.add_argument("--model", default="gemini-decision-2", help="Gemini Decisions model ID")
    ap.add_argument("--api-key-env-file", default=None, help="Optional .env file containing GEMINI_API_KEY")
    ap.add_argument("--interval-days", type=float, default=2.5, help="Max sim-days between general evaluations per nation")
    ap.add_argument("--poll-secs", type=float, default=0.5, help="Wall-clock seconds between /status polls")
    ap.add_argument("--min-confidence", type=float, default=0.48, help="Min top choice probability to override keep_order")
    ap.add_argument("--min-margin", type=float, default=0.12, help="Min (top_prob - keep_order_prob) margin to override")
    ap.add_argument("--no-map", action="store_true", help="Disable attaching fog-honest tactical PNG map")
    ap.add_argument("--during-peace", action="store_true", help="Evaluate generals even when nation is at peace")
    ap.add_argument("--include-all", action="store_true", help="Command units even if Ruler assigned no general or doctrine")
    ap.add_argument("--dry-run", action="store_true", help="Score decisions without sending commands to nf-arena")
    ap.add_argument("--smoke-test", action="store_true", help="Run a standalone live API smoke test and exit")
    args = ap.parse_args()

    api_key = load_api_key(args.api_key_env_file)
    if args.smoke_test:
        return run_smoke_test(api_key, args.model)

    arena_url = args.arena.rstrip("/")
    last_eval_day: Dict[str, float] = {}
    nation_step_days: Dict[str, float] = {}

    print(
        f"[generals] Live Field Generals online | arena={arena_url} model={args.model} "
        f"interval<={args.interval_days}d map={'off' if args.no_map else 'on'} "
        f"conf>={args.min_confidence:.2f} margin>={args.min_margin:.2f}",
        flush=True,
    )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=6)
    try:
        while True:
            try:
                status = http_json(f"{arena_url}/status", timeout=5.0)
            except Exception as e:
                time.sleep(max(1.0, args.poll_secs))
                continue

            if status.get("game_over"):
                print(f"[generals] Campaign concluded ({status.get('game_over')}); standing down.", flush=True)
                return 0

            if status.get("phase") != "Playing" or status.get("paused"):
                time.sleep(args.poll_secs)
                continue

            sim_days = float(status.get("sim_days", 0.0))
            due_nations: List[str] = []
            for seat in status.get("seats", []):
                if not seat.get("alive") or seat.get("disconnected"):
                    continue
                if not args.include_all and seat.get("generals_assigned", 0) == 0 and not seat.get("has_doctrine"):
                    continue
                name = seat["name"]
                step = nation_step_days.get(name, args.interval_days)
                prev = last_eval_day.get(name, -999.0)
                if sim_days < prev - 0.5:
                    # Match reloaded / reset
                    prev = -999.0
                if sim_days - prev >= step:
                    due_nations.append(name)
                    last_eval_day[name] = sim_days

            if not due_nations:
                time.sleep(args.poll_secs)
                continue

            futures = {
                pool.submit(
                    evaluate_nation,
                    arena_url,
                    api_key,
                    name,
                    args.model,
                    not args.no_map,
                    args.during_peace,
                    args.include_all,
                    args.min_confidence,
                    args.min_margin,
                    args.dry_run,
                ): name
                for name in due_nations
            }
            for fut in concurrent.futures.as_completed(futures):
                name = futures[fut]
                try:
                    res = fut.result()
                except urllib.error.HTTPError as e:
                    err_body = e.read().decode(errors="replace")[:240]
                    print(f"[generals] {name} HTTP {e.code}: {err_body}", file=sys.stderr, flush=True)
                    continue
                except Exception as e:
                    print(f"[generals] {name} error: {e}", file=sys.stderr, flush=True)
                    continue

                if not res:
                    continue
                cd = float(res.get("cooldown", 10.0))
                # Adaptive cadence: speed up as Signaling/Telegraph/Radio reduce order cooldowns
                nation_step_days[name] = min(args.interval_days, max(0.5, cd * 0.65))
                for ex in res.get("executed", []):
                    tag = "F" if ex["unit_kind"] == "fleet" else "A"
                    st_lbl = "OK" if ex["ok"] else f"ERR: {ex.get('note', '')}"
                    print(
                        f"[D{ex['sim_days']:.1f}] {name} | {ex['general_name']} ({tag}#{ex['unit_id']}) -> "
                        f"{ex['chosen']} ({ex['confidence']*100:.0f}% conf, {res['latency_ms']}ms): "
                        f"{ex['description']} [{st_lbl}]",
                        flush=True,
                    )

            time.sleep(args.poll_secs)
    except KeyboardInterrupt:
        print("[generals] Stopped.", flush=True)
        return 0
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    sys.exit(main())
