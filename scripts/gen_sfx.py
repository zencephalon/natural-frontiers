#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Generate the diegetic sound effects in `assets/sfx/*.ogg` with text-to-SFX models.

Everything the player hears belongs to one of two places:

* **The map room** (interface): brass pins on an oak table, parchment, a clock, quill,
  wax and coin. Dry, short, close, and the same in every era.
* **The field** (orders and events): what an observer of that age would hear. Oars and
  war horns, field drums and cannon, telegraph and steam, radio and sirens.

Three stages, each cached under `target/sfx_raw/` (gitignored):

1. `gen`   asks FAL-hosted models for several candidates of every *element* below.
2. `judge` has Gemini listen to each candidate blind, say what it hears, and score it.
3. `build` layers the best candidates into cues, matches loudness and encodes them.

Files are named `<cue>[_<era>][_<take>].ogg`. `src/sfx.rs` picks the campaign's era,
falling back to the nearest earlier era and then to the era-less file, and rotates
takes. Any file can be replaced by a recording without touching Rust. The models take
no seed, so regenerating gives new sounds: the shipped files are the source of truth.

Usage (needs `ffmpeg` with libvorbis on PATH):
    FAL_KEY=... GEMINI_API_KEY=... uv run scripts/gen_sfx.py all [name-prefix ...]
    uv run scripts/gen_sfx.py report [name-prefix ...]   # scores and what was heard
    uv run scripts/gen_sfx.py build [name-prefix ...]    # re-mix cached candidates
    ... gen --more [name-prefix ...]                     # add another round of candidates
"""

from __future__ import annotations

import base64
import concurrent.futures as cf
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "sfx"
RAW = ROOT / "target" / "sfx_raw"
SR = 48_000

SONILO, ELEVEN = "sonilo", "eleven"
JUDGE = "gemini-4-neon"

# element -> (prompt, seconds to generate, longest seconds kept). A changed prompt
# needs its old candidates deleted from `target/sfx_raw/`.
ELEMENTS: dict[str, tuple[str, float, float]] = {
    # --- The map room ---
    "ui_click": ("A single small brass map pin set down on an oak table, one short close-up click, dry foley", 1.0, 0.22),
    "ui_tab": ("Turning one large page of an old atlas, a single soft thick paper page turn, close-up dry foley", 1.2, 0.60),
    "speed_tick": ("Two quick ticks of an antique brass pocket watch, close-up, dry, crisp mechanical", 1.0, 0.35),
    "pause": ("Antique clock mechanism stopping: one tick, then a firm wooden and brass clunk, close-up, dry", 1.2, 0.60),
    "resume": ("Winding an antique clock: three quick ratchet clicks, then it starts ticking, close-up, dry", 1.5, 0.95),
    "treaty_seal": ("Quill pen scratching a short signature on parchment, then a wax seal stamp pressed down with a soft thud", 2.2, 2.2),
    "treaty_torn": ("A sheet of heavy parchment ripped in half in one decisive tear, close-up dry foley", 1.5, 1.3),
    "coin": ("A small leather purse of gold coins emptied onto a wooden table, coins clinking and settling, close-up foley", 1.8, 1.6),
    "tech_book": ("A heavy old leather-bound book closed with a soft thump on a wooden desk, close-up foley", 1.2, 0.8),
    "tech_chime": ("An antique mantel clock chimes one soft warm note, mellow and resonant, in a quiet old library", 3.0, 2.6),
    "supremacy": ("A huge deep temple gong struck once, dark and ominous low bronze tone, long decay in a stone hall", 4.5, 4.2),
    # --- Building ---
    "build_city": ("Stonemason at work: three chisel strikes on stone, then a heavy stone block set down with a thud", 2.0, 1.8),
    "build_road": ("Road building by hand: a pickaxe strikes rocky ground, then a shovel scoops and throws gravel", 2.0, 1.8),
    "build_rail": ("Railway workers driving an iron spike into a rail track, three ringing sledgehammer blows, outdoors", 2.2, 2.0),
    "build_fleet": ("Old wooden shipyard: mallets hammering on ship planks, timber hull creaking", 2.2, 2.0),
    "build_fleet_rail": ("Iron shipyard: rapid riveting hammer blows on a steel hull, large metallic resonance", 2.2, 2.0),
    # --- Orders ---
    "order_army_ancient": ("Roman legion on the march, many armoured soldiers in step on a dirt road, armour and shields rattling", 5.0, 2.0),
    "order_army_napoleonic": ("Military marching snare drum, one short crisp field drum cadence of a few beats, outdoors", 2.0, 1.4),
    "order_army_modern": ("Sherman tank driving past on a dirt road, steady diesel engine and squeaking clanking steel tracks, continuous", 7.0, 2.4),
    "order_fleet_ancient": ("Ancient galley: a row of wooden oars pulls one stroke, wood creaking, big water splash and wash", 2.2, 1.9),
    "order_fleet_napoleonic": ("Aboard a wooden sailing ship: brass ship's bell rings twice, canvas sail flaps, hull creaks, waves", 2.6, 2.3),
    "ship_whistle": ("A steamship's deep steam whistle, one short resonant toot across a harbour", 2.5, 2.0),
    "paddles": ("Big paddle wheels of a steamboat churning and splashing water in a strong steady rhythm, continuous", 5.0, 2.4),
    "order_fleet_modern": ("Large naval ship horn, one short deep blast across open water", 2.6, 2.2),
    "order_scout": ("A single horse gallops away on a dirt road, steady fast hoofbeats fading into the distance", 4.0, 2.0),
    "order_scout_modern": ("Vintage motorcycle passes by close and rides away down a country road, engine fading into the distance", 5.0, 2.6),
    "shield_wall": ("Viking shield wall, a large group of warriors rhythmically banging weapons on wooden shields together, outdoors, continuous", 6.0, 2.6),
    "recruit_napoleonic": ("Military field drum roll swelling to one hard final beat, real acoustic marching snare drum, outdoors", 2.6, 2.2),
    "trench_whistle": ("Officer blows a metal trench whistle once, one short loud blast, outdoors", 1.5, 0.8),
    "boots_halt": ("Large company of soldiers in heavy boots marching in unison on a stone parade ground, then all stamp to a halt together", 4.0, 2.8),
    "rifle_bolts": ("A squad of soldiers all work their rifle bolts at the same moment, many overlapping metallic clacks", 1.8, 1.4),
    # --- News ---
    "dispatch_ancient": ("A papyrus scroll is unrolled and opened, crisp dry paper rustle with a wooden roller, close-up foley", 1.8, 1.5),
    "dispatch_napoleonic": ("Two knocks on a heavy wooden door, then a paper letter torn open and unfolded, indoors", 2.4, 2.1),
    "dispatch_rail": ("Antique telegraph sounder clicking out a short burst of Morse code, brass and wood clicks, close-up", 2.0, 1.6),
    "dispatch_modern": ("Old teleprinter machine prints a short burst of text, fast mechanical typing clatter, then stops", 2.0, 1.7),
    "approach": ("Muffled heavy footsteps of an enormous army marching far away, low thunderous rhythm, ground shaking, continuous", 7.0, 3.2),
    "war_horn_ancient": ("Large war horn made from an animal horn, one long powerful sustained note blown across a battlefield, natural outdoor echo", 4.5, 3.4),
    "war_drums_ancient": ("Huge deep war drums beaten slowly by an army, heavy booming hits one after another, outdoors", 5.0, 3.2),
    "war_bugle": ("19th century army camp, a lone bugler plays a military bugle call, natural brass bugle, outdoors with light echo", 5.0, 3.4),
    "war_cannon": ("One distant 19th century cannon shot, deep boom echoing over open countryside", 3.0, 2.8),
    "war_train": ("Steam locomotive blowing its deep steam whistle in two long blasts, old steam train, outdoors", 5.0, 3.4),
    "steam_chuffs": ("Steam locomotive pulling away hard, powerful heavy chuffs getting faster, close by, continuous", 6.0, 3.4),
    "war_horn_modern": ("World War 2 air raid siren winding up and wailing over a city, continuous", 8.0, 4.4),
    "alarm_ancient": ("Warning gong hammered fast and urgently on a city wall, bronze gong struck again and again, outdoors", 5.0, 2.8),
    "alarm_tocsin": ("Church tower bell rung fast and urgently as an alarm, continuous rapid heavy strikes, heard from the town square", 7.0, 3.4),
    "alarm_shell": ("Artillery shell whistles in and explodes at a distance, rubble falling, outdoors", 3.0, 2.7),
    "alarm_modern": ("1940s electric alarm horn on a military base, three long harsh mechanical buzzer blasts, metal diaphragm, outdoors", 5.0, 3.2),
    "cheer_small": ("Huge crowd of people cheering and roaring in victory outdoors, spontaneous joyful celebration, continuous", 7.0, 3.2),
    "bells_joy": ("Many church bells pealing joyfully together over a town, celebration, continuous", 8.0, 3.8),
    "gate_crash": ("Battering ram smashes open a huge wooden castle gate, timber splintering and collapsing", 2.4, 2.1),
    "city_lost": ("Stone wall of a city collapses, heavy rubble and falling masonry, dust settling", 3.5, 3.2),
    "toll": ("One deep slow toll of a large cathedral bell, mournful, long decay", 4.5, 4.2),
    "rout": ("Panicked soldiers running away on dirt, chaotic footsteps, weapons and armour dropped clattering, men yelling", 5.0, 2.8),
    "unrest": ("Riot in the street, a large furious crowd yelling and jeering, continuous, no clear words", 7.0, 3.0),
    # --- Battle ---
    "melee": ("Close combat with many medieval weapons at once, rapid overlapping sword clashes and shield blocks, steel and wood, no voices, continuous", 7.0, 2.6),
    "war_cries": ("A large army of warriors charging and roaring battle cries, hundreds of men, mid distance, continuous", 7.0, 2.8),
    "battle_napoleonic": ("Napoleonic battle in the distance: cannon booms and a ragged volley of musket fire echoing over fields", 3.4, 3.0),
    "battle_rail": ("19th century battlefield heard from a distance, rifle volleys and artillery shells exploding, echoing over fields", 8.0, 3.2),
    "battle_modern": ("World War 2 battlefield heard from a distance, machine gun bursts and artillery explosions, echoing over fields", 8.0, 3.2),
    "battle_naval_ancient": ("Ancient galley rams another wooden ship: huge timber crack, splintering planks, water crashing", 3.0, 2.7),
    "battle_naval_napoleonic": ("Age of sail sea battle heard across the water, a rolling broadside of many cannons, echoing", 6.0, 3.2),
    "battle_naval_rail": ("Battleship fires huge naval guns, thunderous double blast, then a shell hits the sea with a giant splash", 3.6, 3.2),
}

# cue -> (takes, loudness LUFS, layers of (element, start, gain)). No layers: the
# element of the same name on its own. Interface sounds sit well below events.
EVENT, ORDER, BATTLE = -17.0, -20.0, -22.0
CUES: dict[str, tuple[int, float, list[tuple[str, float, float]]]] = {
    "ui_click": (4, -31.0, []),
    "ui_tab": (3, -29.0, []),
    "speed_tick": (2, -30.0, []),
    "pause": (1, -27.0, []),
    "resume": (1, -27.0, []),
    "treaty_seal": (1, -22.0, []),
    "treaty_torn": (1, -21.0, []),
    "coin": (2, -23.0, []),
    "tech_complete": (1, -20.0, [("tech_book", 0.0, 0.8), ("tech_chime", 0.28, 0.7)]),
    "supremacy": (1, EVENT, []),
    "build_city": (2, ORDER, []),
    "build_road": (2, ORDER, []),
    "build_rail": (2, ORDER, []),
    "build_fleet": (1, ORDER, []),
    "build_fleet_rail": (1, ORDER, []),
    "order_army_ancient": (3, ORDER, []),
    "order_army_napoleonic": (3, ORDER, []),
    "order_army_rail": (3, ORDER, [("trench_whistle", 0.0, 0.4), ("boots_halt", 0.35, 0.9)]),
    "order_army_modern": (3, ORDER, []),
    "order_fleet_ancient": (2, ORDER, []),
    "order_fleet_napoleonic": (2, ORDER, []),
    "order_fleet_rail": (2, ORDER, [("ship_whistle", 0.0, 0.8), ("paddles", 0.25, 0.7)]),
    "order_fleet_modern": (2, ORDER, []),
    "order_scout": (2, ORDER, []),
    "order_scout_modern": (2, ORDER, []),
    "recruit_ancient": (1, -19.0, [("shield_wall", 0.0, 1.0)]),
    "recruit_napoleonic": (1, -19.0, []),
    "recruit_rail": (1, -19.0, [("boots_halt", 0.0, 1.0)]),
    "recruit_modern": (1, -19.0, [("boots_halt", 0.0, 0.9), ("rifle_bolts", 2.0, 0.7)]),
    "dispatch_ancient": (1, -21.0, []),
    "dispatch_napoleonic": (1, ORDER, []),
    "dispatch_rail": (1, ORDER, []),
    "dispatch_modern": (1, ORDER, []),
    "approach": (1, -18.0, []),
    "war_horn_ancient": (1, EVENT, [("war_horn_ancient", 0.0, 1.0), ("war_drums_ancient", 0.35, 0.6)]),
    "war_horn_napoleonic": (1, EVENT, [("war_cannon", 0.0, 0.8), ("war_bugle", 0.55, 0.8)]),
    "war_horn_rail": (1, EVENT, [("war_train", 0.0, 0.9), ("steam_chuffs", 0.3, 0.7), ("war_cannon", 2.2, 0.45)]),
    "war_horn_modern": (1, EVENT, []),
    "siege_bell_ancient": (1, EVENT, [("alarm_ancient", 0.0, 1.0)]),
    "siege_bell_napoleonic": (1, EVENT, [("alarm_tocsin", 0.0, 1.0), ("war_cannon", 1.2, 0.35)]),
    "siege_bell_rail": (1, EVENT, [("alarm_tocsin", 0.0, 0.8), ("alarm_shell", 0.8, 0.7)]),
    "siege_bell_modern": (1, EVENT, [("alarm_modern", 0.0, 1.0)]),
    "siege_lifted": (1, -18.0, [("cheer_small", 0.0, 1.0)]),
    "siege_lifted_napoleonic": (1, -18.0, [("bells_joy", 0.0, 1.0), ("cheer_small", 0.5, 0.5)]),
    "city_capture_ancient": (1, EVENT, [("gate_crash", 0.0, 1.0), ("cheer_small", 0.9, 0.8)]),
    "city_capture_napoleonic": (1, EVENT, [("war_bugle", 0.0, 0.7), ("cheer_small", 0.7, 0.9)]),
    "city_lost": (1, EVENT, [("city_lost", 0.0, 0.8), ("toll", 0.7, 0.8)]),
    "rout": (1, -18.0, []),
    "unrest": (1, -18.0, []),
    "battle_ancient": (3, BATTLE, [("war_cries", 0.0, 0.7), ("melee", 0.0, 0.8)]),
    "battle_napoleonic": (3, BATTLE, []),
    "battle_rail": (3, BATTLE, []),
    "battle_modern": (3, BATTLE, []),
    "battle_naval_ancient": (2, BATTLE, []),
    "battle_naval_napoleonic": (2, BATTLE, []),
    "battle_naval_rail": (2, BATTLE, []),
}

# Close, dry foley that must not get the outdoor tail.
DRY = {"treaty_seal", "treaty_torn", "coin", "tech_chime", "supremacy", "dispatch_ancient", "dispatch_napoleonic", "dispatch_rail", "dispatch_modern"}

# Extra guidance for the judge only: associations the generators cannot be told to avoid.
NOTES = {
    "war_bugle": "Must not be the sports-stadium 'Charge!' fanfare or any melody known from cartoons.",
    "cheer_small": "Must be a free cheering crowd, not one drilled shout such as 'Ura!'.",
    "alarm_modern": "Must sound like a machine, never like a voice or a cartoon 'ahooga'.",
    "war_horn_ancient": "Must not resemble a cow, a foghorn or a vuvuzela.",
}

# Candidates (`<element>.<model>.<n>`) that scored well alone but lost a blind A/B of
# the finished cues: thin, off-brief, or with something stray in them.
REJECT = {"ui_click.sonilo.4", "ui_click.sonilo.3", "coin.sonilo.3", "alarm_modern.eleven.2", "coin.sonilo.2", "city_lost.sonilo.1", "speed_tick.sonilo.1", "ui_click.eleven.2", "ui_tab.sonilo.1", "supremacy.eleven.2"}


def layers_of(cue: str) -> list[tuple[str, float, float]]:
    return CUES[cue][2] or [(cue, 0.0, 1.0)]


def takes_needed(element: str) -> int:
    return max([n for c, (n, _, _) in CUES.items() if any(e == element for e, _, _ in layers_of(c))], default=1)


# ---- Services ----------------------------------------------------------------


def http_json(url: str, payload=None, headers=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read()[:300].decode(errors="replace")
            if e.code not in (429, 500, 502, 503) or attempt == 4:
                raise RuntimeError(f"HTTP {e.code}: {body}") from None
        except (urllib.error.URLError, TimeoutError):  # dropped connection
            if attempt == 4:
                raise
        time.sleep(3 * (attempt + 1))


def env_key(name: str) -> str:
    return os.environ.get(name) or sys.exit(f"{name} is not set")


def generate(element: str, model: str, n: int) -> str:
    prompt, secs, _ = ELEMENTS[element]
    if model == SONILO:
        endpoint, args = "sonilo/v1.1/text-to-sound-effects", {"prompt": prompt, "duration": secs, "audio_format": "wav"}
    else:
        endpoint = "elevenlabs/sound-effects/v3"
        args = {"text": prompt, "duration_seconds": secs, "prompt_influence": 0.5, "output_format": "mp3_44100_192"}
    auth = {"Authorization": f"Key {env_key('FAL_KEY')}"}
    # The direct endpoint: these take seconds, and FAL's queue has been seen to stall.
    url = http_json(f"https://fal.run/{endpoint}", args, auth)["audio"]["url"]
    with urllib.request.urlopen(url, timeout=120) as r:
        body = r.read()
    dst = RAW / f"{element}.{model}.{n}.flac"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "-", "-ar", str(SR), "-ac", "2", str(dst)], input=body, check=True)
    return dst.stem


def judge(path: pathlib.Path) -> dict:
    """Score a finished clip against its brief; the listener is not told who made it."""
    element = path.stem.split(".")[0]
    prompt = ELEMENTS[element][0]
    x = master(prepare(element, load(path)), -18.0)
    wav = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-f", "wav", "-"],
        input=x.astype("<f4").tobytes(), capture_output=True, check=True).stdout
    ask = f"""You are a senior game sound designer auditioning a short one-shot effect for a historical grand-strategy game.
First write what you actually hear, in order, without assuming the brief was met. Then score it.
Brief: {prompt}. {NOTES.get(element, '')}
Scores are 1-10, be strict:
realism: 10 = a professional field or foley recording, 1 = obvious synthesiser, artefacts or toy-like.
match: does it contain what the brief asks for, at the right scale and era.
usable: would you ship it. Mark down abrupt cut-offs, late starts, stray music, intelligible modern speech, anything comical."""
    fields = {"heard": "STRING", "realism": "INTEGER", "match": "INTEGER", "usable": "INTEGER"}
    schema = {"type": "OBJECT", "properties": {k: {"type": t} for k, t in fields.items()}, "required": list(fields), "propertyOrdering": list(fields)}
    audio = {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav).decode()}}
    r = http_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{JUDGE}:generateContent",
        {"contents": [{"parts": [{"text": ask}, audio]}], "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema}},
        {"x-goog-api-key": env_key("GEMINI_API_KEY")})
    return json.loads(r["candidates"][0]["content"]["parts"][-1]["text"])


# ---- Audio -------------------------------------------------------------------


def n_of(secs: float) -> int:
    return max(1, int(secs * SR))


def load(path: pathlib.Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ar", str(SR), "-ac", "2", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2).astype(np.float64)


def band(x: np.ndarray, lo: float | None, hi: float | None, order: int = 2) -> np.ndarray:
    kind, edge = ("highpass", lo) if lo else ("lowpass", hi)
    return sosfilt(butter(order, edge, kind, fs=SR, output="sos"), x, axis=0)


def fade_out(x: np.ndarray, secs: float) -> np.ndarray:
    f = min(n_of(secs), len(x) // 2)
    x[-f:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, f)))[:, None]
    return x


def prepare(element: str, x: np.ndarray) -> np.ndarray:
    """Start on the first sound (clicks must feel instant), then bound the length.

    Continuous outdoor sounds rarely end inside the clip, so they get a long fade
    and a quiet open-air reverb that carries on after it.
    """
    keep = ELEMENTS[element][2]
    x = band(x, 25, None)
    loud = np.max(np.abs(x), axis=1)
    floor = 0.16 if keep <= 1.2 else 0.09
    start = max(0, int(np.argmax(loud > floor * loud.max())) - n_of(0.005))
    x = x[start : start + n_of(keep)].copy()
    lead = min(len(x), n_of(0.003))
    x[:lead] *= np.linspace(0, 1, lead)[:, None]
    if keep <= 1.5 or element in DRY:
        return fade_out(x, 0.25 * keep)
    x = fade_out(x, 0.5 * keep)
    rng = np.random.default_rng(1)
    t = np.arange(n_of(1.6)) / SR
    ir = band(band(rng.standard_normal((len(t), 2)), 180, None), None, 2400) * np.exp(-t / 0.33)[:, None]
    ir[: n_of(0.03)] = 0.0
    ir *= 0.22 / np.sqrt(np.sum(ir**2, axis=0))
    wet = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in range(2)], axis=1)
    wet[: len(x)] += x
    return wet


def loudness(x: np.ndarray) -> float:
    """Loudest 400 ms, K-weighted (BS.1770 momentary; the shelf is approximated)."""
    y = band(x, 38, None)
    y = y + 0.58 * band(y, 1700, None, 1)
    w = n_of(0.4)
    c = np.cumsum(np.concatenate([[0.0], np.sum(y**2, axis=1), np.zeros(w)]))
    return -0.691 + 10 * np.log10(max(1e-12, np.max(c[w:] - c[:-w]) / w))


PEAK = 0.80  # about -2 dBFS, leaving room for Vorbis overshoot


def master(x: np.ndarray, lufs: float) -> np.ndarray:
    for _ in range(3):  # limiting costs a little loudness, so settle in a few passes
        x = x * 10 ** ((lufs - loudness(x)) / 20)
        knee = PEAK * 0.6
        over = np.abs(x) > knee
        x[over] = np.sign(x[over]) * (knee + (PEAK - knee) * np.tanh((np.abs(x[over]) - knee) / (PEAK - knee)))
    loud = np.max(np.abs(x), axis=1)
    last = np.nonzero(loud > np.max(loud) * 10 ** (-52 / 20))[0][-1]
    return fade_out(x[: min(len(x), last + n_of(0.03))].copy(), 0.03)


# ---- Stages ------------------------------------------------------------------


def scores() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in RAW.glob("*.json")}


def rank(s: dict) -> float:
    return 0.35 * s["realism"] + 0.25 * s["match"] + 0.4 * s["usable"]


def ranked(element: str, sc: dict[str, dict]) -> list[str]:
    names = [n for n in sc if n.split(".")[0] == element and n not in REJECT]
    return sorted(names, key=lambda n: (-rank(sc[n]), n))


def run(fn, jobs, workers):
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, *j): j for j in jobs}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except Exception as e:  # keep going; a later run fills the gaps
                print(f"FAILED {futs[f]}: {e}", flush=True)


def stage_gen(elements: list[str], more: bool):
    jobs = []
    for e in elements:
        want = {SONILO: 2 + takes_needed(e), ELEVEN: 1 + (takes_needed(e) + 1) // 2}
        for model, n in want.items():
            have = {int(p.stem.split(".")[2]) for p in RAW.glob(f"{e}.{model}.*.flac")}
            top = max(have, default=0) + n if more else n
            jobs += [(e, model, k) for k in range(1, top + 1) if k not in have]
    print(f"generating {len(jobs)} candidates, about ${sum(ELEMENTS[e][1] * 0.002 for e, _, _ in jobs):.2f}", flush=True)
    run(generate, jobs, 9)


def stage_judge(elements: list[str]):
    def one(p):
        p.with_suffix(".json").write_text(json.dumps(judge(p)))

    todo = [(p,) for e in elements for p in RAW.glob(f"{e}.*.flac") if not p.with_suffix(".json").exists()]
    print(f"judging {len(todo)}", flush=True)
    run(one, todo, 24)


def stage_report(elements: list[str]):
    sc = scores()
    for e in elements:
        for i, n in enumerate(ranked(e, sc)):
            s = sc[n]
            mark = "*" if i < takes_needed(e) else " "
            print(f"{mark}{n:34}{rank(s):4.1f}  {s['realism']}/{s['match']}/{s['usable']}  {s['heard'][:200]}")


def stage_build(cues: list[str]):
    sc = scores()
    OUT.mkdir(parents=True, exist_ok=True)

    def one(cue, take):
        n, lufs, _ = CUES[cue]
        parts = []
        used: dict[str, int] = {}
        for element, at, gain in layers_of(cue):
            order = ranked(element, sc)
            seen = used.get(element, 0)  # a repeated layer uses its next-best candidate
            used[element] = seen + 1
            x = prepare(element, load(RAW / f"{order[(take + seen) % len(order)]}.flac"))
            parts.append((n_of(at) if at else 0, x * gain * 10 ** ((-18.0 - loudness(x)) / 20)))
        mix = np.zeros((max(i + len(x) for i, x in parts), 2))
        for i, x in parts:
            mix[i : i + len(x)] += x
        mix = master(mix, lufs)
        dst = OUT / (f"{cue}.ogg" if n == 1 else f"{cue}_{take + 1}.ogg")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-"]
        cmd += ["-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-c:a", "libvorbis", "-q:a", "5", str(dst)]
        subprocess.run(cmd, input=mix.astype("<f4").tobytes(), check=True)

    run(one, [(c, t) for c in cues for t in range(CUES[c][0])], 6)
    files = list(OUT.glob("*.ogg"))
    print(f"{len(files)} files, {sum(f.stat().st_size for f in files) / 1024:.0f} KB in {OUT}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args or args[0] not in ("all", "gen", "judge", "report", "build"):
        sys.exit(__doc__)
    stage, want = args[0], args[1:]
    RAW.mkdir(parents=True, exist_ok=True)

    def named(n: str) -> bool:
        return not want or any(n.startswith(w) for w in want)

    cues = [c for c in CUES if named(c) or (want and any(named(e) for e, _, _ in layers_of(c)))]
    elements = [e for e in ELEMENTS if named(e)]
    if stage in ("all", "gen"):
        stage_gen(elements, "--more" in sys.argv)
    if stage in ("all", "judge"):
        stage_judge(elements)
    if stage in ("all", "report"):
        stage_report(elements)
    if stage in ("all", "build"):
        stage_build(cues)


if __name__ == "__main__":
    main()
