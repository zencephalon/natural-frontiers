"""Shoot the trailer's footage from the real game, with NF_FILM (see src/film.rs).

    cargo build --profile fast
    python3 trailer/shoot.py                # scouting campaigns, then every shot
    python3 trailer/shoot.py army treaty    # only these

Nobody plays the wars: AI campaigns are run and saved every 60 days ("scouts"), and
the shots load those saves. A loaded save replays the same history, so a cut can be timed
to a city that is known to fall. If balance changes move history, read `<scout>.jsonl` for
the new days. Footage, saves and sound logs land in target/trailer/ (gitignored).
"""
import concurrent.futures as cf
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "target/trailer"
GAME = ROOT / "target/fast/natural-frontiers"
EUROPE = {"NF_THEATER": "Europe & Med", "NF_OBSERVER": "1", "NF_ERA": "napoleonic"}
STILL = [[0, 0]]
FLUID = ["units", "names", "lanes", "roads"]


def cam(*keys):
    return [dict(zip(("t", "lat", "lon", "dist"), k)) for k in keys]


def do(t, act, **k):
    return {"t": t, "do": act, **k}


def rush(days, then):
    """Play `days` quickly before the shot, then run at speed `then`."""
    secs = days / 48  # 32x is 48 days a second
    return {"preroll": round(secs, 3), "speed": [[-secs, 32], [-0.02, 32], [0, then]]}


def europe(day):
    return {"NF_LOAD": str(OUT / f"europe_d{day:04}.json")}


SCOUTS = {
    "europe": (EUROPE, dict(seconds=20, stride=20, draft=True, save_every=60, speed=[[0, 32]], camera=cam((0, 45, 13, 1.85)))),
    "world": ({"NF_THEATER": "Global 64", "NF_OBSERVER": "1", "NF_ERA": "modern"},
              dict(seconds=15, stride=20, draft=True, save_every=240, preroll=2, speed=[[0, 32]], camera=cam((0, 28, 20, 2.35)))),
    "powers": ({"NF_THEATER": "World Powers", "NF_OBSERVER": "1", "NF_ERA": "rail"},
               dict(seconds=14, stride=20, draft=True, save_every=60, speed=[[0, 32]], camera=cam((0, 30, 40, 2.6)))),
}

SHOTS = {
    # Influence fills an empty map.
    "bloom": (EUROPE, dict(seconds=5.6, hud=False, hide=["markers", "lanes", "roads"], speed=STILL,
                           bloom=[[0, 8], [1, 14], [2.5, 40], [5, 90]], camera=cam((0, 46.8, 8.5, 1.36), (5.6, 46, 10, 1.62)))),
    "nile": ({**EUROPE, "NF_ERA": "ancient"}, dict(seconds=2.8, hud=False, hide=FLUID, speed=STILL, bloom=[[0, 8], [2.8, 40]],
             camera=cam((0, 29.4, 31.4, 1.17), (2.8, 27.6, 31.6, 1.17)))),
    "himalaya": ({"NF_LOAD": str(OUT / "powers_d0660.json")}, dict(seconds=2.8, hud=False, hide=FLUID, speed=STILL,
                 bloom=[[0, 6], [2.8, 50]], camera=cam((0, 26, 82, 1.27), (2.8, 27.6, 84.5, 1.23)))),
    "strait": (europe(420), dict(seconds=2.8, hud=False, hide=FLUID, speed=STILL, bloom=[[0, 6], [2.8, 45]],
                                 camera=cam((0, 36.0, -6.6, 1.17), (2.8, 36.3, -4.2, 1.20)))),
    # Sixteen months of Europe in five seconds.
    "europe_lapse": (EUROPE, dict(seconds=10.6, stride=2, hud=False, hide=["units"], speed=[[0, 32]],
                                  camera=cam((0, 45, 11, 1.50), (10.6, 43, 17, 2.05)))),
    # Played: march on Prague.
    "army": ({**europe(60), "NF_FONT_SCALE": "1.15"}, dict(
        hide=["forces", "events", "tips"], seconds=5.3, preroll=1, speed=[[0, 0], [1.55, 0], [1.85, 8], [5.3, 8]], camera=cam((0, 48.9, 10.2, 1.22), (5.3, 49.1, 12.2, 1.19)),
        cues=[do(-1, "lead", realm="France"), do(-.9, "point_at", x=700, y=420, over=.1), do(0, "point_unit", lat=49.2, lon=9.0, over=.55),
              do(.62, "click"), do(.74, "point", lat=50.1, lon=14.4, over=.65), do(1.45, "right_click"),
              do(1.8, "point_at", x=800, y=640, over=.7), do(2.5, "hide_pointer")])),
    # Played: the Mediterranean Fleet closes Gibraltar. The war is staged.
    "fleet": ({**europe(60), "NF_FONT_SCALE": "1.15"}, dict(
        hide=["forces", "events", "tips"], seconds=2.8, preroll=1, speed=[[0, 0], [1.5, 0], [1.7, 6], [2.8, 6]], camera=cam((0, 37.6, -3.6, 1.24), (2.8, 37.3, -2.8, 1.22)),
        cues=[do(-1, "lead", realm="Britain"), do(-.9, "point", lat=37.2, lon=-6.9, over=.1), do(-.5, "war", a="Britain", b="Spain"),
              do(0, "point_unit", lat=36.1, lon=-5.1, fleet=True, over=.5), do(.56, "click"), do(.68, "point", lat=36.6, lon=-2.4, over=.6), do(1.4, "right_click")])),
    "blockade": (europe(60), dict(seconds=2.8, preroll=1.2, hud=False, map_text=1.4, speed=[[-1.2, 4], [0, 4]],
                                  camera=cam((0, 36.7, -4.4, 1.12), (2.8, 36.6, -3.6, 1.10)), cues=[do(-1.2, "war", a="Britain", b="Spain")])),
    # Played: dictate a peace, and send it.
    "treaty": (europe(660), dict(
        hide=["forces", "events", "tips"], seconds=2.8, preroll=3, speed=STILL, camera=cam((0, 45, 11, 1.6)),
        cues=[do(-2.8, "lead", realm="France"), do(-2.5, "key", key="D"), do(-2.2, "point_at", x=776, y=208, over=.3), do(-1.7, "click"),
              do(-1.2, "point_at", x=420, y=260, over=.4), do(.15, "point_at", x=372, y=586, over=.75), do(1.25, "click")])),
    "tech": (europe(660), dict(
        hide=["forces", "events", "tips"], seconds=2.8, preroll=2, speed=STILL, camera=cam((0, 45, 11, 1.6)),
        cues=[do(-1.8, "lead", realm="France"), do(-1.5, "key", key="T"), do(-1, "point_at", x=700, y=300, over=.3),
              do(.1, "point_at", x=400, y=338, over=.6), do(.8, "click"), do(1.1, "point_at", x=910, y=338, over=.6), do(1.8, "click")])),
    # War: four real captures.
    "vienna": (europe(360), dict(seconds=1.6, hud=False, map_text=1.5, camera=cam((0, 47.9, 15.6, 1.11), (1.6, 48.1, 16.2, 1.085)), **rush(29.8, 4))),
    "istanbul": (europe(780), dict(seconds=1.6, hud=False, map_text=1.5, camera=cam((0, 40.9, 28.6, 1.15), (1.6, 41, 28.9, 1.12)), **rush(30.8, 4))),
    "strasbourg": (europe(900), dict(seconds=1.6, hud=False, map_text=1.5, camera=cam((0, 48.2, 7.6, 1.13), (1.6, 48.5, 7.8, 1.10)), **rush(12, 6))),
    "london": ({"NF_LOAD": str(OUT / "powers_d0480.json")}, dict(seconds=1.6, hud=False, map_text=1.5, camera=cam((0, 53.4, -1.6, 1.19), (1.6, 52.6, -.8, 1.14)), **rush(31.4, 4))),
    # Two years of 64 realms in five seconds.
    "world_lapse": ({"NF_LOAD": str(OUT / "world_d0336.json")}, dict(seconds=15.9, stride=3, hud=False, hide=["markers", "roads"], speed=[[0, 32]],
                    camera=cam((0, 34, -8, 2.25), (15.9, 28, 112, 2.25)))),
    "title": ({"NF_LOAD": str(OUT / "world_d0816.json")}, dict(seconds=10, hud=False, hide=["markers", "roads"], speed=[[0, 2]],
              camera=cam((0, 24, 28, 2.05), (10, 24, 52, 2.15)))),
}
# One camera, one place, four ages.
for era in ("ancient", "napoleonic", "rail", "modern"):
    SHOTS["age_" + era] = ({**EUROPE, "NF_ERA": era}, dict(seconds=1.6, hud=False, hide=["names"], map_text=1.2, camera=cam((0, 46.8, 8, 1.36)), **rush(288, 3)))


def shoot(name, env, shot):
    path = OUT / f"{name}.json"
    script = OUT / "scripts" / f"{name}.json"
    script.write_text(json.dumps({"out": str(path.with_suffix(".mp4" if shot.get("draft") else ".mov")), **shot}))
    env = {**os.environ, "NF_NO_TELEMETRY": "1", "NF_MUSIC": "0", "NF_WINDOW": "1280x720", "NF_USER_DIR": str(OUT / "user" / name), "NF_FILM": str(script), **env}
    r = subprocess.run([GAME], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    bad = [l for l in r.stderr.splitlines() if "NF_FILM" in l or "panicked" in l]
    print(f"{name}: {'ok' if r.returncode == 0 and not bad else 'FAILED ' + ' '.join(bad)}", flush=True)
    return r.returncode == 0 and not bad


def main():
    names = sys.argv[1:]
    unknown = [n for n in names if n not in SHOTS and n not in SCOUTS]
    if unknown:
        sys.exit(f"no such shot: {', '.join(unknown)}")
    (OUT / "scripts").mkdir(parents=True, exist_ok=True)
    good = True
    for group, workers in ((SCOUTS, 3), (SHOTS, 3)):
        todo = [n for n in group if (n in names if names else True)]
        with cf.ThreadPoolExecutor(workers) as ex:
            good &= all(list(ex.map(lambda n: shoot(n, *group[n]), todo)))
    sys.exit(not good)


if __name__ == "__main__":
    main()
