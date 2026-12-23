#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "pillow>=10"]
# ///
"""Cut the trailer from the footage in target/trailer/ (see shoot.py).

    trailer/cut.py                                        # dist/trailer/natural-frontiers-trailer.mp4
    trailer/cut.py --line "Wishlist now on Steam" -o steam.mp4
    trailer/cut.py --draft                                # quick 540p
    trailer/cut.py --stills 1 14.5 55                     # PNG frames only

Cuts sit on the beats of audio/score.mp3. The game's own effects are laid under the
picture from the cues it logged while filming, so what you hear is what the game played.
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SHOTS = ROOT / "target/trailer"
W, H, FPS, SR = 1920, 1080, 60, 48000
END = 60.0
PARCHMENT, BRASS, GILT = (245, 235, 211), (214, 180, 110), (240, 212, 150)

# (from, footage, zoom at start, zoom at end). Each runs until the next begins.
EDIT = [
    (0.00, "bloom", 1, 1),
    (5.34, "nile", 1, 1),
    (7.87, "himalaya", 1, 1),
    (10.40, "strait", 1, 1),
    (12.91, "europe_lapse", 1, 1),
    (17.35, "army", 1, 1),
    (22.38, "fleet", 1, 1),
    (24.92, "blockade", 1, 1),
    (27.45, "treaty", 1.12, 1.16),
    (29.98, "tech", 1.12, 1.16),
    (32.48, "age_ancient", 1, 1.02),
    (33.76, "age_napoleonic", 1.02, 1.04),
    (35.02, "age_rail", 1.04, 1.06),
    (36.27, "age_modern", 1.06, 1.08),
    (37.55, None, 1, 1),
    (40.38, "vienna", 1, 1.05),
    (41.98, "istanbul", 1, 1.05),
    (43.24, "strasbourg", 1, 1.05),
    (44.49, "london", 1, 1.05),
    (45.77, "world_lapse", 1, 1),
    (50.18, None, 1, 1),
    (50.90, "title", 1, 1),
]
# (from, to, height on screen, size, words)
CAPTIONS = [
    (0.55, 2.70, .50, 96, "Borders are not lines"),
    (2.95, 5.20, .50, 96, "They flow"),
    (5.45, 7.77, .83, 84, "Down rivers"),
    (7.98, 10.30, .83, 84, "Against mountains"),
    (10.50, 12.80, .83, 84, "Through straits"),
    (13.10, 17.20, .84, 66, "A grand strategy game\nwhere influence is a fluid"),
    (17.55, 22.25, .17, 60, "Your armies bend the frontier"),
    (22.55, 24.85, .17, 62, "Close a strait"),
    (25.00, 27.35, .84, 72, "Starve their trade"),
    (27.60, 29.90, .915, 66, "Dictate the peace"),
    (30.10, 32.40, .905, 66, "Advance through the ages"),
    (32.52, 33.72, .84, 84, "Ancient"),
    (33.80, 34.98, .84, 84, "Napoleonic"),
    (35.06, 36.23, .84, 84, "Rail"),
    (36.31, 37.50, .84, 84, "Modern"),
    (37.75, 38.95, .50, 76, "No frontier"),
    (39.05, 40.32, .50, 76, "lasts forever"),
    (40.50, 41.94, .84, 84, "Vienna"),
    (42.02, 43.20, .84, 84, "Istanbul"),
    (43.28, 44.45, .84, 84, "Strasbourg"),
    (44.53, 45.73, .84, 84, "London"),
    (45.95, 50.10, .84, 84, "64 realms. One Earth."),
]
TITLE_AT = 52.93


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def spaced(words, size, tracking, color=PARCHMENT):
    """Tracked capitals on a transparent strip, with a soft shadow."""
    font = ImageFont.truetype(str(ROOT / "assets/fonts/Marcellus-Regular.ttf"), size)
    lines = words.upper().split("\n")
    gap = size * tracking
    widths = [sum(font.getlength(c) for c in l) + gap * (len(l) - 1) for l in lines]
    pad, lead = size, size * 1.32
    img = Image.new("RGBA", (int(max(widths)) + 2 * pad, int(lead * len(lines)) + 2 * pad), color + (0,))
    draw = ImageDraw.Draw(img)
    for n, (line, w) in enumerate(zip(lines, widths)):
        x = (img.width - w) / 2
        for c in line:
            draw.text((x, pad + n * lead), c, font=font, fill=color + (255,))
            x += font.getlength(c) + gap
    shade = img.getchannel("A").filter(ImageFilter.GaussianBlur(size * .16)).point(lambda a: min(255, int(a * 1.5)))
    wide = img.getchannel("A").filter(ImageFilter.GaussianBlur(size * .5)).point(lambda a: min(255, int(a * 1.1)))
    under = Image.merge("RGBA", [Image.new("L", img.size, v) for v in (4, 8, 16)] + [Image.fromarray(np.maximum(np.array(shade) * .8, np.array(wide) * .75).astype("uint8"))])
    return Image.alpha_composite(under, img)


def lay(frame, strip, cx, cy, alpha):
    """Blend an RGBA strip onto a float frame, centred at cx, cy."""
    if alpha <= 0.002:
        return
    a = np.asarray(strip, np.float32)
    h, w = a.shape[:2]
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    a = a[y0 - y:y1 - y, x0 - x:x1 - x]
    m = a[..., 3:] / 255 * alpha
    frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1 - m) + a[..., :3] * m


def scrim(at, width):
    """Darkness under a caption, so words read over a bright map or a busy window."""
    y = np.arange(H, dtype=np.float32)[:, None, None] / H
    x = np.abs(np.arange(W, dtype=np.float32)[None, :, None] - W / 2) / W
    if at > .9:  # over a window: the foot of the picture goes dark
        return smooth((y - at + .115) / .085) * .90
    return np.exp(-((y - at) / .11) ** 2) * np.exp(-(x / (.5 * width / W + .10)) ** 4) * .62


def overlay(frame, t, line):
    for t0, t1, y, size, words in CAPTIONS:
        if not t0 <= t < t1:
            continue
        quick = t1 - t0 < 1.35
        into, out = (.14, .10) if quick else (.32, .22)
        a = float(smooth((t - t0) / into) * smooth((t1 - t) / out))
        s = spaced_cached(words, size)
        frame *= 1 - scrim(y, s.width) * a
        grow = 1 + .022 * (t - t0) / (t1 - t0)
        lay(frame, s.resize((round(s.width * grow), round(s.height * grow)), Image.BICUBIC), W / 2, H * y, a)
    if t >= 50.90:
        # The title: the world dims, the name arrives on the chord.
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.hypot((xx - W / 2) / W, (yy - H / 2) / H * .8)
        frame *= ((.62 - .22 * smooth((t - 52.6) / .8)) * np.clip(1.25 - r * 1.1, 0, 1) * smooth((t - 50.9) / 1.0))[..., None]
        u = t - TITLE_AT
        if u >= 0:
            flash = np.exp(-u * 3.2) * .30
            frame += flash * np.array([255, 226, 170], np.float32) * np.exp(-(r * 3.2) ** 2)[..., None]
            lay(frame, spaced_cached("Natural Frontiers", 142), W / 2, H * .455, float(smooth(u / .35)))
            half = int(430 * smooth((u - .35) / .9))
            if half:
                yb = int(H * .555)
                fade = np.linspace(-1, 1, 2 * half, dtype=np.float32)
                m = ((1 - fade ** 2) * .95)[None, :, None]
                frame[yb:yb + 2, W // 2 - half:W // 2 + half] = frame[yb:yb + 2, W // 2 - half:W // 2 + half] * (1 - m) + np.array(BRASS, np.float32) * m
            lay(frame, spaced_cached("A grand strategy game", 50, GILT), W / 2, H * .615, float(smooth((u - .9) / .6)))
            if line:
                lay(frame, spaced_cached(line, 44), W / 2, H * .76, float(smooth((u - 1.9) / .6)))
        frame *= float(smooth((END - .05 - t) / .9))
    if t < .25:
        frame *= .55 + .45 * float(smooth(t / .25))
    for hit in (40.38,):  # the war opens on a flash
        if 0 <= t - hit < .3:
            frame += 70 * np.exp(-(t - hit) * 14)
    return frame


_cache = {}


def spaced_cached(words, size, color=PARCHMENT):
    key = (words, size, color)
    if key not in _cache:
        _cache[key] = spaced(words, size, .10 if size > 120 else .14 if size != 50 else .30, color)
    return _cache[key]


def spans():
    """Every segment with whole-frame start and end."""
    at = [round(e[0] * FPS) for e in EDIT] + [round(END * FPS)]
    return [(a, b, *e[1:]) for a, b, e in zip(at, at[1:], EDIT)]


def frames(span, only=None):
    a, b, name, z0, z1 = span
    n = b - a
    if name is None:
        for i in range(n):
            yield i, np.zeros((H, W, 3), np.float32)
        return
    foot = "ih-oh" if name in ("treaty", "tech") else "(ih-oh)/2"  # room for the caption
    zoom = f"scale=w='trunc({W}*({z0}+({z1}-{z0})*n/{n})/2)*2':h=-2:eval=frame:flags=lanczos,crop={W}:{H}:(iw-ow)/2:{foot}" if z0 != z1 or z0 != 1 else f"scale={W}:{H}:flags=lanczos"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(SHOTS / f"{name}.mov"), "-vf", zoom + ",format=rgb24", "-frames:v", str(n), "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    last = None
    for i in range(n):
        raw = p.stdout.read(W * H * 3)
        if len(raw) == W * H * 3:
            last = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
        elif i < n - 3:
            raise SystemExit(f"{name} is {n - i} frames short; shoot it longer")
        if only is None or a + i in only:
            yield i, last.astype(np.float32)
    p.stdout.close()
    p.wait()


def render(job):
    k, span, line, draft = job
    out = SHOTS / f"seg_{k:02}.mov"
    size = ["-vf", "scale=960:-2"] if draft else []
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *size,
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23" if draft else "8", "-pix_fmt", "yuv420p", *COLOR, str(out)], stdin=subprocess.PIPE)
    for i, f in frames(span):
        enc.stdin.write(np.clip(overlay(f, (span[0] + i) / FPS, line) + .5, 0, 255).astype(np.uint8).tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit(f"encoding segment {k} failed")
    return out


COLOR = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]


# ---- Sound -------------------------------------------------------------------


def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


ERAS = ["ancient", "napoleonic", "rail", "modern"]
_takes = {}


def game_sound(cue, era):
    """The file the game would play: this era's, or the nearest earlier one's, takes in turn."""
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", cue).lower()
    for name in [f"{snake}_{e}" for e in reversed(ERAS[:ERAS.index(era.lower()) + 1])] + [snake]:
        files = [p for p in (ROOT / "assets/sfx").glob(f"{name}*.ogg") if re.fullmatch(name + r"(_\d)?", p.stem)]
        if files:
            _takes[name] = _takes.get(name, -1) + 1
            return sorted(files)[_takes[name] % len(files)]
    raise SystemExit(f"no sound for {cue}")


def db(x):
    return 10 ** (x / 20)


# Quieter for what repeats, louder for what the picture turns on.
LEVEL = {"Battle": -5, "BattleNaval": -7, "TreatySeal": -4, "CityCapture": 1, "OrderArmy": -3, "OrderFleet": -3, "Dispatch": -99, "TechComplete": -99}


def mix(path):
    bus = np.zeros((int((END + 1) * SR), 2), np.float32)

    def put(clip, t, gain, pan=0.0, secs=None):
        clip = clip * db(gain) * np.array([min(1, 1 - pan), min(1, 1 + pan)], np.float32)
        if secs and len(clip) > secs * SR:
            clip = clip[:int(secs * SR)].copy()
            n = int(.18 * SR)
            clip[-n:] *= np.linspace(1, 0, n, dtype=np.float32)[:, None]
        i = max(0, int(t * SR))
        clip = clip[:len(bus) - i]
        bus[i:i + len(clip)] += clip

    put(load(HERE / "audio/score.mp3"), 0, 0)
    hit, surge = (load(next((HERE / "audio").glob(f"{n}.*"))) for n in ("hit", "surge"))
    for t, g in ((0, -3), (40.36, -6), (TITLE_AT, -5)):
        put(hit, t, g)
    put(surge, 0.1, -7)
    for t in (5.0, 7.5, 10.05):
        put(surge, t, -5, secs=3)
    for a, b, name, *_ in spans():
        if not name or "lapse" in name or name == "title":
            continue
        t0, length, last = a / FPS, (b - a) / FPS, {}
        script = json.loads((SHOTS / f"scripts/{name}.json").read_text())
        for c in script.get("cues", []):
            if c["do"] == "click" and 0 <= c["t"] < length and name != "treaty":
                put(load(game_sound("UiClick", "Modern")), t0 + c["t"], -4)
        if name.startswith("age_"):
            put(load(game_sound("OrderArmy", name[4:])), t0, -10 if name == "age_rail" else -4, secs=1.4)
            continue
        for l in (SHOTS / f"{name}.jsonl").read_text().splitlines():
            e = json.loads(l)
            if e["kind"] == "news" and " captures " in e["text"] and e["t"] < length and re.search(r"captures (Vienna|Istanbul|Strasbourg|London)", e["text"]):
                put(load(game_sound("CityCapture", "Napoleonic")), t0 + e["t"], LEVEL["CityCapture"], secs=1.6)
            if e["kind"] != "sfx" or e["t"] >= length or e["cue"] in ("CityCapture",) or e["t"] - last.get(e["cue"], -9) < .55:
                continue
            last[e["cue"]] = e["t"]
            put(load(game_sound(e["cue"], e["era"])), t0 + e["t"], LEVEL.get(e["cue"], -8) - (6 if name == "army" and e["cue"] == "Battle" else 0) + 20 * np.log10(max(e["gain"], .05)), e["pan"], secs=length - e["t"] + .3)
    put(load(ROOT / "assets/sfx/war_horn_napoleonic.ogg"), 38.55, -12, secs=1.8)
    bus = bus[:int(END * SR)]
    n = int(.4 * SR)
    bus[-n:] *= np.linspace(1, 0, n, dtype=np.float32)[:, None]
    raw = SHOTS / "mix_raw.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_f32le", str(raw)], input=bus.tobytes(), check=True)
    # Two passes: measure, then a straight gain to -14 LUFS under a true-peak limit.
    log = subprocess.run(["ffmpeg", "-i", str(raw), "-af", "loudnorm=I=-14:TP=-1.5:LRA=14:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    m, _ = json.JSONDecoder().raw_decode(log[log.rindex("{"):])
    gain = -14 - float(m["input_i"])
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", f"volume={gain:.2f}dB,aresample=192000,alimiter=limit=0.80:attack=4:release=60:level=0,aresample={SR}", "-c:a", "pcm_s24le", str(path)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", type=pathlib.Path)
    ap.add_argument("--line", default="", help="a line under the title, e.g. a store call to action")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--sound", action="store_true", help="only mix the sound again, and keep the last rendered picture")
    ap.add_argument("--stills", type=float, nargs="+", metavar="SECONDS")
    a = ap.parse_args()
    if a.stills:
        want = {round(t * FPS) for t in a.stills}
        for span in spans():
            if not any(span[0] <= w < span[1] for w in want):
                continue
            for i, f in frames(span, want):
                n = span[0] + i
                if n in want:
                    p = SHOTS / f"still_{n / FPS:05.2f}.png"
                    Image.fromarray(np.clip(overlay(f, n / FPS, a.line) + .5, 0, 255).astype(np.uint8)).save(p)
                    print(p)
        return
    out = a.out or ROOT / "dist/trailer" / f"natural-frontiers-trailer{'-draft' if a.draft else ''}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    wav = SHOTS / "mix.wav"
    with cf.ProcessPoolExecutor(4) as ex:
        sound = ex.submit(mix, wav)
        jobs = [(k, s, a.line, a.draft) for k, s in enumerate(spans())]
        segs = [SHOTS / f"seg_{k:02}.mov" for k, *_ in jobs] if a.sound else list(ex.map(render, jobs))
        sound.result()
    listing = SHOTS / "segs.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in segs))
    video = ["-c:v", "copy"] if a.draft else ["-c:v", "libx264", "-preset", "medium", "-crf", "15", "-maxrate", "24M", "-bufsize", "48M", "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p", "-g", "60", *COLOR]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(wav), *video,
                    "-c:a", "aac", "-b:a", "320k", "-ar", str(SR), "-movflags", "+faststart", "-t", str(END), str(out)], check=True)
    print(out)


if __name__ == "__main__":
    main()
