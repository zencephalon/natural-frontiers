"""Generate restrained, atlas-themed SFX cues in `assets/sfx/*.ogg`.

Uses pure Python synthesis (warm physical/harmonic envelopes + low-pass noise)
and encodes to 48 kHz Ogg Vorbis via `ffmpeg`. Shipped `.ogg` files can be
replaced individually by a sound designer with zero Rust changes.

Usage:
    python3 scripts/gen_sfx.py
"""

from __future__ import annotations

import math
import pathlib
import random
import struct
import subprocess
import tempfile
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "sfx"
SR = 48_000


def lowpass(samples: list[float], cutoff_hz: float) -> list[float]:
    rc = 1.0 / (2.0 * math.pi * max(cutoff_hz, 20.0))
    dt = 1.0 / SR
    alpha = dt / (rc + dt)
    out = [0.0] * len(samples)
    y = 0.0
    for i, x in enumerate(samples):
        y += alpha * (x - y)
        out[i] = y
    return out


def highpass(samples: list[float], cutoff_hz: float) -> list[float]:
    rc = 1.0 / (2.0 * math.pi * max(cutoff_hz, 20.0))
    dt = 1.0 / SR
    alpha = rc / (rc + dt)
    out = [0.0] * len(samples)
    y = 0.0
    prev_x = 0.0
    for i, x in enumerate(samples):
        y = alpha * (y + x - prev_x)
        prev_x = x
        out[i] = y
    return out


def add_tone(
    buf: list[float],
    start_s: float,
    dur_s: float,
    freq: float,
    amp: float,
    attack_s: float = 0.006,
    decay_tau: float | None = None,
    harmonics: list[tuple[float, float]] | None = None,
    freq_end: float | None = None,
) -> None:
    if harmonics is None:
        harmonics = [(1.0, 1.0)]
    i0 = max(0, int(start_s * SR))
    n = int(dur_s * SR)
    tau = decay_tau if decay_tau is not None else dur_s * 0.35
    phase = 0.0
    for k in range(n):
        idx = i0 + k
        if idx >= len(buf):
            break
        t = k / SR
        env = min(1.0, t / max(attack_s, 1e-4)) * math.exp(-t / max(tau, 1e-4))
        if t > dur_s - 0.012:
            env *= max(0.0, (dur_s - t) / 0.012)
        f = freq if freq_end is None else freq + (freq_end - freq) * (t / max(dur_s, 1e-4))
        phase += 2.0 * math.pi * f / SR
        v = 0.0
        for mult, w in harmonics:
            v += w * math.sin(phase * mult)
        buf[idx] += v * amp * env


def add_noise_burst(
    buf: list[float],
    start_s: float,
    dur_s: float,
    amp: float,
    lp_hz: float,
    hp_hz: float = 40.0,
    attack_s: float = 0.004,
    decay_tau: float | None = None,
    seed: int = 1,
) -> None:
    rng = random.Random(seed)
    n = int(dur_s * SR)
    tau = decay_tau if decay_tau is not None else dur_s * 0.30
    raw = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    filt = highpass(lowpass(raw, lp_hz), hp_hz)
    i0 = max(0, int(start_s * SR))
    for k in range(n):
        idx = i0 + k
        if idx >= len(buf):
            break
        t = k / SR
        env = min(1.0, t / max(attack_s, 1e-4)) * math.exp(-t / max(tau, 1e-4))
        buf[idx] += filt[k] * amp * env


def normalize(buf: list[float], peak: float = 0.72) -> list[float]:
    mx = max((abs(x) for x in buf), default=0.0)
    if mx <= 1e-6:
        return buf
    scale = peak / mx
    return [max(-0.98, min(0.98, x * scale)) for x in buf]


def make_buf(secs: float) -> list[float]:
    return [0.0] * int(secs * SR)


def cue_ui_click() -> list[float]:
    b = make_buf(0.055)
    add_tone(b, 0.0, 0.035, 620.0, 0.45, attack_s=0.001, decay_tau=0.008, harmonics=[(1.0, 1.0), (2.3, 0.3)], freq_end=340.0)
    add_noise_burst(b, 0.0, 0.025, 0.35, lp_hz=2600.0, hp_hz=500.0, attack_s=0.001, decay_tau=0.005, seed=11)
    return normalize(b, 0.55)


def cue_ui_tab() -> list[float]:
    b = make_buf(0.11)
    add_noise_burst(b, 0.0, 0.085, 0.55, lp_hz=1800.0, hp_hz=320.0, attack_s=0.010, decay_tau=0.025, seed=12)
    add_tone(b, 0.005, 0.075, 440.0, 0.18, attack_s=0.004, decay_tau=0.022, harmonics=[(1.0, 1.0), (1.5, 0.25)])
    return normalize(b, 0.50)


def cue_pause() -> list[float]:
    b = make_buf(0.16)
    add_tone(b, 0.0, 0.14, 330.0, 0.50, attack_s=0.004, decay_tau=0.045, harmonics=[(1.0, 1.0), (2.0, 0.25)], freq_end=293.66)
    add_noise_burst(b, 0.0, 0.03, 0.20, lp_hz=1200.0, hp_hz=180.0, decay_tau=0.008, seed=13)
    return normalize(b, 0.58)


def cue_resume() -> list[float]:
    b = make_buf(0.18)
    add_tone(b, 0.0, 0.09, 293.66, 0.40, attack_s=0.003, decay_tau=0.035, harmonics=[(1.0, 1.0), (2.0, 0.22)])
    add_tone(b, 0.045, 0.12, 440.0, 0.50, attack_s=0.003, decay_tau=0.045, harmonics=[(1.0, 1.0), (2.0, 0.25)])
    return normalize(b, 0.58)


def cue_speed_tick() -> list[float]:
    b = make_buf(0.06)
    add_tone(b, 0.0, 0.04, 880.0, 0.35, attack_s=0.001, decay_tau=0.009, harmonics=[(1.0, 1.0), (2.7, 0.2)], freq_end=720.0)
    return normalize(b, 0.48)


def cue_order_army() -> list[float]:
    # Muted snare/field-drum cadence (two quick taps + settled beat)
    b = make_buf(0.24)
    for t, amp, f0 in [(0.0, 0.42, 145.0), (0.065, 0.75, 130.0)]:
        add_tone(b, t, 0.13, f0, amp, attack_s=0.002, decay_tau=0.032, harmonics=[(1.0, 1.0), (1.58, 0.35)], freq_end=f0 * 0.72)
        add_noise_burst(b, t, 0.07, amp * 0.55, lp_hz=1900.0, hp_hz=260.0, attack_s=0.002, decay_tau=0.018, seed=int(t * 1000) + 21)
    return normalize(b, 0.68)


def cue_order_fleet() -> list[float]:
    # Warm bronze ship's bell double-strike
    b = make_buf(0.36)
    bell = [(1.0, 1.0), (2.01, 0.42), (2.76, 0.22), (4.07, 0.10)]
    add_tone(b, 0.0, 0.22, 698.46, 0.45, attack_s=0.002, decay_tau=0.085, harmonics=bell)
    add_tone(b, 0.095, 0.25, 880.0, 0.55, attack_s=0.002, decay_tau=0.095, harmonics=bell)
    return normalize(b, 0.62)


def cue_order_scout() -> list[float]:
    # Light agile wooden hoof-tap + crisp fifth glint
    b = make_buf(0.19)
    for t, f, a in [(0.0, 390.0, 0.45), (0.055, 490.0, 0.60)]:
        add_tone(b, t, 0.06, f, a, attack_s=0.001, decay_tau=0.014, harmonics=[(1.0, 1.0), (2.4, 0.2)], freq_end=f * 0.78)
        add_noise_burst(b, t, 0.03, a * 0.45, lp_hz=2400.0, hp_hz=600.0, decay_tau=0.008, seed=int(t * 1000) + 31)
    return normalize(b, 0.58)


def cue_build_city() -> list[float]:
    # Solid stone foundation thud + warm D-major fifth
    b = make_buf(0.38)
    add_tone(b, 0.0, 0.14, 146.83, 0.65, attack_s=0.003, decay_tau=0.045, harmonics=[(1.0, 1.0), (2.0, 0.3)], freq_end=110.0)
    add_noise_burst(b, 0.0, 0.09, 0.45, lp_hz=1400.0, hp_hz=120.0, decay_tau=0.025, seed=41)
    add_tone(b, 0.04, 0.30, 293.66, 0.40, attack_s=0.010, decay_tau=0.11, harmonics=[(1.0, 1.0), (2.0, 0.35), (3.0, 0.12)])
    add_tone(b, 0.08, 0.28, 440.0, 0.38, attack_s=0.010, decay_tau=0.11, harmonics=[(1.0, 1.0), (2.0, 0.28)])
    return normalize(b, 0.70)


def cue_recruit() -> list[float]:
    # Muster drum + muted horn fifth
    b = make_buf(0.32)
    add_tone(b, 0.0, 0.16, 130.81, 0.70, attack_s=0.003, decay_tau=0.048, harmonics=[(1.0, 1.0), (1.5, 0.35)], freq_end=98.0)
    add_noise_burst(b, 0.0, 0.07, 0.40, lp_hz=1600.0, hp_hz=220.0, decay_tau=0.02, seed=51)
    brass = [(1.0, 1.0), (2.0, 0.55), (3.0, 0.28), (4.0, 0.12)]
    add_tone(b, 0.04, 0.24, 293.66, 0.35, attack_s=0.018, decay_tau=0.09, harmonics=brass)
    return normalize(b, 0.68)


def cue_build_road() -> list[float]:
    # Stone mallet + iron rail clink
    b = make_buf(0.24)
    add_tone(b, 0.0, 0.10, 220.0, 0.50, attack_s=0.002, decay_tau=0.024, harmonics=[(1.0, 1.0), (2.4, 0.25)], freq_end=150.0)
    add_noise_burst(b, 0.0, 0.06, 0.50, lp_hz=2200.0, hp_hz=400.0, decay_tau=0.016, seed=61)
    add_tone(b, 0.055, 0.16, 740.0, 0.35, attack_s=0.002, decay_tau=0.045, harmonics=[(1.0, 1.0), (2.76, 0.30)])
    return normalize(b, 0.62)


def cue_war_horn() -> list[float]:
    # Deep orchestral low-brass horn call + distant timpani
    b = make_buf(1.15)
    brass = [(1.0, 1.0), (2.0, 0.65), (3.0, 0.42), (4.0, 0.22), (5.0, 0.10)]
    add_tone(b, 0.0, 0.42, 146.83, 0.65, attack_s=0.065, decay_tau=0.22, harmonics=brass, freq_end=145.5)
    add_tone(b, 0.26, 0.85, 110.0, 0.85, attack_s=0.080, decay_tau=0.38, harmonics=brass, freq_end=109.2)
    add_tone(b, 0.26, 0.85, 164.81, 0.40, attack_s=0.090, decay_tau=0.34, harmonics=brass)
    add_tone(b, 0.0, 0.30, 82.41, 0.55, attack_s=0.006, decay_tau=0.12, harmonics=[(1.0, 1.0), (1.5, 0.3)], freq_end=68.0)
    b = lowpass(b, 1450.0)
    return normalize(b, 0.78)


def cue_treaty_seal() -> list[float]:
    # Wax stamp thud + serene warm harp chord (D major)
    b = make_buf(0.58)
    add_tone(b, 0.0, 0.10, 120.0, 0.65, attack_s=0.002, decay_tau=0.025, harmonics=[(1.0, 1.0)], freq_end=75.0)
    add_noise_burst(b, 0.0, 0.045, 0.35, lp_hz=900.0, hp_hz=80.0, decay_tau=0.015, seed=71)
    harp = [(1.0, 1.0), (2.0, 0.35), (3.0, 0.12)]
    for t, f in [(0.05, 293.66), (0.095, 369.99), (0.14, 440.0), (0.185, 587.33)]:
        add_tone(b, t, 0.38, f, 0.34, attack_s=0.004, decay_tau=0.14, harmonics=harp)
    return normalize(b, 0.68)


def cue_dispatch() -> list[float]:
    # Crisp two-note herald chime
    b = make_buf(0.42)
    chime = [(1.0, 1.0), (2.0, 0.38), (3.0, 0.14)]
    add_tone(b, 0.0, 0.22, 587.33, 0.48, attack_s=0.004, decay_tau=0.085, harmonics=chime)
    add_tone(b, 0.11, 0.30, 880.0, 0.56, attack_s=0.004, decay_tau=0.115, harmonics=chime)
    return normalize(b, 0.64)


def cue_tech_complete() -> list[float]:
    # Ascending celesta/harp triad (D - F# - A - D)
    b = make_buf(0.70)
    cel = [(1.0, 1.0), (2.0, 0.30), (3.0, 0.15), (4.0, 0.06)]
    for t, f in [(0.0, 440.0), (0.08, 554.37), (0.16, 659.25), (0.24, 880.0)]:
        add_tone(b, t, 0.42, f, 0.42, attack_s=0.005, decay_tau=0.15, harmonics=cel)
    return normalize(b, 0.68)


def cue_siege_bell() -> list[float]:
    # Urgent muted bronze watch-bell (two strikes)
    b = make_buf(0.68)
    bell = [(1.0, 1.0), (2.03, 0.48), (2.97, 0.25), (4.16, 0.12)]
    add_tone(b, 0.0, 0.34, 415.30, 0.65, attack_s=0.003, decay_tau=0.14, harmonics=bell)
    add_tone(b, 0.22, 0.44, 392.00, 0.72, attack_s=0.003, decay_tau=0.18, harmonics=bell)
    b = lowpass(b, 2600.0)
    return normalize(b, 0.72)


def cue_city_capture() -> list[float]:
    # Timpani boom + noble brass fifth fanfare
    b = make_buf(0.88)
    add_tone(b, 0.0, 0.35, 110.0, 0.75, attack_s=0.004, decay_tau=0.12, harmonics=[(1.0, 1.0), (1.5, 0.3)], freq_end=88.0)
    brass = [(1.0, 1.0), (2.0, 0.58), (3.0, 0.32), (4.0, 0.14)]
    add_tone(b, 0.03, 0.32, 293.66, 0.48, attack_s=0.025, decay_tau=0.15, harmonics=brass)
    add_tone(b, 0.18, 0.65, 440.0, 0.62, attack_s=0.030, decay_tau=0.28, harmonics=brass)
    add_tone(b, 0.18, 0.65, 293.66, 0.35, attack_s=0.030, decay_tau=0.28, harmonics=brass)
    b = lowpass(b, 2200.0)
    return normalize(b, 0.74)


def cue_battle() -> list[float]:
    # Distant muffled cannon thump + brief percussion rumble
    b = make_buf(0.48)
    add_tone(b, 0.0, 0.26, 92.0, 0.80, attack_s=0.004, decay_tau=0.075, harmonics=[(1.0, 1.0), (1.4, 0.35)], freq_end=44.0)
    add_noise_burst(b, 0.0, 0.32, 0.70, lp_hz=680.0, hp_hz=45.0, attack_s=0.006, decay_tau=0.095, seed=81)
    add_noise_burst(b, 0.08, 0.22, 0.35, lp_hz=1100.0, hp_hz=150.0, attack_s=0.01, decay_tau=0.065, seed=82)
    return normalize(b, 0.66)


CUES = {
    "ui_click": cue_ui_click,
    "ui_tab": cue_ui_tab,
    "pause": cue_pause,
    "resume": cue_resume,
    "speed_tick": cue_speed_tick,
    "order_army": cue_order_army,
    "order_fleet": cue_order_fleet,
    "order_scout": cue_order_scout,
    "build_city": cue_build_city,
    "recruit": cue_recruit,
    "build_road": cue_build_road,
    "war_horn": cue_war_horn,
    "treaty_seal": cue_treaty_seal,
    "dispatch": cue_dispatch,
    "tech_complete": cue_tech_complete,
    "siege_bell": cue_siege_bell,
    "city_capture": cue_city_capture,
    "battle": cue_battle,
}


def write_ogg(name: str, samples: list[float]) -> pathlib.Path:
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{name}.ogg"
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = pathlib.Path(tf.name)
    try:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            pcm = struct.pack(f"<{len(samples)}h", *(int(max(-1.0, min(1.0, s)) * 32767) for s in samples))
            wf.writeframes(pcm)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-c:a",
                "libvorbis",
                "-q:a",
                "4",
                str(dst),
            ],
            check=True,
        )
    finally:
        wav_path.unlink(missing_ok=True)
    return dst


def main() -> None:
    total = 0
    for name, fn in CUES.items():
        p = write_ogg(name, fn())
        total += p.stat().st_size
    print(f"wrote {len(CUES)} SFX cues to {OUT} ({total / 1024:.1f} KB total)")


if __name__ == "__main__":
    main()
