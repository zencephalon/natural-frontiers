#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "scipy>=1.11",
# ]
# ///
"""Generate the diegetic sound effects in `assets/sfx/*.ogg`.

Everything the player hears belongs to one of two places:

* **The map room** (interface): brass pins on an oak table, parchment, a clock's
  escapement, quill, wax seal and coin. Dry, short, close, and the same in every era.
* **The field** (orders and events): what an observer of that age would hear. A cornu
  and oars in the Ancient era, field drums and cannon in the Napoleonic, telegraph and
  steam in the Railway Age, radio and sirens in the Modern. Outdoor or hall acoustics.

No samples are used: every sound is synthesised here from physical building blocks
(struck modes, driven brass, filtered noise, voices), seeded by file name so runs are
reproducible. Files are named `<cue>[_<era>][_<take>].ogg`. `src/sfx.rs` picks the
campaign's era, falling back to the nearest earlier era and then to the era-less file,
and rotates takes. Any file can be replaced by a recording without touching Rust.

Usage (needs `ffmpeg` with libvorbis on PATH):
    uv run scripts/gen_sfx.py                 # everything
    uv run scripts/gen_sfx.py war_horn battle # only files starting with these names
"""

from __future__ import annotations

import concurrent.futures as cf
import pathlib
import subprocess
import sys
import zlib

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "sfx"
SR = 48_000
TAU = 2.0 * np.pi

# ---- Building blocks ---------------------------------------------------------


def n_of(secs: float) -> int:
    return max(1, int(secs * SR))


def times(secs: float) -> np.ndarray:
    return np.arange(n_of(secs)) / SR


def band(x: np.ndarray, lo: float | None, hi: float | None, order: int = 2) -> np.ndarray:
    if lo and hi:
        sos = butter(order, [lo, hi], "bandpass", fs=SR, output="sos")
    elif lo:
        sos = butter(order, lo, "highpass", fs=SR, output="sos")
    else:
        sos = butter(order, hi, "lowpass", fs=SR, output="sos")
    return sosfilt(sos, x, axis=0)


def strike_env(secs: float, attack: float, tau: float) -> np.ndarray:
    t = times(secs)
    return np.minimum(1.0, t / max(attack, 1e-5)) * np.exp(-t / tau)


def hump(secs: float, peak: float = 0.5, sharp: float = 1.0) -> np.ndarray:
    """0 → 1 → 0 swell whose maximum sits at fraction `peak`."""
    x = np.linspace(0.0, 1.0, n_of(secs))
    y = np.where(x < peak, x / peak, (1.0 - x) / (1.0 - peak))
    return np.sin(0.5 * np.pi * np.clip(y, 0.0, 1.0)) ** (2.0 * sharp)


def wander(rng, n: int, hz: float) -> np.ndarray:
    """Smooth random drift, roughly unit variance, changing `hz` times a second."""
    k = max(4, int(n / SR * hz) + 4)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), rng.standard_normal(k))


def burst(rng, secs, lo, hi, attack, tau) -> np.ndarray:
    return band(rng.standard_normal(n_of(secs)), lo, hi) * strike_env(secs, attack, tau)


def glide_noise(rng, freq: np.ndarray, width: float) -> np.ndarray:
    """Narrow band noise whose centre follows `freq` (Hz per sample)."""
    n = len(freq)
    ph = TAU * np.cumsum(freq) / SR
    a, b = (band(rng.standard_normal(n), None, width) for _ in range(2))
    return (a * np.cos(ph) + b * np.sin(ph)) * np.sqrt(SR / (2.0 * width))


def modes(rng, secs, partials, attack=0.0003, detune=0.0) -> np.ndarray:
    """Struck body: sum of (freq, amp, decay tau). `detune` splits partials so they beat."""
    t = times(secs)
    out = np.zeros_like(t)
    for f, a, tau in partials:
        if f >= SR * 0.45:
            continue
        env = a * np.exp(-t / tau)
        out += env * np.sin(TAU * f * t + rng.uniform(0, TAU))
        if detune:
            out += 0.7 * env * np.sin(TAU * f * (1 + detune * rng.uniform(0.5, 1.0)) * t + rng.uniform(0, TAU))
    return out * np.minimum(1.0, t / attack)


def rms1(x: np.ndarray) -> np.ndarray:
    """Scale to unit peak."""
    return x / max(1e-9, np.max(np.abs(x)))


class Scene:
    """Stereo canvas that sounds are placed on."""

    def __init__(self, secs: float):
        self.b = np.zeros((n_of(secs), 2))

    def add(self, x: np.ndarray, at: float = 0.0, gain: float = 1.0, pan: float = 0.0):
        i = max(0, int(at * SR))
        x = x[: max(0, len(self.b) - i)].copy()
        f = min(n_of(0.012), len(x) // 3)
        if f:  # never let a layer stop dead
            x[-f:] *= np.linspace(1.0, 0.0, f)
        th = (np.clip(pan, -1, 1) + 1) * np.pi / 4
        self.b[i : i + len(x), 0] += x * gain * np.cos(th)
        self.b[i : i + len(x), 1] += x * gain * np.sin(th)
        return self

    def space(self, rng, kind: str, wet: float):
        """Convolve with a synthetic room: `room`, `hall` or open `field`."""
        rt, pre, hi, lo, echoes = {
            "room": (0.22, 0.004, 5200, 180, []),
            "hall": (1.10, 0.018, 3800, 120, []),
            "field": (1.30, 0.045, 2100, 170, [(0.23, 0.35), (0.41, 0.22), (0.67, 0.13)]),
        }[kind]
        n = n_of(rt)
        t = np.arange(n) / SR
        ir = np.zeros((n + n_of(pre), 2))
        for c in range(2):
            w = rng.standard_normal(n)
            # High frequencies die sooner than low ones, as in air.
            tail = band(w, lo, hi * 0.35) * np.exp(-6.9 * t / rt) + 0.6 * band(w, hi * 0.35, hi) * np.exp(-6.9 * t / (rt * 0.5))
            if kind == "field":
                tail *= 0.35
                for at, g in echoes:
                    i = int((at + rng.uniform(-0.02, 0.02)) * SR)
                    m = n_of(0.09)
                    e = band(rng.standard_normal(m), lo, hi * 0.7) * hump(0.09, 0.2)
                    tail[i : i + m] += g * e[: max(0, n - i)]
            ir[n_of(pre) :, c] = tail
        ir /= np.sqrt(np.sum(ir**2) / 2)
        dry = self.b
        self.b = np.zeros((len(dry) + len(ir) - 1, 2))
        self.b[: len(dry)] = dry
        for c in range(2):
            self.b[:, c] += wet * fftconvolve(dry[:, c], ir[:, c])
        return self


# ---- Things that make noise --------------------------------------------------


def wood(rng, f=420.0, size=1.0) -> np.ndarray:
    """Knock on timber."""
    p = [(f * r * rng.uniform(0.98, 1.02), a, 0.028 * size / r**0.6) for r, a in [(1, 1), (1.72, 0.6), (2.6, 0.45), (3.9, 0.25), (5.3, 0.12)]]
    x = modes(rng, 0.25 * size, p)
    x[: n_of(0.02)] += 0.5 * burst(rng, 0.02, 700, 5000, 0.0003, 0.004)
    return rms1(x)


def metal(rng, lo, hi, count=11, tau=0.2, secs=0.8) -> np.ndarray:
    """Inharmonic clang: blades, buckles, coins."""
    fs = np.sort(np.exp(rng.uniform(np.log(lo), np.log(hi), count)))
    p = [(f, rng.uniform(0.3, 1.0) * (lo / f) ** 0.35, tau * rng.uniform(0.4, 1.1) * (lo / f) ** 0.5) for f in fs]
    x = modes(rng, secs, p, attack=0.0002, detune=0.004)
    x[: n_of(0.01)] += 0.8 * burst(rng, 0.01, 1500, 12000, 0.0002, 0.002)
    return rms1(x)


def bell(rng, f, secs, tau=1.2, clapper=0.35) -> np.ndarray:
    """Cast bronze bell; `f` is the strike note. Minor-third tierce and slow hum."""
    p = [(0.5, 0.55, 1.6), (1.0, 0.8, 1.0), (1.19, 0.75, 0.8), (1.5, 0.35, 0.55), (2.0, 1.0, 0.5),
         (2.52, 0.4, 0.33), (2.67, 0.3, 0.3), (3.01, 0.4, 0.25), (4.17, 0.3, 0.16), (5.4, 0.2, 0.1), (6.8, 0.12, 0.07)]
    x = modes(rng, secs, [(f * r, a, tau * d) for r, a, d in p], attack=0.0008, detune=0.0016)
    m = n_of(0.03)
    x[:m] += clapper * 3 * burst(rng, 0.03, 900, 6000, 0.0003, 0.005)[: len(x[:m])]
    return rms1(x)


def plate(rng, f, secs) -> np.ndarray:
    """Hammered bronze sheet: brighter and dirtier than a cast bell."""
    p = [(f * r * rng.uniform(0.99, 1.01), a, d) for r, a, d in
         [(1, 0.8, 0.45), (1.41, 0.7, 0.4), (1.93, 0.9, 0.3), (2.37, 0.7, 0.26), (3.08, 0.8, 0.2), (3.71, 0.5, 0.16), (4.6, 0.5, 0.12), (6.1, 0.35, 0.08)]]
    x = modes(rng, secs, p, attack=0.0004, detune=0.006)
    return rms1(np.tanh(1.6 * rms1(x)))


def frame_drum(rng, f=88.0, vel=1.0, secs=0.6) -> np.ndarray:
    t = times(secs)
    pitch = f * (1 + 0.35 * vel * np.exp(-t / 0.02))
    x = np.sin(TAU * np.cumsum(pitch) / SR) * np.exp(-t / 0.13)
    for r, a, d in [(1.59, 0.45, 0.08), (2.14, 0.3, 0.06), (2.65, 0.2, 0.045), (3.5, 0.12, 0.03)]:
        x += a * np.sin(TAU * r * np.cumsum(pitch) / SR + rng.uniform(0, TAU)) * np.exp(-t / d)
    x += 0.9 * vel * burst(rng, secs, 220, 2600, 0.0008, 0.022)
    return vel * rms1(x) * np.minimum(1, t / 0.001)


def field_drum(rng, vel=1.0) -> np.ndarray:
    """Rope-tensioned military side drum with gut snares."""
    x = modes(rng, 0.3, [(172, 1.0, 0.045), (268, 0.6, 0.035), (365, 0.4, 0.028), (520, 0.2, 0.02)], attack=0.0006)
    wires = burst(rng, 0.3, 1100, 7500, 0.0015, 0.045) + 0.5 * burst(rng, 0.3, 500, 2500, 0.001, 0.02)
    return vel * rms1(x + (0.45 + 0.35 * vel) * wires)


def drum_roll(rng, sc: Scene, at, secs, v0, v1, pan=0.0, rate=23.0):
    k = int(secs * rate)
    for i in range(k):
        v = v0 + (v1 - v0) * i / k
        sc.add(field_drum(rng, v * rng.uniform(0.8, 1.0)), at + i / rate + rng.normal(0, 0.003), 0.8, pan)


def boots(rng, sc: Scene, at, men=16, gain=1.0, jitter=0.014, grit=1.0, clink=0.0, width=0.8):
    """One footfall of a marching body of men."""
    for _ in range(men):
        t0 = max(0.0, at + rng.normal(0, jitter))
        f = rng.uniform(62, 105)
        x = modes(rng, 0.14, [(f, 0.7, 0.020), (f * 2.3, 0.6, 0.013), (f * 4.1, 0.3, 0.008)], attack=0.002)
        x += grit * 1.1 * burst(rng, 0.14, rng.uniform(500, 900), rng.uniform(2200, 5200), 0.004, rng.uniform(0.012, 0.03))
        pan = rng.uniform(-width, width)
        sc.add(x, t0, gain * rng.uniform(0.5, 1.0) / np.sqrt(men), pan)
        if clink and rng.random() < clink:
            sc.add(metal(rng, 2600, 8000, 6, 0.05, 0.2), t0 + rng.uniform(0, 0.05), 0.10 * gain, pan)


def hoof(rng, vel=1.0, hard=0.5) -> np.ndarray:
    f = rng.uniform(88, 118)
    x = modes(rng, 0.16, [(f, 1.0, 0.026), (f * 2.3, 0.4, 0.014), (rng.uniform(620, 860), hard, 0.012), (rng.uniform(1250, 1500), 0.5 * hard, 0.008)], attack=0.0012)
    return vel * rms1(x + 0.7 * burst(rng, 0.16, 350, 3000, 0.003, 0.018))


def gallop(rng, sc: Scene, at, strides, period, g0, g1, p0=0.0, p1=0.0, hard=0.4):
    for s in range(strides):
        u = s / max(1, strides - 1)
        for off, v in [(0.0, 0.7), (0.27, 0.8), (0.5, 1.0)]:
            sc.add(hoof(rng, v * rng.uniform(0.85, 1.0), hard), at + (s + off) * period + abs(rng.normal(0, 0.004)), g0 + (g1 - g0) * u, p0 + (p1 - p0) * u)


def brass(rng, secs, f, bright=2200.0, attack=0.05, release=0.12, scoop=0.05, vib=0.004, rough=0.0, f_to=None, glide_at=0.4) -> np.ndarray:
    """Lip-driven horn: upper harmonics open up as the note gets louder."""
    t = times(secs)
    n = len(t)
    env = np.minimum(1, t / attack) ** 0.8 * np.minimum(1, (secs - t) / release).clip(0) * (1 + 0.06 * wander(rng, n, 9))
    env *= 0.82 + 0.18 * np.exp(-t / 0.25)
    f0 = np.full(n, float(f))
    if f_to:
        f0 *= (f_to / f) ** (0.5 + 0.5 * np.tanh((t - glide_at) / 0.03))
    f0 *= 1 - scoop * np.exp(-t / 0.035)
    f0 *= 1 + vib * np.minimum(1, t / 0.5) * np.sin(TAU * 5.3 * t + rng.uniform(0, 6)) + 0.0018 * wander(rng, n, 14)
    if rough:
        f0 *= 1 + rough * 0.02 * wander(rng, n, 60)
        env = env * (1 + rough * 0.35 * np.sin(TAU * 31 * t + wander(rng, n, 12)))
    ph = TAU * np.cumsum(f0) / SR
    x = np.zeros(n)
    cut = bright * (0.25 + 0.75 * np.clip(env, 0, 1.2))
    for h in range(1, int(min(26, 9500 / f)) + 1):
        x += np.sin(h * ph + 0.15 * h) * np.exp(-h * f / cut) * (0.6 if h == 1 else 1.0)
    x = np.tanh((1.2 + 2 * rough) * rms1(x)) * env
    air = band(rng.standard_normal(n), 900, 4200) * env * (0.012 + 0.05 * rough + 0.10 * np.exp(-t / 0.02))
    return rms1(x + air)


def horns(rng, sc: Scene, at, notes, players=3, gain=1.0, spread=0.5, **kw):
    """`notes`: (offset, secs, freq). A few players, never quite together or in tune."""
    for p in range(players):
        pan = 0.0 if players == 1 else -spread + 2 * spread * p / (players - 1)
        lag, det = rng.uniform(0, 0.022), rng.normal(0, 0.0035)
        for off, secs, f in notes:
            sc.add(brass(rng, secs, f * (1 + det), **kw), at + off + lag, gain / np.sqrt(players), pan)


def cannon(rng, near=1.0, size=1.0) -> np.ndarray:
    secs = 1.9
    t = times(secs)
    w = rng.standard_normal(len(t))
    blast = band(w, None, 2600) * np.exp(-t / 0.035) * near + 2.0 * band(w, 110, 1100, 1) * np.exp(-t / 0.15) + 1.2 * band(w, 45, 260) * np.exp(-t / 0.38)
    sub = np.sin(TAU * np.cumsum(34 / size + 58 * np.exp(-t / 0.07)) / SR) * np.exp(-t / (0.24 * size))
    x = np.tanh(2.6 * rms1(blast) + 0.8 * sub) * np.minimum(1, t / 0.0015)
    return rms1(x * (1 + 0.25 * wander(rng, len(t), 25)))


def shot(rng, near=1.0) -> np.ndarray:
    """Musket or rifle report."""
    x = near * burst(rng, 0.25, 900, 9000, 0.0002, 0.006) + 0.9 * burst(rng, 0.25, 220, 1500, 0.0004, 0.03) + 0.7 * burst(rng, 0.25, 70, 300, 0.001, 0.04)
    return rms1(np.tanh(2 * rms1(x)))


def volley(rng, sc: Scene, at, count, spread_s, gain, near=0.6, width=0.8):
    for u in np.sort(rng.beta(1.6, 2.6, count)):
        sc.add(shot(rng, near), at + u * spread_s, gain * rng.uniform(0.35, 1.0), rng.uniform(-width, width))


def shell_whine(rng, secs=0.7) -> np.ndarray:
    f = np.geomspace(1900, 620, n_of(secs))
    x = np.sin(TAU * np.cumsum(f) / SR) + 0.8 * glide_noise(rng, f, 90)
    return rms1(x) * np.linspace(0.05, 1, len(f)) ** 1.6 * np.minimum(1, np.linspace(40, 0, len(f)))


def splash(rng, secs=0.7, heavy=0.5) -> np.ndarray:
    n = n_of(secs)
    x = burst(rng, secs, 350, 5200, 0.012, secs * 0.17) + heavy * 1.6 * burst(rng, secs, 90, 700, 0.008, secs * 0.13)
    for _ in range(int(46 * secs)):  # bubbles and droplets
        d = rng.uniform(0.012, 0.05)
        t = times(d)
        f = rng.uniform(420, 2300)
        i = int(rng.beta(1.3, 2.4) * (n - len(t) - 1))
        x[i : i + len(t)] += rng.uniform(0.15, 0.6) * np.sin(TAU * (f * t + 0.5 * f * 6 * t**2)) * hump(d, 0.15)
    return rms1(x)


def swell(rng, secs, peak=0.4) -> np.ndarray:
    """A sea wave washing past a hull."""
    x = band(rng.standard_normal(n_of(secs)), 180, 2300, 1) + 0.6 * band(rng.standard_normal(n_of(secs)), 90, 420)
    return rms1(x * hump(secs, peak) * (1 + 0.25 * wander(rng, n_of(secs), 18)))


def creak(rng, secs=0.5, f=260.0, r0=26.0, r1=60.0) -> np.ndarray:
    """Timber or rope under strain: stick-slip clicks ringing a wooden body."""
    n = n_of(secs)
    rate = np.linspace(r0, r1, n) * (1 + 0.18 * wander(rng, n, 16))
    ticks = np.diff(np.floor(np.cumsum(rate) / SR), prepend=0) > 0
    ex = ticks * rng.uniform(0.5, 1.0, n)
    ir = modes(rng, 0.06, [(f * r, a, 0.011 / r**0.3) for r, a in [(1, 1), (2.3, 0.8), (3.9, 0.7), (6.1, 0.4)]])
    return rms1(fftconvolve(ex, ir)[:n] * hump(secs, 0.6))


def paper(rng, secs=0.3, lo=1100, hi=8000, crackle=0.5, peak=0.35) -> np.ndarray:
    """A sheet of heavy paper moving: soft hiss broken up by many tiny buckles."""
    n = n_of(secs)
    x = band(rng.standard_normal(n), lo, hi, 1) * (0.35 + 0.65 * np.abs(wander(rng, n, 70)))
    ticks = (rng.random(n) < 260 / SR) * rng.standard_normal(n) * rng.uniform(0.2, 1.0, n) ** 2
    pops = fftconvolve(ticks, burst(rng, 0.004, 900, 7000, 0.0002, 0.0009))[:n]
    env = hump(secs, peak, 0.8)
    return rms1((rms1(x) + crackle * 1.4 * rms1(pops)) * env)


def quill(rng, sc: Scene, at, strokes, gain=1.0):
    t = at
    for _ in range(strokes):
        d = rng.uniform(0.045, 0.11)
        n = n_of(d)
        x = band(rng.standard_normal(n), 2300, 7500, 1) * hump(d, rng.uniform(0.25, 0.6), 0.6) * (0.5 + 0.5 * np.abs(wander(rng, n, 240)))
        sc.add(rms1(x), t, gain * rng.uniform(0.5, 1.0), rng.uniform(-0.08, 0.12))
        t += d + rng.uniform(0.012, 0.05)
    return t


def coins(rng, sc: Scene, at, count, secs, gain=1.0):
    for u in np.sort(rng.beta(1.2, 2.0, count)):
        f = rng.uniform(3300, 5600)
        p = [(f * r * rng.uniform(0.99, 1.01), a, 0.07 / r) for r, a in [(1, 1), (1.62, 0.7), (2.15, 0.45), (2.9, 0.25)]]
        x = modes(rng, 0.25, p, attack=0.0002, detune=0.003) + 0.0
        x[: n_of(0.004)] += 0.6 * burst(rng, 0.004, 2000, 9000, 0.0001, 0.001)
        sc.add(rms1(x), at + u * secs, gain * rng.uniform(0.25, 0.8), rng.uniform(-0.4, 0.4))


VOWELS = {"a": (760, 1180, 2500), "o": (480, 850, 2400), "e": (560, 1750, 2500)}


def voice(rng, secs, f0, vowel="a", rise=1.2, rasp=0.3) -> np.ndarray:
    n = n_of(secs)
    x01 = np.linspace(0, 1, n)
    pitch = f0 * (1 + (rise - 1) * np.sin(np.pi * x01**0.7)) * (1 + 0.012 * wander(rng, n, 11))
    ph = TAU * np.cumsum(pitch) / SR
    size = rng.uniform(0.92, 1.12)
    x = np.zeros(n)
    for h in range(1, 22):
        f = h * f0
        g = sum(a * np.exp(-(((f - fm * size) / bw) ** 2)) for fm, a, bw in zip(VOWELS[vowel], (1.0, 0.7, 0.35), (170, 210, 300)))
        x += (g + 0.03) * np.sin(h * ph + rng.uniform(0, 6)) / h**0.25
    breath = band(rng.standard_normal(n), 600, 3200, 1)
    return rms1(rms1(x) + rasp * rms1(breath)) * hump(secs, 0.3, 0.5)


def crowd(rng, sc: Scene, at, secs, people, gain, mood="cheer"):
    for _ in range(people):
        man = rng.random() < 0.75
        f0 = rng.uniform(125, 215) if man else rng.uniform(230, 340)
        pan, g = rng.uniform(-0.95, 0.95), gain * rng.uniform(0.35, 1.0) / np.sqrt(people)
        if mood == "cheer":
            d = secs * rng.uniform(0.55, 0.85)
            sc.add(voice(rng, d, f0, rng.choice(["a", "a", "e"]), rng.uniform(1.15, 1.5)), at + rng.uniform(0, secs * 0.18), g, pan)
        else:  # angry shouts, broken and overlapping
            t = rng.uniform(0, 0.35)
            while t < secs - 0.25:
                d = rng.uniform(0.14, 0.4)
                sc.add(voice(rng, d, f0 * rng.uniform(0.85, 1.15), rng.choice(["a", "o", "e"]), rng.uniform(0.75, 1.25), 0.5), at + t, g, pan)
                t += d + rng.uniform(0.05, 0.35)


def rubble(rng, sc: Scene, at, secs, gain=1.0):
    n = n_of(secs)
    slide = (band(rng.standard_normal(n), 40, 420) * 1.5 + 0.5 * band(rng.standard_normal(n), 400, 2600, 1)) * strike_env(secs, 0.05, secs * 0.28)
    sc.add(rms1(slide), at, 0.9 * gain)
    for u in rng.beta(1.2, 2.2, int(26 * secs)):
        f = np.exp(rng.uniform(np.log(140), np.log(1500)))
        x = modes(rng, 0.12, [(f, 1, 0.014), (f * 1.8, 0.6, 0.009), (f * 3.1, 0.4, 0.006)]) + 0.4 * burst(rng, 0.12, 500, 4000, 0.0005, 0.01)
        sc.add(rms1(x), at + u * secs * 0.9, gain * rng.uniform(0.1, 0.5) * (300 / max(f, 300)) ** 0.4, rng.uniform(-0.8, 0.8))


def clash(rng, sc: Scene, at, gain=1.0, pan=0.0):
    """Blade on blade or blade on shield."""
    if rng.random() < 0.55:
        sc.add(metal(rng, 1500, 9000, 13, 0.16, 0.7), at, 0.5 * gain, pan)
        if rng.random() < 0.4:  # the blades slide apart
            d = rng.uniform(0.1, 0.2)
            sc.add(rms1(glide_noise(rng, np.geomspace(3200, 6200, n_of(d)), 700)) * hump(d, 0.3), at + 0.02, 0.2 * gain, pan)
    else:
        sc.add(wood(rng, rng.uniform(150, 260), 2.0), at, 0.9 * gain, pan)
        sc.add(metal(rng, 900, 4200, 7, 0.05, 0.3), at, 0.22 * gain, pan)


def steam_whistle(rng, secs, f=430.0, attack=0.07) -> np.ndarray:
    t = times(secs)
    env = np.minimum(1, t / attack) * np.minimum(1, (secs - t) / 0.13).clip(0)
    rise = 1 - 0.10 * np.exp(-t / 0.06) - 0.06 * np.clip((t - secs + 0.15) / 0.15, 0, 1)
    x = np.zeros_like(t)
    for r, a in [(1, 1.0), (1.26, 0.8), (1.5, 0.8), (1.78, 0.45)]:
        ph = TAU * np.cumsum(f * r * rise * (1 + 0.003 * wander(rng, len(t), 12))) / SR
        x += a * (np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.16 * np.sin(3 * ph))
    hiss = band(rng.standard_normal(len(t)), 1400, 9000, 1) * (0.55 + 0.9 * np.exp(-t / 0.05))
    return rms1((rms1(x) + 0.22 * rms1(hiss)) * env)


def chuff(rng, secs=0.22) -> np.ndarray:
    return rms1(burst(rng, secs, 160, 2400, 0.012, 0.05) + 0.8 * burst(rng, secs, 60, 300, 0.01, 0.06))


def pea_whistle(rng, secs) -> np.ndarray:
    t = times(secs)
    env = np.minimum(1, t / 0.012) * np.minimum(1, (secs - t) / 0.03).clip(0)
    trill = 0.5 + 0.5 * np.sin(TAU * 34 * t)
    ph = TAU * np.cumsum(2350 + 130 * trill) / SR
    x = np.sin(ph) + 0.6 * np.sin(1.071 * ph) + 0.1 * np.sin(2 * ph)
    return rms1((x * (0.55 + 0.45 * trill) + 0.25 * band(rng.standard_normal(len(t)), 1800, 6000, 1)) * env)


def siren(rng, secs, top=430.0, up=1.3, hold=0.6) -> np.ndarray:
    """Motor-driven rotor siren: two port rings a minor third apart."""
    t = times(secs)
    spin = np.where(t < up + hold, 1 - np.exp(-t / (up * 0.38)), (1 - np.exp(-(up + hold) / (up * 0.38))) * np.exp(-(t - up - hold) / 1.5))
    x = np.zeros_like(t)
    for r, a in [(1.0, 1.0), (1.2, 0.85)]:
        ph = TAU * np.cumsum(top * r * spin) / SR
        x += a * sum(np.sin(h * ph) / h**1.25 for h in range(1, 9))
    loud = np.clip(spin, 0, 1) ** 1.8 * np.minimum(1, (secs - t) / 0.5).clip(0)
    return rms1(np.tanh(1.3 * rms1(x)) * loud)


def klaxon(rng, secs=0.42) -> np.ndarray:
    """Diaphragm alarm horn."""
    t = times(secs)
    ph = TAU * np.cumsum(318 * (1 - 0.35 * np.exp(-t / 0.03))) / SR
    x = np.tanh(3 * np.sin(ph) + 1.5 * np.sin(2 * ph + 0.6))
    x = band(x, 380, 3000, 1) * np.minimum(1, t / 0.008) * np.minimum(1, (secs - t) / 0.04).clip(0)
    return rms1(x)


def ship_horn(rng, secs, f=92.0) -> np.ndarray:
    t = times(secs)
    env = np.minimum(1, t / 0.09) * np.minimum(1, (secs - t) / 0.18).clip(0)
    x = np.zeros_like(t)
    for r in (1.0, 1.333):
        ph = TAU * np.cumsum(f * r * (1 + 0.002 * wander(rng, len(t), 10))) / SR
        x += sum(np.sin(h * ph + h) * np.exp(-h * f * r / 620) for h in range(1, 14))
    return rms1(np.tanh(1.5 * rms1(x)) * env)


def sounder(rng, down=True) -> np.ndarray:
    """Telegraph sounder: brass armature against its anvil, on a wooden resonator."""
    f = 1750 if down else 1420
    x = modes(rng, 0.07, [(f, 1, 0.009), (f * 1.9, 0.6, 0.006), (f * 3.1, 0.4, 0.004), (410, 0.7, 0.012)], attack=0.0002)
    return rms1(x + 0.0) * (1.0 if down else 0.6)


def morse(text: str, unit: float):
    """Yield (start, length) of each mark."""
    t = 0.0
    for ch in text:
        if ch == " ":
            t += 2 * unit
            continue
        d = unit if ch == "." else 3 * unit
        yield t, d
        t += d + unit


def radio(sc_secs, rng, content: np.ndarray) -> np.ndarray:
    """Squeeze `content` through a field set: narrow band, hiss, squelch tail."""
    n = n_of(sc_secs)
    x = np.zeros(n)
    x[: len(content)] = content[:n]
    x = band(np.tanh(1.8 * x), 420, 2700) + 0.07 * band(rng.standard_normal(n), 500, 3000)
    tail = n_of(0.06)
    x[-tail:] += 0.25 * band(rng.standard_normal(tail), 700, 3000) * hump(0.06, 0.2)
    return rms1(x * np.minimum(1, np.linspace(0, sc_secs / 0.004, n)))


def engine(rng, secs, rate0, rate1, f=85.0) -> np.ndarray:
    n = n_of(secs)
    rate = np.linspace(rate0, rate1, n) * (1 + 0.03 * wander(rng, n, 10))
    fire = np.diff(np.floor(np.cumsum(rate) / SR), prepend=0) > 0
    ir = modes(rng, 0.12, [(f, 1, 0.03), (f * 2.4, 0.7, 0.02), (f * 5.1, 0.4, 0.01)], attack=0.001) + 0.5 * burst(rng, 0.12, 200, 2200, 0.001, 0.014)
    return rms1(np.tanh(1.4 * rms1(fftconvolve(fire * rng.uniform(0.7, 1, n), ir)[:n])))


def stone(rng, f=900.0, chip=0.6) -> np.ndarray:
    x = modes(rng, 0.12, [(f, 1, 0.012), (f * 1.63, 0.8, 0.009), (f * 2.71, 0.5, 0.006), (f * 4.2, 0.3, 0.004)], attack=0.0002)
    return rms1(x + chip * burst(rng, 0.12, 1200, 8000, 0.0004, 0.012))


def iron(rng, f=720.0, tau=0.22, secs=0.7) -> np.ndarray:
    """Hammer on a rail or plate."""
    p = [(f * r, a, tau * d) for r, a, d in [(1, 0.6, 1), (2.76, 1.0, 0.8), (5.4, 0.7, 0.45), (8.93, 0.35, 0.25)]]
    x = modes(rng, secs, p, attack=0.0002, detune=0.003)
    x[: n_of(0.03)] += 1.2 * burst(rng, 0.03, 500, 7000, 0.0002, 0.005)
    return rms1(x)


def tamtam(rng, secs=3.6) -> np.ndarray:
    """Great gong: a low bloom first, the shimmer arriving after it."""
    t = times(secs)
    x = np.zeros_like(t)
    for f in np.exp(rng.uniform(np.log(62), np.log(4200), 130)):
        late = 0.05 + 0.32 * np.clip(np.log2(f / 90) / 5, 0, 1)
        env = (1 - np.exp(-t / late)) * np.exp(-t / (1.5 * (110 / f) ** 0.28))
        x += (90 / f) ** 0.38 * env * np.sin(TAU * f * t + rng.uniform(0, TAU))
    return rms1(rms1(x) + 0.35 * modes(rng, secs, [(66, 1, 1.4), (99, 0.6, 1.1), (147, 0.5, 0.8)], attack=0.012, detune=0.01))


# ---- The map room ------------------------------------------------------------


def ui_click(rng):
    # A brass-tipped map pin set down on an oak table.
    sc = Scene(0.12)
    sc.add(wood(rng, rng.uniform(610, 720), 0.45), 0, 0.8)
    return sc.add(modes(rng, 0.09, [(rng.uniform(3300, 3700), 1, 0.010), (6100, 0.4, 0.005)]), 0, 0.10).space(rng, "room", 0.10)


def ui_tab(rng):
    # Turning a leaf of the atlas.
    sc = Scene(0.34)
    sc.add(paper(rng, rng.uniform(0.17, 0.22), 1300, 8500, 0.45, 0.45), 0, 0.8, -0.15)
    return sc.add(paper(rng, 0.10, 500, 3200, 0.2, 0.2), rng.uniform(0.15, 0.18), 0.5, 0.2).space(rng, "room", 0.10)


def tick(rng, f, body=300.0) -> np.ndarray:
    """One beat of a clock escapement in a wooden case."""
    x = modes(rng, 0.09, [(f, 1, 0.006), (f * 1.52, 0.7, 0.005), (f * 2.4, 0.4, 0.003), (body, 0.55, 0.018), (body * 2.1, 0.3, 0.010)], attack=0.0002)
    x[: n_of(0.006)] += 0.3 * burst(rng, 0.006, 2000, 9000, 0.0001, 0.001)
    return rms1(x)


def pause(rng):
    # The clock is stopped: tick, tock, and a hand laid on the case.
    sc = Scene(0.42)
    sc.add(tick(rng, 2500, 330), 0, 0.7).add(tick(rng, 1900, 250), 0.13, 0.55)
    return sc.add(wood(rng, 190, 1.3), 0.145, 0.75).space(rng, "room", 0.14)


def resume(rng):
    # The clock is wound: three clicks of the ratchet, then it runs.
    sc = Scene(0.5)
    for i in range(3):
        sc.add(tick(rng, 3100 + 170 * i, 420), 0.042 * i, 0.38 + 0.06 * i)
    return sc.add(tick(rng, 1900, 260), 0.19, 0.75).add(tick(rng, 2500, 330), 0.33, 0.55).space(rng, "room", 0.14)


def speed_tick(rng):
    sc = Scene(0.16)
    return sc.add(tick(rng, rng.uniform(2300, 2700), 330), 0, 0.8).add(tick(rng, 1950, 270), 0.062, 0.5).space(rng, "room", 0.10)


def treaty_seal(rng):
    # A signature, then the signet pressed into hot wax.
    sc = Scene(1.15)
    end = quill(rng, sc, 0.0, 5, 0.30)
    sc.add(modes(rng, 0.3, [(92, 1, 0.045), (176, 0.6, 0.03), (330, 0.3, 0.018)], attack=0.003) + 0.35 * burst(rng, 0.3, 120, 900, 0.004, 0.03), end + 0.09, 0.85)
    sc.add(paper(rng, 0.12, 700, 3500, 0.4, 0.2), end + 0.11, 0.22)
    sc.add(rms1(glide_noise(rng, np.geomspace(900, 380, n_of(0.07)), 260)) * hump(0.07, 0.3), end + 0.30, 0.16)  # wax lets go
    return sc.space(rng, "room", 0.18)


def treaty_torn(rng):
    # The parchment is ripped across.
    sc = Scene(0.95)
    n = n_of(0.46)
    x = band(rng.standard_normal(n), 900, 9000, 1) * (0.25 + np.abs(wander(rng, n, 190))) * np.linspace(0.35, 1.0, n) ** 1.2
    fibres = (rng.random(n) < np.linspace(300, 1100, n) / SR) * rng.standard_normal(n)
    x = rms1(x) + 0.9 * rms1(fftconvolve(fibres, burst(rng, 0.005, 700, 6000, 0.0001, 0.0012))[:n])
    x *= np.minimum(1, np.linspace(0, 30, n)) * np.minimum(1, np.linspace(25, 0, n))
    sc.add(rms1(x), 0, 0.85, -0.1)
    return sc.add(paper(rng, 0.22, 600, 5000, 0.7, 0.2), 0.52, 0.45, 0.3).add(wood(rng, 240, 1.0), 0.60, 0.25, 0.3).space(rng, "room", 0.16)


def coin(rng):
    # A purse emptied onto the table.
    sc = Scene(1.0)
    sc.add(wood(rng, 230, 1.0), 0, 0.30)
    coins(rng, sc, 0.0, 17, 0.62, 0.55)
    return sc.space(rng, "room", 0.16)


def tech_complete(rng):
    # The last line is written, the treatise is shut, and the study bell rings.
    sc = Scene(2.3)
    end = quill(rng, sc, 0.0, 4, 0.22)
    sc.add(modes(rng, 0.3, [(118, 1, 0.04), (215, 0.6, 0.025), (390, 0.35, 0.015)], attack=0.002) + 0.5 * burst(rng, 0.3, 200, 2200, 0.002, 0.025), end + 0.05, 0.6)
    sc.add(bell(rng, 1175, 1.6, 0.55, 0.12), end + 0.20, 0.42, 0.15).add(bell(rng, 1760, 1.4, 0.45, 0.10), end + 0.42, 0.34, -0.15)
    return sc.space(rng, "hall", 0.22)


def supremacy(rng):
    sc = Scene(3.6)
    sc.add(rms1(modes(rng, 0.4, [(58, 1, 0.09)], attack=0.004)), 0, 0.35)
    return sc.add(tamtam(rng), 0, 0.9).space(rng, "hall", 0.25)


# ---- Building ----------------------------------------------------------------


def build_city(rng):
    # Mason's chisel, then a dressed block lowered into its course.
    sc = Scene(1.0)
    for i, t in enumerate([0.0, 0.17, 0.33]):
        sc.add(stone(rng, rng.uniform(1500, 1750), 0.5), t + rng.normal(0, 0.006), 0.42 + 0.05 * i, -0.25)
        sc.add(metal(rng, 2600, 7000, 6, 0.05, 0.2), t, 0.10, -0.25)
    grind = band(rng.standard_normal(n_of(0.16)), 200, 1800, 1) * hump(0.16, 0.7) * (0.4 + np.abs(wander(rng, n_of(0.16), 90)))
    sc.add(rms1(grind), 0.40, 0.25, 0.1)
    thud = modes(rng, 0.4, [(74, 1, 0.07), (131, 0.7, 0.045), (260, 0.4, 0.02)], attack=0.002) + 0.4 * burst(rng, 0.4, 200, 2000, 0.001, 0.02)
    return sc.add(rms1(thud), 0.55, 0.9, 0.05).space(rng, "room", 0.22)


def build_road(rng):
    # Pick, shovel of gravel, rammer.
    sc = Scene(1.0)
    sc.add(stone(rng, 1150, 0.8), 0, 0.55, -0.2).add(metal(rng, 1800, 5200, 7, 0.09, 0.4), 0, 0.14, -0.2)
    for u in rng.beta(1.5, 2.0, 70):
        sc.add(stone(rng, rng.uniform(900, 3200), 0.4), 0.20 + 0.34 * u, 0.12 * rng.uniform(0.3, 1), rng.uniform(-0.3, 0.6))
    sc.add(paper(rng, 0.34, 500, 4200, 0.3, 0.35), 0.20, 0.22, 0.15)
    return sc.add(frame_drum(rng, 72, 0.8, 0.4), 0.64, 0.75).add(stone(rng, 420, 0.8), 0.64, 0.3).space(rng, "room", 0.18)


def build_rail(rng):
    # A gang driving spikes: two hammers, the rail singing underneath.
    sc = Scene(1.5)
    for i, t in enumerate([0.0, 0.25, 0.5]):
        sc.add(iron(rng, 640 + 25 * i, 0.26, 0.9), t + rng.normal(0, 0.006), [0.55, 0.65, 0.85][i], [-0.35, 0.35, -0.1][i])
        sc.add(wood(rng, 140, 1.6), t, 0.4)
    sc.add(rms1(burst(rng, 0.6, 1800, 9000, 0.08, 0.16)), 0.62, 0.12, 0.4)
    return sc.space(rng, "field", 0.22)


def build_fleet(rng):
    # Caulking mallets in the yard, a hull creaking on the slip.
    sc = Scene(1.4)
    for i, t in enumerate([0.0, 0.16, 0.36, 0.52]):
        sc.add(wood(rng, [520, 470, 560, 380][i], 1.3), t + rng.normal(0, 0.007), 0.6, [-0.4, 0.3, -0.3, 0.1][i])
    sc.add(creak(rng, 0.62, 210, 20, 52), 0.55, 0.42, 0.1)
    return sc.add(splash(rng, 0.55, 0.9), 0.95, 0.30, 0.2).space(rng, "hall", 0.16)


def build_fleet_rail(rng):
    # Riveting an iron hull.
    sc = Scene(1.5)
    for i in range(9):
        sc.add(iron(rng, 410 + rng.uniform(-8, 8), 0.10, 0.4), i * 0.068, 0.42 + 0.03 * i, -0.2)
    sc.add(rms1(plate(rng, 118, 1.2) + 0.5 * iron(rng, 230, 0.3, 1.2)), 0.72, 0.8, 0.15)
    return sc.add(chuff(rng, 0.4), 0.98, 0.18, 0.4).space(rng, "hall", 0.24)


# ---- Orders ------------------------------------------------------------------


def order_army_ancient(rng):
    sc = Scene(0.9)
    for i, t in enumerate([0.0, 0.30]):
        sc.add(frame_drum(rng, 92 - 8 * i, 0.8 + 0.2 * i), t, 0.75)
        boots(rng, sc, t + 0.02, 10, 0.7, 0.014, 0.8, 0.45)
    return sc.space(rng, "field", 0.12)


def order_army_napoleonic(rng):
    # Ruff and tap from the drummer; the file steps off.
    sc = Scene(0.9)
    for t, v in [(0, 0.35), (0.045, 0.45), (0.09, 0.95), (0.27, 0.55), (0.36, 0.9)]:
        sc.add(field_drum(rng, v), t + abs(rng.normal(0, 0.002)), 0.65, 0.1)
    for t in (0.09, 0.36):
        boots(rng, sc, t + 0.01, 10, 0.55, 0.014, 0.8, 0.2)
    return sc.space(rng, "field", 0.12)


def order_army_rail(rng):
    # Officer's whistle and hobnailed boots.
    sc = Scene(0.95)
    sc.add(pea_whistle(rng, 0.16), 0, 0.20, 0.15)
    for t in (0.17, 0.43):
        boots(rng, sc, t, 14, 0.9, 0.013, 1.3, 0.25)
    return sc.space(rng, "field", 0.12)


def order_army_modern(rng):
    # Acknowledged on the net; engines move.
    sc = Scene(1.0)
    t = times(0.2)
    blip = np.concatenate([np.sin(TAU * 1050 * t[: n_of(0.045)]), np.zeros(n_of(0.035)), np.sin(TAU * 1050 * t[: n_of(0.045)])])
    sc.add(radio(0.26, rng, 0.6 * blip), 0, 0.30, 0.1)
    d = engine(rng, 0.7, 24, 38, 62) * hump(0.7, 0.4)
    return sc.add(d, 0.18, 0.6, -0.1).add(rms1(band(rng.standard_normal(n_of(0.6)), 900, 3600, 1)) * hump(0.6, 0.5) * (0.6 + 0.4 * np.sign(np.sin(TAU * 17 * times(0.6)))), 0.24, 0.09, -0.1).space(rng, "field", 0.10)


def order_fleet_ancient(rng):
    # The keleustes' beat and one pull of the oars.
    sc = Scene(1.15)
    sc.add(frame_drum(rng, 120, 0.7, 0.4), 0, 0.45)
    for _ in range(7):
        sc.add(wood(rng, rng.uniform(280, 380), 1.0), 0.05 + abs(rng.normal(0, 0.018)), 0.18, rng.uniform(-0.7, 0.7))
    for p in (-0.6, 0.0, 0.6):
        sc.add(splash(rng, 0.55, 0.6), 0.10 + rng.uniform(0, 0.03), 0.34, p)
    return sc.add(creak(rng, 0.4, 230), 0.28, 0.22).add(swell(rng, 0.75, 0.35), 0.3, 0.22).space(rng, "field", 0.08)


def order_fleet_napoleonic(rng):
    # Two bells, canvas filling, the hull leaning over.
    sc = Scene(1.6)
    for t in (0.0, 0.2):
        sc.add(bell(rng, 1230, 1.3, 0.36, 0.25), t, 0.42, -0.2)
    d = 0.32
    flap = band(rng.standard_normal(n_of(d)), 110, 1500, 1) * np.abs(np.sin(TAU * 8 * times(d))) ** 2 * hump(d, 0.4)
    sc.add(rms1(flap), 0.30, 0.36, 0.35).add(creak(rng, 0.5, 200, 18, 40), 0.42, 0.26, 0.1)
    return sc.add(swell(rng, 1.05, 0.4), 0.35, 0.30).space(rng, "field", 0.08)


def order_fleet_rail(rng):
    # Steam whistle and the first turns of the paddles.
    sc = Scene(1.5)
    sc.add(steam_whistle(rng, 0.42, 370), 0, 0.42, -0.1)
    for i in range(3):
        sc.add(chuff(rng), 0.50 + 0.21 * i, 0.40, 0.2).add(splash(rng, 0.3, 0.8), 0.54 + 0.21 * i, 0.22, 0.3)
    return sc.space(rng, "field", 0.16)


def order_fleet_modern(rng):
    sc = Scene(1.5)
    sc.add(ship_horn(rng, 0.62), 0, 0.75).add(swell(rng, 1.0, 0.45), 0.42, 0.24)
    return sc.add(engine(rng, 0.9, 15, 19, 48) * hump(0.9, 0.4), 0.45, 0.22).space(rng, "field", 0.22)


def order_scout(rng):
    # A rider away at the gallop.
    sc = Scene(1.0)
    gallop(rng, sc, 0, 3, 0.27, 0.85, 0.40, -0.25, 0.45)
    return sc.add(metal(rng, 3000, 8000, 6, 0.06, 0.25), 0.02, 0.08, -0.2).space(rng, "field", 0.09)


def order_scout_modern(rng):
    # Dispatch rider's motorcycle.
    sc = Scene(1.0)
    a = np.concatenate([engine(rng, 0.34, 46, 92, 130), 0.9 * engine(rng, 0.56, 70, 112, 135)])
    return sc.add(a * hump(0.9, 0.3, 0.8), 0, 0.7, 0.1).space(rng, "field", 0.10)


def recruit_ancient(rng):
    # Spear shafts and shields: the levy answers.
    sc = Scene(1.35)
    for i, t in enumerate([0.0, 0.33, 0.66]):
        sc.add(frame_drum(rng, 84, 0.8 + 0.1 * i), t, 0.6)
        for _ in range(9):
            p = rng.uniform(-0.8, 0.8)
            sc.add(wood(rng, rng.uniform(170, 330), 1.6), t + abs(rng.normal(0, 0.016)), 0.22 + 0.05 * i, p)
            if rng.random() < 0.6:
                sc.add(metal(rng, 1400, 6000, 8, 0.08, 0.35), t + abs(rng.normal(0, 0.02)), 0.08, p)
    return sc.space(rng, "field", 0.16)


def recruit_napoleonic(rng):
    # Drum roll and the ranks coming to attention.
    sc = Scene(1.35)
    drum_roll(rng, sc, 0.0, 0.62, 0.25, 0.75, 0.1)
    sc.add(field_drum(rng, 1.0), 0.66, 0.9, 0.1)
    boots(rng, sc, 0.68, 18, 1.0, 0.010, 1.0, 0.35)
    for _ in range(5):
        sc.add(wood(rng, rng.uniform(400, 560), 0.8), 0.86 + abs(rng.normal(0, 0.012)), 0.16, rng.uniform(-0.6, 0.6))
    return sc.space(rng, "field", 0.16)


def recruit_rail(rng):
    # Assembly on the bugle, boots on the platform.
    sc = Scene(1.6)
    g = 392.0
    horns(rng, sc, 0, [(0, 0.13, g), (0.15, 0.13, g * 4 / 3), (0.30, 0.42, g * 5 / 3)], 1, 0.5, bright=2600, attack=0.018, release=0.05, scoop=0.03)
    for i in range(3):
        boots(rng, sc, 0.62 + 0.26 * i, 16, 0.9, 0.012, 1.2, 0.25)
    return sc.space(rng, "field", 0.18)


def recruit_modern(rng):
    # Boots halt, rifle bolts run home.
    sc = Scene(1.35)
    for i in range(3):
        boots(rng, sc, 0.24 * i, 18, 0.9, 0.010, 1.1, 0.15)
    for t, lo in [(0.76, 1500), (0.90, 1100)]:
        for _ in range(4):
            sc.add(metal(rng, lo, 6000, 9, 0.03, 0.15), t + abs(rng.normal(0, 0.012)), 0.24, rng.uniform(-0.5, 0.5))
    return sc.space(rng, "field", 0.14)


# ---- News --------------------------------------------------------------------


def dispatch_ancient(rng):
    # A runner reins in; the scroll is opened.
    sc = Scene(1.3)
    gallop(rng, sc, 0, 2, 0.28, 0.45, 0.75, 0.5, 0.05)
    sc.add(paper(rng, 0.42, 700, 5200, 0.8, 0.5), 0.68, 0.40)
    return sc.add(wood(rng, 520, 0.7), 1.08, 0.22).space(rng, "room", 0.20)


def dispatch_napoleonic(rng):
    # Two raps at the door, wax cracked, letter unfolded.
    sc = Scene(1.3)
    sc.add(wood(rng, 215, 1.9), 0, 0.75, -0.3).add(wood(rng, 205, 1.9), 0.17, 0.85, -0.3)
    sc.add(rms1(burst(rng, 0.03, 900, 6000, 0.0003, 0.005)), 0.55, 0.35, 0.1)
    return sc.add(paper(rng, 0.20, 1000, 7500, 0.9, 0.4), 0.60, 0.42, 0.1).add(paper(rng, 0.24, 1000, 7000, 0.7, 0.4), 0.84, 0.36, 0.2).space(rng, "room", 0.24)


def dispatch_rail(rng):
    # Telegraph sounder: "NF" in Morse.
    sc = Scene(1.3)
    for t, d in morse("-. ..-.", 0.056):
        sc.add(sounder(rng, True), t, 0.7).add(sounder(rng, False), t + d, 0.6)
    return sc.space(rng, "room", 0.20)


def dispatch_modern(rng):
    # Continuous-wave Morse through a receiver, then the teleprinter.
    sc = Scene(1.4)
    unit = 0.045
    x = np.zeros(n_of(0.78))
    for t, d in morse("-. ..-.", unit):
        k = times(d)
        i = int(t * SR)
        x[i : i + len(k)] += np.sin(TAU * 690 * k) * np.minimum(1, k / 0.004) * np.minimum(1, (d - k) / 0.004).clip(0)
    sc.add(radio(0.82, rng, 0.6 * x), 0, 0.36)
    for i in range(6):
        sc.add(tick(rng, 1500 + rng.uniform(-90, 90), 240), 0.84 + 0.066 * i, 0.5, 0.2)
    return sc.space(rng, "room", 0.16)


def approach(rng):
    # A column on the road, still over the hill: mostly low end, drawing nearer.
    sc = Scene(2.3)
    for i in range(7):
        g = 0.35 + 0.65 * i / 6
        boots(rng, sc, 0.04 + 0.29 * i, 22, g, 0.020, 0.35 + 0.5 * i / 6, 0.12 * i / 6)
        if i % 2 == 0:
            sc.add(frame_drum(rng, 64, 0.8, 0.7), 0.04 + 0.29 * i, 0.55 * g)
    sc.b = band(sc.b, None, 3400, 1)
    return sc.space(rng, "field", 0.35)


def war_horn_ancient(rng):
    # Cornu and carnyx over war drums.
    sc = Scene(2.9)
    kw = dict(bright=1900, attack=0.07, release=0.22, scoop=0.10, vib=0.006, rough=0.35)
    horns(rng, sc, 0.0, [(0.0, 0.75, 146.8), (0.72, 1.85, 220.0)], 3, 0.75, 0.6, **kw)
    horns(rng, sc, 0.75, [(0.0, 1.75, 110.0)], 2, 0.6, 0.3, **{**kw, "bright": 1400})
    for t, v in [(0, 0.8), (0.72, 1.0), (1.08, 0.6), (1.26, 0.7), (1.44, 1.0)]:
        sc.add(frame_drum(rng, 58, v, 0.9), t, 0.7)
    return sc.space(rng, "field", 0.45)


def war_horn_napoleonic(rng):
    # Signal gun, long roll, call to arms.
    sc = Scene(2.9)
    sc.add(cannon(rng, 0.8), 0, 0.75, -0.25)
    drum_roll(rng, sc, 0.35, 1.25, 0.25, 0.7, 0.3)
    g = 293.7
    call = [(0, 0.14, g), (0.16, 0.14, g * 4 / 3), (0.32, 0.14, g * 5 / 3), (0.48, 0.34, g * 2), (0.86, 0.14, g * 5 / 3), (1.02, 0.85, g * 2)]
    horns(rng, sc, 0.55, call, 2, 0.55, 0.35, bright=2700, attack=0.02, release=0.07, scoop=0.03)
    return sc.space(rng, "field", 0.35)


def war_horn_rail(rng):
    # Troop train: a long whistle, bugle, and the engine taking the strain.
    sc = Scene(2.9)
    sc.add(steam_whistle(rng, 0.32, 392), 0, 0.40, -0.3).add(steam_whistle(rng, 1.15, 392), 0.42, 0.46, -0.3)
    for i in range(6):
        sc.add(chuff(rng, 0.3), 0.55 + 0.34 * i * (1 - 0.035 * i), 0.5, -0.1)
    g = 293.7
    horns(rng, sc, 1.15, [(0, 0.13, g * 4 / 3), (0.15, 0.13, g * 5 / 3), (0.30, 1.0, g * 2)], 2, 0.48, 0.4, bright=2700, attack=0.02, release=0.1, scoop=0.03)
    return sc.add(cannon(rng, 0.2, 1.2), 1.45, 0.45, 0.4).space(rng, "field", 0.35)


def war_horn_modern(rng):
    # Air-raid siren; the first detonations a long way off.
    sc = Scene(3.7)
    sc.add(siren(rng, 3.6), 0, 0.62)
    for t, p in [(1.35, 0.6), (1.95, -0.5)]:
        sc.add(band(cannon(rng, 0.1, 1.3), None, 260), t, 0.7, p)
    return sc.space(rng, "field", 0.40)


def siege_bell_ancient(rng):
    # The watch beats a bronze sheet on the wall.
    sc = Scene(2.0)
    for i in range(6):
        sc.add(plate(rng, 330, 1.0), 0.19 * i + rng.normal(0, 0.008), 0.55 + 0.05 * (i % 2), 0.05)
    horns(rng, sc, 0.62, [(0, 0.95, 164.8)], 1, 0.40, bright=1500, attack=0.08, release=0.25, scoop=0.12, rough=0.4)
    return sc.space(rng, "field", 0.30)


def siege_bell_napoleonic(rng):
    # The tocsin: a church bell rung without pause.
    sc = Scene(2.7)
    for i in range(5):
        sc.add(bell(rng, 415, 2.2, 0.75, 0.4), 0.31 * i + rng.normal(0, 0.010), 0.55 + 0.08 * (i % 2), -0.1)
    return sc.add(cannon(rng, 0.15), 0.95, 0.26, 0.5).space(rng, "field", 0.30)


def siege_bell_rail(rng):
    # The tocsin again, under rifled shellfire.
    sc = Scene(2.8)
    for i in range(5):
        sc.add(bell(rng, 370, 2.2, 0.7, 0.4), 0.33 * i + rng.normal(0, 0.010), 0.50, -0.2)
    sc.add(shell_whine(rng, 0.62), 0.45, 0.14, 0.4).add(cannon(rng, 0.5, 1.2), 1.07, 0.50, 0.4)
    return sc.space(rng, "field", 0.32)


def siege_bell_modern(rng):
    sc = Scene(2.5)
    for i in range(3):
        sc.add(klaxon(rng), 0.56 * i, 0.50, -0.1)
    sc.add(cannon(rng, 0.3, 1.3), 0.35, 0.5, 0.5)
    return sc.add(cannon(rng, 0.2, 1.3), 1.25, 0.45, -0.5).space(rng, "field", 0.30)


def city_capture_ancient(rng):
    # The gate gives way, then horn and cheering.
    sc = Scene(2.9)
    sc.add(cannon(rng, 0.0, 0.8), 0, 0.35)
    for i in range(5):
        sc.add(wood(rng, rng.uniform(95, 190), 3.5), 0.02 * i + abs(rng.normal(0, 0.01)), 0.55, rng.uniform(-0.4, 0.4))
    sc.add(creak(rng, 0.4, 150, 30, 14), 0.10, 0.35)
    crowd(rng, sc, 0.38, 2.0, 44, 1.5)
    horns(rng, sc, 0.55, [(0, 0.28, 220.0), (0.30, 1.2, 293.7)], 3, 0.55, 0.6, bright=2000, attack=0.05, release=0.25, scoop=0.07, rough=0.2)
    return sc.space(rng, "field", 0.30)


def city_capture_napoleonic(rng):
    # The colours go up: bugle, drums and cheering.
    sc = Scene(2.9)
    drum_roll(rng, sc, 0.0, 0.42, 0.3, 0.8, 0.25)
    sc.add(field_drum(rng, 1.0), 0.46, 0.8, 0.25).add(frame_drum(rng, 62, 1.0, 0.9), 0.46, 0.7)
    g = 293.7
    horns(rng, sc, 0.46, [(0, 0.16, g), (0.18, 0.16, g * 4 / 3), (0.36, 0.16, g * 5 / 3), (0.54, 1.1, g * 2)], 3, 0.6, 0.5, bright=2700, attack=0.02, release=0.2, scoop=0.03)
    crowd(rng, sc, 0.65, 2.0, 44, 1.5)
    return sc.space(rng, "field", 0.30)


def city_lost(rng):
    # A wall comes down and one great bell tolls.
    sc = Scene(3.4)
    rubble(rng, sc, 0, 1.5, 0.8)
    sc.add(bell(rng, 196, 3.0, 1.25, 0.3), 0.55, 0.75, 0.0)
    return sc.space(rng, "field", 0.40)


def siege_lifted(rng):
    # Shields beaten on the ramparts, and cheering.
    sc = Scene(2.4)
    for i in range(5):
        for _ in range(7):
            sc.add(wood(rng, rng.uniform(170, 320), 1.6), 0.21 * i + abs(rng.normal(0, 0.014)), 0.22, rng.uniform(-0.8, 0.8))
        sc.add(metal(rng, 1300, 5500, 8, 0.08, 0.35), 0.21 * i, 0.08)
    crowd(rng, sc, 0.45, 1.8, 40, 1.5)
    return sc.space(rng, "field", 0.28)


def siege_lifted_napoleonic(rng):
    # The town rings its bells: four in a descending round.
    sc = Scene(3.0)
    for i in range(8):
        f = [784, 698.5, 659.3, 523.3][i % 4]
        sc.add(bell(rng, f, 1.9, 0.55, 0.22), 0.165 * i + rng.normal(0, 0.006), 0.38, [-0.4, -0.1, 0.2, 0.45][i % 4])
    crowd(rng, sc, 0.55, 1.9, 34, 0.9)
    return sc.space(rng, "field", 0.30)


def rout(rng):
    # Drum loses the beat, arms are thrown down, the line runs.
    sc = Scene(2.1)
    for t, v in [(0, 1.0), (0.2, 0.7), (0.47, 0.6), (0.58, 0.35)]:
        sc.add(frame_drum(rng, 80, v, 0.5), t, 0.7, -0.2)
    for t in np.sort(rng.uniform(0.12, 1.0, 5)):
        sc.add(metal(rng, 900, 6500, 11, 0.14, 0.6), t, 0.20, rng.uniform(-0.7, 0.7))
        sc.add(wood(rng, rng.uniform(180, 420), 1.5), t + 0.05, 0.25, rng.uniform(-0.7, 0.7))
    for i in range(46):  # every man for himself
        u = i / 46
        boots(rng, sc, 0.25 + 1.45 * u + rng.uniform(0, 0.05), 1, 0.42 * (1 - 0.75 * u), 0.03, 1.2, 0.1, 0.9)
    crowd(rng, sc, 0.2, 1.1, 14, 0.7, "angry")
    return sc.space(rng, "field", 0.25)


def unrest(rng):
    # A crowd in the square, beating on a barred door.
    sc = Scene(2.4)
    crowd(rng, sc, 0, 2.0, 34, 1.7, "angry")
    for t in (0.35, 0.62, 1.05, 1.32):
        sc.add(wood(rng, rng.uniform(115, 135), 3.0), t + rng.normal(0, 0.01), 0.65, 0.15)
    for _ in range(9):  # crockery
        sc.add(metal(rng, 2400, 9500, 6, 0.03, 0.15), 1.42 + 0.22 * rng.beta(1, 2.5), 0.12, 0.5)
    return sc.space(rng, "field", 0.28)


# ---- Battle (loops of attrition: heard often, so distant and varied) ----------


def battle_ancient(rng):
    sc = Scene(1.9)
    crowd(rng, sc, 0, 1.6, 22, 0.9, "angry")
    for t in np.sort(rng.uniform(0.0, 1.45, 15)):
        clash(rng, sc, t, rng.uniform(0.5, 1.0), rng.uniform(-0.8, 0.8))
    for _ in range(3):  # arrows overhead
        d = rng.uniform(0.18, 0.28)
        sc.add(rms1(glide_noise(rng, np.geomspace(3400, 1300, n_of(d)), 500)) * hump(d, 0.4), rng.uniform(0, 1.2), 0.12, rng.uniform(-0.8, 0.8))
    sc.b = band(sc.b, None, 5200, 1)
    return sc.space(rng, "field", 0.45)


def battle_napoleonic(rng):
    sc = Scene(2.0)
    sc.add(cannon(rng, 0.5), 0, 0.8, rng.uniform(-0.6, 0.6))
    volley(rng, sc, 0.35, 20, 0.6, 0.30)
    sc.add(cannon(rng, 0.25), rng.uniform(0.85, 1.1), 0.55, rng.uniform(-0.7, 0.7))
    sc.b = band(sc.b, None, 4200, 1)
    return sc.space(rng, "field", 0.50)


def battle_rail(rng):
    sc = Scene(2.1)
    sc.add(shell_whine(rng, 0.5), 0, 0.12, 0.3).add(cannon(rng, 0.6, 1.2), 0.5, 0.85, 0.3)
    volley(rng, sc, 0.1, 14, 1.6, 0.24, 0.8)
    sc.add(cannon(rng, 0.2, 1.1), rng.uniform(1.0, 1.3), 0.5, -0.6)
    sc.b = band(sc.b, None, 4600, 1)
    return sc.space(rng, "field", 0.50)


def battle_modern(rng):
    sc = Scene(2.1)
    for at, k, p in [(rng.uniform(0.0, 0.1), 7, -0.5), (rng.uniform(0.95, 1.1), 6, 0.4)]:
        for i in range(k):
            sc.add(shot(rng, 0.7), at + i * 0.088, 0.32 * rng.uniform(0.8, 1), p)
    for t, g in [(0.42, 0.9), (rng.uniform(0.7, 0.9), 0.55), (1.45, 0.6)]:
        sc.add(cannon(rng, 0.35, 1.35), t, g, rng.uniform(-0.7, 0.7))
    sc.b = band(sc.b, None, 4200, 1)
    return sc.space(rng, "field", 0.50)


def battle_naval_ancient(rng):
    # The ram goes in: splitting timber, oars, water.
    sc = Scene(2.0)
    sc.add(cannon(rng, 0.0, 0.7), 0, 0.30)
    for i in range(9):
        sc.add(wood(rng, rng.uniform(110, 420), 2.4), 0.35 * rng.beta(1, 3), 0.42, rng.uniform(-0.5, 0.5))
    sc.add(creak(rng, 0.7, 170, 55, 16), 0.18, 0.45).add(splash(rng, 0.9, 1.0), 0.12, 0.45, -0.3).add(splash(rng, 0.7, 0.7), 0.7, 0.30, 0.5)
    crowd(rng, sc, 0.3, 1.2, 14, 0.5, "angry")
    return sc.space(rng, "field", 0.35)


def battle_naval_napoleonic(rng):
    # A rolling broadside.
    sc = Scene(2.2)
    for i in range(5):
        sc.add(cannon(rng, 0.45), 0.13 * i + abs(rng.normal(0, 0.03)), 0.6, -0.7 + 0.35 * i)
    sc.add(splash(rng, 0.8, 0.9), 0.95, 0.30, 0.4).add(wood(rng, 150, 3.0), 0.85, 0.3, -0.3).add(creak(rng, 0.5, 190), 1.0, 0.16)
    sc.b = band(sc.b, None, 4000, 1)
    return sc.space(rng, "field", 0.45)


def battle_naval_rail(rng):
    # Heavy naval rifles; a column of water where the shell falls short.
    sc = Scene(2.3)
    sc.add(cannon(rng, 0.5, 1.5), 0, 0.9, -0.3).add(cannon(rng, 0.4, 1.5), 0.10, 0.7, -0.2)
    sc.add(shell_whine(rng, 0.55), 0.55, 0.11, 0.3).add(cannon(rng, 0.0, 1.2), 1.08, 0.45, 0.4).add(splash(rng, 1.0, 1.2), 1.10, 0.5, 0.4)
    sc.b = band(sc.b, None, 4200, 1)
    return sc.space(rng, "field", 0.45)


# name -> (recipe, takes, loudness LUFS). Interface sounds sit well below events.
EVENT, ORDER, UI = -17.0, -20.0, -26.0
CUES = {
    "ui_click": (ui_click, 4, -31.0),
    "ui_tab": (ui_tab, 3, -28.0),
    "speed_tick": (speed_tick, 2, -29.0),
    "pause": (pause, 1, UI),
    "resume": (resume, 1, UI),
    "treaty_seal": (treaty_seal, 1, -22.0),
    "treaty_torn": (treaty_torn, 1, -21.0),
    "coin": (coin, 2, -23.0),
    "tech_complete": (tech_complete, 1, -20.0),
    "supremacy": (supremacy, 1, EVENT),
    "build_city": (build_city, 2, ORDER),
    "build_road": (build_road, 2, ORDER),
    "build_rail": (build_rail, 2, ORDER),
    "build_fleet": (build_fleet, 1, ORDER),
    "build_fleet_rail": (build_fleet_rail, 1, ORDER),
    "order_army_ancient": (order_army_ancient, 3, ORDER),
    "order_army_napoleonic": (order_army_napoleonic, 3, ORDER),
    "order_army_rail": (order_army_rail, 3, ORDER),
    "order_army_modern": (order_army_modern, 3, ORDER),
    "order_fleet_ancient": (order_fleet_ancient, 2, ORDER),
    "order_fleet_napoleonic": (order_fleet_napoleonic, 2, ORDER),
    "order_fleet_rail": (order_fleet_rail, 2, ORDER),
    "order_fleet_modern": (order_fleet_modern, 2, ORDER),
    "order_scout": (order_scout, 2, ORDER),
    "order_scout_modern": (order_scout_modern, 2, ORDER),
    "recruit_ancient": (recruit_ancient, 1, -19.0),
    "recruit_napoleonic": (recruit_napoleonic, 1, -19.0),
    "recruit_rail": (recruit_rail, 1, -19.0),
    "recruit_modern": (recruit_modern, 1, -19.0),
    "dispatch_ancient": (dispatch_ancient, 1, ORDER),
    "dispatch_napoleonic": (dispatch_napoleonic, 1, ORDER),
    "dispatch_rail": (dispatch_rail, 1, ORDER),
    "dispatch_modern": (dispatch_modern, 1, ORDER),
    "approach": (approach, 1, -18.0),
    "war_horn_ancient": (war_horn_ancient, 1, EVENT),
    "war_horn_napoleonic": (war_horn_napoleonic, 1, EVENT),
    "war_horn_rail": (war_horn_rail, 1, EVENT),
    "war_horn_modern": (war_horn_modern, 1, EVENT),
    "siege_bell_ancient": (siege_bell_ancient, 1, EVENT),
    "siege_bell_napoleonic": (siege_bell_napoleonic, 1, EVENT),
    "siege_bell_rail": (siege_bell_rail, 1, EVENT),
    "siege_bell_modern": (siege_bell_modern, 1, EVENT),
    "siege_lifted": (siege_lifted, 1, -18.0),
    "siege_lifted_napoleonic": (siege_lifted_napoleonic, 1, -18.0),
    "city_capture_ancient": (city_capture_ancient, 1, EVENT),
    "city_capture_napoleonic": (city_capture_napoleonic, 1, EVENT),
    "city_lost": (city_lost, 1, EVENT),
    "rout": (rout, 1, -18.0),
    "unrest": (unrest, 1, -18.0),
    "battle_ancient": (battle_ancient, 3, -22.0),
    "battle_napoleonic": (battle_napoleonic, 3, -22.0),
    "battle_rail": (battle_rail, 3, -22.0),
    "battle_modern": (battle_modern, 3, -22.0),
    "battle_naval_ancient": (battle_naval_ancient, 2, -22.0),
    "battle_naval_napoleonic": (battle_naval_napoleonic, 2, -22.0),
    "battle_naval_rail": (battle_naval_rail, 2, -22.0),
}

# ---- Mastering ---------------------------------------------------------------

PEAK = 0.80  # about -2 dBFS, leaving room for Vorbis overshoot


def loudness(x: np.ndarray) -> float:
    """Loudest 400 ms, K-weighted (BS.1770 momentary; the shelf is approximated)."""
    y = band(x, 38, None)
    y = y + 0.58 * band(y, 1700, None, 1)
    p = np.sum(y**2, axis=1)
    w = n_of(0.4)
    c = np.cumsum(np.concatenate([[0.0], p, np.zeros(w)]))
    return -0.691 + 10 * np.log10(max(1e-12, np.max(c[w:] - c[:-w]) / w))


def master(x: np.ndarray, lufs: float) -> np.ndarray:
    x = band(x, 38, None)
    x = x - 0.5 * band(x, None, 120, 1)  # most players listen on small speakers
    for _ in range(3):  # limiting costs a little loudness, so settle in a few passes
        x = x * 10 ** ((lufs - loudness(x)) / 20)
        knee = PEAK * 0.6
        over = np.abs(x) > knee
        x[over] = np.sign(x[over]) * (knee + (PEAK - knee) * np.tanh((np.abs(x[over]) - knee) / (PEAK - knee)))
    loud = np.max(np.abs(x), axis=1)
    last = np.nonzero(loud > np.max(loud) * 10 ** (-52 / 20))[0][-1]
    x = x[: min(len(x), last + n_of(0.03))]
    f = min(n_of(0.03), len(x) // 4)
    x[-f:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, f)))[:, None]
    return x


def render(job: tuple[str, str, int]) -> tuple[str, float, int]:
    stem, key, _ = job
    fn, _, lufs = CUES[key]
    x = master(fn(np.random.default_rng(zlib.crc32(stem.encode()))).b, lufs)
    dst = OUT / f"{stem}.ogg"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-"]
    cmd += ["-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-c:a", "libvorbis", "-q:a", "4", str(dst)]
    subprocess.run(cmd, input=x.astype("<f4").tobytes(), check=True)
    return stem, len(x) / SR, dst.stat().st_size


def main() -> None:
    want = sys.argv[1:]
    jobs = [
        (key if takes == 1 else f"{key}_{i + 1}", key, i)
        for key, (_, takes, _) in CUES.items()
        for i in range(takes)
        if not want or any(key.startswith(w) for w in want)
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    with cf.ProcessPoolExecutor(max_workers=6) as ex:
        done = list(ex.map(render, jobs))
    if not want:
        for stale in {p.stem for p in OUT.glob("*.ogg")} - {d[0] for d in done}:
            (OUT / f"{stale}.ogg").unlink()
    print(f"wrote {len(done)} files, {sum(d[1] for d in done):.0f} s, {sum(d[2] for d in done) / 1024:.0f} KB to {OUT}")


if __name__ == "__main__":
    main()
