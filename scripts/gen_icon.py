"""Generate the Natural Frontiers application icon (`assets/icon.png` and `assets/icon.ico`).

Pure standard-library Python (no Pillow dependency). Renders a 256x256
obsidian-and-brass engraved globe & compass emblem matching `src/theme.rs`, then
downsamples cleanly to build a multi-resolution Windows `.ico` (16..256 px).

Usage:
    python3 scripts/gen_icon.py
"""

from __future__ import annotations

import math
import pathlib
import struct
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "assets" / "icon.png"
OUT_ICO = ROOT / "assets" / "icon.ico"


def clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp01((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def mix(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend(dst: tuple[float, float, float, float], src: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    sr, sg, sb, sa = src
    dr, dg, db, da = dst
    out_a = sa + da * (1.0 - sa)
    if out_a <= 1e-6:
        return (0.0, 0.0, 0.0, 0.0)
    r = (sr * sa + dr * da * (1.0 - sa)) / out_a
    g = (sg * sa + dg * da * (1.0 - sa)) / out_a
    b = (sb * sa + db * da * (1.0 - sa)) / out_a
    return (r, g, b, out_a)


def sample_icon(x: float, y: float) -> tuple[float, float, float, float]:
    """Sample normalized [-1, 1]^2 icon coordinates -> linear-ish RGBA in [0, 1]."""
    r = math.hypot(x, y)
    # Rounded obsidian squircle backdrop so the icon reads crisply on both light and dark docks.
    ax, ay = abs(x), abs(y)
    corner = 0.24
    qx = max(ax - (0.92 - corner), 0.0)
    qy = max(ay - (0.92 - corner), 0.0)
    sd_box = math.hypot(qx, qy) - corner
    bg_a = 1.0 - smoothstep(-0.012, 0.012, sd_box)
    if bg_a <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    # Subtle obsidian vignette matching PANEL_BG (#0d1118)
    vig = clamp01(1.0 - 0.35 * r * r)
    col = (0.055 * vig, 0.072 * vig, 0.105 * vig, bg_a)

    # Outer brass rim on the squircle
    rim = (1.0 - smoothstep(0.0, 0.022, abs(sd_box + 0.030))) * bg_a
    col = blend(col, (0.76, 0.63, 0.39, rim * 0.65))

    # Globe sphere (radius 0.72)
    gr = 0.72
    globe_a = 1.0 - smoothstep(gr - 0.012, gr + 0.012, r)
    if globe_a > 0.0:
        nx = x / gr
        ny = y / gr
        nz_sq = max(0.0, 1.0 - nx * nx - ny * ny)
        nz = math.sqrt(nz_sq)
        # Directional light from upper-left
        ndotl = clamp01(nx * -0.45 + ny * -0.50 + nz * 0.74)
        lat = math.asin(max(-1.0, min(1.0, -ny)))
        lon = math.atan2(nx, max(nz, 1e-4))

        # Deep bathymetric ocean base
        ocean_r = mix(0.05, 0.11, ndotl)
        ocean_g = mix(0.11, 0.22, ndotl)
        ocean_b = mix(0.19, 0.34, ndotl)

        # Stylized warm parchment/terrain continents via smooth harmonic mask
        n1 = math.sin(lon * 2.1 + 0.5) * math.cos(lat * 2.2 - 0.3)
        n2 = 0.55 * math.sin(lon * 4.3 - lat * 2.7 + 1.1)
        n3 = 0.28 * math.cos(lon * 7.1 + lat * 5.2 - 0.4)
        elev = n1 + n2 + n3 - 0.12
        land = smoothstep(-0.04, 0.08, elev)
        land_r = mix(0.16, 0.36, ndotl) + 0.05 * clamp01(elev)
        land_g = mix(0.18, 0.35, ndotl) + 0.04 * clamp01(elev)
        land_b = mix(0.15, 0.26, ndotl)

        base_r = mix(ocean_r, land_r, land)
        base_g = mix(ocean_g, land_g, land)
        base_b = mix(ocean_b, land_b, land)

        # Luminous soft "influence is a fluid" washes colliding across the globe:
        # Warm brass-gold power in NW, crimson-terracotta in E, sea-cerulean in SW
        w_gold = math.exp(-((nx + 0.28) ** 2 + (ny + 0.24) ** 2) / 0.18) * (0.35 + 0.65 * land)
        w_crimson = math.exp(-((nx - 0.34) ** 2 + (ny + 0.08) ** 2) / 0.16) * (0.30 + 0.70 * land)
        w_teal = math.exp(-((nx + 0.10) ** 2 + (ny - 0.34) ** 2) / 0.17) * (0.40 + 0.60 * (1.0 - land * 0.4))

        base_r = mix(base_r, 0.92, clamp01(w_gold * 0.65))
        base_g = mix(base_g, 0.74, clamp01(w_gold * 0.65))
        base_b = mix(base_b, 0.34, clamp01(w_gold * 0.65))

        base_r = mix(base_r, 0.86, clamp01(w_crimson * 0.60))
        base_g = mix(base_g, 0.31, clamp01(w_crimson * 0.60))
        base_b = mix(base_b, 0.26, clamp01(w_crimson * 0.60))

        base_r = mix(base_r, 0.32, clamp01(w_teal * 0.55))
        base_g = mix(base_g, 0.68, clamp01(w_teal * 0.55))
        base_b = mix(base_b, 0.88, clamp01(w_teal * 0.55))

        # Subtle brass graticule lines (meridians + parallels)
        meridian = abs(math.sin(lon * 3.0))
        parallel = abs(math.sin(lat * 3.0))
        grid = max(1.0 - smoothstep(0.0, 0.045, meridian), 1.0 - smoothstep(0.0, 0.045, parallel))
        grid *= 0.22 * (0.4 + 0.6 * nz)

        # Rim atmosphere highlight
        fresnel = (1.0 - nz) ** 2.4
        base_r = clamp01(mix(base_r, 0.90, grid) + fresnel * 0.16)
        base_g = clamp01(mix(base_g, 0.76, grid) + fresnel * 0.18)
        base_b = clamp01(mix(base_b, 0.46, grid) + fresnel * 0.24)

        col = blend(col, (base_r, base_g, base_b, globe_a))

    # Crisp engraved brass equatorial bezel ring around the globe
    ring = 1.0 - smoothstep(0.0, 0.024, abs(r - gr))
    col = blend(col, (0.87, 0.73, 0.46, ring * 0.95))

    # Four subtle compass cardinal ticks outside the globe bezel
    ang = math.atan2(y, x)
    cardinal = min(abs(math.sin(ang * 2.0)), 1.0)
    tick_band = smoothstep(gr + 0.01, gr + 0.03, r) * (1.0 - smoothstep(gr + 0.09, gr + 0.11, r))
    tick = (1.0 - smoothstep(0.0, 0.065, cardinal)) * tick_band
    col = blend(col, (0.95, 0.84, 0.54, tick * 0.92))

    # Small compass star at the center of the globe
    star_r = 0.18
    if r < star_r + 0.05:
        d_cross = min(
            abs(x) * 2.8 + abs(y) * 0.42,
            abs(y) * 2.8 + abs(x) * 0.42,
        )
        star = 1.0 - smoothstep(star_r * 0.36, star_r * 0.44, d_cross)
        # Subtle shadow behind compass star for legibility
        shadow = 1.0 - smoothstep(star_r * 0.42, star_r * 0.62, d_cross)
        col = blend(col, (0.04, 0.05, 0.08, shadow * 0.45))
        col = blend(col, (0.96, 0.85, 0.55, star * 0.95))

    return col


def render_rgba(size: int, supersample: int = 2) -> bytearray:
    buf = bytearray(size * size * 4)
    inv_ss = 1.0 / (supersample * supersample)
    for py in range(size):
        for px in range(size):
            ar = ag = ab = aa = 0.0
            for sy in range(supersample):
                for sx in range(supersample):
                    fx = ((px + (sx + 0.5) / supersample) / size) * 2.0 - 1.0
                    fy = ((py + (sy + 0.5) / supersample) / size) * 2.0 - 1.0
                    r, g, b, a = sample_icon(fx, fy)
                    ar += r * a
                    ag += g * a
                    ab += b * a
                    aa += a
            aa *= inv_ss
            if aa > 1e-6:
                r = clamp01((ar * inv_ss) / aa)
                g = clamp01((ag * inv_ss) / aa)
                b = clamp01((ab * inv_ss) / aa)
            else:
                r = g = b = 0.0
            idx = (py * size + px) * 4
            buf[idx] = int(round(r * 255))
            buf[idx + 1] = int(round(g * 255))
            buf[idx + 2] = int(round(b * 255))
            buf[idx + 3] = int(round(clamp01(aa) * 255))
    return buf


def encode_png(width: int, height: int, rgba: bytes | bytearray) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(rgba[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def encode_ico(png_entries: list[tuple[int, bytes]]) -> bytes:
    """Pack PNG-compressed frames into a standard multi-size Windows `.ico`."""
    header = struct.pack("<HHH", 0, 1, len(png_entries))
    offset = 6 + 16 * len(png_entries)
    dir_entries = bytearray()
    payload = bytearray()
    for size, data in png_entries:
        w = 0 if size >= 256 else size
        h = 0 if size >= 256 else size
        dir_entries.extend(struct.pack("<BBBBHHII", w, h, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)
    return header + bytes(dir_entries) + bytes(payload)


def main() -> None:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    sizes = [16, 32, 48, 64, 128, 256]
    entries: list[tuple[int, bytes]] = []
    for sz in sizes:
        ss = 3 if sz <= 64 else 2
        rgba = render_rgba(sz, supersample=ss)
        png_bytes = encode_png(sz, sz, rgba)
        entries.append((sz, png_bytes))
        if sz == 256:
            OUT_PNG.write_bytes(png_bytes)
    OUT_ICO.write_bytes(encode_ico(entries))
    print(f"wrote {OUT_PNG} ({OUT_PNG.stat().st_size} B) and {OUT_ICO} ({OUT_ICO.stat().st_size} B)")


if __name__ == "__main__":
    main()
