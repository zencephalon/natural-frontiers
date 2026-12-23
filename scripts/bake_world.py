#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "h3>=4.0",
#   "numpy>=1.26",
#   "pillow>=10.0",
#   "pyshp>=2.3",
#   "requests>=2.31",
#   "shapely>=2.0",
# ]
# ///
"""
Bake real Earth GIS data (NOAA ETOPO 2022 + Natural Earth) into compact binary
files for Natural Frontiers (`data/world.bin` and `data/overlays.bin`).

Purely physical features drive the simulation; political borders and city names
are stored separately as toggleable reference overlays.
"""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import h3
import numpy as np
import requests
import shapefile
from PIL import Image
from shapely.geometry import LineString, Point, shape
from shapely.prepared import prep
from shapely.strtree import STRtree

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_WORLD = ROOT / "data" / "world.bin"
OUT_OVERLAYS = ROOT / "data" / "overlays.bin"

H3_RES = 3

# Public domain / CC0 datasets
DATASETS = {
    "ne_50m_land.zip": "https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.zip",
    "ne_50m_coastline.zip": "https://naciscdn.org/naturalearth/50m/physical/ne_50m_coastline.zip",
    "ne_50m_lakes.zip": "https://naciscdn.org/naturalearth/50m/physical/ne_50m_lakes.zip",
    "ne_10m_rivers.zip": "https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip",
    "ne_50m_borders.zip": "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_boundary_lines_land.zip",
    "ne_50m_places.zip": "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_populated_places_simple.zip",
    "NE1_50M_SR.zip": "https://naciscdn.org/naturalearth/50m/raster/NE1_50M_SR.zip",
    "ETOPO_2022_60s.tif": (
        "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/"
        "60s_surface_elev_gtif/ETOPO_2022_v1_60s_N90W180_surface.tif"
    ),
}

# Cell flags
FLAG_LAND = 1 << 0
FLAG_COASTAL = 1 << 1
FLAG_SHALLOW = 1 << 2
FLAG_LAKE = 1 << 3
FLAG_ARID = 1 << 4
FLAG_ICE = 1 << 5

# Biome IDs
BIOME_DEEP_OCEAN = 0
BIOME_SHALLOW_SEA = 1
BIOME_LAKE = 2
BIOME_FERTILE = 3
BIOME_TEMPERATE = 4
BIOME_STEPPE = 5
BIOME_DESERT = 6
BIOME_MOUNTAIN = 7
BIOME_TUNDRA_ICE = 8

# Edge kinds
EDGE_LAND = 0
EDGE_RIVER_DOWN = 1
EDGE_RIVER_UP = 2
EDGE_COASTAL_SEA = 3
EDGE_OPEN_OCEAN = 4
EDGE_EMBARK = 5
EDGE_DISEMBARK = 6
EDGE_STRAIT_WATER = 7
EDGE_CANAL_SUEZ = 8
EDGE_CANAL_PANAMA = 9
EDGE_STRAIT_FERRY = 10

EDGE_FLAG_ICE_SEA = 1 << 0

# Strategic waterways that are narrower than a 60 km H3 res-3 cell.
# Ensuring explicit naval connectivity across these throats preserves
# Earth's real maritime topology (Mediterranean, Black Sea, Baltic, Red Sea,
# Persian Gulf, Malacca, Suez, Panama) at global hex scale.
# Format: (name, (lat1, lon1), (lat2, lon2), edge_kind)
STRATEGIC_WATERWAYS = [
    # Gibraltar: Atlantic <-> Alboran / Mediterranean
    ("Gibraltar", (35.95, -6.35), (36.15, -4.55), EDGE_STRAIT_WATER),
    # Bosporus & Dardanelles: Aegean <-> Marmara <-> Black Sea
    ("Dardanelles", (39.75, 25.55), (40.65, 27.65), EDGE_STRAIT_WATER),
    ("Bosporus", (40.65, 27.65), (41.75, 29.65), EDGE_STRAIT_WATER),
    # Kerch Strait: Black Sea <-> Sea of Azov
    ("Kerch", (44.65, 36.45), (46.05, 36.75), EDGE_STRAIT_WATER),
    # Messina: Tyrrhenian <-> Ionian
    ("Messina", (38.55, 15.45), (37.55, 15.85), EDGE_STRAIT_WATER),
    # Danish Straits: Kattegat <-> Western Baltic
    ("Danish Straits", (56.45, 11.15), (54.75, 12.25), EDGE_STRAIT_WATER),
    # English Channel / Dover
    ("Dover", (50.45, 0.35), (51.55, 2.25), EDGE_STRAIT_WATER),
    # Bab-el-Mandeb: Red Sea <-> Gulf of Aden
    ("Bab-el-Mandeb", (13.65, 42.65), (12.15, 44.35), EDGE_STRAIT_WATER),
    # Strait of Hormuz: Persian Gulf <-> Gulf of Oman
    ("Hormuz", (26.65, 55.15), (25.55, 57.65), EDGE_STRAIT_WATER),
    # Strait of Malacca: Andaman Sea <-> Singapore <-> South China Sea
    ("Malacca North", (3.65, 99.65), (1.35, 102.75), EDGE_STRAIT_WATER),
    ("Singapore", (1.35, 102.75), (1.65, 104.85), EDGE_STRAIT_WATER),
    # Sunda Strait: Indian Ocean <-> Java Sea
    ("Sunda", (-6.65, 104.75), (-5.35, 106.45), EDGE_STRAIT_WATER),
    # Korea / Tsushima Strait
    ("Tsushima", (33.55, 128.45), (35.55, 130.45), EDGE_STRAIT_WATER),
    # Tsugaru Strait: Sea of Japan <-> Pacific
    ("Tsugaru", (41.35, 139.65), (41.55, 141.75), EDGE_STRAIT_WATER),
    # Taiwan Strait
    ("Taiwan Strait", (23.25, 118.45), (25.65, 120.65), EDGE_STRAIT_WATER),
    # Tartary / La Perouse
    ("La Perouse", (45.75, 141.15), (45.75, 143.35), EDGE_STRAIT_WATER),
    # Strait of Magellan
    ("Magellan", (-52.85, -74.35), (-52.45, -68.25), EDGE_STRAIT_WATER),
    # Suez Canal (open in Rail 1869+ and Modern eras): Eastern Med <-> Northern Red Sea
    ("Suez Canal", (32.05, 32.35), (27.35, 34.15), EDGE_CANAL_SUEZ),
    # Panama Canal (open in Modern 1914+ era): Caribbean <-> Gulf of Panama
    ("Panama Canal", (10.15, -79.85), (8.15, -79.35), EDGE_CANAL_PANAMA),
]

# Short strategic ferry/strait land-to-land crossings
STRATEGIC_FERRIES = [
    ("Gibraltar Crossing", (36.55, -5.45), (35.35, -5.45)),
    ("Bosporus Crossing", (41.25, 28.55), (40.85, 29.75)),
    ("Dardanelles Crossing", (40.55, 26.25), (39.65, 26.85)),
    ("Dover Crossing", (51.35, 0.95), (50.65, 2.15)),
    ("Messina Crossing", (37.85, 14.85), (38.35, 16.25)),
    ("Oresund Crossing", (55.65, 11.95), (55.75, 13.65)),
    ("Bab-el-Mandeb Crossing", (13.35, 43.55), (11.85, 42.65)),
    ("Malacca Crossing", (2.85, 102.05), (1.15, 101.05)),
    ("Sunda Crossing", (-5.25, 105.15), (-6.55, 106.35)),
    ("Tsushima Crossing", (35.25, 128.95), (33.55, 130.45)),
    ("Tsugaru Crossing", (40.85, 140.75), (42.05, 140.75)),
]

# Curated strategic reference landmarks (shown only when Labels toggle is ON)
CURATED_CITIES = [
    ("Paris", 48.8566, 2.3522, 5),
    ("London", 51.5074, -0.1278, 5),
    ("Madrid", 40.4168, -3.7038, 4),
    ("Rome", 41.9028, 12.4964, 5),
    ("Milan", 45.4642, 9.1900, 4),
    ("Vienna", 48.2082, 16.3738, 5),
    ("Berlin", 52.5200, 13.4050, 5),
    ("Warsaw", 52.2297, 21.0122, 4),
    ("Kyiv", 50.4501, 30.5234, 4),
    ("Moscow", 55.7558, 37.6173, 5),
    ("St. Petersburg", 59.9343, 30.3351, 4),
    ("Istanbul", 41.0082, 28.9784, 5),
    ("Athens", 37.9838, 23.7275, 4),
    ("Gibraltar", 36.1408, -5.3536, 4),
    ("Cairo", 30.0444, 31.2357, 5),
    ("Alexandria", 31.2001, 29.9187, 4),
    ("Baghdad", 33.3152, 44.3661, 5),
    ("Tehran", 35.6892, 51.3890, 5),
    ("Riyadh", 24.7136, 46.6753, 4),
    ("Aden", 12.7855, 45.0187, 4),
    ("Hormuz", 27.06, 56.45, 4),
    ("Kabul", 34.5553, 69.2075, 4),
    ("Samarkand", 39.6542, 66.9597, 4),
    ("Delhi", 28.6139, 77.2090, 5),
    ("Mumbai", 19.0760, 72.8777, 5),
    ("Kolkata", 22.5726, 88.3639, 4),
    ("Dhaka", 23.8103, 90.4125, 4),
    ("Singapore", 1.3521, 103.8198, 5),
    ("Bangkok", 13.7563, 100.5018, 4),
    ("Hanoi", 21.0285, 105.8542, 4),
    ("Jakarta", -6.2088, 106.8456, 5),
    ("Beijing", 39.9042, 116.4074, 5),
    ("Shanghai", 31.2304, 121.4737, 5),
    ("Chongqing", 29.5630, 106.5516, 4),
    ("Guangzhou", 23.1291, 113.2644, 4),
    ("Taipei", 25.0330, 121.5654, 4),
    ("Seoul", 37.5665, 126.9780, 5),
    ("Tokyo", 35.6762, 139.6503, 5),
    ("Vladivostok", 43.1155, 131.8855, 4),
    ("Sydney", -33.8688, 151.2093, 5),
    ("Lagos", 6.5244, 3.3792, 5),
    ("Kinshasa", -4.4419, 15.2663, 4),
    ("Addis Ababa", 9.0320, 38.7469, 4),
    ("Nairobi", -1.2921, 36.8219, 4),
    ("Cape Town", -33.9249, 18.4241, 5),
    ("Algiers", 36.7538, 3.0588, 4),
    ("New York", 40.7128, -74.0060, 5),
    ("New Orleans", 29.9511, -90.0715, 5),
    ("Chicago", 41.8781, -87.6298, 4),
    ("San Francisco", 37.7749, -122.4194, 5),
    ("Mexico City", 19.4326, -99.1332, 5),
    ("Panama City", 8.9824, -79.5199, 5),
    ("Havana", 23.1136, -82.3666, 4),
    ("Bogota", 4.7110, -74.0721, 4),
    ("Lima", -12.0464, -77.0428, 4),
    ("Rio de Janeiro", -22.9068, -43.1729, 5),
    ("Buenos Aires", -34.6037, -58.3816, 5),
    ("Santiago", -33.4489, -70.6693, 4),
]


def download_datasets() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in DATASETS.items():
        dst = RAW_DIR / filename
        if dst.exists() and dst.stat().st_size > 1000:
            print(f"[cached] {filename} ({dst.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"[download] {filename} <- {url}")
        tmp = dst.with_suffix(dst.suffix + ".part")
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            got = 0
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        got += len(chunk)
                        if total > 5_000_000:
                            pct = 100.0 * got / total
                            print(f"  {got / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)", end="\r", flush=True)
            if total > 5_000_000:
                print()
        tmp.replace(dst)

    # Extract zips
    for name in DATASETS:
        if not name.endswith(".zip"):
            continue
        extract_dir = RAW_DIR / name[:-4]
        if extract_dir.exists() and any(extract_dir.iterdir()):
            continue
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"[extract] {name}")
        with zipfile.ZipFile(RAW_DIR / name, "r") as zf:
            zf.extractall(extract_dir)


def prepare_elevation_grid() -> tuple[np.ndarray, int, int]:
    """Downsample ETOPO 2022 60s GeoTIFF to 7200x3600 (3 arc-min ~5.5 km) float32 grid."""
    w, h = 7200, 3600
    cache = RAW_DIR / f"etopo_{w}x{h}.f32"
    if not cache.exists():
        tif = RAW_DIR / "ETOPO_2022_60s.tif"
        gdal = shutil.which("gdal_translate")
        if not gdal:
            cand = "/Applications/Postgres.app/Contents/Versions/latest/bin/gdal_translate"
            if os.path.exists(cand):
                gdal = cand
        if not gdal:
            raise RuntimeError("gdal_translate not found; needed to resample ETOPO GeoTIFF")
        print(f"[resample] ETOPO 2022 -> {w}x{h} float32 via gdal_translate...")
        tmp = RAW_DIR / f"etopo_{w}x{h}.tmp"
        subprocess.run(
            [
                gdal,
                "-of", "ENVI",
                "-ot", "Float32",
                "-outsize", str(w), str(h),
                "-r", "average",
                str(tif),
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(cache)
        hdr = tmp.with_suffix(".hdr")
        if hdr.exists():
            hdr.unlink()
    grid = np.fromfile(cache, dtype=np.float32).reshape((h, w))
    return grid, w, h


def load_vegetation_rgb() -> tuple[np.ndarray, int, int]:
    """Load Natural Earth NE1_50M_SR physical color raster downsampled to 3600x1800 RGB."""
    tif_dir = RAW_DIR / "NE1_50M_SR"
    tifs = list(tif_dir.rglob("*.tif"))
    if not tifs:
        raise FileNotFoundError(f"No .tif found in {tif_dir}")
    img = Image.open(tifs[0]).convert("RGB")
    w, h = 3600, 1800
    img = img.resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    return arr, w, h


def sample_raster(grid: np.ndarray, lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    h, w = grid.shape[0], grid.shape[1]
    u = ((lons_deg + 180.0) / 360.0) * w
    v = ((90.0 - lats_deg) / 180.0) * h
    ix = np.clip(np.floor(u).astype(np.int32), 0, w - 1)
    iy = np.clip(np.floor(v).astype(np.int32), 0, h - 1)
    return grid[iy, ix]


def load_shapefile_geoms(folder: str):
    shp_dir = RAW_DIR / folder
    shps = list(shp_dir.rglob("*.shp"))
    if not shps:
        raise FileNotFoundError(f"No .shp in {shp_dir}")
    sf = shapefile.Reader(str(shps[0]))
    fields = [f[0] for f in sf.fields[1:]]
    out = []
    for sr in sf.iterShapeRecords():
        geom = shape(sr.shape.__geo_interface__)
        rec = dict(zip(fields, sr.record))
        out.append((geom, rec))
    return out


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat * 0.5) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def all_h3_res3_cells() -> list[str]:
    cells: list[str] = []
    for base in sorted(h3.get_res0_cells()):
        cells.extend(sorted(h3.cell_to_children(base, H3_RES)))
    return cells


def find_nearest_matching_cell(
    lat_deg: float,
    lon_deg: float,
    cell_to_idx: dict[str, int],
    is_land: np.ndarray,
    want_land: bool,
    max_ring: int = 3,
) -> int | None:
    seed = h3.latlng_to_cell(lat_deg, lon_deg, H3_RES)
    for k in range(max_ring + 1):
        candidates = h3.grid_ring(seed, k) if k > 0 else [seed]
        best_idx = None
        best_d = 1e9
        for c in candidates:
            idx = cell_to_idx.get(c)
            if idx is None:
                continue
            if bool(is_land[idx]) != want_land:
                continue
            clat, clon = h3.cell_to_latlng(c)
            d = haversine_km(
                math.radians(lat_deg),
                math.radians(lon_deg),
                math.radians(clat),
                math.radians(clon),
            )
            if d < best_d:
                best_d = d
                best_idx = idx
        if best_idx is not None:
            return best_idx
    return None


def bake() -> None:
    download_datasets()
    elev_grid, ew, eh = prepare_elevation_grid()
    veg_rgb, vw, vh = load_vegetation_rgb()

    print("[h3] Generating H3 res-3 global cells...")
    cells = all_h3_res3_cells()
    n_cells = len(cells)
    print(f"[h3] {n_cells} cells")
    cell_to_idx = {c: i for i, c in enumerate(cells)}

    lats_deg = np.empty(n_cells, dtype=np.float64)
    lons_deg = np.empty(n_cells, dtype=np.float64)
    h3_u64 = np.empty(n_cells, dtype=np.uint64)
    for i, c in enumerate(cells):
        lat, lon = h3.cell_to_latlng(c)
        lats_deg[i] = lat
        lons_deg[i] = lon
        h3_u64[i] = int(c, 16)

    # Sample elevation & intra-cell ruggedness using center + 6 boundary vertices + 6 midpoints
    print("[elev] Sampling elevation and relief ruggedness...")
    elev_mean = np.empty(n_cells, dtype=np.float32)
    rugged_m = np.empty(n_cells, dtype=np.float32)
    sample_lats = []
    sample_lons = []
    counts = np.empty(n_cells, dtype=np.int32)
    for i, c in enumerate(cells):
        clat, clon = lats_deg[i], lons_deg[i]
        bdy = h3.cell_to_boundary(c)
        pts = [(clat, clon)]
        for blat, blon in bdy:
            pts.append((blat, blon))
            # midpoint handling antimeridian
            dlon = ((blon - clon + 180.0) % 360.0) - 180.0
            mlon = ((clon + 0.5 * dlon + 180.0) % 360.0) - 180.0
            pts.append((0.5 * (clat + blat), mlon))
        counts[i] = len(pts)
        for p_lat, p_lon in pts:
            sample_lats.append(p_lat)
            sample_lons.append(p_lon)

    all_s = sample_raster(elev_grid, np.array(sample_lats), np.array(sample_lons))
    pos = 0
    for i in range(n_cells):
        k = counts[i]
        vals = all_s[pos : pos + k]
        pos += k
        elev_mean[i] = float(np.mean(vals))
        rugged_m[i] = float(np.std(vals))

    # Load Natural Earth land & lakes polygons
    print("[land] Classifying land, ocean, and major lakes...")
    land_geoms = [g for g, _ in load_shapefile_geoms("ne_50m_land")]
    lake_geoms = [g for g, r in load_shapefile_geoms("ne_50m_lakes") if r.get("scalerank", 9) <= 4]
    land_tree = STRtree(land_geoms)
    lake_tree = STRtree(lake_geoms)

    is_land = np.zeros(n_cells, dtype=bool)
    is_lake = np.zeros(n_cells, dtype=bool)
    for i in range(n_cells):
        pt = Point(lons_deg[i], lats_deg[i])
        # Check lakes first (Great Lakes, Caspian, Victoria, Baikal, Tanganyika, etc.)
        in_lake = False
        for idx in lake_tree.query(pt):
            if lake_geoms[idx].contains(pt):
                in_lake = True
                break
        if in_lake:
            is_lake[i] = True
            is_land[i] = False
            continue
        in_land = False
        for idx in land_tree.query(pt):
            if land_geoms[idx].contains(pt):
                in_land = True
                break
        if in_land:
            is_land[i] = True
        elif elev_mean[i] > 5.0:
            is_land[i] = True

    # Sample physical vegetation/desert/ice color from NE1_50M_SR
    print("[arability] Computing physical arability and biomes from relief + NE1_50M_SR...")
    rgb = sample_raster(veg_rgb, lats_deg, lons_deg).astype(np.float32) / 255.0
    r_ch, g_ch, b_ch = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    # In NE1_50M_SR:
    # - Lush green vegetation has g > r and g > b
    # - Deserts (Sahara, Arabia, Gobi, Outback) are pale warm tan: high r & g, lower b, r >= g
    # - Ice/snow (Greenland, Antarctica, high Himalayas) are bright neutral white: r,g,b > 0.86
    greenness = np.clip((g_ch - 0.5 * (r_ch + b_ch)) * 5.0 + 0.35, 0.0, 1.0)
    brightness = (r_ch + g_ch + b_ch) / 3.0
    warmth = r_ch - b_ch

    # Process navigable rivers from Natural Earth 10m
    print("[rivers] Extracting navigable river arteries onto H3 cells & edges...")
    river_records = load_shapefile_geoms("ne_10m_rivers")
    cell_river_rank = np.zeros(n_cells, dtype=np.uint8)
    # Pair of adjacent cell indices -> max river rank along that shared river line
    river_edge_rank: dict[tuple[int, int], int] = {}

    for geom, rec in river_records:
        sr = rec.get("scalerank", 10)
        if sr is None or sr > 7:
            continue
        # Map scalerank 1..7 -> river_rank 5..1 (higher = major navigable artery)
        rank = max(1, min(5, 6 - int(sr * 0.72)))
        lines = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        for line in lines:
            if not isinstance(line, LineString) or line.length < 0.15:
                continue
            # Sample points every ~0.2 deg along the river
            steps = max(2, int(line.length / 0.20) + 1)
            prev_idx = None
            for s in range(steps):
                pt = line.interpolate(s / (steps - 1), normalized=True)
                c = h3.latlng_to_cell(pt.y, pt.x, H3_RES)
                idx = cell_to_idx.get(c)
                if idx is None:
                    continue
                if rank > cell_river_rank[idx]:
                    cell_river_rank[idx] = rank
                if prev_idx is not None and prev_idx != idx:
                    # Only record river edge if cells are direct neighbors
                    if h3.are_neighbor_cells(cells[prev_idx], cells[idx]):
                        key = (min(prev_idx, idx), max(prev_idx, idx))
                        if rank > river_edge_rank.get(key, 0):
                            river_edge_rank[key] = rank
                prev_idx = idx

    # Compute neighbor sets first so we know coastal flags
    neighbors_list: list[list[int]] = [[] for _ in range(n_cells)]
    for i, c in enumerate(cells):
        for nb in h3.grid_ring(c, 1):
            j = cell_to_idx.get(nb)
            if j is not None and j != i:
                neighbors_list[i].append(j)

    flags = np.zeros(n_cells, dtype=np.uint8)
    biome = np.zeros(n_cells, dtype=np.uint8)
    arability = np.zeros(n_cells, dtype=np.float32)

    for i in range(n_cells):
        lat = lats_deg[i]
        abs_lat = abs(lat)
        el = float(elev_mean[i])
        rug = float(rugged_m[i])
        land = bool(is_land[i])
        lake = bool(is_lake[i])
        has_water_nb = any(not is_land[j] for j in neighbors_list[i])
        has_land_nb = any(is_land[j] for j in neighbors_list[i])

        f = 0
        if land:
            f |= FLAG_LAND
            if has_water_nb:
                f |= FLAG_COASTAL
        else:
            if lake:
                f |= FLAG_LAKE | FLAG_SHALLOW | FLAG_COASTAL
            else:
                if has_land_nb:
                    f |= FLAG_COASTAL | FLAG_SHALLOW
                elif el > -250.0:
                    f |= FLAG_SHALLOW
                # High Arctic / Antarctic sea ice
                if lat > 73.5 or lat < -64.5:
                    f |= FLAG_ICE

        if not land:
            if lake:
                biome[i] = BIOME_LAKE
            elif f & FLAG_SHALLOW:
                biome[i] = BIOME_SHALLOW_SEA
            else:
                biome[i] = BIOME_DEEP_OCEAN
            arability[i] = 0.0
            flags[i] = f
            continue

        # Land classification
        is_ice_sheet = (
            abs_lat > 70.0
            or (lat < -60.0)
            or (brightness[i] > 0.87 and warmth[i] < 0.04 and (abs_lat > 58.0 or el > 3200.0))
        )
        is_desert = (
            not is_ice_sheet
            and (
                (r_ch[i] > 0.72 and g_ch[i] > 0.65 and warmth[i] > 0.07 and g_ch[i] <= r_ch[i] + 0.02)
                or (warmth[i] > 0.13 and r_ch[i] > 0.66 and g_ch[i] < r_ch[i])
            )
            and abs_lat < 50.0
        )

        if is_ice_sheet:
            f |= FLAG_ICE
        if is_desert and cell_river_rank[i] < 4:
            f |= FLAG_ARID

        # Physical arability (0..1): rewards moderate climate, low relief, vegetation, rivers, coasts
        lat_factor = math.exp(-((abs_lat - 32.0) / 26.0) ** 2)
        if abs_lat > 60.0:
            lat_factor *= max(0.0, (70.0 - abs_lat) / 10.0)
        elev_factor = 1.0 if el < 600.0 else max(0.0, 1.0 - (el - 600.0) / 2800.0)
        rug_factor = max(0.05, 1.0 - rug / 650.0)
        veg_factor = float(np.clip(greenness[i] * 1.15, 0.05, 1.0))
        if is_desert:
            veg_factor = 0.05
        if is_ice_sheet:
            veg_factor = 0.0

        # River valley fertility boost (Nile, Tigris-Euphrates, Indus, Ganges, Yangtze, Yellow, Mississippi)
        river_boost = 0.0
        if cell_river_rank[i] > 0 and not is_ice_sheet:
            river_boost = 0.12 * cell_river_rank[i] * elev_factor * max(0.25, lat_factor)

        coast_boost = 0.08 if (f & FLAG_COASTAL) and not is_ice_sheet and not is_desert else 0.0

        arab = float(np.clip(lat_factor * elev_factor * rug_factor * veg_factor + river_boost + coast_boost, 0.0, 1.0))
        if is_ice_sheet:
            arab = 0.0
        arability[i] = arab

        if is_ice_sheet:
            biome[i] = BIOME_TUNDRA_ICE
        elif el > 1900.0 or rug > 380.0:
            biome[i] = BIOME_MOUNTAIN
        elif is_desert and cell_river_rank[i] < 4:
            biome[i] = BIOME_DESERT
        elif arab > 0.56:
            biome[i] = BIOME_FERTILE
        elif arab > 0.30:
            biome[i] = BIOME_TEMPERATE
        else:
            biome[i] = BIOME_STEPPE

        flags[i] = f

    # Build directed edges with pass-aware elevation crest sampling
    print("[edges] Building directed terrain graph with pass-aware mountain profiles...")
    # Map (u, v) -> (distance_km, climb_m, edge_kind, river_rank, edge_flags)
    edges_by_src: list[dict[int, tuple[float, float, int, int, int]]] = [dict() for _ in range(n_cells)]

    # Precompute 3 parallel tracks across each land-land edge to detect narrow mountain passes
    # Track offsets perpendicular to edge: -0.22, 0.0, +0.22 of edge length
    # Taking min over tracks of max elevation along each track finds valleys & passes automatically!
    t_vals = np.linspace(0.15, 0.85, 7)

    # Batch land-land edges for fast numpy raster sampling
    land_pairs: list[tuple[int, int]] = []
    for u in range(n_cells):
        for v in neighbors_list[u]:
            if u < v and is_land[u] and is_land[v]:
                land_pairs.append((u, v))

    print(f"[edges] Profiling {len(land_pairs)} land-land corridors across 3 parallel pass tracks...")
    n_lp = len(land_pairs)
    pass_crest = np.zeros(n_lp, dtype=np.float32)
    if n_lp > 0:
        u_arr = np.array([p[0] for p in land_pairs], dtype=np.int32)
        v_arr = np.array([p[1] for p in land_pairs], dtype=np.int32)
        lat1 = lats_deg[u_arr]
        lon1 = lons_deg[u_arr]
        lat2 = lats_deg[v_arr]
        lon2 = lons_deg[v_arr]
        dlat = lat2 - lat1
        dlon = ((lon2 - lon1 + 180.0) % 360.0) - 180.0
        cos_lat = np.maximum(0.15, np.cos(np.radians(0.5 * (lat1 + lat2))))
        # Perpendicular vector in deg
        plat = -dlon * cos_lat
        plon = dlat / cos_lat

        track_maxes = []
        for off in (-0.22, 0.0, 0.22):
            cur_max = np.full(n_lp, -1e9, dtype=np.float32)
            for t in t_vals:
                slat = np.clip(lat1 + dlat * t + plat * off, -89.9, 89.9)
                slon = ((lon1 + dlon * t + plon * off + 180.0) % 360.0) - 180.0
                vals = sample_raster(elev_grid, slat, slon)
                cur_max = np.maximum(cur_max, vals)
            track_maxes.append(cur_max)
        # The best pass across the cell border is the lowest of the 3 parallel track crests
        pass_crest = np.minimum(track_maxes[0], np.minimum(track_maxes[1], track_maxes[2]))

    pair_crest: dict[tuple[int, int], float] = {}
    for idx_p, (u, v) in enumerate(land_pairs):
        pair_crest[(u, v)] = float(pass_crest[idx_p])

    for u in range(n_cells):
        lat_u = math.radians(lats_deg[u])
        lon_u = math.radians(lons_deg[u])
        land_u = bool(is_land[u])
        el_u = float(elev_mean[u])
        for v in neighbors_list[u]:
            lat_v = math.radians(lats_deg[v])
            lon_v = math.radians(lons_deg[v])
            land_v = bool(is_land[v])
            el_v = float(elev_mean[v])
            dist = haversine_km(lat_u, lon_u, lat_v, lon_v)

            eflags = 0
            if (flags[u] & FLAG_ICE) or (flags[v] & FLAG_ICE):
                if not land_u or not land_v:
                    eflags |= EDGE_FLAG_ICE_SEA

            if land_u and land_v:
                key = (min(u, v), max(u, v))
                crest = pair_crest.get(key, max(el_u, el_v))
                # Effective climb = ascending to the lowest pass crest + mild ruggedness penalty
                climb = max(0.0, crest - el_u) + 0.25 * max(0.0, crest - el_v)
                climb += 0.25 * (float(rugged_m[u]) + float(rugged_m[v]))
                rrank = river_edge_rank.get(key, 0)
                if rrank > 0:
                    # River direction: downstream if elevation drops (or gentle flat river)
                    if el_u >= el_v - 5.0:
                        ekind = EDGE_RIVER_DOWN
                    else:
                        ekind = EDGE_RIVER_UP
                    # River valleys cut straight through rugged terrain
                    climb *= 0.22
                else:
                    ekind = EDGE_LAND
                edges_by_src[u][v] = (dist, climb, ekind, rrank, eflags)
            elif (not land_u) and (not land_v):
                shallow = bool((flags[u] & FLAG_SHALLOW) or (flags[v] & FLAG_SHALLOW))
                ekind = EDGE_COASTAL_SEA if shallow else EDGE_OPEN_OCEAN
                edges_by_src[u][v] = (dist, 0.0, ekind, 0, eflags)
            elif land_u and (not land_v):
                edges_by_src[u][v] = (dist, max(0.0, float(rugged_m[u]) * 0.2), EDGE_EMBARK, 0, eflags)
            else:
                edges_by_src[u][v] = (dist, max(0.0, float(rugged_m[v]) * 0.2), EDGE_DISEMBARK, 0, eflags)

    # Inject strategic maritime straits, canals, and short ferries
    print("[straits] Injecting sub-hex strategic waterways & crossings...")
    for name, (la1, lo1), (la2, lo2), ekind in STRATEGIC_WATERWAYS:
        u = find_nearest_matching_cell(la1, lo1, cell_to_idx, is_land, want_land=False, max_ring=3)
        v = find_nearest_matching_cell(la2, lo2, cell_to_idx, is_land, want_land=False, max_ring=3)
        if u is None or v is None or u == v:
            print(f"  [warn] could not link waterway {name}")
            continue
        dist = haversine_km(
            math.radians(lats_deg[u]), math.radians(lons_deg[u]),
            math.radians(lats_deg[v]), math.radians(lons_deg[v]),
        )
        edges_by_src[u][v] = (dist, 0.0, ekind, 0, 0)
        edges_by_src[v][u] = (dist, 0.0, ekind, 0, 0)

    for name, (la1, lo1), (la2, lo2) in STRATEGIC_FERRIES:
        u = find_nearest_matching_cell(la1, lo1, cell_to_idx, is_land, want_land=True, max_ring=3)
        v = find_nearest_matching_cell(la2, lo2, cell_to_idx, is_land, want_land=True, max_ring=3)
        if u is None or v is None or u == v:
            print(f"  [warn] could not link ferry {name}")
            continue
        dist = haversine_km(
            math.radians(lats_deg[u]), math.radians(lons_deg[u]),
            math.radians(lats_deg[v]), math.radians(lons_deg[v]),
        )
        # Only add if not already direct land neighbors
        if v not in edges_by_src[u]:
            edges_by_src[u][v] = (dist, 0.0, EDGE_STRAIT_FERRY, 0, 0)
            edges_by_src[v][u] = (dist, 0.0, EDGE_STRAIT_FERRY, 0, 0)

    # Flatten CSR edges
    offsets = np.zeros(n_cells + 1, dtype=np.uint32)
    flat_edges: list[tuple[int, float, float, int, int, int]] = []
    for u in range(n_cells):
        offsets[u] = len(flat_edges)
        for v, (dist, climb, ekind, rrank, eflags) in sorted(edges_by_src[u].items()):
            flat_edges.append((v, dist, climb, ekind, rrank, eflags))
    offsets[n_cells] = len(flat_edges)
    n_edges = len(flat_edges)

    print(f"[write] Writing {OUT_WORLD} ({n_cells} cells, {n_edges} directed edges)...")
    OUT_WORLD.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_WORLD, "wb") as f:
        f.write(b"NFRW0001")
        f.write(struct.pack("<II", n_cells, n_edges))
        for i in range(n_cells):
            f.write(
                struct.pack(
                    "<QfffffBBBB",
                    int(h3_u64[i]),
                    float(math.radians(lats_deg[i])),
                    float(math.radians(lons_deg[i])),
                    float(elev_mean[i]),
                    float(rugged_m[i]),
                    float(arability[i]),
                    int(flags[i]),
                    int(cell_river_rank[i]),
                    int(biome[i]),
                    0,
                )
            )
        f.write(offsets.tobytes())
        for v, dist, climb, ekind, rrank, eflags in flat_edges:
            f.write(struct.pack("<IffBBBB", v, dist, climb, ekind, rrank, eflags, 0))

    print(
        f"[done] world.bin: {OUT_WORLD.stat().st_size / 1e6:.2f} MB | "
        f"land cells: {int(np.sum(is_land))} | water cells: {int(np.sum(~is_land))} | "
        f"river cells: {int(np.sum(cell_river_rank > 0))} | river edges: {len(river_edge_rank)}"
    )
    bake_overlays()


def bake_overlays() -> None:
    """Bake vector overlays (`data/overlays.bin`): coastlines, major rivers,
    toggleable political borders, and curated reference cities."""
    print("[overlays] Baking coastlines, rivers, borders, and reference cities...")

    def extract_polylines(folder: str, max_scalerank: int = 10, simplify_tol: float = 0.08):
        polylines: list[tuple[int, list[tuple[float, float]]]] = []
        for geom, rec in load_shapefile_geoms(folder):
            sr = rec.get("scalerank", 5)
            if sr is not None and sr > max_scalerank:
                continue
            rank = max(1, min(5, 6 - int((sr or 3) * 0.7)))
            g_simp = geom.simplify(simplify_tol, preserve_topology=False)
            lines = [g_simp] if g_simp.geom_type == "LineString" else list(getattr(g_simp, "geoms", []))
            for line in lines:
                if not isinstance(line, LineString):
                    continue
                coords = list(line.coords)
                if len(coords) < 2:
                    continue
                # Split very long polylines to fit u16 length cleanly
                pts = [(math.radians(y), math.radians(x)) for x, y in coords]
                for start in range(0, len(pts) - 1, 500):
                    chunk = pts[start : start + 501]
                    if len(chunk) >= 2:
                        polylines.append((rank, chunk))
        return polylines

    coast_lines = extract_polylines("ne_50m_coastline", max_scalerank=10, simplify_tol=0.10)
    river_lines = extract_polylines("ne_10m_rivers", max_scalerank=6, simplify_tol=0.02)
    border_lines = extract_polylines("ne_50m_borders", max_scalerank=10, simplify_tol=0.08)

    with open(OUT_OVERLAYS, "wb") as f:
        f.write(b"NFRO0001")
        f.write(struct.pack("<IIII", len(coast_lines), len(river_lines), len(border_lines), len(CURATED_CITIES)))
        for group in (coast_lines, river_lines, border_lines):
            for rank, pts in group:
                f.write(struct.pack("<BH", rank, len(pts)))
                for lat_r, lon_r in pts:
                    f.write(struct.pack("<ff", lat_r, lon_r))
        for name, lat_d, lon_d, pop_rank in CURATED_CITIES:
            b = name.encode("utf-8")[:250]
            f.write(struct.pack("<ffBB", math.radians(lat_d), math.radians(lon_d), pop_rank, len(b)))
            f.write(b)

    print(
        f"[done] overlays.bin: {OUT_OVERLAYS.stat().st_size / 1e6:.2f} MB "
        f"({len(coast_lines)} coasts, {len(river_lines)} rivers, {len(border_lines)} borders, {len(CURATED_CITIES)} cities)"
    )


if __name__ == "__main__":
    if "--overlays-only" in sys.argv[1:]:
        bake_overlays()
    else:
        bake()
