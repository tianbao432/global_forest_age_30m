#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Global forest age in the Robinson projection with eight native-grid insets.

Python 3.10+ and numpy, rasterio, matplotlib, Pillow. No network access.
Run: python -u forest_age_atlas.py --workers 6
To edit points, modify SITES below or use --sites forest_age_points.csv.
For a fast site check use --preview-sites. Only the eight windows will be read.
The optional cache contains per-tile summaries only. It can be removed between runs.
The final constant is an offline land silhouette from the project's RESOLVE 2017
model_regions layer, used for geographic context only. It never sets forest ages.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "GDAL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import base64
import csv
import hashlib
import math
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling, transform

# --------------------------- USER SETTINGS ----------------------------
ROOT = Path("/data/global_carbon_sink/tianbao_age_mapping2020/fina_map_loss")
TILES = ROOT / "map/tiles"
OUTPUT = ROOT / "VIS"
YEAR = 2020
NOMINAL_RES_M = 30
DEFAULT_WIDTH_KM = 55.0  # 3.6 km across the wide panels
SEARCH_KM = 0.0  # Fixed centres. Set to 10 to allow a local search for more valid pixels.

#       a      b      c
#       d    WORLD    e
#       f      g      h
# Panel, region, country, longitude, latitude, label_dx_pt, label_dy_pt.
# East and north are positive. Offsets move the letter, never the point.
# Give a row an optional eighth value (width in km) to zoom that panel alone.
# Pass --sites to override these rows with an editable UTF-8 CSV.
SITES = [
    ("a", "Oregon",         "USA",       -122.2000,  44.2000, -20,  13),
    ("b", "Dalarna",        "Sweden",      14.3650,  60.9000,  15,  13),
    ("c", "Greater Khingan", "China",     121.5100,  50.8333,  17,  15),
    ("d", "Basque Country", "Spain",       -2.6760,  43.3415, -20,   7),
    ("e", "Borneo",         "Malaysia",   117.8125,   5.0167,  18,   9),
    ("f", "Tapaj\u00f3s",        "Brazil",     -54.9589,  -2.8567, -21, -13),
    ("g", "Nyungwe",        "Rwanda",      29.2473,  -2.5553,  18, -12),
    ("h", "Tasmania",       "Australia",  146.6838, -43.0986, -21,  -5),
]
# ------------------------- END USER SETTINGS --------------------------
# A unique filename suffix keeps the original atlas, preview and report untouched.
STEM = f"Global_forest_age_{YEAR}_latlon_shiftup"
WGS84 = CRS.from_epsg(4326)
ROBINSON = CRS.from_string("+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs +type=crs")
SITE_FIELDS = ("panel", "region", "country", "lon", "lat", "label_dx_pt", "label_dy_pt", "width_km")


def load_sites(path=None):
    rows = SITES
    if path:
        with path.expanduser().open("r", encoding="utf-8-sig", newline="") as src:
            reader = csv.DictReader(src)
            if not set(SITE_FIELDS[:7]).issubset(reader.fieldnames or []):
                raise ValueError(f"CSV fields: {', '.join(SITE_FIELDS)}. Leave width_km blank for auto.")
            rows = [tuple(row.get(k, "") for k in SITE_FIELDS) for row in reader]
    sites = {}
    for row in rows:
        key, region, country, lon, lat, dx, dy, *widths = row
        key = key.strip().lower()
        if key not in tuple("abcdefgh") or key in sites or len(widths) > 1:
            raise ValueError(f"Use one row per panel a-h. Check row {row!r}.")
        lon, lat, dx, dy = map(float, (lon, lat, dx, dy))
        if not (-180 <= lon <= 180 and -59 <= lat <= 84 and np.isfinite([dx, dy]).all()):
            raise ValueError(f"Invalid coordinate or offset for {key}. Use longitude, latitude in degrees.")
        if not region.strip() or not country.strip():
            raise ValueError(f"Set both region and country for {key}.")
        site = (key, region.strip(), country.strip(), lon, lat, dx, dy)
        if widths and str(widths[0] or "").strip():
            width = float(widths[0])
            if not 0.4 <= width <= 50:
                raise ValueError(f"Panel {key}: width_km must be blank or 0.4..50.")
            site += (width,)
        sites[key] = site
    if len(sites) != 8:
        raise ValueError("Provide all eight panels, a-h.")
    return [sites[k] for k in "abcdefgh"]

# The overview displays the area-weighted mean over valid cells in each
# 0.05-degree bin. All zooms come from the source tiles, never from this layer.
DEG = 0.01
NX, NY = round(360 / DEG), round(180 / DEG)
STOPS = [1, 10, 20, 30, 45, 60, 80, 100, 125, 150, 200, 300]
COLORS = ["#be5031", "#eb913c", "#f7c958", "#e7dc73", "#a9cf72", "#60b17a",
          "#20937f", "#117278", "#20566f", "#384575", "#502e68", "#281b49"]
INK = "#162f3d"
MUTED = "#45606d"
NODATA = "#e7e8e4"
OCEAN = "#f4f8fa"
PIN = "#d64638"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles", type=Path, default=TILES)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=4, help="Workers for summarising global tiles")
    p.add_argument("--band", type=int, default=1, help="One-based forest age band")
    p.add_argument("--dpi", type=int, default=600, help="Export resolution for PNG and TIFF")
    p.add_argument("--sites", type=Path, help="Editable CSV file, overrides SITES")
    p.add_argument("--preview-sites", action="store_true", help="Check local windows against a locator only, in a separate folder")
    p.add_argument("--width-km", type=float, default=DEFAULT_WIDTH_KM, help="Approximate width of each top and bottom inset")
    p.add_argument("--search-km", type=float, default=SEARCH_KM, help="Maximum fallback centre shift; 0 fixes all centres")
    p.add_argument("--min-cover", type=float, default=0.35, help="Keep the anchor when this fraction is valid")
    p.add_argument("--include-zero", action="store_true", help="Include zero if unmasked and not tagged as NoData")
    p.add_argument("--ignore-value", type=float, action="append", default=[], help="Additional raw NoData value, repeatable")
    p.add_argument("--check-only", action="store_true", help="Inspect headers and overlap without plotting")
    p.add_argument("--no-cache", action="store_true", help="Do not read or write the overview cache")
    p.add_argument("--save-crops", action="store_true", help="Also write georeferenced native-grid crops")
    p.add_argument("--font", default="DejaVu Sans", help="Installed typeface, e.g. Arial")
    a = p.parse_args()
    a.tiles = a.tiles.expanduser().resolve()
    a.output = a.output.expanduser().resolve()
    a.sites = load_sites(a.sites)
    if a.preview_sites:
        a.output = a.output / "site_preview"
        a.dpi = min(180, a.dpi)
    if a.output == a.tiles or a.tiles in a.output.parents:
        p.error("Place --output outside the tile folder.")
    if not (1 <= a.workers <= 64 and 90 <= a.dpi <= 900 and a.band >= 1):
        p.error("Invalid worker count, DPI or band number.")
    if not (0.4 <= a.width_km <= 80 and 0 <= a.search_km <= 50 and 0 <= a.min_cover <= 1):
        p.error("Use --width-km 0.4..50, --search-km 0..50, --min-cover 0..1.")
    return a


@dataclass(frozen=True)
class Tile:
    path: Path
    x: int
    y: int
    w: int
    h: int
    key: str


def file_key(dataset, a):
    stamps = []
    for name in sorted(set(dataset.files + [dataset.name])):
        f = Path(name)
        if f.is_file():
            s = f.stat()
            stamps.append((str(f.resolve()), s.st_size, s.st_mtime_ns))
    return hashlib.sha256(repr(("overview-2", DEG, stamps, a.band, a.ignore_value,
                                a.include_zero)).encode()).hexdigest()[:32]


def inventory(a):
    if not a.tiles.is_dir():
        raise FileNotFoundError(f"Missing tile directory: {a.tiles}")
    files = sorted(p for p in a.tiles.rglob("*") if p.is_file()
                   and p.suffix.lower() in (".tif", ".tiff") and not p.name.startswith(".")
                   and not p.name.lower().endswith((".partial.tif", ".tmp.tif", ".aux.tif")))
    if not files:
        raise FileNotFoundError(f"No GeoTIFFs in {a.tiles}")
    print(f"Inspecting {len(files):,} input tiles in {a.tiles}", flush=True)
    tiles, specs, grid = [], set(), None
    for f in files:
        with rio.open(f) as ds:
            t = ds.transform
            if ds.crs != WGS84 or t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
                raise ValueError(f"Expected north-up EPSG:4326 tiles: {f}")
            if a.band not in ds.indexes:
                raise ValueError(f"Missing band {a.band} in {f}")
            if ds.tags().get("AGE_YEAR", str(YEAR)) != str(YEAR):
                raise ValueError(f"Unexpected forest age reference year in {f}")
            k = a.band - 1
            if not np.isfinite([ds.scales[k], ds.offsets[k]]).all() or ds.scales[k] == 0:
                raise ValueError(f"Invalid band scaling in {f}")
            if grid is None:
                grid = t
            if abs(t.a / grid.a - 1) > 1e-9 or abs(t.e / grid.e - 1) > 1e-9:
                raise ValueError(f"Mixed pixel sizes: {f}")
            x, y = (~grid) * (t.c, t.f)
            if max(abs(x - round(x)), abs(y - round(y))) > 1e-4:
                raise ValueError(f"Input is shifted relative to the first tile: {f}")
            l, b, r, top = ds.bounds
            if l < -180.00001 or r > 180.00001 or b < -90.00001 or top > 90.00001:
                raise ValueError(f"Expected longitude -180..180 and latitude -90..90: {f}")
            specs.add((ds.count, ds.dtypes[k], str(ds.nodatavals[k]), ds.scales[k], ds.offsets[k]))
            tiles.append(Tile(f, round(x), round(y), ds.width, ds.height, file_key(ds, a)))
    active = []
    for t in sorted(tiles, key=lambda it: it.x):
        active = [u for u in active if u.x + u.w > t.x]
        for u in active:
            if min(t.y + t.h, u.y + u.h) > max(t.y, u.y):
                raise ValueError(f"Overlapping source tiles: {u.path} and {t.path}. Select one mosaic.")
        active.append(t)
    print(f"Pixel spacing: {grid.a:.10g} by {-grid.e:.10g} degrees. Band {a.band}.")
    meridional_m = abs(grid.e) * 111132
    if not .80 <= meridional_m / NOMINAL_RES_M <= 1.20:
        raise ValueError(f"Row spacing is about {meridional_m:.1f} m. Check NOMINAL_RES_M and --tiles before labeling the map.")
    print(f"Formats (bands, type, NoData, scale, offset): {sorted(specs)[:6]}")
    print(f"Valid range: {0 if a.include_zero else 1}..300 years. Additional raw exclusions: {a.ignore_value}")
    for letter, name, _, lon, lat, *_ in a.sites:
        x, y = (~grid) * (lon, lat)
        owner = next((t.path.name for t in tiles if t.x <= x < t.x+t.w and t.y <= y < t.y+t.h), None)
        print(f"  {letter}  {name}: {owner or 'anchor outside tile coverage'}")
    return tiles, grid


def read_age(ds, win, a):
    raw = ds.read(a.band, window=win, masked=True)
    data = raw.data.astype("float32", copy=True)
    if raw.mask is not np.ma.nomask:
        data[raw.mask] = np.nan
    nodata = ds.nodatavals[a.band - 1]
    if nodata is not None and np.isfinite(nodata):
        data[raw.data == nodata] = np.nan
    for value in a.ignore_value:
        data[raw.data == value] = np.nan
    data *= ds.scales[a.band - 1]
    data += ds.offsets[a.band - 1]
    ok = np.isfinite(data) & (data <= 300)
    ok &= (data >= 0) if a.include_zero else (data > 0)
    data[~ok] = np.nan
    return data


def population(start, delta, size, offset, limit):
    v = start + (np.arange(size) + .5) * delta
    ids = np.clip(np.floor((v + offset) / DEG + 1e-9).astype('int32'), 0, limit-1)
    cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    return cuts, ids[cuts], v


def summarize(args):
    tile, a = args
    cache = a.output / ".overview_cache" / (tile.key + ".npz")
    if not a.no_cache and cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as rec:
                return int(rec["x"]), int(rec["y"]), rec["acc"], int(rec["n"]), True
        except Exception as exc:
            print(f"Rebuilding unreadable cache entry {cache.name}: {exc}", flush=True)
    with rio.Env(GDAL_CACHEMAX=64*1024**2, GDAL_NUM_THREADS="1"), rio.open(tile.path) as ds:
        if file_key(ds, a) != tile.key:
            raise RuntimeError(f"Tile changed during processing: {tile.path}")
        t = ds.transform
        xc, xi, _ = population(t.c, t.a, ds.width, 180, NX)
        yc, yi, neg_lat = population(-t.f, -t.e, ds.height, 90, NY)
        if np.any(np.diff(xi) != 1) or np.any(np.diff(yi) != 1):
            raise ValueError(f"Resolution is too coarse for {DEG}-degree summaries: {ds.name}")
        acc = np.zeros((2, len(yi), len(xi)), dtype='float64')
        n = 0
        # The cosine is proportional to spherical area on the shared regular grid.
        weights = np.cos(np.deg2rad(neg_lat))
        # Read whole groups of bins per block, even where tile edges cut a bin.
        xstep = max(1, int(4096 * t.a / DEG))
        ystep = max(1, int(1536 * -t.e / DEG))
        for i in range(0, len(yi), ystep):
            ie = min(len(yi), i+ystep)
            r0, r1 = int(yc[i]), int(yc[ie]) if ie < len(yi) else ds.height
            row_cuts = yc[i:ie] - r0
            wt = weights[r0:r1, None]
            for j in range(0, len(xi), xstep):
                je = min(len(xi), j+xstep)
                c0, c1 = int(xc[j]), int(xc[je]) if je < len(xi) else ds.width
                z = read_age(ds, Window(c0, r0, c1-c0, r1-r0), a)
                ok = np.isfinite(z)
                good = int(np.count_nonzero(ok))
                if not good:
                    continue
                n += good
                z[~ok] = 0
                for layer, arr in enumerate((z, ok)):
                    rows = np.add.reduceat(arr, xc[j:je]-c0, axis=1, dtype='float64')
                    rows *= wt
                    acc[layer, i:ie, j:je] = np.add.reduceat(rows, row_cuts, axis=0)
        if file_key(ds, a) != tile.key:
            raise RuntimeError(f"Tile changed while being read: {ds.name}")
    x, y = int(xi[0]), int(yi[0])
    if not a.no_cache:
        temp = cache.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez_compressed(temp, x=x, y=y, n=n, acc=acc)
        temp.replace(cache)
    return x, y, acc, n, False


def overview(tiles, a):
    if not a.no_cache:
        (a.output / ".overview_cache").mkdir(parents=True, exist_ok=True)
    start, n, cached = time.monotonic(), 0, 0
    sums = np.zeros((2, NY, NX), 'float64')
    k = min(a.workers, len(tiles))
    pool = ProcessPoolExecutor(max_workers=k, mp_context=get_context("spawn")) if k > 1 else None
    try:
        # Keep a bounded number of results in flight on very large mosaics.
        for j in range(0, len(tiles), 6*k):
            inputs = [(t, a) for t in tiles[j:j+6*k]]
            results = pool.map(summarize, inputs) if pool else map(summarize, inputs)
            for i, (x, y, block, count, reused) in enumerate(results, start=j+1):
                _, rows, cols = block.shape
                sums[:, y:y+rows, x:x+cols] += block
                n += count
                cached += int(reused)
                if i == 1 or i % 25 == 0 or i == len(tiles):
                    print(f"[{i}/{len(tiles)}] valid={n:,} cached={cached} elapsed={(time.monotonic()-start)/60:.1f} min", flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    if n == 0:
        raise ValueError("No valid ages. Inspect --band, the mask and pixel values.")
    world = np.full((NY, NX), np.nan, dtype='float32')
    np.divide(sums[0], sums[1], out=world, where=sums[1] > 0)
    return world

# Physical layout in inches. All inset axes have the same metres per page inch.
FW, FH = 13.2,9.25
MARGIN, GAP = .18, .19
WIDE = (FW - 2*MARGIN - 2*GAP) / 3
SIDE = 2.37
MID = FW - 2*(MARGIN + SIDE + GAP)
PANEL_H, SIDE_H = 2.10, 3.70
MIDDLE_Y = 2.66
PANELS = ([(MARGIN+i*(WIDE+GAP), 6.78, WIDE, PANEL_H) for i in range(3)] +
          [(MARGIN, MIDDLE_Y, SIDE, SIDE_H), (FW-MARGIN-SIDE, MIDDLE_Y, SIDE, SIDE_H)] +
          [(MARGIN+i*(WIDE+GAP), .14, WIDE, PANEL_H) for i in range(3)])


def fetch(tiles, x, y, w, h, a):
    """Integer window mosaic on the original lattice. Never resample a crop."""
    z = np.full((h, w), np.nan, dtype='float32')
    for t in tiles:
        l, r = max(x, t.x), min(x+w, t.x+t.w)
        top, bottom = max(y, t.y), min(y+h, t.y+t.h)
        if r <= l or bottom <= top:
            continue
        with rio.open(t.path) as ds:
            if file_key(ds, a) != t.key:
                raise RuntimeError(f"Source changed while processing: {t.path}")
            win = Window(l-t.x, top-t.y, r-l, bottom-top)
            z[top-y:bottom-y, l-x:r-x] = read_age(ds, win, a)
    return z


def pixel_size(grid, lat):
    """Approximate east-west and north-south spacing on the WGS84 ellipsoid."""
    phi = math.radians(lat)
    den = 1 - .00669437999014 * math.sin(phi)**2
    mx = math.radians(grid.a) * 6378137 * math.cos(phi) / math.sqrt(den)
    my = math.radians(-grid.e) * 6378137 * (1-.00669437999014) / den**1.5
    return mx, my


def crop(site, rect, tiles, grid, a):
    key, label, country, lon, lat, _, _, *width = site
    mx, my = pixel_size(grid, lat)
    scale = width[0]*1000/rect[2] if width else a.width_km * 1000 / WIDE
    w = max(3, 2 * int(rect[2] * scale / (2 * mx)) + 1)
    h = max(3, 2 * int(rect[3] * scale / (2 * my)) + 1)
    x, y = (~grid) * (lon, lat)
    x0, y0 = math.floor(x) - w//2, math.floor(y) - h//2
    z = fetch(tiles, x0, y0, w, h, a)
    fraction = np.isfinite(z).mean()
    dx = dy = 0
    if a.search_km > 0 and fraction < a.min_cover:
        # Only valid coverage and distance enter the fallback, never age values.
        # Try the closest candidate first, then retain the highest coverage if
        # none of the candidates attains the requested minimum.
        pitch = max(600, min(w*mx, h*my) / 2, a.search_km*1000/12)
        radius = int(a.search_km * 1000 / pitch)
        offsets = set()
        for u in range(-radius, radius+1):
            for v in range(-radius, radius+1):
                sx, sy = round(u*pitch/mx), round(v*pitch/my)
                distance = math.hypot(sx*mx, sy*my)
                if 0 < distance <= a.search_km*1000:
                    offsets.add((distance, sx, sy))
        for _, sx, sy in sorted(offsets):
            trial = fetch(tiles, x0+sx, y0+sy, w, h, a)
            value = np.isfinite(trial).mean()
            if value > fraction:
                dx, dy, z, fraction = sx, sy, trial, value
            if fraction >= a.min_cover:
                break
    aff = grid * rio.Affine.translation(x0+dx, y0+dy)
    cx, cy = aff * (w/2, h/2)
    shift_km = math.hypot(dx*mx, dy*my)/1000
    mx, my = pixel_size(grid, cy)
    left, top = aff * (0, 0)
    right, bottom = aff * (w, h)
    info = dict(panel=key, region=label, country=country, anchor_lon=lon, anchor_lat=lat,
                center_lon=round(cx, 8), center_lat=round(cy, 8),
                shift_km=round(shift_km, 3),
                west=round(left, 9), south=round(bottom, 9), east=round(right, 9), north=round(top, 9),
                columns=w, rows=h, nominal_m=NOMINAL_RES_M,
                pixel_width_m=round(mx, 3), pixel_height_m=round(my, 3),
                width_m=round(w*mx, 1), height_m=round(h*my, 1),
                valid_percent=round(100*fraction, 2))
    print(f"{key}  {label}: {w} x {h} cells, valid {fraction:.1%}, centre offset {info['shift_km']} km", flush=True)
    if fraction < a.min_cover or fraction == 0:
        print(f"WARNING: low or missing coverage in panel {key}; check the source tiles.")
    if a.save_crops and fraction > 0:
        dest = a.output / f"native_{key}_{YEAR}_latlon_shiftup.tif"
        with rio.open(dest, "w", driver="GTiff", width=w, height=h, count=1,
                      transform=aff, crs=WGS84, dtype="float32", nodata=-9999, compress="DEFLATE") as ds:
            ds.write(np.where(np.isfinite(z), z, -9999).astype('float32'), 1)
            ds.set_band_description(1, "Forest age (years)")
            ds.update_tags(AGE_YEAR=str(YEAR), SITE=label, COUNTRY=country)
    return z, info


# Robinson overview in millions of metres, omitting Antarctica below 60 S.
WORLD_BOX = (-17.11, -6.36, 17.11, 8.48)


def project_xy(lon, lat):
    x, y = transform(WGS84, ROBINSON, np.atleast_1d(lon), np.atleast_1d(lat))
    return np.asarray(x)*1e-6, np.asarray(y)*1e-6


def project_layers(world, width):
    l, b, r, t = WORLD_BOX
    height = int(round(width * (t-b)/(r-l)))
    dst = from_bounds(l*1e6, b*1e6, r*1e6, t*1e6, width, height)
    def warp(src, bbox, dtype, nodata=None):
        target = np.empty((height, width), dtype=dtype)
        reproject(src, target, src_crs=WGS84, dst_crs=ROBINSON,
                  src_transform=from_bounds(*bbox, src.shape[1], src.shape[0]), dst_transform=dst,
                  src_nodata=nodata, dst_nodata=nodata, resampling=Resampling.nearest,
                  num_threads=2, warp_mem_limit=128)
        return target
    packed = zlib.decompress(base64.b64decode(LAND_MASK))
    land = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(1450, 3600)
    background = warp(land, (-180, -60, 180, 85), "uint8", 0)
    # Mask wrapped pixels beyond the antimeridian on the curved outline.
    lats = np.linspace(-60,85,1451)
    edge_x, edge_y = project_xy(np.full_like(lats, 180.), lats)
    y = t - (np.arange(height)+.5)*(t-b)/height
    x = l + (np.arange(width)+.5)*(r-l)/width
    limit = np.interp(y, edge_y, edge_x, left=-1, right=-1)
    outside = np.abs(x)[None,:] > limit[:,None]
    background[outside] = 2
    ages = None
    if world is not None:
        ages = warp(world, (-180, -90, 180, 90), "float32", np.nan)
        ages[outside] = np.nan
    return background, ages


def draw_inset_coordinates(ax, info, pe):
    """Place true WGS84 lon/lat labels on the eight original native-grid maps.

    Longitude ticks sit just below each inset; latitude labels stay inside
    the right edge, avoiding the tight left figure margin and the scale bar.
    Only annotations are added: map pixels and panel sizes are unchanged.
    """
    west, east = info["west"], info["east"]
    south, north = info["south"], info["north"]

    def decimals(span):
        # Distinguish adjacent labels even when --width-km zooms very closely.
        if span >= 0.08:
            return 2
        if span >= 0.008:
            return 3
        if span >= 0.0008:
            return 4
        return 5

    lon_places, lat_places = decimals(east-west), decimals(north-south)

    def cardinal(v, long, precision):
        if abs(v) < 0.5 * 10**(-precision):
            v = 0.0
        direction = ("E" if v >= 0 else "W") if long else ("N" if v >= 0 else "S")
        return f"{abs(v):.{precision}f}\N{DEGREE SIGN}{direction}"

    # Three coordinates along the lower edge of every panel.
    for t in (0.12, 0.50, 0.88):
        lon = west + t * (east-west)
        ax.plot((t, t), (0, -0.015), transform=ax.transAxes,
                color=INK, linewidth=0.5, clip_on=False, zorder=10)
        ax.annotate(cardinal(lon, True, lon_places), xy=(t, 0), xycoords="axes fraction",
                    xytext=(0, -3.2), textcoords="offset points", ha="center", va="top",
                    fontsize=10, color="#000000", annotation_clip=False, zorder=11)###################################################################################

    # Two latitude labels inside the right edge. White halos keep them legible
    # on both young and old forest colours without masking large raster areas.
    halo = [pe.withStroke(linewidth=2.6, foreground="white", alpha=0.96)]
    for t in (0.26, 0.74):
        lat = south + t * (north-south)
        ax.plot((0.991, 1.0), (t, t), transform=ax.transAxes,
                color=INK, linewidth=0.6, zorder=10)
        ax.text(0.982, t, cardinal(lat, False, lat_places),
                transform=ax.transAxes, ha="right", va="center", fontsize=10,
                color=INK, path_effects=halo, zorder=11)


def render(world, crops, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
    from PIL import Image

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [a.font, "DejaVu Sans"],
                         "font.size": 10, "text.color": INK, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.linewidth": .5, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(FW, FH), facecolor="white", dpi=100)
    SHIFT_UP = 0.08  # inches; shift all panels and figure-level labels upward together
    def axes(box):
        x, y, w, h = box
        return fig.add_axes([x/FW, (y+SHIFT_UP)/FH, w/FW, h/FH])
    def text(x, y, s, **kw):
        return fig.text(x/FW, (y+SHIFT_UP)/FH, s, **kw)
    knots = np.asarray(STOPS, dtype=float)
    if a.include_zero:
        knots[0] = 0
    cmap = LinearSegmentedColormap.from_list("forest_age", COLORS, N=1024)
    cmap.set_bad(NODATA)
    norm = Normalize(0, len(knots)-1)
    def tone(values):
        return np.interp(values, knots, np.arange(len(knots))).astype('float32')

    # Titles sit in the white margin and do not obscure the observations.
    for rect, site, (z, info) in zip(PANELS, a.sites, crops):
        x, y, w, h = rect
        letter, label, country, *_ = site
        text(x, y+h+.155, letter,     
        va="center", size=15.5,     
        weight="bold", color="#00675e")
        name = text(x+.246, y+h+.145, label,            
        va="center", size=12,            
        weight="bold", color="#000000")
        renderer = fig.canvas.get_renderer()
        total = name.get_window_extent(renderer).width
        factor = min(1.0, (w-.36)*fig.dpi / total)
        if factor < .72:    
            print(f"WARNING: abbreviate the place name for panel {letter}.")
        name.set_fontsize(name.get_fontsize() * factor)
        ax = axes(rect)
        ax.set_axis_off()
        ax.imshow(tone(z), interpolation="nearest", resample=False,
                  aspect="auto", origin="upper", cmap=cmap, norm=norm)
        draw_inset_coordinates(ax, info, pe)
        if not np.isfinite(z).any():
            ax.text(.5,.5,"No valid pixels",transform=ax.transAxes,ha="center",va="center",color=MUTED)
            continue
        # A local metric bar uses the true width of this geographic window.
        scale = next(x for x in (10000,5000,2000,1000,500,200,100,50,20,10,5,1)
                     if x <= .255*info["width_m"])
        unit = f"{scale/1000:g} km" if scale >= 1000 else f"{scale} m"
        pos = .135/w
        edge = pos+scale/info['width_m']
        halo = [pe.withStroke(linewidth=3.0, foreground="white",alpha=.92)]
        ax.plot([pos,pos,edge,edge],[.16/h,.115/h,.115/h,.16/h],transform=ax.transAxes,
                color=INK,lw=1.35,solid_capstyle="butt",path_effects=halo)
        ax.text((pos+edge)/2,.195/h,unit,ha="center",va="bottom",fontsize=8.7,
                transform=ax.transAxes,weight="bold",path_effects=halo)

    # Central map with vector site marks. The land silhouette is context only.
    x0 = MARGIN + SIDE + GAP
    l, b, r, t = WORLD_BOX
    map_h = MID*(t-b)/(r-l)
    map_top = MIDDLE_Y + SIDE_H + .058
    ax = axes((x0, map_top-map_h, MID, map_h))
    ax.set_axis_off()
    bg, proj = project_layers(world, max(2100, min(4700, round(MID*a.dpi))))
    ext=(l,r,b,t)
    ax.imshow(bg, extent=ext, origin="upper", vmin=0, vmax=2, interpolation="nearest",
              cmap=ListedColormap([OCEAN, NODATA, "white"]), aspect='auto')
    for longitude in range(-150,180,30):
        ll = np.linspace(-58,83,120)
        ax.plot(*project_xy(np.full_like(ll,longitude),ll),color='#869da7',lw=.34,alpha=.27,zorder=1)
    for latitude in (-30,0,30,60):
        ll = np.linspace(-179.9,179.9,160)
        ax.plot(*project_xy(ll,np.full_like(ll,latitude)),color='#869da7',lw=.4,alpha=.36,zorder=1)
    global_cmap=cmap.copy()
    global_cmap.set_bad((0,0,0,0))
    if proj is not None:
        ax.imshow(tone(proj), extent=ext, origin="upper", interpolation="nearest", resample=False,
                  cmap=global_cmap, norm=norm, aspect="auto",zorder=2)
    ax.set(xlim=(l,r),ylim=(b,t))
    for site, (_, info) in zip(a.sites, crops):
        x, y = project_xy(info["center_lon"], info["center_lat"])
        px, py = float(x[0]),float(y[0])
        ax.scatter(px,py,s=36,edgecolor="white",linewidth=1.05,c=PIN,zorder=6)
        ann=ax.annotate(site[0], xy=(px,py), xytext=site[5:7], textcoords="offset points",
                        size=12.4, weight="bold", ha="center", va="center", zorder=5,
                        arrowprops=dict(arrowstyle="-",lw=.9,color=INK,shrinkA=1.0,shrinkB=3.6))
        ann.set_path_effects([pe.withStroke(linewidth=2.7,foreground='white')])
        ann.arrow_patch.set_path_effects([pe.withStroke(linewidth=2,foreground='white')])
    title = "Site preview" if a.preview_sites else f""
    text(x0, MIDDLE_Y+SIDE_H+.207, title,ha='left',va='center',size=13.7,weight='bold', color=INK)
    text(x0+MID, MIDDLE_Y+SIDE_H+.19, f"",ha='right',
         va='center',size=10.4,color=MUTED)
    bar_y = MIDDLE_Y + .185
    bar_x, bar_w = x0+.98, MID-2.27
    text(x0+.045,bar_y+.055,"Age (yr)",weight="bold",ha='left',va='center',size=10.4)
    bar=axes((bar_x,bar_y,bar_w,.113))
    bar.imshow(np.linspace(0,1,1024).reshape(1,-1),aspect="auto",extent=(0,1,0,1),
               cmap=cmap,interpolation="nearest")
    bar.set_axis_off()
    for pos, k in zip(np.linspace(0,1,len(knots)),knots):
        text(bar_x+bar_w*pos,bar_y-.037,f"{k:g}",ha="center",va="top",size=8.7)
    from matplotlib.patches import Rectangle
    fig.add_artist(Rectangle(((x0+MID-1.0)/FW,(bar_y+SHIFT_UP)/FH),.145/FW,.113/FH,
                             transform=fig.transFigure,facecolor=NODATA,linewidth=.4,edgecolor='#bdc8c8'))
    text(x0+MID-.783,bar_y+.055,"No data",va="center",size=9.1,color=MUTED)
    for extn in (("png",) if a.preview_sites else ("pdf","png","tif")):
        dest=a.output / f"{STEM}.{extn}"
        temp=a.output / f".{STEM}_{os.getpid()}.{extn}"
        try:
            if extn=="pdf":
                fig.savefig(temp,dpi=min(a.dpi,450),metadata={"Title":f"Global forest age in {YEAR}"})
            else:
                if extn=="png":
                    fig.set_dpi(a.dpi)
                    fig.canvas.draw()
                    rgb=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
                rgb.save(temp,dpi=(a.dpi,a.dpi),**({"compression":"tiff_lzw"} if extn=="tif" else {}))
            temp.replace(dest)
            print(f"Saved {dest}",flush=True)
        finally:
            temp.unlink(missing_ok=True)
    plt.close(fig)


def main():
    a=parse_args()
    tiles, grid=inventory(a)
    if a.check_only:
        return
    a.output.mkdir(parents=True,exist_ok=True)
    crops=[crop(s,rect,tiles,grid,a) for s,rect in zip(a.sites,PANELS)]
    world=None if a.preview_sites else overview(tiles,a)
    render(world,crops,a)
    report=a.output / f"{STEM}_sites.csv"
    with report.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f, fieldnames=list(crops[0][1]))
        writer.writeheader()
        writer.writerows(info for _,info in crops)
    print(f"Saved {report}", flush=True)


# Packed offline land silhouette (Base64 + zlib, not forest-age values).
# This self-contained data is needed for the global background, so keep it intact.
# 3600 x 1450 binary cells: 0.1 degrees, 60 S to 85 N.
LAND_MASK = (
    b"eNrsvX9w5cZ94Nl44BCciB7QkbOiozFBr3Nx7ra2NDpdRWN7PGAqvjiXyka5yl3WVVt1w5y31q5KNprEufN4NZoGPYmprTih9p+1"
    b"r84RZ8tblWzV7lm3e5UoF1sP4/F6lLNj6jZbiXK2RYxHNpVEFkFR1gPn4XUfuvGrATR+Aw94YyKxJJLvB9Cf/v7+djcAx9fxdXwd"
    b"X8fX8XV8HV/H1/F1fB1fx9fxdXwdX8fX8XV8HV/H1/F1fB1fx1fm9fg2JtfxQMzkJZkq9i/5GOKsXUvyFo5e5vGgzMwl2M4/TCVG"
    b"0D4emBm5Fq8AbKuKNDYCeACI2ADnjsema9HSHNuGb2GU+SIkE2YThCQPnwGg87PzH+h4CDu8zgNAyJgYWw4PbKW+UN4+uukqTdeN"
    b"cbyZfQ/lMcEu3UpCTQ2wOD8MFI3Hz1hZOadijbxsh4giFT7vOjj2Rzu7VJsIHsUIXcmSUgVRcDUn5l/68WB2cV0WXIMWhHe3XTnk"
    b"alGDwrUB5CPUjoezExF02am5NHTRBW1h+1gI+3GJzpCLOPWKMITYOkVEb4O6LfAYYD8uiPUMgr4ilagCJUSdfxgw/Q3HAzr1y/E/"
    b"z8upQNxMmWBgS7mpyVTGZMfruapxzeBxODH9i7LbsdKk0PYjDZq6Fl01uQKJLwpYb/QmkVX6SwAuCsfDOj0PBi27Xqil8gkSJt6f"
    b"gGq5/0lSMJZrQkFcd0oO4Mtg/Xhkp+bFONfYVYdKqg711OUG8sTOBIqnLbEUeC8uW4H8VT52ZqamQFnzd8h3Y0SSaaHXVYw3PWCy"
    b"b+9c7G6MT9iKvuG80KpXqhwHnaF1y7psV4W6WRrk0LLPwniMIWJ0LvgkXXAJXnbltrVqk3RMjypHU8nkhwIpo8qWpt2ubycAYi34"
    b"GF2mVvIomB3tqlP4/V6P/IjuKKO0wM7wjRmlt+0TpAk1NmYQHUETWICOLbRPedo1o8BRL/45bgbw7CDKUqQOBeKIUjx7oWHkgaFe"
    b"jCm7n6YpR0F2rrUQ9jPH9FYDOozZY7SqLXqiRjiqeDewjJIJlrifKPi6F7bcN6NsYV059mRcQaLIxLDbLHRCoW/t5qmu1AiaTK0o"
    b"Mu5oWwkazXdEL5WMeu9K3iT0ptKy4UGcWKHwWJ4KFIuLkf9mrT0RFKhpXnPUPyECnX/APEPrzqK27HGX1xmFOIo0rIJuYg0jMRlK"
    b"TDAq+PD+m22p5Tqho6wF7LhZKqbudN48Nam+ufvStYLnjxB2N3ydpyRqDBhh81Q5gmGNuPmJf9n0MoGS7Qe0yXgCIt6z3nVqVPTM"
    b"lMKAs0CQAfUSos6rdm3BLkVwq6XmUQHrVOqcSXcd27KtfoJ29OjJ1xmJ/M1dWTNRvIkJMWn5vO14oQjI8bKgWubRPfjbfstTuUhi"
    b"PvfjD0zPk1KBhejXmXKCVorT5mXo76pI8EaQNCN2S4fOfysxHbqslEqruPxp54UllZ7yg9zpYQwkcldnndn3lOs4mSVu7K5zZVyH"
    b"wx3nX3MoWYFchiIolQ0JiMHZd5ttbKXhSS/bsovh1Dnf9UVl1M1dl8SBCVsVCe4RNEKgxaevyuvOKHTdRyDlRT+hO+JMkUVwqQTA"
    b"u04G5VEQuJuMCgwJXgZM81NRPSpWbXgSgGjNCbvgTNYtH7gQoBMValvFfUvh7lyTE8RspkpTKJqarAtKFQJz/z2g5JBd38Pi+hUJ"
    b"X8wgeAsbK2SqOXeDd0qIlHh3rqqSvaItkjUpGoaTC/ounJulKSFN3oSH5cIvhRg5bfI56gS5ajL5nbIJLJ/J9TJGFjrQxbvIF6V5"
    b"MqiHyNzmJcirDLqiWWb6qhWyaWdcMbELVDPCmaFahfkBkqR3JuPdk42xol6nTgTNBryWQbG0DydXqOuidaaake1gVnApFW96mupd"
    b"o0gFK+o0XncD3sACinVK62KpquAaEAxiOzda7DeVSLGadEPeRZk1Kxo66G55NhSDq3WGsYzaPYvfgw3LGWKTtL7JLWXDJddOqHdZ"
    b"MzkMp/1VOnZICKpCtYJfuQwFFWsiaRMwgkikZuANdV6yR7kblwOE8Z+NR1f5CyWmENNMkEJUqGRITH9xrVwTZ/bIm3cjQWdajncC"
    b"PQoZnjfN+mBQ0RfiyRaxwyS8a7G3bVG9WwiyrdRIOSPpPjZfIg8PmrBDhUVJoi1UBl0vrJFZhc62ZDMCJ2m2i0wwNsUDybPlRpeO"
    b"OZ/2zWJe8WvQyxropANGbi3qVnwn6dyVmSYYcxTOHYXUQoBM1KTNV/segUx3ucgraWLojqPjULuxmux5SSJGczNO0A6btoKAAklm"
    b"0KRmOr/2n3q3smsvOrpquXj0uE2LIS0nouj0FPHRbK8wvkjWvkfzX47rokMCl4rDUWjBpDo+qVAQvbveYi8aRsitBN6Km78/nOl2"
    b"C1FnQwXJJ6iRdZvr9Mf90BuUa5hEEZwqtIDwksjJ5AlGK4qOrsghGNH6DKKTWGWCvOyi6G43YlM3BoW+zBuB5aisbyxQrL/tvMQs"
    b"W/QIGm1O4VmtMwmB4EHfbzFDV3RJ9fQnm5GRayS4yNYYjhgWcTCILd5STDquq+7vltucyTO60l/04zPBXStPlInl2YYRVjTOquta"
    b"U1UqbEBFsrGCDm+6N9V+KkiazcBeCJJVgp/28DeTJLvgkX1IUKw3Qq2na1KXxiRujWhw0jhOG+Xa127qbHbMKAby+8YgXWxGh4z8"
    b"hsRh6pelKEGiO7EzW+sIvQHuL6aBJdpgrZO2M2FqBHWwOrPOqKD9ukDmIBE7iQqhLH9SwntHscUSazXVtgFOFiMoavAFanPtaRAk"
    b"Ogg5Zl6a4ZBQ0MljUHb0KaC2ASRbvdHsRtnyF8FgtdS4Enpy623Vsv90M1WtJ7G1GnEr3R1DIqM1p4ab3DWAUNGWFgoTdOX/GXKX"
    b"bTuJSvAFyzNEEJokamDHBtKN0SLmHPv7jdzywdaqlb/34d2lwi8O3EOh9S4I2QAzeMkkYDYYlWWQUyEkZqwclXKedpEwgilgtYat"
    b"uKygK4W3C4F40/IJTu7CdZr1L5pyoapx3nVH/YEb6360SBqB5KgKFeoYJbK/F1gp+OJLmujKoDSlVX5LM4dQ8slIRuKXS5SgJQ+R"
    b"OoqGSgI+D8VqEEVz90cVvYSWcAnK0wGozlZxYskbGYpCtKN5Gt1NkDpezOOOGURRggresYFazXnawEYJgDuCa6chUqeQ7xJnayWh"
    b"RCe16kVasbW4xBZ6q3g1oLobkXgDv+C1tytGVakv9eIhvc1L+bsaNBTUz4y1ldEiHRPRF4ik/oDOUCsyRqrrjb7qj6q7T8lhRYXj"
    b"SL15tgRBH/jl6YjgzKhRIdG8pyZivQ9agT9vxbbYIW9/tmLchfG4sC8rhNWCFraVlbTErZFvmw0plF19waxuFkbx15DFXqJ/XMuE"
    b"mZzzzmyF54zqmqr4RJfarNgFd7ESRJ925irFXsXymQWGeLNFtONdNAnDqjO1HEFA1wvXuQb5BGUz1Et489RMABSzWqCJ+6czL/OS"
    b"2kLA7PP31MiuqfamWsLhE3etmsqmsA+rzNIxibJbjuaXiRag7z5Elg3u2aGPbxaOyRPTY4jmFnaLh3ZSPfdeLBFHKjN0KM1ApUs7"
    b"NTegAEo46wxf8gzSFgh3+QdASjaoWiKUNw2w+vYSb6hHUC2/0N8ChqSVnaB2ByK4GcZlrqmR3f+J3il1TnhhewQnaBTvrBCqDuwK"
    b"8SnfXcZ3NYqYtKwnzdcLVhi6kCeHpVWpNG3/leiLLRTOPSMIJ6BNPH2Fthba59QHDjE8OsKQLIM5DOeyVH0bXekfCwBcqvbe8klL"
    b"qUzni0dQc2XxWdDniyyslm1fkBRXz8iYVnhJdptsd4BpPH9kY/vxISRbnN9iLGX1Kuip8+KgKsG10u8o7piIkaZK53qy744oEslu"
    b"u4bL03YVo2MQva17Ib7pZbcXBJdv1KWDlZOUMh6cA2en86DFl+2fie9n3O+mNaItbhvUzJsq43BDW7EUSlA0gBidvmLUQxOr557Q"
    b"e5/XTk9Fz6hFG0AVtJbY9QijHpfq34xt9Zbuec9GkFBTyObZG4rvTUOsMVorvlDJ99UWKkyfXWNxSjmLYrHBnKMTBHw1LoN5N/lU"
    b"K5m+QtebsA0tILsr403XEBKhwsomOSiZqI9V6odHBE2I2BPBBgvVODhfsDqFRV6PFd39637S2HUW4qOS57TR5vOLHWlR/YxsOAEd"
    b"9B6RlNxJnw/cNCGia1rWJaJVXoy4yA2doyJPJ/uvZgGM2IAHEUan3pp2rFt6BEIQq5316A/epjmuKLjXvU/nZtQt51nPYaj6JXGN"
    b"3iKrgRZXGxtao/UHVEpsJKyyp3WzMphxmwtUl+iOI7HQDcFFsg28GDwksU1kthqKm5NY9z1WL+Nrw+bqntMpohYHmHoykZ2VUj8N"
    b"5G3vZHe9IykUyBk6pv+Unr4hXTFD57+e8EfB1P1A11htiuD2FAgWPtbpVMahNmKGD6TQr7BlS+husZPizz90KtjuXX7h7Utk4wG4"
    b"5Z2ebFof0sRmwyMVwfY76GHBGoOYdTLYu7KsuTcsFt1aeK0rhrwAlqyc+ElDdW5LdvcDCs5eaqjmojoP3TrB7Bt+KhrxFzvmO/YU"
    b"npi7++kbHRHEQTO2t0+FDvwdLYifpeBW9nKS8S1sS61Gy0KO0rgUs5YVCPpfQnqIgGhe6KQxg97Ch/AQ+ztNU8vtKAd7QcDsqYGN"
    b"EqRZO7vlDnd6v6+l/nm5iA7NsxteuKK4mfBuWmvEmwhv4q0XXKPh2GTTVSx77s4OUpkZWWLeQGxclNssg0ujYveL1GyAVl5c627e"
    b"iVxZ6MShEcnRGlQqVLrQmTyzPMbuidaa2M6GeHi0o/vVkJYea6fYJnpCjggaRd6NJO9wo856M9x6vHLVjKbd/NXYjSP02xS1Fp9J"
    b"LiITwlCto0SJv3uLLCgJjuLoyp1RubOH7mVGirxujZ6kDCdGY8OrtvuwUkHXOQdgnpZQsGkCb/GI0F13DW9Xg3UA5iA5fVDBE+/g"
    b"Othg16YzLVp+WDnaUJAC4GY9EYzujy90Vk1Mm63kQHl5E5NyIX6MHpJsNyYgNpx/sE2GyqFz07kVSKEmQMA0DHcQSGhMVJ9AIxh+"
    b"9Y+cRzDaHeInV/K0fDEikkY3qcHo6ZYzFfaVvGGXfyM7nO/3WnpmcxZhqrcq422AJ0tqWZtRbjc8WCgjKhowWwRhb3d3gt0dt0dC"
    b"X2WMD8sajXJdhlKh51Os7EjiZH/35/KPDUTdINx0DO+lVr+kYAVSySJoOvMgSzutut/UDUFX/+9vZwd4gtWSAjjUW17KKQsY5Qj5"
    b"oQVy0to6f1/84HIdhY5UmRwciJvmn7oT1Gp+YxWFpBGvttwepLqn62VfVrYQ5uond+Mn2A1BMSdtBL1DX44ad3Kcb97BeNRyFrho"
    b"i2hWOKEpt7VYsLAY99eBW2PtKgZM9Zg/tI7JGe3DIC0hFsr3wWLCAW+0vn0g8WNuFpANyYYZIkjc5QLWuqMNvFR+ucHynp+U0GXV"
    b"j2olX6VkP0+RxkNnxPafg3jcrvWAyJmaWgEJNNPzopaAb1qxJ77MfySjUxlkszH+MbbuFFQw00FjkzvVnTggXRqF54tprbFOEnSt"
    b"PrUk+0dc5kxhADNKu2u0d52Jls9yU1fdFJUEnsHWvd25VHfXkWAPJ3fHUVJ8yi65/fP8WU8/8wzZW8ho+/FSvkC56KvZ6GlunIQa"
    b"cRZshUmvOUPwce53dZBak7mpI/eIMQD9jZo9M6jSlb7bXjtGhgH7//LVm02+Qmp9RcmtJEEJcT25dEeUvsYL+S/70nblIcTxCTso"
    b"CzJOtM5sx+GqdPmQ3pTszz56ZuTQb6jJsNv/poDy3iZdqa1v7AM3XkxMWn+jdQBy25voU7pNfDEZxMMELrkTGQwNuBkuxEWXvLL5"
    b"ooNs3n1K29ulSnY3lMlWo4Mi2u0ctK+0nNHnKlGZHfo8GbQCyJCxNO6vxomv2+nAlYGhtghasWm2y+dr0E3m/Z11/WL99cw4S8g9"
    b"f0DExknUvt2QeYpNwSW06O04URq99+mEuzCgV4KHdZ7qiEw2E5wkPU6G3/hBW54gPbQ8J5LL3elQJKsTbHhV64CgawzpHQp6HsEb"
    b"iV8YIUGjDwSDRSG0KVsxyMYUZJXLGXqm1ZKjPA71B7y7pT71QSiD6YZQeCJXvY2daaK2LYQKR8xda+/OMbJoK/va4pnGs5BqVXSx"
    b"BwClyNGeTlirC9h3iyW3x/CWroauqBPd0o25DIjoqWWVQ3qIb9srsq6arT+dnpRLcuP0xDwlj6DFjTKGQ3pqw2705oVOUjJisEUT"
    b"dU3IYQ6y6R3MKXlui2MHNeAupycEvddnbS842P+jXAVDDsKT8Z7ZthJFPN8NeRtpi7lalH/NqXSPVS2ZQ+6MoNuTfQ90j4XE7InT"
    b"h4bo6UuGoEHPpk7Vked3cwvviqOGtvBR666oyfW+g3WfQiWC2CA1K5nzyWZXWjRQJmjuHfTQecZem97O8iKTfaJLfdNdGWGYm7Am"
    b"8rHRth3keRveiWCiSUP7igTxjuOl7vHzc52Egyh4kCPlUUrQDPFaJBHqE9SuuAtaPyxk3a2cPxlJm5oAj6y2ZVDnet/UlZEtAACs"
    b"RnCMtmOzQylaTWwlHESBDG66y4mpCEm+xnRReRvME+jj64c/ombF9LtWnnQ5n7Zvtmz8uT0yIUG47zxmVSFcefRG4iAOujHP9nQV"
    b"qbffqxEpURuqFyn4u1ZiKyC4cInqkHn84lFGQLSp5HToLZIvHDpzxeiQoNtbXRXhHoqcoec7CBAfTrPjz1+wEU1NmMH4qy7BfTN4"
    b"drpu2gmTdr9OIro0GZxzAnaUa38dgmKbBGXewnZ/aZHkmHKyiqA6QbwZIWV4Fmlrf5qa1I8NQGRx2Wuyfw/e8Z7uRKY/uO+YyORQ"
    b"aoRgiqqUJljNNOnC3hQ271RwGkGSrtYleqZU7oqJtOswZur9Ibw6nGq2xi/9RSrUtug7Kd527zh87Yaf5r39KB6P0u5U3MfPZj6F"
    b"YEzhhEbuDtBuqch5GOA+pw7Uir4Mts7wagRfg1MNKgRmD80wEREQdH4PsTFYZDIcwSu/TvasTJHB+zH+ZuZTiF66qn2CBk9/U+cs"
    b"6EyohhBBm3TvnYrJIBXs8RS9GYlD0A6OfgEKokbyfDB7I/0ku5acKtrZOxwI3rZXt1snaPK0DiHobkPm3OUVpRpB19QoseSITk8U"
    b"0qZH0NvB9u177M2FyQUZb+j+ygrZb9wKrz+z33yNb4G+A9XtzK91m8OeadNgKDwpd1Wr4MZM7nWzoiWkeop405IWEjzExc+xh3ZT"
    b"E9VNod2MdZq7E8v0VoD6NpPdEwEdjv/5UOPKoHU2e201xItC2+GvxCug+JvCY8N3PWypGj9Ix4jk5nctZYSE5Ojlx3JNTGAZI7I4"
    b"Cw4Bb5m14BYp/G0RyO9ZGRzdvI+rLCWSQL1Xy45DyXp91O7usI8k5ogctN8F6QxbrUqQPDpE5DO/I8V2UtALDX0jkaPkzxeZu/Jf"
    b"JbtcuN8k+uqfIYh/Jy21Jo1wXi5ohwQkrRrCnUTA4qk/eriwv82FWlWLIvcDd9i0pHf9k4IGLL06UBiuv12vkFivEyvHEMOi0qQD"
    b"48qQsJ5/A5t7Wev83FDN+bg7rcZKR3FpEMNEoTNCS66axZUvPYgmr+LU8cusC2m5kpUfT0T25uepASXMYSvY/GjcIePPFUm/N0vJ"
    b"u+Ze5hhCsbAbJ1zLfYUZT7FLfgqDzMOhFs3qVyEopnlDdhElmhFNOUNdLtSC6fun+AdvgjPaSaSgxL6b57gTTHMPS0sVwR38LfL4"
    b"TyX+VJSf9ogBlBzcB/GhDAiqQWhkVy1P+C5RhqN6M8sgqjjr9FOIpXJGMmPJleL/JJMtf+MELTvFlJ3YSie4an3mYRuSbYYSd6kX"
    b"JXjzfeBGrqaJl8Bk/+Fcj4Y2Y59TqhNckDP6TIVsn0axs/3oTScuL7HFgJq+fUNgB7kW/7tbVkpXzMXPpH7bKSA85TybmNSi84Xv"
    b"+OHRhq5eN/NNDTuRFE/eGNlBSK6uRjP8WH3e/675tPpMPo0SilRK3wNH9n+S+enBA8vkZeuA+J2sW7yXJqAmVX3RB5+QsHQD5mqa"
    b"3agQrimRk1wowclmdYKoSEdG1aJfufyqG15vs87UOnDPTxz4k4HbFbSPt24mPSqyMenCfIaSJ03sOsCTik0Jyovyn1jKxvhmnscg"
    b"6n/9VZZg0KsbPsFEwq1e5XO/0rAY/ugAn1rXY4pyCbinsVB1PokHHMGXjFTevtuOBnnTbsYcMzH+AFkzWZGgeLQHDbiJZXxYKgW5"
    b"BJMEx2K7BMurGYVZ1HleTp+jopnt0SBWwSLXp3kq6KcJWmH3IUfYz5AO8McyYp0jg2wfINpbVUO9Eb6FLzj/V2SKh3P1rEdQE9hG"
    b"+nYJlp+kaFhMDfOi/nk5+U7XdKxTffpXAd5g4r7I97ecoTrINrrCS9Vj9et/rtIQbFgoMcVoeU5J+3bLAMuWsU8pOEoQr6W6E4kg"
    b"LZbkZQkyh9PSrm3zMDTmeuLgJYmW37QMF5HkJivmdZfWpP/F0fdXC89w5ot808REENdxr2RQ4Li38CVuyC04IzyXEdNj/PmQ4IHJ"
    b"vArisPfXcUZsvJmswllKuvgPzqnuispqCvTnFNE2If4cEaZCu2UxVRw1aKAMrlstAyybveYmGHQhbqpUUorUwQkrkjvj2mA5nEgC"
    b"knXivGhKSBDjv8WJ4FTGSELn06Nz5dUFqntlvTzB9/zd+bXzVhlXnWkvhx5BdqIr0ySo5tltoZhHNIBoQHKnC2Z6SO9hW09sHC2j"
    b"S86NhN+0ewDj0nSKNvRpWWk18iT4lSqRxCtvf0qdwOAW8zOpcgBaxhyCm+0StCIGGeZpHjkrj86OoL6oOgRDf5QzEbeGgOw4RVGZ"
    b"P+K9zrgEBuukOUQIgkdyqiuHkDheS7/PZbKSUphoFQj+kbH3wE4QCjwL3pTvjSqOqtSY4YnmQq9Oi6DofvGtfVPSyynRhEFdIHt6"
    b"k88mnctML2FU+t9B2mOgTv02bSH4gmsSEP+ny2AVhGkZFK8kEV9l43aeipSrFDiFbzy2z9zlL+KbMFcVKyPPFQsIRpextO/J0E1c"
    b"ZRgYYKsKwSA3oQvQ3U8EgfeSxdeIm9u2vKNAXwDAcTvt+fALnOhetgRL/vOgzntkcOp/G9f1PI3/WpVgfm+0wyRUML5yvVjalxyl"
    b"u4iTnkzrahQD0e3LhFuWmBtiZNab6dFXQHjO+Zh/4zW90GfRuO+kKRlxaJ//OUJ3xdu5V3U36CD7tPqjYH/kIFEketgxjTs5BEW7"
    b"QjghfG5v9JVYYq9g4t75tkU3YWVVbRKtdl2nu1GbIlNPTLeGMK+mDIBtB21NxpYRHEvHPhP19K6T0/TEffy1nwWXINNBitFS0uby"
    b"PPis6h3504eqpLXlvxiPdmOPdXaZE3JyJnbwXxZQpklwRwk9ZyUvyMgmaNJnO/CjcozVg51AU7OkycfsGl6Kehmccp57pAdjQdSj"
    b"pCkaTG8qIE336W0Won2RTI4KoQRQRyqOC9AR5nh0zB0t+312YOAO0JQJfpXJcoXT/qVywYTHXUvRs0ZUqNxmmOecz5PoZCELljbB"
    b"aZ/gDnmtdj58PUouQNbcVsq0tBpZuWCW90RFTdnfTZR0JnjyemIGsVtUMadOBAQP8PQvI1LG04qV+eIfMfB7lDjRYsBfXyVBAtLI"
    b"Ylw8cdcMmqtqEHUYpEh7OiS4zD8F+0xGOIgNuULLvQTetjdMaqlkaK9GFLtfDtQCLXoOAqkDhDr7rWZpR8YlpWaUIcNXCVRT3+ut"
    b"+qRpNEDN6LLbI0fS4gswuz3yV/gEdV/XnylPcAX8e87ND5PuuRr7RVBVkkNfHk6foM0WWV/XSitRSmqc8gfpmYCg5u/fdI6eO6WL"
    b"JPZAJ+mDz7uESSpAPcougV3ha0nD+54KfsxgdUUolLEAbkO1tyuoHdDSmINtbKkLgnJWxrSYh5yWtbHdZTf0MclWMarjbJxzglDH"
    b"hxGob+ru2O+tHCHbYyu691kjvl+V4jAb3kSrEM4Lp37+h7K8tEjeF9D9YpzrrZjVLl7zpED3IZv2hcCjWXWnYgQPMzxV6I0spJ99"
    b"3vvQlwRSgEFvot+IwtG6Eij1G0lpGwDhxZTSkvmxKmUzco2+cHa/WBHHPdPQVZcwXCOBgtBQiS3i6eQyKxHMyh2o7kg4/7pGCAqu"
    b"Yna3HkFSuOrcBNQxFf/Mc+ie5Yy2BT6QElxb51RcbZHkze0jnJf4vcg6TKa7h5PEWBEYJEb1zglapWLBIp6S86Tz9JlPfsU3K3Pv"
    b"8bZnZglq7tkFouENKHomKWr/dIPPSN6n6xP/1yqlwbPJneoSEzpcuLj6QV+t3GDGzJus0N9js9NLb5ig6U9d++2ayaojehK2FEij"
    b"3+komEFGMSFvAyVFTarftuXKi3cn/80qzKmfCf64SPIhthJdTP7ByrgXBKMx0D1NCTXEf+F99ABI27avn7d9gpQ0fcGZD/m9JstJ"
    b"c5ey9R+cIOXwoBpAfEmBucMBg9WrnPODPXGkomhKnRO01xqVQWTSIFx7RHccNT2Y0S9rvoU90OdFX/a/5Z4H5rexG/Fa4Intr/Dl"
    b"THAAPlmpQ0Y4ek64P38CqkyxZWufF/0T2GpsKWRH18sFq7tF61juETo/S2bu824LjQDxThCFWkCh0/bJQF0FewOaQkxnvuXXNlKi"
    b"idMKer2SBJ7Qwclh1gP8JpuOkbK1l4LxUfcA40GxWpcg7apYB4+TZ3TPzfxRjFURxwgafhV3x/QD7LEeE8KH8VZKbeIKORm2yvVj"
    b"ADyylT8cqhuoKLNIsJ5e91w4c15kepukZ2DoizsEt0OCEtkBN2jVO4j17m5tvPoui69FqzaJrgHpC3+Z+QgaQzDHZ1OCAwj6hFCo"
    b"KYNki3rJnvMMqmMVfxoAXbZZgjA0ODLpMPH3l7Efs+NVoMnL3KyLZFQlqDmTZpTvTMPA48qSQbn9NsNicmM0rEY/iNGaP32X78FI"
    b"NiWbKUrOM/NGCXP9JLP2mBVtCL/0ef4CuXKHsMbe+54CExqGi/6zCVpyDwiadoNq1OcksE4tku6EnwoERlsp/ubbvDytcIh/9x/Z"
    b"pUpOedccyN8DjXjJ0Mw/hMA1k2DYA4SxJdCNaOaPRd0FM9RIusBEXjIlGToMiE0wkH0D97kW7+eriyBYHBUgSP4h5gW+7oP0IJyI"
    b"+zJNZNvt9ShBJq/hw/Q796IhTMIko5TiUtVLyF0nZpBv1nKVkQkk3JfL1ptNbtOB345+xbvC/4SMDLqnC4dDAbWIPv/OJpegsFRD"
    b"BuF+PkHRL29m+qxybwjiFgjGjslA3wr/U2UIirTjOhSLscDci3Qf5lcARb0GwTlYhKCZS9DoL8FmcrW/nSqdyS8NZXBvfDXya7TN"
    b"iwflGgTv4fYXsLV2y/NF5TxHpkcEr0fz26NKH7Ib+el1scS0CaVi+OqlpUjbPeIRXKkRTDzC9x1vRwmqOG8mIzDdbsMchaB8TdXr"
    b"OTOJmf0DWYZ3O1qcjQzM5QjBXcRxY+pshZdiI4woQcU/KzBrAsL+EDSVfVYKxRsNeDJZAzDejxydyOY+JohxR9+1b/90PLW9pqLq"
    b"4WD65LTeyzjL+Qpy17l/AfeJYKRcKowa+MztzL9GjnyOKNx9ZhXRKt6Lt8JIloo3awQTadGuHTo4BtBzCB7cWlPMPilR2uxhRxra"
    b"639mps+OIkFCdCgODUbjqXE3i3gcH6/hyKSiMQZsajsn1Lt1B/VKBLGl4HCuOxZx4WL97VEOM/6moojZ9UzTZD+elllawfEmAnKn"
    b"N2uI4Mm0e3pC2GLyGzz5YjahtlftPnmiDsEP4sC1IDvySnZ9gpOMZIaCt7SkGdx+IJ6WgYc43o8GkyGif2CvUsRDvZCeJBP91KyU"
    b"f/qA0Z9YgrZd2nvhuOAC6Yia8wUokVWBvsbac0NIVQvRkuN7ozL4ducVl2KWzfswxcj3UedS0QQ92aRwq8Fcq6D3hCByG2dJ48eR"
    b"5g2nRupDrZpd4cAwkv69IUA4JIWp4Drv7oQcCQVVfBAzgyc9J0y+lW8fhWe30iP0sNXVyouVwuRg19erIpvoc55wvc5BUIWFcJVX"
    b"UrbAezGO+J5vgDNyzBe9lGjzlWViuS5ePA0LdHCfVDKUuz9/+4OniDgokSyDq9GOHms5eImefBlKgeT4wPuMdA4fugauRDOih3g/"
    b"xunhP8VAltAVR4CeyCeoZiVZXFsqY+/g+JkjqPEzFs0/jC4JHFfUwmBOijgy4GHHJkYXFQ5+YfTb8XWEtmOTNmmZLn8dzHyGi6I1"
    b"0mYydYIya8qB2Pbc+yIZQXFz49VkiEbWBg8di8No2HfYahzK1Ts/G0+yIGxIt2laNr+J+x3szfxqdPc4rcEehSlmYwI7eES0yPvb"
    b"/j5aA5Cw/mmOIdSINzhhkd1jHEX3F5W2dn4r7ptoRKgPKcHD/BXY7L0sLYqxCKG50szULtsfPpn2WrSv/jUF2/KRfi+H4It009AJ"
    b"YwcHn1Ojfsuv/trNnTiUjziK92ZUjNIBvom5lVdiD3ytuSaTaUYToncS2ffo08NpqG1DMbipSkcJvAlHOrHn8DBK0FhK7A0uw2/u"
    b"3t5lLEHhpJod+1lPJmln4LJ8GXipkZ77AmpbIlsInWGbzq7AYAilKMGBUmDjQQM88h/YoC7zWo5pTSlBcMbMYNDe6jsBYvtTBjve"
    b"Y1ADhCb4GOtKjKx4FjTyi1X+rhbfw0VlkDlt5rUYLzSTjgwKCPqPuNP+l2oKusytt14Dwv4kMuD34iI7wEYTK9kV+tBOII1LcMaC"
    b"CVdHMTI4jfs3lFBYIgRfBvFTeu7BOwX2OjiKU0i/Ho0RY82GJuiXZs+TATGC09AhpBrJVVmOQhhcjjn/kY5fvhI9Ge7tOcpxRu/d"
    b"jjoykW4EfQXAxlr1pnG9EQwkDP3waXhi9Kw+XuxFLNMPR4O9cb5YDWCUStZLJRh14iIyaM6fYBdx9DaXHV77vuSR8znPRGxKm5vv"
    b"uxt4mAFBJu+fOKJnsD1m06BGuhXcKEIwsgX88+7KDFYFiGRA0vzx3d45MWQXEMOPklDEDlpa6wTD/UiZ2fKpJJ7fUBmC3FWfFwHp"
    b"q9ogMwHl7U6yEwukxKib7BBcn5mA0JaNU6GGwgcaO6P1Ns25tzduuB/p18Ik+sXESs+NbT13yRLElnoDa5fyNe4wFkjJsdjYmQbp"
    b"VfzeXV9lnAb1MT0omFvy+VZdUhOECs/Rojvo/rD8/dU4wcnmLqM6l/lcHiM1dTuxoytn4egQR33RCEG3Sn84SzlRJib+40D/zAPw"
    b"mVazazqIOPPP2/ow6l2wBA8++PtGdPUfN1V2k741d222osb88MjPd2Yvq81MzogTv9Bqdk1jCIrQWgI/GBJMbBHzEkb5zaFv8pSi"
    b"lGcGIYw9fjy0mpsxhINUC9OmNffy5668vF2P1LS+HPdFr7+NSYymHevh742xUKrbl7NKNysxvN9Hgul9l63ZwZG/M6CKo/1n/HhO"
    b"kF8q0PxCN6Iy18FaieIgTWRLCQUvz5YMZhxF39Y3Ho0MKgomtB7Skt9mcwY9v4PQHfabg7wXSvGHfyCRY5y1ysRa2dUF9R1gbyDN"
    b"n6B6bz6eHdUSXREhVDFHtJ7MJRjJqnDSL9bMyaA+dYKmx4uEFKGBCzY6Q19N0GFORH8mBcwf3wxzvJn92t+FEaN3Inl7MwYwUj1d"
    b"mgpBw/tssqFFKF00NU080tHTCcUXBhjqI6kz7gJScqN5ETzKHlFga7R2NeMXS/Ace5RWS3bwkEr9RHe9PgN4mziD5Xc6f5RI4vHl"
    b"hHxhnjgmAj27wAFaq+rNqAV5ePYJmpGuTSOcrS0ZdMtLqrjHbjCrVciM0ZzxHf9N0sZp4axKly+k5HYayrdflKLRILy7ZJA94OSX"
    b"Wza89IvnyDpFKWxOMR7CePJKMpOpBZmXf50VKOQGHafvMRiCTwAwmH2AkSTWihAAFVr+wvCbMLMqkGyZixL1pa0AjYS+VGPdIBA2"
    b"9/ai+ZeTdxlB/3gBR4fGUhX2dtNfGKhDv3SkYLfqhFaTdQctoPyBOgSjVs+ZKUufvQsIIt4uLYoZTQ7eaTDf6xEM9PUK28apyRxL"
    b"dwqH3sq1ejIYU+cCvhsuPepuu6MZ6yawQXMymOYwiiRGNH5kN2nNxEmg2g/X6hA88SfsjVybwhqR6afVBH4o+OVGtrZIOL9GYpeX"
    b"18GJZKeScCFMidXYBwiIBx9i7oMc7/zmu08GU4L5tfsbU9pXmFpr1AYbrnfxQvJ2/tBHaV+uI4JSZB0uEez74re3PYsEObU3clpg"
    b"ZNjnHm5BAuXYSlx5VSXz6XTyfj4QuKJmHYJXP7Mfe+5ECvT6zOH7Cv/cohhBZrOj2hdLMJw8tGFFo37OSvJ2/MqlYNYyg1F37GXe"
    b"KrPX1b4Tix96f5NPMPaqCWrsBr7O2j36rx/wOYpuG/B80tT9pOF7Mus1+Ml4B+fJIOp7aSnRgGbs8uxgi/UVJhrwAhmRnirrfy9y"
    b"BC1xP+/0fiW+ViuWiAAca5wH3du93XOCYP5tMc+e2xmktHcHjICpxJGhp0k7Q2n4ss+VHr+T1a4D8N2ulLFxcJzg+HN9J6ip+3Ev"
    b"Zp7bfNnaxajBtxm0tcxRnaPbXpyv8NcKSv4+7qWCif8QfbGwD4fxTEZcZ6L9njcaIpDqVkylvyJpdEW3e3scLoPhmWXhqZw+J+5T"
    b"xA5luv/RYSIXFW9zQl9+/2wRNDonKNm+yvbMMeTek99OLpXRmrFK8QlOaijht3x2c6YIoowep/0pEbR8gv7CKW7Ed87w3dXqdlAt"
    b"QtDY6DdBO2rhPg2mLoO/GdeiAcHASVnkbQHjcX3cKIEs1p8/+q39RII9/qRI7++aFwsq4eGxvIxofjDRwOJsFI/nnNBBjhIc8NrR"
    b"/kfPGb2/VjiYlEGW4Mgdkr4K3wJYIU8AsjRacD3A/5C/+b0mMzLBYjJ/1l+M1Quj4Y37y58og2w1U4u+Fk9dHEDc8oqtmtnrJQWj"
    b"HTE+CfProMzobzSgxtN1tpFBUN53/nEWiN9Zq65FZY5FZmWQbi9n9nUBtkbnoDUnxQ1Bgc50T/+pdgP20cwgGKx903ivcQgg+q/i"
    b"1wJnbUzcD2fduqDE3EsfFLhHO7Mbb5gFO9Pd64isWL6vDRkUYzIo8G5pTwMKqnHsJ6DbyAwzZNAGP0Tvop8EbXe6aUW3XeEAvA8/"
    b"vzS40aYMZhaO3muAv4eB8DKoE00Mswi+7KaiTKVnwhcSpK2WQhEzCEAyGNQUbDxzf+1CvZGlszMdyacBHmpKnfLg7m//vhq/FSHy"
    b"syN+B1Y/ZdCkNxs9CEovvESLjq6IT3z0T5rwqNJ19h0jI2em3v4Fx8WxqgMU3xXdet+I2Qu6ghu/cQb2kqBGCZqRooNRPHQie9l9"
    b"Qv3kG3/PvrcFguGXZe1yrg7f+iI4daZWPDhOEDwRsSpEIo2eFpXIHPS3j84J57ky6Hja4z/+eXH4L5oOByNx2l46QfHy/Z+CplSn"
    b"zynW6mPFH1Tr82Zc7khF5vsElCH4r5z//SIRY9g4QVEoMqtEffB/4Zceq2IHfd/2JzkEhZki+PfJTqpZSnQuNZxADlL778yDX60Z"
    b"06Ps6eL9OSVq//s7N3EVLTqXkdkOvnvibRDd15yoPzBK5nQfRBTbNvu0ZKXff+XMgNeaDweZcUOZ1aOF/8NUqpQmfsX790OxmyFZ"
    b"vHkvvhh/m87p3hKMr2bZ3OentyIyyD6N5cje0c6TErCbmEqplRB62hEQ0jC9dfdcFfvnn3p+X+z4ZHoz7/QG6KS7pVqvlahvBQ/o"
    b"uYdcg+KdZSQaYthO4rqi5BfSmd/S3t4qQQRkDaQfU/5e/PEqBP2dEh+4vBtVCNpAA0tfIMG8RrbCsPpL0Io0MN0gPgzMUkcy6XyI"
    b"SJuDdGwvvE+vq2esnAwQrQ2Kae7Kj08OK/iigv+lD8RbYPQfcubyQyQOddQpxNZcPwkOmXQVIWjTAVIyHVFEjqBlM1CahK/bcyKo"
    b"u3tsLkGQRfC+o60qMhhsDvCheJR8nyboD3u7eThPLO/0VQZ11kF5ng6QmvXIxKMIToz3w0HtPz/8PnfRGNzFVbNrZrYn4xrn1H21"
    b"BviPtRoET+4n7sYZmdfwK77mUXpvBh2DM76pS0aODJJyqoAtJZoV3Xjz2lmvYqM0TFCNRhNSaursR3+n1tKzbZ5GOOV924qA+ruP"
    b"jBZ6mOZVneY1TmXG8xY5BFRmB161T5BtWH3CO40RFCKBmudvpZq0Oj33xNSR63PR8NPv6VDH/Q3nbcYV1QVtvvBSreD6PIAqs92V"
    b"UHlxgVnEDsJxndxZ+vUDsu8YeNcbzB8f6Sm7KEGl1PpJhtI1sBitB8tNEoydXwkgbongdlqpa623+TRTiqSycCmCIisag0kk1XWh"
    b"HYLIM4t6KwTnUz083NtsjAHIoZh2OFJlmhQiAxs7AlCmWbfy7c1WtrD75ya0RNAN6EO/yZuUy4kuzJ5cKrnFs2SsXw+HHVTRosYa"
    b"gLE1CHjvn22im80QZKYKHdMhNlshKP9T3w7+DZU4X630MYggxw6sCDbZWUQK1ahaTovKrL2A12IBh7EkT241o0WV6N8FiF9vkNsP"
    b"hplxuoksifrcfZ2QntrW1YsQ/hxYldc8boEZLLP8Tk7aC8YdNebmrlyDjRBkUgdPulGr3SDBD4cEaRYbzQf9aD0WQSYTYWDr/HKQ"
    b"QH6Nt81A6uKJkZfe/gbnr+vCz/zm03IjBMN5MH7BnWm/35wzKjwfE/bLAkYXJb+6RDY77HMmG4AbjgQthHbNOmGX8GQ2/dYgjhAu"
    b"D/7TZbO0/ed9O3Nk0kTz7rNBGWQmzT+iAYuA7SU69X6d/tLuYyaGrc7gTSYjg02xBEEb7By4Z2fw6vnyCrrcCEHmZOrJ0HAdm7XG"
    b"ALLLaI7o7CY9e5Sau6zCVnpqBoPILWLXDKm4myfe0kQTSykyKM2t4tOlu/ARfDKjPIgtUrrcwQVObS1+rUa/iBB0F7x5s2ld7DnB"
    b"qBXQ5eKPrtwEgnlRxnylJuhn4Rmxlob3E87hH8ekyjpqlOAgkr2jgQq2yV5cfl+csN3jWkTS5SvhyHhGRKGjzmkwWj8PT8tNEIyk"
    b"Q2wgEYJfakqHfnaoRb+INKRZHwpHSUA9LAqmFGeok1oyuX+JPrXBe5t0Hm6VJzi0MuNBjK+RtYuTzzQDcE3aZxWSl9KANI4de1+O"
    b"NmdFiYo4a71Z6uUSfJXzlz+8919VWGtvZzeIj/+ALOAfNxMQCqRCpkWyTOSDH2UyeEC2pb1CjQ7dK1G5OkFdGnOcw7Vf+t8rpIMR"
    b"r/TOENxL9VkrpNE0MfpJCnveoJ9cAr3bf8RON4MV8o00+yTz0EuWfGHSBEHWECJXrL/cCEGoKdFJ61Y9VJbgICOthvpFEFdz8TDZ"
    b"ofk9/Cmx87mjnSY0BGMI912CsJGkjKrFClVu29r97FSa62Fi1EqvFVUjqIGfeZJLcO+qdV8TBDlDuNoIQUdhcqaCe893HKAa7fuZ"
    b"alJmXJmgm5YsnesgUTCQVi7yJGd888/t8klFLbOWnONPl7vOgP30CWP5Z81kpraHXcigmUbCUbBWBYKvAWmXJ7wieufLF5UmCHJS"
    b"O280ko4RuV93j29srJ4WJ3jBhLDnJbUqEDTAG/zl76O9b39DauT22pFBUbuBsRz/KMETedvdx1RkD4zsR6sFAlkVnNJJKSfGFg75"
    b"3tHBt6wr5QkanLxl8lWvNJFQm/trjmen+PrI7SyGRu9kMHOBV+k4S8YTII3xWd7fPiqYUKxNMJ5Xc69fbcAZFd1Y3Y6HGAJ0Zzrt"
    b"LO7hgZGZbdGlA0ISA8spaR7l8APnNxq5v8JpiXIyKLwGkwrZsYyUoL0qGe4akSTBUacEjSwZLB1OuGuy+KL7Xx7qV4QK95dMsg4T"
    b"HncjdhDcgYkpI+DfdAfDWnMJ4oBgV9xGhSYvLkpwLe7IkMWGL3Jfeu+h9tHyXXoGp6lebUcGwX+bfOZHsfd1DkHNPdqwZ20WCKQH"
    b"E+VlUCRvEUZL3D8+eCgP9NLu259x7kItmp4vdc2B3048s4x/3AsfbM17QH0mMjISrmYHJSoMN1LmuCVNyrer8QSsHRn0jvaNzIWV"
    b"30UewSNtAArlY0rnfmtmAfTMzsGyMvhOug3wYoqAWv8QmbUVhc6NqZHeBEExMSIqOaqXzufDtLnTsR+DQWY4aJR2ZLK8ehvjigdq"
    b"MZ9KOukuJABOGiGoJkZE2Uce2DdSCfaxwyLwGA/LKtGjLIKX4V7FuzTYHAlPBl/96SZcGXKydtQx+Ad7L9KucHoAaC8JonRtUsy8"
    b"CNE5/Mpp590fTnntuY+RpaBb9ay1wB1H1Igd/OgwHtA/PsKeSvpaTwla2QQnZZWor+f4BN/28XswvqeeqiAlngtJc97E4pfVFSlu"
    b"OCAZohOE4CdnSgaD7KVU0hFAc1l/P31J+r2KZy6GyvljLw84WrQZO7gC4zsZq27HaI8JGtkEt0ulG+WctU6Ll44ehqgSwQCQ8JXn"
    b"eOP4WiNalIicHfuFg3SOfMMTPSWoZxMcliQ4yX79wqXHcbU9PMKZpiwlsmrkeq4pgnrsF2408fJPgZ4SBJkEbaVkWvtO9gvebr0N"
    b"H8F69vrHV7lLoP9tEwDf92p8RBRC8ChMbfSOoA0yA3pzvszz/4yaFz+KF373Tl17/Qq/NtFIm8UCGtITr6ME/4kVfn3vCFqZBHdL"
    b"OXgSum2TjMxSRhpcub5V907X+Mc8jZsg+LG/irsGCv7S2rvscKb3jqABmkuqOfbth/OCx5293d26+l7jt/t9oD5AYf1L8VwwdHyk"
    b"xy5DdoOWaarIfIujpcIon/CH+PWl3LTVYWWCVnKCFZmMpa5fejpuWSDWRHykoooEayatLbW4dWmAIFKfzs98//V25aU/ydtr3BAK"
    b"z8CYd3cBbwlYhzhz8rSnInNl0MwhWCaWENHludwRumGqu9+t+DhaRpsMbmbphPBpNUbwPqxuYD2UwQemStBUK5rBSgQlG/xB7gj9"
    b"b/aV8vWz+HTjd2rUj+kHQNTiEZaI1VvYXAQdyWAuQb1Bgm+1wMtreS969/i/q2wa3pDNeN498rTrdQnep7txCvvU4mRokJN+l+K5"
    b"jp4QBEUIXi72/JO/ACA3MXJSXYQ1nuilDG9i/3e0mip0NDTFOMGTSDJIcniln3bQTNsmPuLJLBZ6/gffqwNhkEvwqcVaEZWWagbx"
    b"+E7N5Lb8BtkePKaZRPv6c6TD6VQ1grAewdyuIh3cej2TILWThfIyov2CDnIBgnl1XvnLmgTTFNl+zXjCgWPdgxGMeAciNt+8FtY7"
    b"/+10ZVDLVaLC+61MgtTwiMX6E4o5rO8HK3ViJEc8TqUJ8dA4U5egPT+6EfXvxMnGZ7+uZftQLWat883gCTMzJ+Py1VeLECxkhQQJ"
    b"iLAewfS+fVRPCJ37QoOzYpTgPdh8B/bFcW3KBBEoMB5GAYJrywUev3hAvV/DgmiZWZF6DWtuclWKRcnOT/+z6wqo+MkpJ9VQ7oyx"
    b"pJRDp2J50Xw9KhQHeKamJ5Plzz9fs9UQafFNVQfQ9Do7SK/v3JQrRwXWCYHMzLZceE4LZnp3TFofXMXMmlQhvi2amccuQVYxQdsJ"
    b"JmR3TPQpr1qyihNc4hJsctdOhuB+awT1unYQA7pxmBkRzK+6xyFMV4G6jmRdgsWrg0LRF87VLLFly3AdgspoGBC0ItbRBurroJPN"
    b"7Y0C+krSlsnOaRa3y6L4gKwUTYc4seXCI/UIpu8yj+oglF3PzYjvbOz8JENb62Rv+yIEVxzlwEmcSZk5N85VlKD0jXVxu2ZEnzaW"
    b"6DKsEU5IviekRAmq2FCCbZqnfOkFtOiiM/d0ssc253GKt0GfK5yRlIaGuFvnmbJkcKfOnvf3+nM2RhDikYqx3QVArOXPGyTpO8Tz"
    b"Wk461mUIFpdWaaKf2K+RLTQyCFpKrSqvL+JK5Mmlj9LP/k9qFwSF/Go4krXdVILFXdHThe2PeOhYFLsNGURXHIVnnamnRTXA7vVP"
    b"XDzP87W6IGiLRfoZHKvkTNwf48VsxQk+UKKCo4HJG61oUZLAuK3XI6i7BMMTh7Afuww7IGgWKUZaskpIXeYRLKpFhaIVRCrcmnCz"
    b"pgymBGa287x71XsOVVZJh+MwxMMh7ugy5guYG/My1R2neUahKEH5+hMlwmYNjL7QjicDa4WEAUE1+BRBfyi6TGfKEYVROITRz1/h"
    b"ESyqReVnSwzUoxp4z+/XeSghbSsJu15QP++++yzYDdNq8A7u8losnEUwVVRHBs8ulZnqACz+y1oEs9Nb1SPCQ/ru88ynCJ3yw/al"
    b"wkGordoaJ0d4o+CjlwrC3uwMTo2AcNMCa0qemq1cmnDIsfnEq90SPDSKpmLRZQXxqp1Fk52lpr3ypKNJqyPcQjl5VaOWK+MTpJ8i"
    b"dLx/mlU8g/yCgjkEnynqipZqESNHo9cYmU2c8/bq/WqQyp7ii7rzYGq3BM3iuVidSzDRfsk/wOfUXKlxkq4B8M7vVreDqpZNUK8p"
    b"g7/k5udQ92awUF478GQSDw55Y8F1TlfLjRPZZVX5Kq6qR00ph+BaZYIufyGU5a7PV9KKVyStJEG1aGVisexAOfpp8ZHKKQ4rp0hf"
    b"XQaFxyi3/hC0SxS0+ARrdkCntsk4odcvV34slNN0a69XJujxD2dCxwSNEt9vKgmCckEZFEqPFBHav40frVG88SLPPlX2Rb1++/7I"
    b"oF5iiYaRbNdVeATFmFheBGfLjxRpX//FynaQjGwmwcrdat4J0gzBjg8GKbMbsgkxp+dAK6IQK4yU87mDb+5uVyY4144M/kP306VQ"
    b"1jsNB/dxGRUw4RLM16CVRoustTl1uF91ePLsk1HTDCohQaVLgoeoDEEbouIE/fBPBJ+frzxcj6KqBC0w344vKtNcmsB4TN0G9HYZ"
    b"JW7xZBDl+C569cgL3HsBVz2GEQE5E/7HawT0Wqg57S4Jkh1nkSmVksESBCWwdhqAswv/T52mX1h9X9xs+1R9k0qb7kjDLBgRYKci"
    b"WMoMGzDhtsg51cHFS7W2jqhBUM+Ujep3JdH3yvuBKzr4ZqdZ7VINqkYyopdyGvcWBnUCfmGM9yoTFJRW0qLL9L3SRhi07HZIEJXL"
    b"ympKQgalDKduFRRe5ZJG8I8mG1WfzZjPUi8bn698T674zqn7niu63KkWzdqHJJn/0GR8LUEwfTbPgdrXFq6c+DfkjBa835Vq7wsk"
    b"Kx7B+SGemYsjcRLKzKSt1hwmtboWNZTdDOtxvv7OTqrni+LdmQGInBhZL0GwgUvBh5VvN53gBIAGbtsjKOL9vgIbJR1XMSGDotUy"
    b"wXHl+08XDYdg7f3xJH9MlNnRodTvMRrJmJUZJ9i8ljI5yqQiQSPa6Je/kdi4a4ImJ3vZ4kVzfo3nPPQGCHo31bfzzfLCfzFJsFWA"
    b"wvO/gJC51QLBSRNWcNcZklkCSI98tBqoG5Xw2C3hRXx4X9MP4nywvVzz1kgQuAHWZ42glMhGnW3XDKL1bTzcbdwaAKW2L4qRaF0q"
    b"2Ke222OCgtmuGRzdwo+3kUtU626/IWBLCDrXcq8aWZujGg865BGMPbnYriPj6Kpv7zcebhmldpbKym933ytaXgbt7I6Ypq9xGyrI"
    b"mXWwru6QZ5Rg4vBqpV2AxOP7elNpR3LUlew1uNYO6BV/m7KZIxjzAK60TPBRjA/VphAyWqNuOCjYbMA6ywQvtUxwgPG3mlqazh4u"
    b"iT9Rk+ByNDUzQ5ntWJvFessEAW1xbMz8hamerReaStwWyyn3RwaxBqZ63Y8tpTmCSrAJvtpMPne2RJAmhKdN8D0YvaM5Myh5ty8h"
    b"qLUpgru9tYMSrp0RLnmdwugkas6R8eJA2mle2wLMX0zrMoKd8IG9JEhO7LWbI+hl05zn0N5SX4Wm7ALSAyM4ziAYsR/LrRN0nFHt"
    b"h5sjKLtq1AkK9wZ1s/ID0ezhWa35MhghuNS+ED5caAPbYvls4JfHHNFBp1B9/WDg2SN425hicYlcJwtsxV8YoBOd2J4MovpOmdAv"
    b"M1fAfTIdgtOAFvfXrzXx/KSpDPudWXKYo6kXrM7YZZDnX5oyQQFB/UIDN/88weYpEK/L+vuRoGzX7cIuf93AZom1HXZ6PA+DxJrg"
    b"S+X3G0GLEJwDU1ejkxKZD3srzQxKITTRMwr1lEMpgqg/MsgeWzYVmhL83oni97in/2DK7FPD5LYYz3RXqhAasyeDOlCsSHPadDQq"
    b"th8sfo+vpEiGxe5GLLHeacXrHmx+Up0xESQETTD9S7a/XXyknk9ZT2fIjNi5SRP7cp27gtPs3UWNEZS7ICii4nbQvJayKNrdwDHi"
    b"yRxa31deDLk0kgmc/rW+XNwOHmgpBHXvCdiaUK0U707RW+rTuhhHHLogeBmcLHyLL6VVfK6yEaCMWZ6VO3hm7rI7IgjN4irLWOUT"
    b"vEOgjezI6I8+XueupBkkaLXfHpriM9yGRXOEms4fW1sha84uRWwYWqx3Vx1ck3pvN7siODkqOlyIHMct3uIQhDSeXWUz0qjWigGl"
    b"qarrVAP6bgiq+A4smIe3FlNqBpZrBtbDgH6IX6xFUC7Opje+jGP4pS4Iyvgfl7hF5yY5BE0qdIoeyOBkiJ+4qH2fGcIEwbVpEXy1"
    b"uKUOk2aR6zZmfFFhImxP/gr/64/UIijMHkEymN3I4J3iej6F4M1YHk0An1fmD+qVeDc7ZFHJpSGPr3QRTRRXV7oX7yT/IgePEGTm"
    b"J+8f1SM4NSFEDblDdOdqsxOCj8PiWoIbbSMlkcsWDKleSC/MnBq1aZK5i7wo/uvic+w8l6CtBnbSr6eIulyzSF9lT0O7y+iCiJ+M"
    b"OiF4u/gcs7nRtgUTNV1JU+ouvCqUWIvGPZ02txEDE9nBaXVqBJnrc1lzTPBWhSf+4sX4I6a0CcEKqu1iFQ0DPccDzYEuZVCPy+CU"
    b"ggkwSD41vyta/0Egv8aVQX9zNpHWOihBDM7WlcFHyhuimFdmTnWTdS1OUJsSwcIeg/A6UPcNnnB4+s6WyOdZXnvBg2gaWpSt0CY2"
    b"rdXEoykSdJOBITYR9Iwgkh33kti602k5S0TOsBCCwm5dt0wpPHauQrU0kHS9MtTqdcv5htebJajWXn/eahngZYW2NNmpQ7ulucfi"
    b"udcTNe+reKD6IuW1Ct4/TDiHapbWOwnxQmOWk6ocdasDguW8dvuEHztwro0n087Wa5Wg+RbJjWXUqGdjZBMEq0tLg+aiTpfg1Jvu"
    b"k1o0L6H0txkrCDZeFM3mOkUKD64peLyiymGsZapicqbZXzS41QI1GufBxc4J1oqIVKzLRpvqfcwPxMg/1+JS+7qWKYP0IInnG63Q"
    b"A7DShQxGn7uQSk1rQyKHmCpvTD1jS1eK2onJaLAObTJAerrhUMMjuNoBwfIaX097z8Z5AJvbCuCBwoGYsvvJjcSj6KwcJ3ejzsgY"
    b"VOofpRNmMSDY9nZcdVpSZLwE5iHfmK+AiTp1GXTG6uMv/7zzhnvUuHcfyGDyOGTtgWZlMEbwVH9l8DnhiXf/50/fz/vT0BnLK7uN"
    b"Tb6HSziBY5JSj+yUeoednpPkrgpNbxdFRT5c6nK6twS/pwEN/No3uJL7lzZYuHy5sRtTShgg/AfxN5gsQfNi4jGbrl7FJu6l3hL8"
    b"9+DjTzo+ONfJ27Ivnv315ipkSUP1Bu+OLgL/bJzIPX2RfTgDaHHJbVgGYznElre4r2MH58BVC6z+My7BbYxsbLZoBw3eva7RZ4in"
    b"0MxIqHRd1GJvtRuWwdjEFbS+yiCaozWwRZ4nR+ur32mp7uU6J5CvvgTXcWH/6nXpeD/diOdMMWq4Gc4C3V1llYXbPsEheCtwyZq5"
    b"FhOJWSHFADk00CDqrBgRGbypJeDX7KQacSr04f4x04wlShK0V739d+c40aAmNjoXE12/mpDiBM47BN9vGwmCwTTbTBK82UIwseqv"
    b"v5P6S9BacyygDQROMu4VsEDkpEWCOuBl1V23dRebj6bG83gzucPXXj1iY64r6vkzwgv91aKmvqQSVZpc5X5BB4e4gT1IMnxRA9gX"
    b"wuCTHTshkXbRIo8m6QmCDW/PRu942Xv8e/X+EjzQREoweZaHE2NMmjXo8jBhaz72aEog5jgr0cMetUieVFxLOM/NEvRcUW9XTlmb"
    b"NsHia9ZvkNSVTY4ygcnsJG52f1Q56e+dSfofQ+8h1qKvj4QjaH6t5TWlPkFX+M5OFWC5uOgTQBkSGTwN4gKy6lcI2iT4YDIG2HYJ"
    b"olj8GCUI2l4V7Okeb2/ji30iGKv4rhBJcwZkJfG2JwSMcaNN5/dxvM7kIVGr7kPo0fjRihgINGiboBdEqe4AGD2WwXN040KHoB6f"
    b"hEtOfPFGo3d2f5Kg+Cm+CyHQf+3Gw7NQi7a9DMNzXVQ6cwZ6jwle8ggqZuwP18j+Xs1qD4Uz0Tf5BEUUU7uEoBh4rmhxWgSpGZnv"
    b"c5eF5RFUYy79LQ080HRmiUdQ4hN0u1SlqBYNtSpaaPvsEe+WVXp692K/CUJK0BsZ3yG1vwvAhTYJ2rJLMNFZh/iBUbTpArW9JtgO"
    b"qgS6t8Cr3wQtf6wOgiFaB2Abm20RHLsbtzmfL4yyCMrRXyuMiLTbgG8FBE2wuNxrgnTzGdN70/XArzhaaqFfWYkoUGqEaeIunaAU"
    b"jeglhqDSKkEzIGiB5TO9JmhQWVh133TnHv/Xf7VGCGrtEdSJENl5WlRII2i1vKopJIivnVnvP8ENdzNK7bIQptQ8K95kbVONBhLJ"
    b"GmCyNh51Dhnv5enij1iFtRF+v2lqUyYolrxV5x9XaYHbAAsS64qpuOE7UyO+nuhi2cqsjYdveQ5M8+w7hiC+DRZ7TZCwk2yvKO6/"
    b"90s0If+Nhu5oNUnQcHWFmbxdO0XxmmCaO5p44eDAvdczvSe4Qwgi5r1UbzS1I5Xg7zYOI+GW4Lp8JzMJyh0RZMfSAF1q0dxuZV3w"
    b"24TMtghKeAjZ+qwbgLo4klRswHdGTQDKNXGNmiI49Q1JyoW6LkEkeGu7IGlQ83OTDd4QArbvlpBY3vJtDB2lXXbK2SluWWmCTYSD"
    b"Yic9T+UIuj1fhKAu2sEINXpDXvnhWe/GTNELND1hVyCnuyG4YCcEzQhBfcoE5SoEJbrzx+NcTdawXdbIEVo+Di2RLk2LIadG8Gg3"
    b"cGRW6L1PQM8JklFBSqzHqcX7CXoXoOvzSTuFCBrl9Uu163A73J56vxMtmkVwl0OQ+vjRcunLTd6PkozYQ9fUIbgmpgf0jNiZBQg2"
    b"ciCCqQQ6SMKd+KLlEoY6r9ZttkyQhlqUDYkLv51JUGHvaRoh/bek4Pkpwa1pA8ztPhimEDSVdghKfILzwKsvReOJVIJUlwl5D9fA"
    b"fjO6gNnv7mBjtYoyaIOWCIopBOcl75uuqlkExYiDnyeEk/o9h1qYgoFNe3VteDI+wVvsotjXp0DwPP1DwrpZaYl6uwhBs76r893Y"
    b"V5uzQhCIoCU7KHAJCrQvYGTFsRhpb0cFCi92JWd1yA3myX0d2UoXezrFCU5yCEJvfMTQYW02hI3dCUvQ48Lcz/OpE6CADOoN1H2Z"
    b"2SuuX5T6QBAXIWhH3tcSQTbgk7wye9x0W6lv17IJDtMc6xoEjVWh4bFohaCvvNQMQailRWE0ItU8YXLtnxYzhHYqQb1AQNhA0oa1"
    b"4EawcKLPBAVvggtZ7kSDMohAhKARk6yk8w5Zgq1vMMrOoLdbU1/zUiGzTeuD+Er0bY160AJ3kgue5TXjL/HfNhcjODGmQpCdvKtw"
    b"yuvnK1V4TREnF5LYS80TnEQRibYLJ+HKeEEtejGeoTDLT896ZhCAx7XpbexbnaB35nV2crL5aILuN6v62lGNERSYe1BZxdA6wYjr"
    b"CTtwREsTtBRXdbBu+ASeaY+gHbReMATlWH1QZtQpZNG3TjDiej6+3gnBcs0k7okO0cqbddioC81XU5d9cIBDkKDd02I1Xjo9tZYJ"
    b"RpSmCWaAoB8+RHIAL7Xoi/pDZAG//yIaEOrBW7TY42iUoHJMkKs7IpEwmmuF4DBiYpd9hR8jaAa6Mk6QsBU0eYoE9VnQorzzGo1m"
    b"d2KE6a1oMOnJoADojVhwZIApWMKo/bgzMzIYdxaXWiMY9e4e8iIwJfoKF+hIj4onfasmTVEGwSszSdCca/iGIDdOOR2ECjGCu7f9"
    b"Te9i5V+zgqtdj+Dp35xJgtpyw0GsylNSq1eCnLYRIciso0C6YIgxgmtTJbg4iwSR9FXQHsFwgHCQxA2j0V2Cc5sJa1QcL1usCVMk"
    b"uPKzs0jQbrwqDXlK9B1h6G77kG8BIqRphm5EnaBfutpGImY3haDdCcHaaga0aAeZX2pBqOERnNxw6OnpjT4UP26DYBiixNa+dUOw"
    b"prP2lSemQlD1TKJr4ChBS3LufSFUutu8qdWK6gxnvRnVZt0QzAx5809eaD6Zy4ScYe1GcQkK7glLROwOiYwtZjGyWiKIUgmi7ggO"
    b"Kz9NCwR51TfZk0GJrF6kBG8iIGjrv53V6tLSCkI7/Fg95lFovZPB3GtitknQZO5S8622hCm1G7YOhN0bGff2xdYIinwfAHfRJVPb"
    b"DjZOUOCqaCnoeHL4Udunv7Ca05MNWiJoBWNm94Kg2GOCOkcGEVCoL6j/1BL4SF66rxU7aBC9NeIS7KTEK/SYIKWmubLnmZh9G8ga"
    b"3dfiHTn3brclg2EAY8TvvJsifYNtBk0TJD+6y/N9GQSSQ5C+xjgJzom5bWRiG2aQaPH9ZHeJ1EnPPai70NVoUauTEZLd49EDGRRt"
    b"csi0K/xnpVyC1YRwP/uJnQ8d7SSVKOiKoNpggaxZgrQ3Zh1ECZII41SktJstg5MKDzXJfmKH4LUBZ/bCY4Ix35h2GOocguT4QytP"
    b"R1oN2Ah+MpskXwbq3UFwhNokSBjsxgjS9ZYD6OKVbuQRlNpwZGRCSk7qTNjR6UsMwd2SD3NnVC2PlNXZLEcZKFokmnCEykEqDAt0"
    b"E1oAZKxv3a1B8IS3L7sx+3bwaIzbvB2qKH2uwTAZIFjGJCp5BN+cFgQVTUUhXqLgvKvBzdkneMNuPhuv8NKicYLEcd9wXuu+eJwR"
    b"qabd+k6dviDbJaiDfsSDSiEfmnt9215uWwa9LpwHbgTGxnCHz/okAPdvZdzck1kEx1VjqBtkqd0ldxIZfSNYRQard6kJ+QRtIAUy"
    b"qEcICp4ns5NLkE/q/32qKkF6aroXycTP/YTd5EXrEPxTtNqmDKLwTPBw40RIteO2o8PmsgsrWU+ny1XracShklZdjwslItlOANYp"
    b"L91u4ZYfS+sj8q7znsJ6wpjPDgizns4Wq3uizqwAgFkT3j3BGiHTjTolzZSTTlmC+iD593PADQjtSzn3niWDT6UQHBUiSE3HiUQ6"
    b"Q+qoRl8n+XurBkExJSi8P1sGBXdDEhWjbQ2A7dxGQD7BD96s4YmGwh0NHmTUEUGheEowqUWrE3x+LVep8wZEsH1ruaODszu5BPmx"
    b"0s5Pls4+JXuvEgS7ksEaxYk/quF8raT8fhHy4sEYwXmF6rDl91WUweonYUcIRm9QGXdNsDRJdNiG6c6uXNHMNph713+8YK0lT4Ap"
    b"TLByUk1jRy1GEL/WEcHKSRn76eHUCT5MfzkPLsl4Dbw1VbvnEaxfD4XxAqGmQn3WCOKTqFWC8QERToPT+/SXkogBfhqAR/jCdT3P"
    b"DhbLP40yukqEeJ+MoKm4K4IrlQ2hcW6qBMVngbqveZ77Hj6d6kcf5BL8eo1OtTAIYyewqMNu2kW9infFNqefa9U1jg8IcT9u+tWm"
    b"wweEVC/sVi7Bz9Vpk3E/eBgN6YUN3BnBQWUZvFQvsT2/lC2DvNyDO0iigm1J09IS17dDCU4heE9tgif+TnSOkQUBXREUKhtCq95G"
    b"MoJZjmC4bYywidGD2ho4l3JfkCWYLPHVae5CQKKfPJiL6XkZd2YHqxN87mKrdpAng0wOcml1kCJKphp4jWrDvijZntoIbtToCcHt"
    b"yjK42ibBlzleMwqspePSLC2kaFErDLeV5gn6ywSVKEGlO4LV+7laOaAmIyvK5K3wLYNUfzMIuo5/4wQtANHLvniHZuA0+bEzgpUT"
    b"FE+3YLqFjKwok/2HB+vOP9f4Zb4jNfA5mico+PZPYZMy9JzY2ZNBoz2CKFYBF19w7zS4Zyuj/GeFU6B5LRoQlBmCAj0ctTOCo37J"
    b"oHcWSex0zxfcVBZDcEEEC3xAdkiwmV25WHdWxOEW0HaYkZG6JFjZX/t0G9Ep0MVYZULQdADteeqC+nOGtE0/BOZys9Dt7Kvmy39I"
    b"0FC6JFi5Sl93U8PFLEXKELRsESPaMxPI4IdsAvtE5uzT0wmiWgD/lswN4S9ZPXErrStkKlflKv2oTcNs+tNLk4laRLRBJvBkfgmB"
    b"ucGqoI28PDZGKi8LLcl8fCYcudnTStdVqixGLMEbvAC2/wTbmnTOJz9rr/pJW8MddrJHrNvnROXya2B5Ecy/64PeXpmblspLgKV3"
    b"F4zRmzCqVui1k6ltYYRxZyX6OgRbk0GDiZMPuRV7fxe6bayTsRRMjj41Uj3RbYzgbYiqeQBGUCG0I0PYHUGpUtdWizIYVNrmIE7r"
    b"uSCaTPBeSwZvrUyyEyn4jnKAjyrFGsh9aqHnBItda+3cEPRHBnJqq77eov9cc4RUc5d9lQrLnf+dsjDarUNQZQhKyfhnNgi2JYMm"
    b"J9cQ+6454osCQZfpybJWOVNgkXPUrtTsOGQJyt0S7J0d9LP/UgbBeffWdcnU6J5dpR6C9FRaolrtENA4wUU/pO6OYOU9O9B6S0rB"
    b"AMnCghaP/OkrNbJbiVxlA655+vGfynoJP+v6FEh6MrBbgpUTo60teNSSZpASTHThi17SpsJDuKcPVsjZPB/K4CQcQdQpwao163+5"
    b"NsX70gFnydp8dUUyfv7NmLOnZfGGQ5UxI7hbX7RyYhS1JYTuIC0ncmSC3qAxH5Nx/8qosvFXGGatugVFPIeqBI1W7eAwV2ULdYz5"
    b"hIz77b1GCMKOCVZO4LdEUDY4QU7cysxFCOoVHGqSzHntf4AIVnJFw8P0vOOdUId2sHJA2FI8KJuceZUguMYQFKuERE8CUrCVz1Z0"
    b"33wZXBbwZ+kNXuqOYMWAcNKW2pAtDsG4n0AOTBXCOlWFkMgiDoAx+EhFgl40IXhbaexbZncEq4YTH2/LLvNaXOIyqOyFOvyiVZbg"
    b"yHdlTHCzouXAsR0wDzokWDWkNxba8qzA0wbA2TKoMDMIGmWe4Xv+fzxxRcb2wlbZODIkGNnc7WSXMlgxIDRaigdpw66QQ9DRsn52"
    b"RCpHMCi9POcQxO8aVidossr+ni4JVgwIn5zm7dhJzWEH4mhW0iPvgxUCekZxXQyVPcSfELWZk0H0Y9O8ncSabIHxCq9VIviXVQLh"
    b"kOCdXw9uFmH8uyKYPRk0OyXI6tOCtjymMMdSDYJg+Np84AXaQ3QK9IvgsJRb1q5r7O6vYaYrKdmu6I1tVXhPaAf/wcc9L3ALW5to"
    b"EcyeDD4/1eDmWxm+9FrFiOi3btXIQz1rkFoJ6fuVVGvx8sIMEtSnGtzo+dgnpTSIc3156f2TfJc1xXRMdFIaUcgxqCoCHV9Lfcqp"
    b"pRBsJK8Us7C3f0T6xqMVS/Tih2luVsW2uKB21+xbJ6+GpnozeWnjSrndO7L9w3JV1bPmfu3IeMsy7p5gFT+gtVS8VNIVrU7wVRVD"
    b"tbIhBGDB+dodAN+Krc4Jgt4TzItciosSY/lefLOtwpoEdYD1jjb3Za6F9QqxbWtb88vtEnQrCdQo7u1WOFDEjM42fQ1f727VUlhe"
    b"E2o+SbOJ7QrzpXyV2lYdjmbd597Q9/Ct7glWUaPtOdBcvWafroA9+9rGhyWWoQ25BC+D/56szdF6QHC3NyLIVwcol2Bpg7aF71Rx"
    b"f1htsHaZ3K4OewCwvBZqzXhLlb6vfFIC7XjLtWsQFNAy2dqmFwRLR4StqX6Vn1X5TuNppasYwQoE7chss8gWKed7AHBQ2pWZbkYm"
    b"1+5WYPE2jB6rTpDu+K1gS+m4KhGMm1Z2CKasRPO+sAJBu9bKF7LbsLCNzS1rsQ8AF8qroanGEvlfWEWYVGzL1Qk6hnngOHSSBXpy"
    b"9YWgWs35rUJQqXaCFvOtj2NbMvtCUKluz5tRAnnqEDWd2CXL6L9Tj+A5jCWjH/wGZQm2NvOq+U5VGybRhTpVtTPfwEjS+0FQKEtQ"
    b"b0kEM1AY55lX1SAYSV7IdQiCn4FY0PuiReWU/P1UgglZKxSXmqGxNCoVl5JJtJs1CIrgoe6r85WTMk2n1gvdBrNez26gPFjxCu9a"
    b"+1Fo94eg1KUjU9ShCgUVdUeQVZuqNasEjW5UgRG+qDuC7PnAs0uwq6AmeFEjMjis9C5G/yxCsz8ExZkgqAVRf83SCm2yqNJl+T2W"
    b"4ALuEcFSERXSOiKoB1F/1BLL44pJmf1aMih03yHDJ5j7WAh0SjCpBsqX6EnAVIUgOmAiKbFPBEFxfm1ufkMU27gQwYhPqFS1g+V3"
    b"I/lV5pS6fhFUq7ljDV+wgAwKTRHEwe6lZa6HDIag3iuCxZ/m5fY1QUY4IaBERKNWBIgqVAi/ZvRWBg+6l0GhEMFkch1W44ertMow"
    b"24sLO30iCLFZeGMOoyuCJiOopmuN6b54sKoWrdAqcxRqTmHYLy1qFK6TthYFiYWEn70N4fYroMa5NRXOLWCjiaf6RFCJE5x0IIN5"
    b"BFFUZ+rehgjVN7mtldoG4ld7BBDIDhe5ay2ai0KPE5QJwTpp0fK+DBMPvtongpLDpehc1jsjSCePyoik898/vVrVFSURIYJlo3rm"
    b"6Rf7RdCkc3mfFLHHvSVoR2IHCzzuMNivCtAmdSp1p6REMk+/1C+CVmFt1CFBosMY/9F3Xqsd4PbGO5yYfpltu7Ah7M6G1B48SnC/"
    b"7wSNCMGdGhZwgk2H4EH0GFu9w8JM7XRIcRnUOiRo14gdYgucEP6gE5J8oqQVZZPCgxkjGIS/enuqPD+Cq368QvL6v8kapu1yUT0b"
    b"DM/3jaCYRxC2TLAIHK3B6M8m8nf6rd5Pe6WdgLl+EbT5A4gYgitq9wT1Qrq+mIGkWsV6xvtpq7QJ6RdBNc/CvPBfv9tb4tReLqmI"
    b"Fitkt4r1wFgY38DWH7hPhQrVqA5YgkYfCe6mT/7BKnhT9wSLXdvFCKr46xidu2/iRhKFKmvsenB9tmQwdBZngOBG0W7sIwyfFY48"
    b"gSxiOq/0NprII4jW6BCbsMPqUuGSw2SjaGTkcLMf/D2qHwu+41RvCaKsOtsuRlTyVHJefL8I8lKAP104tj2A2F74Avmv211npOqX"
    b"l3K6FeidK7rcZW2iKMH1Uh/1xI2qAWHPCOopBEdIcqy82ySqkBJUa89QqUx0wB1loQR96/1lvu/DfSVIykt8f/qmAZDs5QMXyORu"
    b"jWCl3utb/OxpmY+IuD155abealERmxp/BP8UgMW9cG/Uae+pVkEGEeDb9FGRLgs5JxJZ7W9q29Zlbhr4Jepj3NYCb8PqFcGjZNtn"
    b"tIqYW6OIXvufyn55b+0gUNCanFoQcwjqQczWGsFKxXY7SXBSZjb8aTy+GM5mfZAYoTNiquIX7PUXvNfB9rruK3UNOl7WHid5qRR1"
    b"ZeJ21M5+J7rYS3oadWWW7ufeMw3ll1dD0q0QXKuakkEql6Anz/kl69uxF+XkR+1+yp9OXZQnlCIFXamVtUvk3KJqKRlHZvY4aqNw"
    b"ZBKP5NHOLNbo16ip096W3qTJatu2CFbrGrTlZC1JLxGZjD+V655Op0OhAWdUX+ZmDpOJkz65ohhxCBrFp8MQv7Pc9/UXIIAmgJN8"
    b"36txgqdqOTJkW58dTuareFrtI6Uqi6MeE1SPou68Wyocc5KXzaYlaKV7sXptiU+wuFH920lm1J9jVHoVEFo8PWZwCK41TNCRwtMV"
    b"HZld0h2xVYvguNSG230mKCMeQZOTfm46sbRM/79qC9ONJEGrDEHrilLNDvbMpxGAgniDuMYh2PCtk/M8z1YneAsrPO+ruFS5EeBr"
    b"WXLOIyiB3hHEhQjKzTvULkEZV1sBYSYJ2qX8InftxAvFJPGlqP3uG8Gk6kkevik3XmBZMpZIRAon1WTQTJ5/VY4g3n7CefGX1EJL"
    b"er8U3PZi7wiqmKN6XucV8RpO7i6vn3ZsSuVVgJYKeO5GmTQ5ePwxjCSm2SldGzwP+ntBzJm4yTrEyRbS8+fqdDkhZQ1yCJZwT9DS"
    b"WUcDbGNttgP6tW3eodJJk7fYDsGKfswu7R5TObddpuB/xphTHR1+vRTBtb4RVIfOc4v5PQUnmi7Sn6VLKWsspR4kCZZL8Yz+zwOJ"
    b"ECywPRvqMUHqoYj5nVlCO20WcnUtytGYWrlPHN2+t1BWu+cBPSEjxhODSVhi3whiDkEDlNPL+7tFKyE9Jihi3gK0pBaV2mmzUKoT"
    b"1JL4LVDWNxoWFvjeXrSFScjvChHbmYi1CEo85V/ON0LFdgeyehvQU4KcpRPrKa9r3pGqTpBjvulAl1CihV/5Qo9l0PHdOEsn9Nkk"
    b"eOR/5AZu9jL7TFAhPoGU31PQjjGoQdDgmDzfOSqTHi02W/rsyow4BNNktQUNUIMg4HazkLjHKPa5dnF577czyvoEkzSCF1pJLcFa"
    b"mg3y25TxWCsm24W3qQxveLV/BIVN/HRoUTzv+hpf2w4az0jgZgl6roxc1MeFxU7TfrXXBB35ez5hjzSuxaKnmDbtCdchqPI9DnSm"
    b"TpTCU9jBeAjrvVSjL0Tisl2+3icyOD8317gKr0NQ4RJcOgsaJsh4AFofLSHRPUquDLpN28u9Ceg5d81E3s0SDMulgz4CBOQ0NiXX"
    b"93IJnu6NI0PCUzktf7nUlgzO95KgnCRo8BQeeY6F3jgy7RIcpwT0c70kKKGIT7CTRbB9RwaVEIxEYvT1NVf//5jcqAzOFEGUlkVy"
    b"CS61TrCMaku83/wJV/9fbJagAfp9ibYW98st3mj3jCCvO8T6SXewzWZPl3ym5wQFlIiszBSHp/l8UNMEzTYImncHwQeQAOb6RFBL"
    b"ekK2RO9cMITvL4K4EEGl+Rp9PUnRk9GIfR/VopIBGjWEL/WeoAbm8wnKPSQYb5JAMiWoGGAuQGjB2gT/sPcE9bg+Wk8l2GidRa7r"
    b"ISbCvoAgEP0uJntYm+Bbek4QJPQR98hdieaWlvpNcIsSVKkO+QVMtn4y86vIu/k+U99l0Hns+9xiS0Zr1puat+dyXf8i8QFb9Cbd"
    b"88Ydb+Yp4wcayJGOdSD0Ox4kBMXc5rp5R/zONJvarUfQ4hjSHcrOs+On3tVMlhu5m270WQadB54r1B55Zh3MAEHB98TWmyFouZa1"
    b"zzJox4LjVIJnQc8J7rsto2ZWCau0b+oMj9prglJiAXoGwR5pUd4ZhHsG/dgIwfvqyiBx9PReyyCML0BPJXi52W9W6ponmZuEVmJ5"
    b"3QZSMpTgXF8JDooR1N38W5PhhFqXoMTtC2yY4Fh3A64eXw+QB4Y5BFfJPxouEdYjiHmJVSKDw1h7eX0RFHpO8BFLi2q01CrEuWar"
    b"9LguQYGX7hbU2BSsmVb7j2Sm6HO9bDT0XRkr5lWkEvzhhsOYehdn8THt0YKxLIpaWwYlRwbn13ocENprUYWUSlDuUXGJ2jyV01b2"
    b"X+BmCdKopdcRvTNpfyMqEKkE5xvt1qpbhuUlRu0BuIDH0QFXa3+N3PfUqPp61FqkEpSImelJOOiptzhBOdku+X1AUIlt9J/qcpL0"
    b"YHMxfc2RpROtSG+SUltZK30nKNnR50wlKDRqDi400EKWATesqjxbt91X7TtBEUV1WroM9ikcpARhuuCE13vqfMudWSAIcJRgVlea"
    b"NhsEI4/wcKaM5buiAKK+E4RaxCnIIthgrbNWpA1dgmqRLt0slym3B0ObCYKqHonOprQBThOt1EqRDsEMgvl7Y16bGYLCzBE0ixLM"
    b"Sh3kqXK6P0b/CSo6O6CT6RAUmiAoZ5mvIgQLtTlBu/cENUpwkiGDV4SmXRmxVYJ2Q3PFmg2CK1HX0OYN90ebLrDUJmhlEURRfQ2r"
    b"ejIuQavvBE9HUxc2V+N9z0W41CuCYqEmT/Woki+KfIJq7wmCPIKS71c3mQmqS9AuTFC+nn+sC5+ge1yPas4EQSmDIGRCrLUGv29S"
    b"hyDKNHFaMa/pcxmuDIJfXZ0lgmI6QQGbIlnjTH9oqkpff3mRniWDejGN/fsZt4HUT4fR1kwRtJJ/0h1vwHSbteZ6Q9DIEi6rmMa+"
    b"mHWM3ek1Jtrq/yWky6CENbJFrFuaaEoGa/dSZx+VxT7Eanrc/kIWQf94EEmbdYLyi3S8zXXqjEp9IWgVJfhg+mf8VZZL7DckiDND"
    b"cJJG8FWqh4jrsNqPxLbvyhQj+IDz81/zUzLfzCA4XpoiwZVm8pS7KQSdJyDa5pN9SoumdIzy7CBRonv8vPYfZhD8RjC5p0DwfCMy"
    b"uO+GTYk8LtGbn1UaPsy0AYJaQYJKCsEv7L64lpFy+9JgigSb2PAs2Do8QRB6/tz3+pTYdjRGUYLE7f0Sr8iI9nUBFwtIZuHi5zPI"
    b"YC+DS+6BBVpz2W2hZRk0Y8HEbV5p6es/xf+EcWazSW+vwLXgrKO/7BI2epTYpgQFXKRIT77rBscTevxPU7T52BmL8Zkpe6B1t/6c"
    b"ZwgmE2fnXF30QnPJ7WkSpJMv2Rdj/rsPp+iCl644bs60JehSzfcP3ACNPiATMihf1H2CjjJ6fXZkUI+pl1s8V1ZLIXhNUad/TMi5"
    b"unaJSXPp7LPTyXzGHfRXmkurNUFQz/BoIypQ5WlRO9UeT8A5ZfpF3foRocx5epl1CUSM9F7JoJ4hg/H8z0aat8rptzD7vnI+l6DO"
    b"DrPJuo9WYzI4aICgkU7Qjj/a1TyCUdnuohyhaM0TVKIEd6mH/Ss9IggKlSZIOCGmxRuQG4nAtRmUQSVJEMZl0PlJaKbl4EQDBF9O"
    b"z66aMZVtgzTIkCuDj3eRzK6bdFaTnnhsLFyC643c7VwzMliMINl5DKYQTFaejpYa37ajmGtwpeYHXAlaf0yWoBFh3Fi/wVz92gT3"
    b"3BdeOEg3o0gzlQpPtGu79pUMi1JXi04SEzgWWihN7nfbDEGlGMEVzvfZcfPvX68lSwWrU0F4qjE7aKUQJE/bmJettkpQz58xdpg0"
    b"TdK/0oEMgvVmCA73A4JCLLDS5AaFUG6EYMqnHD2XT9CMEkQR+moXnkxzxQKb+RU6E/XK7X4RTOlhOnwio/QSVbSDXZ78KrNNELEE"
    b"V6MEG6u5SI0QTEntmGfyCfra5AKXYBd2sG4vLnPcEEPQjivappIVYiMEUxwiYzVjgsZMJTel2s02eBfrEownRoV4cgP2j6Ba0JER"
    b"UnPf2/4vRq4x7LCyWzOGgYkBSBCkPzfUNdIQQbkyQf8vv8z1UVe7IAgbI2jwtaiAgdJYvrAZO5jyMQUIorSpRHd63u1kuVLN1UVq"
    b"wsgnCLrG0Fi52A+C6evPChC0sgiewl0s+hRqElS4oZKZ8MdUu5E9jhoiCPLru3yCWpqXatCb62TZbk0nQ84hyMrqp/sSD1YmiFJj"
    b"fZ3eXDcEjZpCATkEX+GOhdUfgrAaQSs1v0dTMrEnXJoOQWg0pdas8DcW1+VpgOB9DWlRtRpBRrc8miTY0ZF1NffUF7kE/VmxEIkp"
    b"GtAxSpsEdZCXkwlfITwaLqPw/iLsRvXZtE4xr5tP5xZeXua/zuw3QS2XYPgK4VMJtmJHLfd1W0bVuJlXUrVoA85oU76oUk0Gmb/s"
    b"J9gKuJt9mS82N6YhKpM/Fkbtu20gJ2OnekQcgsNUgh9N/KUrGVxqbkxD458kuART9FQ3BHkyeKRlJixiyU81QTAhg0tgNi4YtRJ0"
    b"3W5SsE+pjSzNalMGdZBHkHHFhJ2EFhVjZmJutd/ggttTXU0zGrtKcoEQTKrLgRKo0YVuCaI0gjlp35h5vxHdL6i8HdR6g1KJPIZC"
    b"GtXtBMF1117WdkabWECo8wmifIIZu1eSaGIGFw9GCY5oKyafoO3uemz1gaDBl2W7HEEh2ihjkN9EH8+aFYKRzKhAVYvFmpR30h1c"
    b"kDMWR84LnKfUOyZoViaop98JmRbR3QxFe25GCLJ5Ne+x7qxFBsGLJcYGIAvQB7UMQC12o8CaCZUIaul3QvcO1qIme35GCLLtap48"
    b"RtbzuubR0bVXHYKAOgxrHRH05lcJghdSfR0h+e5oH4I0O2aRycrwnAKZTPpFgS4LcQja9XzsBghi/ufYIC+asDPEE3F0kw1mSo1O"
    b"0h6HEnRMwnvoDKWP1a0MUmWYt+yFR9DMIIhnmSD4UOZ0FpG7pMdtpqx7tnmlGJ5TjYUVCBpZBLVZJphw7L4R+fO7vaxMI9/VgAiO"
    b"DF5xwsivheilZFCeIYJCtknxcjC+ZyZ0HU3wTw3RaxLUkgRnJiBMCgb31tnoaDBNgqNC/YZaPkEtI2XKIzg7MphQSbmTb9CpDHJD"
    b"en6eUkl3N9UcGVZmiWBcJdlrU1PYVWu8QjEZlNPnZUhwl2tHZ0oGpZIyuDCTBI1MGTSTb52hRLdYkuBcY99UuUJYgaCeSLhtZz2z"
    b"jPHsEIz7ZXkEB+UQLrZAEBSpDka1C8gkaM82QRlHNqjKNQDlcr7n0vV1dYKwQHUw8n0oSXAr6wNk3PcD6XPSvA1eS9kExw0QNEFp"
    b"gjhKcDTbBDO6ERq45huWQcJiSS1gBZnvG/IIylkfMVta1HXMhuN2CDqh2irHs6hFcEEpYAUz7WCcoJ4MsWaJYFSNvtzwpy+UI4gK"
    b"EJxT8pOieVr0RekuIhgd2qYXgJzkf02tAqFSRAQzCDpz1payZoEyY41PUjmCVZM2SmME5UJ2W0p9KIfgNSHLfZuprJofqH0lmI45"
    b"ic9BvwiaBTIId/TEX9ayCA7unzGC1Bu9mlmpYR/f6BVBowDBOGVxG8Wsf9QZHcizRvD/b+/8Y+w47sO+8/bx9iSeuOdYqc4lxX2u"
    b"AdstCpOy2ppOaO6lBuICCSIH/aNG4YSX+A/7DyOiWwMiUoa7ilzTaFJRSJvWQYyQLVr0nyJ2039cWNEtK9dS0MJ0i8AWbKNvGbml"
    b"Ahu6paSSS93ebvfXe29/zO7O7s7MzuzNF7Al8Y5v38xnvj9n5rvh3M6leX1svhp+20/fIkrQ6kIweL5Q2MmPWr4aOHwRjLunPdIQ"
    b"GLBC0EIlCKoJPvX1AkG7SNDki2B8B1lZRm1rU9QyywBW1DTbEyxZ2t2LtQQBZ8lErITL9wBsOmGKbxGy1ThuTiATXDJyS7+jXiiU"
    b"ooo9nrm7RQH85YDvEyiOZmo/veWGmV8LVnO50Cn9znSnQNDlXQfjuoneWO1ngeCt7dYE7eZyMP8Ei1au7vd2sFTQcR1WQ3ig1byg"
    b"CkaH07toaubstskswTfy2YSPoPQIBH3e/WCpuFaXDp3uHPDikP08QRfBqJgIC8rME/S4JCgj7vPOWrpYsxjc9yaorTaILRIEJU4J"
    b"SgGRUOYxzASvZ3WwdqbVgzqCddvETePfZppg3C7ndXyfegai4j1vL61a+ln1jr0rQaOBIKsVGwMxGG0lXz4BcbN95H9kP0oiRDA4"
    b"zSVBHc0PtjvzuzHFWpKJDbyCdixLaUEwr8zng9q3HAOmE8LdxqnZGDKZyBNEC83gBE/VEPxE8HucJoTLC0N1fmCt36djyOnl1A82"
    b"RIwA/XJaoW5zwtjkkqC8upJdR1Dpn272vL4ko50I6U5wQ+czmwD7SJEMGJiguyRooaVHFoJNKBA0+CQore5jEajsAlwEPfIEJe52"
    b"eHPh2e6gBO8hhDIAoXqbIWgiECy+xtdyuSSoLW9F+qQ0HEswChCTVqOOoFJL8F/gy6eGCEbro7zJwAQD6R0+2iWdHgRf9ba3OdRB"
    b"wAdBcxPxlpVe5weVmgs/cvAN/zM7/MYyoVzEnw9Kc3wJIeLp8s4EJ5e1Fy5d4JKgnuaDLgEd1LElhEnjbxv1iXZrKzr7pPKswSdB"
    b"hdAdNKwE3cTBWY1P1Op0MBcbHxQU+qx81Xa4JCgTJKjhC0ZDgnse8hPhOjitvfgKXqoByHSyqJK5gxbJr1zDSRDlBRgVBLcXPt/S"
    b"K6yoZp254eIuSlFTwj9sItg1G/oBvnQiQLvnXkHQWuQaK8Pu53kp7pmdt6vniPFo9Ht+A8GtobOJIJx8X+pO0F4SNCqsqOJt7hic"
    b"FtZSV1ivgxsDE7QQCap1BCd6YFYRBKGTvcQrwCRGIxHJ4CNo62hfsIKguYiNMwTzcRHwpYmxzSvBd3FB0MZBUKoiKPnr4CS3VlQl"
    b"0dECL8E3NLTbVT0IStIzFq8EZbR6x5AEfc1FUhAFmtEvGhVr1ZFMRBDwHcmQsKJzfAjB9cz3/d1uBEGogx+7lr2OkZHLU+kBc8Yr"
    b"QqgVxXDyx8CYTuRWnNlQYYITfM9ukNlPKwTfl9ell80LvBI0ygQ32bKiOWbAb6oRFgin5hFEBJUKK3p23f78eZdXgnp5Sf4qjn1p"
    b"DDp4ADn5Atz6xKiK4AMRwUmFDp7Y2rmgcUtQS95ll5t8SZr2RngcY0rfIrUtH8YwlzWZ1QaFky98nlmXPNXjlWB05ccqzIS5JU/7"
    b"1nUVMgRnTQT9irKmHkirLS+npKW/pPq8ElT+oEgwDBbOSl/oS1ClroNSLcFrUcqgQa2oHXr+qzK3BGXXKBHEUSVU7u9ij0W3EFxv"
    b"0RimZwwm573Mssr7vFm4TBXg8UtQK/hBxcdC8Cl8W7wZB90UlJUILm4NaFmCuQGD65Ot0JRySxC4aoGg7mU7nneWK/huTiwJmg1B"
    b"GYRgakXXv+plnHPeim5H7wozz/FKUHKVAsHQqH4QV7UHV0eS9JshuN4KgpN5ZDk/VnGJJlTUB17gluBH5LwfBHjO4E+x3Zy4lnHQ"
    b"7QmmweskzveqrmAo96WNy9wSPPF0fkBKOE9H+6e3R65gr8k0bfQqNZGMpDpSxQ21tfBv3pM2+bWix0C+jKGG/2n0v80DsFnRhRkF"
    b"nQgunWQlwSR42wq4JajkL1+FAZ0Jss5np6MV/VTPS0tFgtpuE0G5huAkq4P5zzkdrlp/evXb3BKUrdyS1PcCS8NwAFF+ZhdrMDrT"
    b"AySCVb+jResA7MHSwZCgN1Vvmtwi9LIEt8KJso10kFOr+6dO8O0vLbWnP8GXIAQvROcNgWptc5sQ5hLcKCu+nQ5yplh9PvhJfOfu"
    b"G+hkC6MVvzPNEsxnT6GbUG89/YDFrxXNmcxIcV7dxbJt/wS+i9hplNKFYLrJ8qBuLYOdQph2XZqpr94C/BIEWYJgEWUkBM0+BylV"
    b"jGU1X+9KcHHaNSF4BbIB9fHQxL74qsQ1QTvvSpYEp+8LnEt9lBtXaVtB6+BXRzCpyMEKb6EfPPa+V7fsceigsiDoSSHXqfGm2Z0g"
    b"vh1CU+1OcD1HcONauaZmhL/06duSwy1BOev0lEyuZksT3e1hRQG+lD7dmfUaLJ1RQ9lYmvYfF9KGEN3mEy8Bh9tsQsmalXixvxjE"
    b"75Vzwx+xQRCtNV49wSdjQPKVkgrK0bJQrkquybEO+mWCobwdeg22CLoIBM1aHQTPlAgq0d9Qr5o3+LWi9zLBWWxFn85cGuqzdf0k"
    b"bYJ6TdeZ82mhoURQjcf9Zel/8quDdzILV11cuQzQYoda0YYgWMFhYix/pxB0avG4v3ZR4pYg8DIHZYoE9/qcZFYY0sGpvlxWhXAo"
    b"7u8bnHbXv8StGb1cIOhnK5oXe6xM4FMmqNUYjUodnEX/5z/uSvwSPJkZlBYTzHQS8fuUKnDroNNM0AMVmfnl1EqWtj5jKxN8ypPX"
    b"uSW4bqwWt5peXK9s5Mg8warM3FjGq4U1GQ/Q+DVH3uSWYKhyke3RthcETaNFDkYznUAg6EoVLcaM9AJF8EJeBxOdvbyT5IVZz8lX"
    b"RhhxjG4wHSsR7BON9tkhnHclCD8pOQueTgl6kIRe0rclwG9ZLbJ2of7tL6+G2HrV7b3Wyk1XB9XIZFScOVuMo0gwTugl1eSboBES"
    b"jLcoEoJWgEkHcSeEdjNB16w42B2cTP8JSwcl5UsSeItjgnrwL6PkbdGU3GaVYFNcrESQCwe7wcIn+3ldXEhidJUtmd+LE/FMfzGy"
    b"eIum5Pf4JRh1hjHhUVU6kOJ43FVlg2OCavAtKXB1D1ZF8Xt9Ll5pqi7IkZOr4LwYSJHT0vvd9DkmGIKTA1vzYVN+wFBZTUIgCODe"
    b"ElQQXBUA9nyudTAyUUpgQoJH32RHB5sT0IigU0vwYv4a8CoLDHi2oo/GBEF8ULS16SJEcN7FoIfBWAVBecHfzr8Qcm1ZHQ1cjgme"
    b"NGKC+7dgU3mz++cexauCzQSNZoIFOZb+89K7uCZ4LCIovXvudIofquWRQQh6FQSh40jL2bKnBQHHBKPylyed1t1OeTQ1P4jwygkn"
    b"iUchfnC3NheJCPIcyUiz3cj2POV12pWjRrD5i2hWGP/CCV6rXYmyr/NNMInBDd/oZryqP5UyQcWs0kFJqyWo9KwAM0IwgBMMcBA8"
    b"oFAWXdZlYF/lCfhfT1OLYJ93gnEsXUGwe0YIsMFD7wxUIngk+SpyHUE54F4HpXtu9XaePYwV3e9EsCJtAEo9wT3uCd72qgl23zij"
    b"W9iuTRvk4Ds1invzdr/aBQPyTp8EQW0QgtDfmxh1BP+53aJ/G5MyORpUb6l3LhiCm1S3JhoIWnUEo5Mlq1/Y5o/gWtQHSOtcC6nM"
    b"sPsA28VKUDJerhm+tN1McMI0QTk6JaJiJ4g3pZcQCRZClhS8/lp1VU1dDxfbnGsrGp/zUbAT7BWMHnT6GnJV7KxBz8F8IikMR+Zi"
    b"l2+Cq6wI6za9gVEFuxLcSX1dTUnnRPRN5yb3BAF+ghpGHfRQB1EgmP6n4tcSDIInRkyw+9BwnrNwOxJc6CAsEgLJUfuNqCD1S6hR"
    b"H8ultYpsoruD6N3PwuhA0IKWPpVgXkkwGruHesx+wh/BHim9jFEHnY4EVz+AfL+fWRFck/gXvZf9Il1X60lwHZZQyskZ/XNtdJBl"
    b"wZ/S47w6YaOuGbOKYBmt4i1jUX86Yh0M8C8K+gTLNwfjkkP8j63orwmCaFUZq3OhBpVghcVYMyB2WIuGNk34jgBgdf5td/5IpVzb"
    b"RI5udrsRrOryC3udr74kqHO+udRAsMfVunJM1LXUhpjTGE61QYcTTH9qjtmKOrg+0+4RnyIS1M0WBBPbGTUkUW53JgjYIVgddljn"
    b"PCyfafUoliLO8LTmm5hlCxG9yynqPAZuj0EHqwn6xkFHX6iWCepECULEWnwTCMFVGw9p1ARD6XhJWSkbwo4ZRt/RqeVgKHTJS9U7"
    b"NnqCHWdQLn8EIsE5tl3K2eKxTpng0r1yW1TbRolF20QSkEkq7A91Swh7FIYuLR7rQpaXLfHbE69lCezt3umE04dgjwuaCfxT5VUQ"
    b"Dfi+NCLRSTgio6TF3TYN+5TX6wgG5uEhaPb9UGkogresVPWhBLfHQ1ALCDjC5EMjbA4suKkWHVtVwYjRqeVFGNtz2Tw0OtgtI1RS"
    b"H7YqWyESNHDVZiOCJpSg1s+/cqeD3bQALGbfl9oRxGIBFivTSgjmP2QjaoM0O0QEO67WxdI/A0sw0HWwH0E7WTj5D3k0CLjuf9Ca"
    b"oN/1UxP0m1mCe60Jmr3G5cAI6mMzoo3Fkq7VLLuslbdbRzI9CKoVBIOxJRONBLuF3aBkAI0uBHuMS1kStEuR6AgJ3qs2Zh3DwdJb"
    b"pnXfbt5i8nVcRbWInVdJcLW8tkafTQSv4VopjkSVIIj/OpxgppnlCAg2zerrFJ9VJNgr4oj/OigSjEyO/4nVf6+PXwcDms/yNVxF"
    b"tWi5+NmtpO3MV9gZVSx6CtphngxBzWing07P5ZKEnglBe0XQv776rU2hg23kWEsravdaLlHIudJBJ2PIR6WCzb0IqTndeYmg1edZ"
    b"yQGL5adcyKSD1qgINm694sudgNnSD/Z6dJIQGotP2V7kGHmCI4hkFHoE5UaCno5R/Y0oGNXzGhcTXL0ZTD4MNRmqBPNWtGfryDiU"
    b"0fLeNF6vq0gGCILt1L0xbMoT9HoTNIsE1fzhHzCG8ppOj6DauFzyBN3ea9OOkFlFggdj4NaiToIvcFtrVvhr2NLBNBhV4gFMchZn"
    b"XJtLzVdScIbejQSXTdl293oTVCJWBYI6Bv/KmACqBBtTl6vYEvqU4KrlWmQ65d1gdBl9M0Gbpg7exuiBo8wh9YPbKUEdt2sXBIty"
    b"B1s6OIkdRPJyu0VZWwlGSFBml2A/d6WYMcGo5dr24s/OE3AMg8unMbV0IUCwX8gom0lNNJuUGCMkiHAIECfBxuTzPr50cEeKDYie"
    b"WQkGzKxsCIKkCPZ88JlqgrlPPjl2N4j1eGyru9g9HfBWBMwJg9GVP90tDinKE0+MnuB9OgR38ZfzToUEbSUT00IX5Vm+CSJcCrtj"
    b"DkSw78PWo5TeBhCCWe0GZ0evgwdUCPo6xvu7mcFdNI2VMsMIyiRPygAmCAZUCHo6gQgqdIT71qL1lgInSLQZAoUdZBA0n+HE+Ljq"
    b"h7k6xntL2QVjqeknKSaAESTb3ZB89UdDuEJk0yDoGD7+E1bx/U9lQdAGpUhmk/+mQDokgiCYTtSkDsH+AXbVvxmfiUmXoLr3TGlE"
    b"F8I1zDlBlEY9uAhu1xF8JvCvYX+qGt8aMOx0qD8urY7Q12qct9pWA5opfU0F6ErgXsUcyKzFo3vT/PBOam4OihYahEPTTgqCWAiG"
    b"X+TTmLdE1GR05qlyHJxGSUr4EO0c736QZmG0JnfRipcY+4eiSkoQMtSQ3N3o+4QPOXeZb4IGVR2UEY844clCFSuuOD2XVj6N/KKM"
    b"m6VEBPnWQaQeIQ6NBbOL/7qGHNVEg4NPfvSFog7uhfiCiyHBcJmc4fvkGkooOsdIkEpXwxXB5Iz9u39Ril7jo+cqdu8J7bRphD94"
    b"hzs2I1puGfK1IQjimNeEYPDe9xbHeseRHg/97v1omTxg8wwQrU2PPQRBBxvBfzebFQma6X9FBlS1Rk/wHr7nTdBb/OJYNjsge88l"
    b"T3C5/aHxpoPrrXXCx+cHW7SotLCt0MXumJGLkpamWuP7BDdSn118i7RFezwTG0HfhhAEjjMDMcFjvGUToDXBA0yOYkeSjlA67Zsj"
    b"uO9sFghGPS4irLH2/fza6HXw/jVsBKe1K2XPwL0pGRPcc4uZU0TQWlVP+ZJJe4J/4WEjqOi1uq7iPGIRyen4eelrInMEVz1+1zi7"
    b"S7/WPha98Vt4zOh2QyTjZsvsmNLs+BO9o6t/X+rgkuB7OdPBo00Ey+2BviJjy5iU+iaKKuZKHkge6EzNEsEHcmuaJyWUW8eG/ted"
    b"LRoEw2lVrmGuIpjxAO21ghX14nlItVCRFm824ITgV0pGpkm+ga+23aCDQMV97VTO6GCRYMJ1okSmyOSH4KPfbEvw4B5egpVd3GbZ"
    b"gB8PweR0mrcOiWQWfSnB3w//7zxH1182cuZJG4BgpRWdSQ8amM+oxhfQAmejONg4Fk2qpeB++G8XJIOf6ujPWW2t6G18te2653k5"
    b"wLiqF9GasLYgBJd+8HPxP7He0CIrv5Yl+AhiicvG5Oq1eoIq/lPGxsoiywUdTHclPm7FQTk3u4SyY87aWdFIbu3j0QmjfkNQwZzQ"
    b"S+mp7TRtWH56OJojZnJKRpJe2JHSxvh8FEgVJ/vyQVSCr2JaokG9Dsr4j+Zoq9wytz4esqRnErTT05Lkxo88zgdBu21RLZKX6BBU"
    b"cB/NWY8JusWnR+d8HfnqnaVDORndFV3n8G1aAJ0gntbURkNGj5vgVuJanyv4wXAVa66yeMhmSDDivC7b4yV4DVM42kBQxX2w42zy"
    b"kQkqeZGJRu1FdU/JPCQmKHFCEHSxoqEtuosrrqghqOEuyZzLEdSyx2Q8NXhpJ9HT0Cvy1C4PoOpEVqKZ/3XCBL3sjzERPJmYTrcQ"
    b"ykgJwWd3El+Z/KRTAjN4SRxVByPS18nngxrua8MalKCbrt2kPhXlEFHDPIgOctA/FvXsZhDgefdLZU3mIJ5B3EU1SU0JggvZp6cE"
    b"/YcSu5DCjQkWIihrLARfjDt/mgQJ3ozn1cBbVFtevHaV6NCyqWYC3bjVzGa0PaGbSa3BlR6VAHcn8NEA7n0al29SatIVd/V19nEV"
    b"1eQk3Hblr2fXj50QDMfzxCupqsbd1+RA4a7rYX0kE1+Y3A+Cd+3hivDrCb4Pf1EtWRWu4ma9sBPHVPet6E/8xJCCeAVd1rE2chye"
    b"YKF1MmGCjnSDxM39aIie5mWfnljR+KzoZOEK0xP4HG1RtCI4x0VQjlS6wtO60h6JxtDxEK95xVg0zh4m6YuzpguiasYD698cjx/E"
    b"N62VRaD/EM3rI7vYexBtpa/dvQQlKK1efWYEryy9YyJP8uASQXMWiPkSWtWjvhrOq7nK6LHp4Eb6rrOzWYJe5rWEC4LvtD4b/nbW"
    b"0mxLo9NB52FyD7wWBHffL+FOJhZW1LcaCcZNKrWAu1fVn9ttQfANDOdGjWp19//Rp0gQjPTaD04mXnhpRZcvd12WxR69DHmdCPv9"
    b"nk620cGbuoNlPqsKP7sGgYv7ZpJCxJcEwerj5dJTdH8nIejnKgKsE1w/34LgtzGkaTWFUW/ldzEmZeldjGu2ai510IkMqm84Beuw"
    b"k66vzJ8rzL8cTf5qC4J/FgTPEyur4b/9mRJMnN/cUu0sQTVwtRzBS9EetlEqJ5xknaCityD41cjCGIRS+lxDEowEZwm2l6xTK4Jf"
    b"i1N3fUFq+mkzDrGWrQ8zppP59xMea0mw9+zKtHXwdPLEO6+oliTrx+P/uB6tJGtx+xoYe3Zk3uevHSk/ft3+bbYJTo0WBOcYogxA"
    b"m+BW8kR3Jzoc+gE5HoQV6aCl+6v4OEK668iQmt6ZkZTVMkbOI/tAH2tJJsr3UigPWbEJuJl8fEhQi3OWox7YjZjKwa6rQJKZE6xf"
    b"8W2TTRg4cjUdZZ2Y2IfoLoz4F5JQN/KDsQ6q/pFrekww8FSIDVBYj2SC9tJveivSiXuYW6oV10yan8jPSveia24RQSMhGIBjJ6MG"
    b"edk3qXurSg3rZ0i7ELRJELxNjqCWJRimF0FwIRz4bkjQjGfg6XWghs49VwXOjNFim6DWgWC/UEZFIOjjX6Uph0nsiaMRaKkOyoH5"
    b"NyQ5/BPDgI/xNNsE9Q4EXRJaf48cQbng2fS4w5GW5oMgkOzogBPwtQDaSWOLbYIdAO4H/eeTqg6CIkEnIZjEopIHtmNF847Dv8H6"
    b"6AgGRAi+GgS4e8nkCGbMom7txATTU02Lqov/TrihYTubAJ0ImgQWzau4W4sWBpkJTc7Fe7eqreQLB97aeehXkJkmKHci2C86g6f0"
    b"t3C3Fi2sGTtbZTFjglLwava3LubCOn/GRzqhdCLYL52AB09/SZCgkV91CZswgQh+vPrDbWmaD8yXP3mA6XRCvRdQTyf0iov65Ahq"
    b"MLsREXRrEp3FXzhxw2aZoNZJB/u5KXhC6DQRnPR7IoRgqfmBDCOo3WlDENAn6Hcg6BOw3I6BzUxDn2jDCP6VmgW9iIfVN63x6WA/"
    b"gnKtFfUIEJQrCLpKTZy8GKR6a4RWtF8wKjf7Qdhfm/ULRksYNAc4p+p8dFqLUe6MUAf76UhHgj2DUSjBvToLnyYRisN2LNqNYK9Y"
    b"EdAnqMMI2tKHf1JXbkjBKUwb0Y75YE9HCCeYiWRen+IfJoygVK7ePVIkCBjvmNeRYNDr/cBwghkX5OMmKFcQ/EndhMTkNuLesbPR"
    b"WdF+KaHRSHCCeZgAQlC3pce+Xbe8YoLrwB8JwXm57wTeooyjk9pcqiE4r1teVlTSXpejiGaHXYJyVx30SRL08PbbXYs0q+TNdEd6"
    b"LNjM/MFmvGWh5wluxQQZ1kHADEFXJ7U9GG0PGVCCm7nt94RgodH31pWI4OYICQYcEQzlw9nSWBKF6eGfnJnmSga2lO9gKWtvHgQ/"
    b"iuMZQbAxknE1Uhu8kZz4XEkHIyoX8ppq5yMDU76WVi9OCoIIOkiU4MbpmOCkuMWR2UoA23Fnw0xkYIGrqTHVxpcP9iKoNRF0tnGP"
    b"cy29FG9mCBZOMIHt+G1oILuQ5LS4NkqCPVJ6FaaETpYggTLI+0s5ZukMWvw2tAxB3woNfhyyaaYg2Gi6s/uDJAhqrxY/tFT4mRZ0"
    b"MHBCgx+XgBV2K2vyEAThVpQswYlWyulLOnjELtT8nJBn/FVY7v3bmaBFkKBLYML0Uo/iEkGlSDCMqN6MV6rMcIcSYwCC0FKel3GO"
    b"7mkSBBv3xNZeLhBc5aXs9qwEGjMEiWYTMUE3bvpTExRYhTXNA8HuoYyF+Zm+TLCyHZrMZGHUpuZJ7xhobYjh951XpfR7BAlCwycf"
    b"ENyjT4xjCOTcZjeClxmuq3XVQRs3QYkowSMJEL3SQIdolVk+zsqYznMMX38x6BOE671EppXF4pmR6X41HG30HxXffS0meBx6h5Dh"
    b"yxP6nP5xNXiCaRA78btUfD86j+rWt53UoQEVYDcj7BqMOrgJWmQJLsgcLD+8osYNtaJrEs8E53QIOoQJLj7+NiipYOTktHKknAtA"
    b"LzBLUB1AB42mogyJMmRDlLRZXtI5gmcEwSaC2aKMSZ/g1xt08JggODRBubZaMLkICZRzv/F3x1aU6UNQH4LgwjyWfxAlERuLwFM+"
    b"SBp2HBAy5sSWJgMENcIE07VqFfckkrDJKdikO/mAao3dzkBDEITGv37GnpNp6enG7/96s2BHk06/y3wv/Rbey/kxyuzGMggE79Eg"
    b"eJAlSOplKxpEw+M3n9nAyn83P0KZSeknDfsaAwrATrDZBMKjp4xH/ntEnX7BC0bf1yoSjN9HmtXW0+y+uGAAKwoneIVsPrgabHEN"
    b"S9nXu+j7cYe812KWq8U4fVySLUYJGp1UsFfZBB7/vkiBYBxDfSr8+ItxTW1DOrIdt/yZLW/UG8k2lxt/y8z3UEqvB2VGdPqV7UaC"
    b"JqnBxl7fcLZA/CIt6cgXT91KNHAZoBqulK4hOUdQtaSL3BZGsROER09PUyAorasvBrp7GZz1oosTR7+0ZxdOHRrPR2v6znNxhGBl"
    b"0FrShswpQR97Ows4QZMGwcgXKq6va967Axv87AVLArtmeUa8v7W4dLjYwZja0sOMEuxYVsNNUM/2QiBKUJfty8FHvccD1/38x6Pg"
    b"BjYjn5HSS4cLDd14P7PvNu9I0MRMUEvemE44konlhnkpuHFwKnmOVq6URm76OWnRzXkhW+mxfEEQTtDXktc20yBo/dTFwLePJhm7"
    b"Vj7bKKffwMj+KMo58OkgVnusIOQOe3gJqvVV0YDw+6iB5ARvmZLsWXEobsGKHMmPCnDx6eCEIEGo7GK9fQZLYFwdW9cvpEJU5ruY"
    b"sLwfSpDRoxYope05cYK51obk3wnvrFi60CJHYiq8T0irHr9A2nG4JYi5q5Pe0JSL4jvhZZi+/2yCVUlr20sl3WTzsEy3i9i9LhJo"
    b"7BDU4UvxQkrQyZ/0ZXSDiXpPJ1gkcwtOkGAClhwvrBtIaJ2c7Ht4N/BtMIHxEbwDJTghaT7N2ADZtdbJmWTMgeqsj0gHHcwE3UUu"
    b"Y5C6flYKwa0qN5iJaDzp4qoyqnprIyJoYyaYpvNvkrtAWNLB15YcayIuJ+P6FB9jIr6DcSwG7bIojOD9nDukcen5vBcTbIi4nBx0"
    b"gK891/bQBM1+FqyKoE2qLRfkSyARzI2T1XMWnbZ4JTIE08Sehg7GdRnVa7AV1tSUmBf6BOVKP5gSpHLpORqD4jasNFseKUESb5zI"
    b"FtdoTNvl8H+n4DH12tKM+hIHotFOB2vKQIsCNw2CUZR5Hv6jZR76RD5kW9tmkmCHDcI5doIH+csTNqWxbzRaC1KllOmwBPsWLqvL"
    b"rTqpwihMqxFyAzWng4DNzQn6LzSvTmAWBOl0wbrQ/KZyLTdS4I2GYE8/pTcRpDRTVZvu09lycv5Z7kTEJSYJIm0Q+hhDUWZ0UFKq"
    b"flClmycXIRBT0rhBOMe7O1ihg/vZ4zKUgvhjbbwmu9Jhi5cEwSF0sFI37bET7DvBGiN+sBTep+mC7HBFsBjbG8STiRod1AbTwYez"
    b"OuiMXQfJEVRpH5RZOL7ffj5TjMkTXOdNB8mng9UE/YEIgtt21nDnC97ra6wT1FG6cOHb360lqKysKM0apLxnf9aqsqLMA+xQ2iZH"
    b"UF7pIFWChp2NP/MElxtMFqsEVdolmRVBgxWCgRkTTGsxKjyS2mTVMQ5IsHgpY0HQpbzilbkku7Pl3kMFwfXx6CBmz5uJRTN+cIfm"
    b"HKzFBw8n9QSZFWVYglkddJVSPkhr4cuBtzldX0QGIyfYu2ppVIW+gxGcRAX+sxufTP7rFGcE5UEJ5ksF2ZrM+qraRSGlj7pwXTyb"
    b"2gh/5AR7Vy2DJoJRLLqeEKTTzkz+r+GqOnj7d5MYzeCMoFQ6rkK4sA0CFB1ME+mzND1J+qJBI+CWYDAwwXJlG+zSrEvNzXRCTL4I"
    b"GpQL29Vme1HZzthpOurwoZyH3x05wX2bWBkPQvAylSnYzRHUOWnQ3Jxgw+WORex5fo5gXMUyqKhD3j9wR1CjTNBoJOiuCOo0JhPk"
    b"CRrUjhwPQ/D/mcR10MnoIA2CSj5PCkZOsHfR0EC0osls2hQJvsYpQZVuKFqTvQxN8GUkgtvwutyA0rIw2ndKQTuCNE5cyPmSPXd+"
    b"sGVZzSL3uDLBGU2C/pJgx4eu80HQJqfyfmlv4qepEEwf628vrGjHh3rMENwjSbBuwShFHbxG5eyontNB0ERwu+oHZw+9DgYvFXQQ"
    b"MElQ4pygRZDgjYIOgjlxgtNMhvrrZkqwfpXOKn8yUASkMUyQ/An8Y5kMVTWRdLD6NWgDHbChnE3UpZ9PF/0gcYLrP28tCfpqTyt6"
    b"SPLBOoJfKhMkHN9tXLOXNYaUoDT49TfCBC2CBF8uW1HCBEGkbwuCx5YEZ50/cHsAgoAdgq8XzlKRJ3gl1LdFKOel7zcLCW6084Ob"
    b"iDn9lCpBfwCC6Tl8L2MeCBP81+ED5ELNPnzoWb7MKF0dzIe+u7VniskTvBkqvJyv2UeKf0kQ7Ji8JDp4QI3gw/OQIMjHaADHuXS6"
    b"0u6gjEmeID0dVOMBFaJsWq3dsBeV2NHBJcH3kSaoxQMy8iNrGOUOewRVqgRR1svid58k3VsmGvpNkDrjb2YIOlwRVIYjaNQTPE+a"
    b"YDT0q69DrGhNTv9B9gjKdAnuot+tmZMm+Hj4tK/eLZwfMZoIbh9ugkZ9zrmbmT7yUeEB7EpPgxX9O+wRlAYj2KCDDxGPCo3sFUYf"
    b"zYqeY5agS4dgi/ttGmmCRzRIogQaCOoyewQTtXCNwQjuwgmeDf/9GkmCYA7ZdgENVlRjsMNMshLdqkztgLYOLhQgalmpUcyjfmSi"
    b"6KDGoBVVcrf3CO8Poh8qjqdSpUjQ2VkGdjUEAYMEk8Kgo9AgCNAfMY3+/VmatYzZkmBtKagbQaItAWIP+JZMg6CC7mrfIk7wCCwG"
    b"biY4Y9QR+hJegjJa8rlfVTx/wI8W1hdoVqNsJIJmZ4KAsDUxaeggiqInv3k8IJ4OyrAQSm5qudI9ljMJj+SfNp7XxhCLohPUiROc"
    b"qrBEtFEH7W0GEcaO8P/oKM2ayRP0s1GGRZDghgqz30qTDj6W/04n2XGEnkEho2eJ4NqfwQanNOng2bwOsnGmJv7W95snd97brMmo"
    b"RTUVT/pZB1CFOPkzCATz0Qkbh0vjLM2jccpCRi3JKMR1sGxEA0eym61o/rSh8gZLpVE2CNqUrOiGBlk8Vvpg5Iz+/P/dGTibh1cn"
    b"hiRoZr8RwVj0GKS6ABZV4rrn5pBdfr/JBEGFIYKZ4IqoDhoTaElWa/dcVg4Hy41ntTF1+JURA5kFQYJj3pWhD9fbRFBTaRMwghBZ"
    b"B4kTdLMJPcFjMiD4HaiJ0UnHwEOHMsQJmtkvRJTgVejwjNZtc2ZMEFRZIejllhTBA79ycBMTQdYc4cAE7ZxZJ0pwD2oB2hM0BUFY"
    b"rBuQtqIKlKAtNbePy75FG/WW09QeC0EF8fMBBYLQOAo0E5xlnSnq4+zDooOuREsH5dq+UnXm+0z2Q76D+DiHuNVlhKA9MEGUJpwn"
    b"uhDcYiWd8AXB/IdYEiuC2BjII0xwW6IXi2IgqDBEEDEhdAkTlKgRlFDOrDYT7HHmgkpo1nVkNZUQRCNNnCDAMU6ZoTf8ADoEJVSC"
    b"xrBW9C7ip5xghyBiMGqPhmC923hb4k8MFgg+V/g6BA+haERjbsYI3sNI0EDMNokT1LEQNKG1tlHroI5IUCe9RdCD4IwLHdwnRFBj"
    b"hWCDQ56hldUimbJvRXESVBEJasQJHnTWwTzB7RnrBPexElQQ6wXEDzv0qB5mmlAChtTRaLgwMTKCALU4VC+sWFCIDs4JEZQR10fL"
    b"Q3/YCb6M9jEbhy8fBIjXakgTbCrQviFxJywQNIsRDzmCTXVgnxPFQ86P6BAszbA5UFGtfqRcE+yvFIjrnjTBxv3QmkRmTRCskK+U"
    b"dIQcQaMHQZhs80KQ6NRZJYLEZqp5M+1ufSLIoCAds/CJrhS7FCsO5wY53J1gjKBClCDKfrY5SoLeYAQBzsRC3uvm8oEgWP+ckh/M"
    b"qLyMk6DSdaypXu4caoKJB9pt0kFtcIIwj2GxrINIsaiLi2CjDmqFBaNgdEuIp7ogYe8ZQRCZoF4gKFMNRGO5Xv6b55jdoEcl6BC1"
    b"YHYxbSRzVM1EO58Os6I69zpoEyXoFAkSOegENvXOBDWTwQ6/tAnKaASJHVWbyfvdr2mptiSbXBM0iRJ0i8HG8g8wHuXbRrzjAyWo"
    b"uKxcuu6aTZANBL1KghepF4ArUnoPb2mBhA76AxL0i7+1NKs4Qxrk1jkOnCDUk4BtPnTQJzuDbtHWLufwMvVksCLw9qt2RyC2dcYg"
    b"QSyqYKB8vJwPnDASlHsRNCoDJD50kDBBv/htlgQxnmtAb+MIi4R1hutq1Ajq1Yf7KwnSjtgqCWoMpxNaxzHhfFD2l3xCBJFDUeh6"
    b"VcJQhk+C9/DpoIZSiSR2XBQ9kAm8CeSv+8KK1jmi6wVnSYBgi/dGe7ANXcNknOBu7fUX2gTxz9YGuhGF504MhzI6LR1UUIp2pAhu"
    b"9SWo2FwTxBLJyCgEA1YJyi7XBLFcyAToBPGPcstAJxhsjY3gPqYZRfGDpAieCdoQhNmA55klaFByg3UEkxnbXPwOgcj9bBuCX4GV"
    b"QLvc+ZyMjKCBGskQIHixDcE/viDxJAYlN1j3JJs4wTZuEHrWieGjTowRnLNA0BkZQd09bDrojMyKGhR1UCd02FA/xATvahdPk36S"
    b"k6/xCYKYYvy0Pccr5J9kC4JEal2JfJGCtq8IqoIgdoIWfYKuIIiToCkIMk7QoLAt0UTQyi+owQny1diJ3nJEIagQUoF2+WAwJoIW"
    b"jVk081bUoT5KngkCQZDzfhYNBO0ZXYKErCg4vAStTRoEr+cJ2oMTtEZDEGuNGSWbUKIjqvgJyi0J/mg0BN0BCJLQgLYEvdEQtOkQ"
    b"tFgj6I+GINa51FEjGXNwgjylEzK9mExHmC9ZEMQ7Nok2QUCGYNtYlKd0Qqbn0DXUTgjSUAQPeEwnZGqhaPXVF4c4wbY1mcBZ54Yg"
    b"oBaKVhM081PtM0DQHQlBiwpBTyJP0DikBPH6cwVF0w0y6TQSQUMQ7KaDxXDHJjBM5B3e9Cqst8VPKFN3iV6iQdAr/BKRipbetihz"
    b"ehQE36BCsLCXRObNdVrbUOZro7CimEehIIVLhiUIYssHbSoEC85WIzHKbbUtwevcEFToHbpThitBfvSQEsSsg+pwBN9zRRDkWwff"
    b"/UxbgvYoCFo0HkVnO7w1QX6Obcv0CMIf5W1TGOWm0EFyj/JpEJTeczgJ7lBRdxqjfPDx8RIc3IpS2Q5X3imsKLnyDxWC2uEkaI6G"
    b"INAFQRwy4KGiQBDkWwfHTFA9FH6w9SkLQZA1K9raD35HEGSLYOtYdLir9DOMi9OmYMoO6Bxwb03Q4kYHNYqjMIa7oqCO1w8OrYOU"
    b"LnqNmKBG0ZvrwxFU+PGDLBPUOCL49igIPkfjWXR2eOXxEjQo+gJ1OIKtddAbBUGLxjQKgoKgIEiNoMyRH+SHIM3L5IAjgr4giPow"
    b"Om+kat0KIRAEUU22M/w4x0uQSvJJiaAxVoKA6iDU4Qjqh5EgfmeuDFdCHi1BmVo3maqnWYIgsUzXoUJQEgSJEcSvHWC4zFkbaz5I"
    b"87goNPKl9YJitTdBwB9BKrmLw8BAu5aK1hknSKc5ls0xQdazCToELUGQAME5sTHow5wWlUbcKx3QTAdhBCVGCbqCIBpBXxAkR5BE"
    b"lKgJghQJ2jQIeoKgIHjICVYOzCdCUB1sotoSdEZA0KJB0BEESSW6/j4Jgso+LwRtXghWl+zfbdJYMLYgSIygMi6C4NAR9BUqmmCx"
    b"StDinqCnUJlHUxAkRnBtXASlw0dwg8o8SoIgKYLuGRrzSPE0inHYIhlCBI3BduEOHUGHTK6tD1Z91EdqRavf6mjTWDGOIEiMoGnR"
    b"IGgzYG3GSlAyaTzPYmCkA3Z7IzouhczzlMGOtkNG6uljJkgmHSyU1WgebVcgW5PqCC6AVu0uees0CHpDjtSs3bDgnuDBdTLPA4Md"
    b"ZZBh5ztG0AihUgdNGgSdAQnGz77IfzMShXJbMTBY4UOBhioG7wedKgn6VAhaw+lgiuhRY6wEPSoEzaFGerBcPOWE4h5fBGXKVgQM"
    b"FvApcOXXeNdB6gT3hwr4FLjyrwh+b1xW1KGhg95QI/Ubl7DNvQ5SIUj1VK0KfzDgvLBdqYOk1mDmPYAG3YWuwvkoqyuvgiCKZAOH"
    b"e+ZQBKUmgvyUZMq13T16BIOh1qpTdCNzfksy5WB6TtaKqIMtdAVuImOCKr/JROXOtUl+HilPkwIfHDBCjdO4vbkEIWjQI+iwQDCa"
    b"gfJOr8O/DtKInOjGe2rF4FSYDtr8EvQJe3Iw2CZqDUGXZ4IqnKBLkKAfFZbpx3taBUEFRpB9cKcbCJLzA0P5GrkqBg4JOjpv55zM"
    b"RitKzkUt9+NumEMR9Io/sAxuT6qVt8d80iMwFtEu5YEuCDp7BRcBQp3k95xT+ZQBcYLJBupgBLekteJZ5lAnA4510IDng8RGkMSi"
    b"VyzDHIQgLEIzHK51MFjqRCo62REAJZlHRRqEICx6CmzAcWG7vPpUwiO4MlC2JVfmeYYN3uS3sC2VW1gQHsFDAxEEehVB3SwRdHkm"
    b"uHaV8AiMgcIEtSpLCgneQicILNYJxuaGZLKtD1Q1VirGBV6Q2hCUTMYJBiYgbOb0gRZx5bguS8BuQXCHLYAAckBEJxtMq+ZwixX6"
    b"6JMhQQN9c2nGFkEZclhbfZqnUKxV+Qm+pELf1oLgJusEffaWGbZQBr4yQWjYWxDcYp0gTwWldjJ5Z5UHNkwDfXtQvc7UqBSez7pi"
    b"k4tmCx1UXcYsS8DxERFcYhXLw3V2SGOLoCYIwpKqOoLq26wTdA8hQNBia0JhK1LQhQ7GVG6iE5SZJ2gfPoBamzY3gHmChy8WlYNX"
    b"pBabS2zNkCAYE3TzwWg9QYMpHQwEwYhgYSlzTvAQ+sFJISivD8d1SxBkUFR0go/uzNgm6B5Kggr6FDzoME5wvKVtTASPsJQxA0Fw"
    b"Gc0gE5x8htXvLQiiEZR3TguCrBI8QCksgh2GtukVQRDmTxocnfMwozG00EHEhMrdEgQZj0UbCP7GScatqMgHGwgqf8S2DvqHkqDc"
    b"wg/qz7KdDnqCYANBzRcEGY5F5wgEGXI0gaiLwqaCc4LO4ST4T9C3SNXQiq4zZjrE7lJui9dsiv9MSTPZ1UHrcBLU0KPxo9GpDIYJ"
    b"8pLQA1IEG5ewGnWgYWSaDFGSyaX0vo4Si4dZ9A1WghlBcJUQRnMRtchzUAgGLBOUDqlEXN7WUCK5RxiqXBkioc+ZUe8xlEhOY4fg"
    b"uiHSwZUZDRHeegrFBmls66AlHVrRA/MXUNDoTBP0Di/A0BOGptTjnaB9iAmCEEvwChpBjxm7IVQwI64knd1GmzWHSYLaoU0GU9mU"
    b"pJ8y0WaNFVuVv4R99TCHMQtLivA7AbMETUkIaJ4ElV2CXxYAUV2Pw8qxbVXoYDeC1oxJgt8RdFAJMrPYVVFQ45ygJrL5bsveZGk5"
    b"CYJtAtE0mxAEGSbYnBEaDE2VLrYlSgTlRv3SGJoqcb4CooONdGR2pgoIghCCNsK0CYIsS7OPY5aggBfLNgJBVr6rjPni4PooCF5o"
    b"JuizSVDoYNRxO/OO4mqCzGyECz9YnJBmKzqJCLqM6qAldLDZBx6LCDoMEvSEDqbpRENN5mRkumxWvnCmgYOrC4Ihm9A8PlBvinRr"
    b"JjNJ0FEOaROLglEypfP1eAz7tMKOv8kSlMT2YGwf1QYFM6xfVNmxVjmCujCiIUFPbyL44g/ZJOgKfIv0qoHg7T//EDuZsywIFnP1"
    b"ZoKBq3iCIMcEo6liJ2KQvafEhYmChjUQBBFBdkofwBUE2xNkaarATwxBMJ+vNxFU2Gr+eNQUfjAvWhNBja3FrgqCxRlpIqizNVWq"
    b"pQkr2pogS7UrzdRWG/S24JfUOMyGUIclgrr15NKM3hJl0TRDbgpWWVrqeubAqCUIhvIQAkGToe97znxS3Fwq+cGmdIOl7/uRjA4q"
    b"gmDqB2t/gbF3AZzcXJ2ykAXBNGG36mogjBHUV6VtT+hgGsn4DYSZyrv0VUYfyAJfQvD1hkjHZYugIYoyRSv5dG0GzdhEGU8bIhQt"
    b"ZgvP1gcybN2T9YA4cl8i+N/6JPy0xQeiJV5BTh00hapMfd2TinCDxZTeM+sT/svsJbCCIDrBMJD5PnPBswhkcrJ+pu6n54N9pvzg"
    b"eoagLeAhLvicjp5lRwcFQRQTG07UU7mZev/A3+iMINhKov1w53r2T2YsfCVBsEWyWNwdPDPwNwJXRCTT0ogydkXvy0IHWxvR/B9N"
    b"Bv5K/0UVBFsaUYutr/S1nxZWtIWw1+8D3DquCx1Eny4GO7b84w+JTiQtk2e2vtKD++cMsbmELAp78wTunMPXU+1wJBOMEdz+wkcE"
    b"Qa4JSq4qtujbhaKsrfSzugDIN8Fzujhj0S4UZW2i3tgT2WC7UJSxowzgP14TnUWR5QEWCb7jkiDYLhRljeBLhghkkOU4g+XjR37w"
    b"hMgGkeUUgwHDkV/YFaFoOyvKGEH1dUMcFkUWg8GXbOp3xXFfdHmCwYDhqbvsbu9OmPtGOoMBg/q22KBHF43BgMEQRyxa5V7suZv4"
    b"JRPM+sEpa19I3mUtFJWD/assE5yxZ0cttr6QsvumKvLBVgRNtr7QluGroibTRnYY+z4ntAVBUdlG8jrMeeZja5dUds4aWuwTZHCd"
    b"n1DZSScEwS7yvCZOWaCLyt4iA58VTZpbyFEGv9MlQbCFbDL4nTxNnPjlW7xAEOQ7wTFEUy6+RREEOVfBf3sgmnLxLQ87giDXApxv"
    b"CYJcy+RPHNEIgWs5dmfXEI0QuNbB+8GSoCmmg8dk4rd2rwmCXEcyv39ZFYEMz/LQ859VRSDDs6x91+XulMVEYMvGoi84Knf3B2eC"
    b"WyaS8W3+zqr9ieC2Em2pgxwFMpcEt5UcNxZ+kKNA5geC20pOvL7Yo+eI4NtHReq6lPXgJyp3NTVftwS5ZWRu/JA7KwqC7wsdXIr8"
    b"3U/yp4OGLcCt1vP8X/FH8N4fCXCrjP7gN/kjaL8gwC3lyPdOaGJ3kGs/+LGLumiTzndC+Ilkh3cuCHKaTdy4mBDcE3PBqXzv64bY"
    b"HeRaB2/9RBdukGeZ/pukLipuvXAr3zqpijsTXGcTX/hTVRxzQpU1Fv2gfKAIgsg+h0WCT86FDqInzyx+qeOKJghyLbquiXSQb4Ln"
    b"hQ5yTvBXBEG+5QO/vFsiOBPTwpG4TxW7IExOa2JaOJLr0yLBB/6XIWwqPwLMyUGhLqr6ujCjHMnmO2IdfGv1J7Kjizo3R/JzP2MU"
    b"dPBxR2SHPMnOf/9NLXf37ITykjhxwZP8zAdfMHL3PyfqTaGCPMnfPHYvv0cve+q/F9PCkWztf6BwXPTCo8KI8iQnNoJ5CPCljOU8"
    b"JmaFJ5meSdogZNoP/zUxK1zJsctz8RplngUcu/sdPXBsMROIcpq5b7Rx+/eUwLojohd+RfsHgX1LXF3iVibS/p77eUMU0vj1g9Y8"
    b"sBxNbNLzK95Hgqed3ezmBB8iC3SpfNe6pNgcXuFl8S1kA8nehfktcQmbZzn+x8GNQGzq8ivyt56cWzuaIMhvOvGrLxm2ZIi6Gr/p"
    b"xN43gr+QRZ90juXkGf1bughlOJa/+rfl39HF3ReOZeuuc1wTNyc4lsd+vPeohtoL4WUxXyzGMvv/+wri2wrANRHwMCi//Bs/tAxE"
    b"R3jqupgv9mRTevQ/P4HYkAS8JeaLPZme+n7wJupZGVG7YdEPBvM/vYfamOukmC8GCT7qgfgO4QWEX1YOYSizzv43fHw9bgvkqM1q"
    b"qFhiybMn8pVt43PRyfsdBIUV6QSL8g9//64RqHfERHArx547vx/8JzEP/MoRde+jokcs17L25+5THxTTwLFM/vIVMQl8yx98UswB"
    b"51n9ezbFJHCO8EExB5zLVEwB5/LXxRTwbkbFFAgRIkSIECFChAgRIkSIECFChAgRIkSIECFChAgRIkSIECGsitjWFyJEiBAhQoQI"
    b"ESJESEexxBQIESJEiBAhQoQIGUYmYgqECBEiRMghdoOmmAMhQoQIESJEiBB+5f8DY3cnCA=="
)

if __name__ == "__main__":
    main()

