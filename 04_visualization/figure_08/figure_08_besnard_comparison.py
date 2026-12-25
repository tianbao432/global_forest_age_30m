#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare two forest-age maps in a single print-sized figure.

Default: global comparisons (a-d) and eight pairs of local windows (e-l).
Run: python forest_age_combined.py
Redraw from populated caches: python forest_age_combined.py --plot-only
Optional: --global-only or --local-only for a standalone section.

The global comparisons use paired geographic preview cells, including age
300. They describe map agreement, not independent ground validation.
R-squared is the squared Pearson correlation of the sampled ages, as in
the original script (equivalent to R-squared for OLS with an intercept).
Bias is our map minus Besnard. Global differences are in years.

Outputs: PDF, PNG, LZW TIFF and a global summary CSV in the output folder.
Dependencies: NumPy, Matplotlib, Pillow. Rasterio is needed for raw rasters
and reprojection, pyproj for the Robinson projection, Fiona for a new land
mask. Existing plot-ready and local caches can be redrawn without GIS tools.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MKL_DYNAMIC", "FALSE")

import numpy as np

OUR_DEFAULT = Path("/data/global_carbon_sink/tianbao_age_mapping2020/fina_map_loss/map/tiles")
BES_DEFAULT = Path("/data/global_carbon_sink/Besnard_map/GAMI100/tiles_5deg_V2.0")
LAND_DEFAULT = Path("/data/global_mapping/drive_forest/global_shp/GADM_global_shp.shp")
OUT_DEFAULT = Path("/data/global_carbon_sink/tianbao_age_mapping2020/Compare_Tianbao_Besnard")

AGE_CLASSES = [(0, 30), (30, 60), (60, 90), (90, 120), (120, 150), (150, 300)]
AGE_LABELS = ["0\u201330", "30\u201360", "60\u201390", "90\u2013120", "120\u2013150", ">150"]

# Typography and layout are measured at final print size, in points.
PAGE_WIDTH = 522.0
INK = "#000000"
DIFF_LABEL = "Our \u2212 Besnard (years)"
DIFF_BAR_FRACTION = 0.80
AXIS_PT = 9.3
TICK_PT = 8.1
TITLE_PT = 10.2
LETTER_PT = 11.8
COORD_PT = 7.8
PRODUCT_PT = 8.5
STAT_PT = 8.4
MAP_H = 77.0
ROW_GAP = 30.0
BOTTOM_MAP = 49.0
PAIR_GAP = 21.0
INNER_GAP = 2.4
MARGIN_LEFT = 16.5
MARGIN_RIGHT = 6.5
PAIR_WIDTH = (PAGE_WIDTH - MARGIN_LEFT - MARGIN_RIGHT - PAIR_GAP) / 2
RIGHT_COLUMN = MARGIN_LEFT + PAIR_WIDTH + PAIR_GAP
COMBINED_NAME = "01_Global_and_Local_Forest_Age"

SITE_DEFAULTS = [
    ("Sweden Dalarna", 15.30, 60.30, 0.50),
    ("Sweden Norrbotten", 20.10, 66.50, 0.50),
    ("Sweden Smaland", 14.50, 57.20, 0.50),
    ("Germany Berchtesgaden", 13.00, 47.60, 0.45),
    ("Spain Basque Country", -2.40, 43.00, 0.40),
    ("China Xiaoxinganling", 129.20, 47.10, 0.50),
    ("Amazon", -62.60, -5.00, 0.65),
    ("Rwanda", 29.70, -2.10, 0.35),
]


@dataclass(frozen=True)
class TileInfo:
    path: str
    left: float
    bottom: float
    right: float
    top: float
    shift: float = 0.0


@dataclass(frozen=True)
class PreviewGeom:
    height: int
    width: int
    dx: float
    dy: float
    lat_min: float
    lat_max: float


def say(msg: str) -> None:
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def save_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=True), encoding="utf-8")
    os.replace(tmp, path)


def tile_key(tile: TileInfo) -> str:
    return f"{tile.path}|{tile.shift:+.0f}|{tile.left:.9f}|{tile.right:.9f}"


def preview_geometry(width: int, lat_min: float, lat_max: float) -> PreviewGeom:
    height = int(round(width * (lat_max - lat_min) / 360.0))
    if height < 1:
        raise ValueError("Preview height must be positive")
    return PreviewGeom(height, width, 360.0 / width, (lat_max - lat_min) / height, lat_min, lat_max)


def setup_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    apply_paper_style(plt)

    # Forest-age scale: fresh mint -> teal -> blue -> violet -> muted clay-red.
    age_cmap = LinearSegmentedColormap.from_list(
        "forest_age_v6",
        [
            (0.00, "#D4EBCF"),
            (0.12, "#A8D8B6"),
            (0.28, "#69BCA8"),
            (0.46, "#2D9A98"),
            (0.62, "#3B789D"),
            (0.78, "#6A67A2"),
            (0.90, "#9B679B"),
            (1.00, "#CD7A71"),
        ], N=256,
    )
    age_cmap.set_bad((0, 0, 0, 0))

    # Publication blue <-> neutral light center <-> warm rust.
    diff_cmap = LinearSegmentedColormap.from_list(
        "age_diff_v6",
        [
            (0.00, "#2B6EA1"),
            (0.20, "#6AAED6"),
            (0.40, "#CFE3F0"),
            (0.50, "#F7F6F2"),
            (0.60, "#EFD9CC"),
            (0.80, "#D98D67"),
            (1.00, "#B45A3C"),
        ], N=256,
    )
    diff_cmap.set_bad((0, 0, 0, 0))
    return plt, age_cmap, diff_cmap


def shifted_tile_footprints(path: Path) -> List[TileInfo]:
    import rasterio
    with rasterio.open(path) as ds:
        if ds.count != 1 or ds.crs is None or ds.crs.to_epsg() != 4326:
            raise ValueError(f"Expected a single-band EPSG:4326 raster: {path}")
        t = ds.transform
        if abs(t.b) > 1e-12 or abs(t.d) > 1e-12 or t.a <= 0 or t.e >= 0:
            raise ValueError(f"Expected north-up geographic grid: {path}")
        b = ds.bounds
        result: List[TileInfo] = []
        for shift in (-360.0, 0.0, 360.0):
            left = max(-180.0, float(b.left) + shift)
            right = min(180.0, float(b.right) + shift)
            if right - left > 1e-10:
                result.append(TileInfo(str(path), left, float(b.bottom), right, float(b.top), shift))
        if not result:
            raise ValueError(f"No part of raster overlaps conventional longitudes: {path}")
        return result


def build_index(folder: Path, pattern: str = "*.tif") -> List[TileInfo]:
    folder = folder.expanduser().resolve()
    if folder.is_file():
        files = [folder]
    else:
        if not folder.is_dir():
            raise FileNotFoundError(f"Input folder does not exist: {folder}")
        files = sorted(p for p in folder.rglob(pattern) if p.is_file())
    if not files:
        raise FileNotFoundError(f"No age TIFFs match {pattern!r} in {folder}")

    try:
        import rasterio
    except ImportError as exc:
        raise ImportError("Install rasterio to index input TIFFs.") from exc
    index: List[TileInfo] = []
    skipped = 0
    for i, path in enumerate(files, 1):
        try:
            index.extend(shifted_tile_footprints(path))
        except Exception as exc:
            skipped += 1
            say(f"[SKIP] {path.name}: {exc}")
        if i % 500 == 0:
            say(f"[INDEX] {i}/{len(files)} source TIFFs")
    if not index:
        raise RuntimeError(f"No valid geographic age files in {folder}")
    say(f"[INDEX] {len(files)} source files; {len(index)} longitude footprints; skipped={skipped}")
    return index


def _preview_signature(index: Sequence[TileInfo], geom: PreviewGeom, tag: str) -> str:
    manifest = []
    for tile in index:
        p = Path(tile.path)
        st = p.stat()
        manifest.append([str(p.resolve()), st.st_size, st.st_mtime_ns, tile.shift])
    payload = {
        "tag": tag,
        "method": "nearest-v1",
        "manifest": manifest,
        "w": geom.width,
        "h": geom.height,
        "lat_min": geom.lat_min,
        "lat_max": geom.lat_max,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def _fill_preview_from_tile(src, tile: TileInfo, canvas: np.ndarray, geom: PreviewGeom) -> int:
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    c0 = max(0, int(math.floor((tile.left + 180.0) / geom.dx)))
    c1 = min(geom.width, int(math.ceil((tile.right + 180.0) / geom.dx)))
    r0 = max(0, int(math.floor((geom.lat_max - tile.top) / geom.dy)))
    r1 = min(geom.height, int(math.ceil((geom.lat_max - tile.bottom) / geom.dy)))
    if c1 <= c0 or r1 <= r0:
        return 0

    display_left = -180.0 + c0 * geom.dx
    display_right = -180.0 + c1 * geom.dx
    display_top = geom.lat_max - r0 * geom.dy
    display_bottom = geom.lat_max - r1 * geom.dy

    src_left = display_left - tile.shift
    src_right = display_right - tile.shift
    win = from_bounds(src_left, display_bottom, src_right, display_top, src.transform)
    block = src.read(1, window=win, out_shape=(r1 - r0, c1 - c0),
                     resampling=Resampling.nearest, boundless=True, masked=True)
    arr = np.asarray(block.filled(0), dtype=np.float64)
    arr = arr * float(src.scales[0]) + float(src.offsets[0])
    valid = (~np.ma.getmaskarray(block)) & np.isfinite(arr) & (arr >= 1) & (arr <= 300)
    if not np.any(valid):
        return 0
    tgt = canvas[r0:r1, c0:c1]
    new = valid & (tgt == 0)
    tgt[new] = np.rint(arr[new]).astype(np.uint16)
    return int(np.count_nonzero(new))


def build_preview(index: Sequence[TileInfo], geom: PreviewGeom, cache_dir: Path,
                  tag: str, refresh: bool = False, progress_every: int = 25) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    import rasterio
    signature = _preview_signature(index, geom, tag)
    arr_path = cache_dir / f"{tag}_preview_{geom.width}.npy"
    state_path = cache_dir / f"{tag}_preview_{geom.width}.json"

    if refresh:
        for p in (arr_path, state_path):
            if p.exists():
                p.unlink()

    if arr_path.exists() != state_path.exists():
        raise RuntimeError(f"Incomplete preview cache for {tag}; rerun with --refresh")

    if arr_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("signature") != signature:
            say(f"[CACHE] Input files changed for {tag}. Rebuilding preview.")
            arr_path.unlink()
            state_path.unlink()

    if arr_path.exists():
        state = json.loads(state_path.read_text())
        canvas = np.load(arr_path, mmap_mode="r+")
        finished = set(state.get("finished", []))
        say(f"Resume preview {tag}: {len(finished)}/{len(index)} finished")
    else:
        canvas = np.lib.format.open_memmap(arr_path, mode="w+", dtype="uint16", shape=(geom.height, geom.width))
        canvas[:] = 0
        canvas.flush()
        finished = set()
        save_json(state_path, {"signature": signature, "finished": [], "complete": False})

    t0 = time.monotonic()
    for i, tile in enumerate(index, start=1):
        key = tile_key(tile)
        if key in finished:
            continue
        with rasterio.open(tile.path) as src:
            _fill_preview_from_tile(src, tile, canvas, geom)
        finished.add(key)
        if i % progress_every == 0 or i == len(index):
            canvas.flush()
            save_json(state_path, {"signature": signature, "finished": sorted(finished), "complete": len(finished) == len(index)})
            elapsed = (time.monotonic() - t0) / 60.0
            say(f"Preview {tag}: {len(finished)}/{len(index)} | elapsed {elapsed:.1f} min")

    canvas.flush()
    save_json(state_path, {"signature": signature, "finished": sorted(finished), "complete": True})
    say(f"Preview ready for {tag}: {int(np.count_nonzero(canvas)):,} valid pixels")
    return canvas


def build_land_mask(land_shp: Path, geom: PreviewGeom, cache_dir: Path) -> Optional[np.ndarray]:
    if not land_shp.is_file():
        say(f"Land shapefile not found: {land_shp}")
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256(json.dumps([
        str(land_shp.resolve()), land_shp.stat().st_size, land_shp.stat().st_mtime_ns,
        geom.width, geom.height, geom.lat_min, geom.lat_max,
    ]).encode()).hexdigest()[:16]
    out = cache_dir / f"land_mask_{sig}.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")

    import fiona
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds as transform_from_bounds
    from rasterio.warp import transform_geom

    shapes = []
    with fiona.open(str(land_shp)) as src:
        crs = src.crs_wkt or src.crs
        for feat in src:
            geom_obj = feat["geometry"]
            if geom_obj is None:
                continue
            if crs:
                geom_obj = transform_geom(crs, "EPSG:4326", geom_obj)
            shapes.append((geom_obj, 1))
    if not shapes:
        return None
    mask = rasterize(
        shapes,
        out_shape=(geom.height, geom.width),
        transform=transform_from_bounds(-180.0, geom.lat_min, 180.0, geom.lat_max, geom.width, geom.height),
        fill=0, dtype="uint8", all_touched=False,
    )
    np.save(out, mask)
    return mask


def extent_from_geom(geom: PreviewGeom) -> Tuple[float, float, float, float]:
    return (-180.0, 180.0, geom.lat_min, geom.lat_max)


def mask_background(arr: np.ndarray, land: Optional[np.ndarray]) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32).copy()
    out[(out <= 0) | (out > 300)] = np.nan
    if land is not None:
        out[np.asarray(land) == 0] = np.nan
    return out


def sample_paired_values(our_preview: np.ndarray, bes_preview: np.ndarray, n: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    our = np.asarray(our_preview, dtype=np.int16)
    bes = np.asarray(bes_preview, dtype=np.int16)
    valid = (our >= 1) & (our <= 300) & (bes >= 1) & (bes <= 300)
    idx = np.flatnonzero(valid.ravel())
    if idx.size == 0:
        return np.array([]), np.array([])
    rng = np.random.default_rng(seed)
    if idx.size > n:
        idx = rng.choice(idx, size=n, replace=False)
    ys = our.ravel()[idx].astype(np.float32)
    xs = bes.ravel()[idx].astype(np.float32)
    return xs, ys


def paired_metrics(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {"R2": np.nan, "RMSE": np.nan, "MAE": np.nan, "Bias": np.nan, "N": 0}
    d = y - x
    # Preserve the previous comparison metric: Pearson correlation squared.
    # This is association between the two map products, NOT prediction skill.
    r = np.corrcoef(x, y)[0, 1] if x.size > 1 and np.std(x) > 0 and np.std(y) > 0 else np.nan
    return {
        "R2": float(r ** 2) if np.isfinite(r) else np.nan,
        "RMSE": float(np.sqrt(np.mean(d**2))),
        "MAE": float(np.mean(np.abs(d))),
        "Bias": float(np.mean(d)),
        "N": int(x.size),
    }


def latitude_profiles(our_preview: np.ndarray, bes_preview: np.ndarray, geom: PreviewGeom,
                      bin_degrees: float = 5.0):
    edges = np.arange(math.floor(geom.lat_min / bin_degrees) * bin_degrees,
                      math.ceil(geom.lat_max / bin_degrees) * bin_degrees + bin_degrees * 0.5,
                      bin_degrees)
    centers = (edges[:-1] + edges[1:]) / 2
    means_our = np.full(len(centers), np.nan)
    means_bes = np.full(len(centers), np.nan)
    counts = np.zeros(len(centers), dtype=np.int64)
    row_lat = geom.lat_max - (np.arange(geom.height) + 0.5) * geom.dy
    for i, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        rows = np.flatnonzero((row_lat >= lower) & (row_lat < upper))
        if rows.size == 0:
            continue
        total_weight = 0.0
        s_our = 0.0
        s_bes = 0.0
        for row in rows:
            our = np.asarray(our_preview[row], dtype=np.float64)
            bes = np.asarray(bes_preview[row], dtype=np.float64)
            good = (our >= 1) & (our <= 300) & (bes >= 1) & (bes <= 300)
            n = int(good.sum())
            if n == 0:
                continue
            w = max(0.0, math.cos(math.radians(float(row_lat[row]))))
            counts[i] += n
            total_weight += n * w
            s_our += float(our[good].sum()) * w
            s_bes += float(bes[good].sum()) * w
        if total_weight > 0:
            means_our[i] = s_our / total_weight
            means_bes[i] = s_bes / total_weight
    return centers, means_our, means_bes, counts


def grouped_differences(our_preview: np.ndarray, bes_preview: np.ndarray,
                        max_per_group: int = 12000, seed: int = 42) -> List[np.ndarray]:
    our = np.asarray(our_preview, dtype=np.int16)
    bes = np.asarray(bes_preview, dtype=np.int16)
    valid = (our >= 1) & (our <= 300) & (bes >= 1) & (bes <= 300)
    rng = np.random.default_rng(seed)
    groups: List[np.ndarray] = []
    for (lo, hi) in AGE_CLASSES:
        g = valid & (bes > lo) & (bes <= hi)
        idx = np.flatnonzero(g.ravel())
        if idx.size > max_per_group:
            idx = rng.choice(idx, size=max_per_group, replace=False)
        diff = our.ravel()[idx].astype(np.float32) - bes.ravel()[idx].astype(np.float32)
        groups.append(diff)
    return groups


def intersect(a: TileInfo, bbox: Tuple[float, float, float, float]) -> bool:
    west, east, south, north = bbox
    return not (a.right <= west or a.left >= east or a.top <= south or a.bottom >= north)


def read_display_mosaic(index: Sequence[TileInfo], bbox: Tuple[float, float, float, float], out_w: int, out_h: int) -> np.ndarray:
    west, east, south, north = bbox
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    canvas = np.full((out_h, out_w), np.nan, dtype=np.float32)
    dx = (east - west) / out_w
    dy = (north - south) / out_h
    for tile in index:
        if not intersect(tile, bbox):
            continue
        c0 = max(0, int(math.floor((tile.left - west) / dx)))
        c1 = min(out_w, int(math.ceil((tile.right - west) / dx)))
        r0 = max(0, int(math.floor((north - tile.top) / dy)))
        r1 = min(out_h, int(math.ceil((north - tile.bottom) / dy)))
        if c1 <= c0 or r1 <= r0:
            continue
        left_d = west + c0 * dx
        right_d = west + c1 * dx
        top_d = north - r0 * dy
        bottom_d = north - r1 * dy
        left_s = left_d - tile.shift
        right_s = right_d - tile.shift
        with rasterio.open(tile.path) as src:
            win = from_bounds(left_s, bottom_d, right_s, top_d, src.transform)
            block = src.read(1, window=win, out_shape=(r1 - r0, c1 - c0),
                             resampling=Resampling.nearest, boundless=True, masked=True)
            arr = block.astype(np.float32).filled(np.nan)
            arr = arr * float(src.scales[0]) + float(src.offsets[0])
            arr[(~np.isfinite(arr)) | (arr <= 0) | (arr > 300)] = np.nan
        xc = left_d + (np.arange(c1 - c0) + 0.5) * dx
        yc = top_d - (np.arange(r1 - r0) + 0.5) * dy
        in_tile = ((xc >= tile.left - 1e-10) & (xc < tile.right - 1e-10))[None, :] & ((yc <= tile.top + 1e-10) & (yc > tile.bottom - 1e-10))[:, None]
        tgt = canvas[r0:r1, c0:c1]
        fill = in_tile & np.isfinite(arr) & ~np.isfinite(tgt)
        tgt[fill] = arr[fill]
    return canvas


def local_bbox(lon: float, lat: float, size_deg: float) -> Tuple[float, float, float, float]:
    half = size_deg / 2.0
    west = max(-180.0, lon - half)
    east = min(180.0, lon + half)
    south = max(-60.0, lat - half)
    north = min(85.0, lat + half)
    return west, east, south, north


# -----------------------------------------------------------------------------
# Plotting and global cache preparation
# -----------------------------------------------------------------------------


def fmt_lat_tick(v, pos=None):
    n = int(round(v))
    if n == 0:
        return "0" + chr(176)
    return f"{abs(n)}" + chr(176) + ("S" if n < 0 else "N")


def make_robinson_background_and_diff(diff, geom, land, map_width=2100):
    """Reproject preview difference and land mask, never raw 30 m rasters.

    Return difference in Robinson meters, including a projected earth outline.
    Reproject with nearest-neighbor to preserve sampled age differences.
    """
    from pyproj import CRS, Transformer
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds as transform_from_bounds
    from rasterio.warp import reproject

    crs_rob = CRS.from_proj4("+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs")
    transformer = Transformer.from_crs("EPSG:4326", crs_rob, always_xy=True)
    lon = np.linspace(-180., 180., 721)
    lat = np.linspace(geom.lat_min, geom.lat_max, 321)
    boundary_lon = np.concatenate((lon, np.full(len(lat), 180.), lon[::-1], np.full(len(lat), -180.)))
    boundary_lat = np.concatenate((np.full(len(lon), geom.lat_min), lat,
                                   np.full(len(lon), geom.lat_max), lat[::-1]))
    px, py = transformer.transform(boundary_lon, boundary_lat)
    valid = np.isfinite(px) & np.isfinite(py)
    outline = np.column_stack((px[valid], py[valid]))
    xmin, xmax = float(np.min(px[valid])), float(np.max(px[valid]))
    ymin, ymax = float(np.min(py[valid])), float(np.max(py[valid]))
    width = int(map_width)
    height = int(round(width * (ymax - ymin) / (xmax - xmin)))
    src_transform = transform_from_bounds(-180., geom.lat_min, 180., geom.lat_max,
                                          geom.width, geom.height)
    dst_transform = transform_from_bounds(xmin, ymin, xmax, ymax, width, height)

    # Invalid cells require a distinct numeric nodata value.
    source = np.where(np.isfinite(diff), np.asarray(diff, dtype=np.float32), -9999.).astype(np.float32)
    dest = np.full((height, width), -9999., dtype=np.float32)
    reproject(source=source, destination=dest,
              src_transform=src_transform, src_crs="EPSG:4326",
              dst_transform=dst_transform, dst_crs=crs_rob.to_wkt(),
              src_nodata=-9999., dst_nodata=-9999., init_dest_nodata=True,
              resampling=Resampling.nearest, num_threads=2, warp_mem_limit=256)
    dest[dest == -9999.] = np.nan

    projected_land = None
    if land is not None:
        projected_land = np.zeros((height, width), dtype=np.uint8)
        reproject(source=np.asarray(land, dtype=np.uint8), destination=projected_land,
                  src_transform=src_transform, src_crs="EPSG:4326",
                  dst_transform=dst_transform, dst_crs=crs_rob.to_wkt(),
                  resampling=Resampling.nearest, num_threads=2,
                  init_dest_nodata=True)
    return dest, projected_land, (xmin, xmax, ymin, ymax), outline


def _preview_source_stamp(cache_dir, geom):
    """Describe the already-computed preview data without inspecting raw tiles."""
    summary = {}
    for tag in ("our", "besnard"):
        data = cache_dir / f"{tag}_preview_{geom.width}.npy"
        meta = cache_dir / f"{tag}_preview_{geom.width}.json"
        if not data.is_file() or not meta.is_file():
            raise FileNotFoundError(
                f"Cached global preview missing for {tag}: {data}. "
                "Run once without --plot-only to build it."
            )
        state = json.loads(meta.read_text(encoding="utf-8"))
        if not state.get("complete", False):
            raise RuntimeError(f"Preview for {tag} is incomplete: {meta}")
        st = data.stat()
        summary[tag] = [state.get("signature"), st.st_size, st.st_mtime_ns]
    return summary


def _get_cached_preview(cache_dir, tag, geom):
    path = cache_dir / f"{tag}_preview_{geom.width}.npy"
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.shape != (geom.height, geom.width):
        raise ValueError(f"Cached preview shape mismatch for {tag}: {arr.shape}")
    return arr


def _cached_land_mask(cache_dir, geom):
    """Reuse a V3 cached land mask; never reopen the land shapefile."""
    files = sorted(cache_dir.glob("land_mask_*.npy"),
                   key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in files:
        try:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.shape == (geom.height, geom.width):
                return arr, path
        except Exception as exc:
            say(f"[CACHE] Ignore damaged land cache: {path.name} ({exc})")
    return None, None


def _ready_signature(source_stamp, land_file, geom, seed, robinson_width):
    def file_id(path):
        if path is None:
            return "NO_LAND_MASK"
        st = path.stat()
        return [path.name, st.st_size, st.st_mtime_ns]
    spec = dict(version="essd_v4_ready_v2", source=source_stamp,
                land=file_id(land_file), seed=int(seed),
                robinson_width=int(robinson_width),
                grid=[geom.width, geom.height, geom.lat_min, geom.lat_max],
                density_n=150000, box_n=18000)
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def _load_ready(cache_path, expected_signature):
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            if str(data["signature"].item()) != expected_signature:
                say("[CACHE] Saved plot data is outdated. Regenerating from previews.")
                return None
            keys = ("lat", "our_lat", "bes_lat", "scatter_x", "scatter_y",
                    "rob_diff", "rob_land", "rob_outline", "rob_extent",
                    "has_land", "r2", "rmse", "mae", "bias", "n")
            ready = {k: data[k].copy() for k in keys}
            ready["boxes"] = [data[f"box{i}"].copy() for i in range(6)]
        say(f"[CACHE] Reused plot-ready global data: {cache_path.name}")
        return ready
    except Exception as exc:
        say(f"[CACHE] Plot-ready cache invalid: {exc}; regenerating from previews")
        return None


def _save_ready(cache_path, signature, ready):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in ready.items() if k != "boxes"}
    for i, box in enumerate(ready["boxes"]):
        payload[f"box{i}"] = box
    payload["signature"] = np.asarray(signature)
    tmp_path = cache_path.with_suffix(".npz.tmp")
    try:
        with tmp_path.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        os.replace(tmp_path, cache_path)
        say(f"[CACHE] Saved plot-ready global data: {cache_path.name}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _prepare_ready(our, bes, land, geom, seed, robinson_width):
    """One-time derivation from cached global previews, without native TIFF reads."""
    say("[PREPARE] Paired-age boxplots, latitudinal profiles, density sample")
    boxes = grouped_differences(our, bes, max_per_group=18000, seed=seed)
    lat, our_lat, bes_lat, _ = latitude_profiles(our, bes, geom)
    x, y = sample_paired_values(our, bes, n=150000, seed=seed + 1)
    if x.size == 0:
        raise RuntimeError("No valid common forest-age cells in cached previews")
    stat = paired_metrics(x, y)
    say("[PREPARE] Robinson reprojection of the global age difference")
    # The gray land background and difference both originate in the cached previews.
    a = mask_background(our, land)
    b = mask_background(bes, land)
    diff = a - b
    diff[~(np.isfinite(a) & np.isfinite(b))] = np.nan
    rob_diff, rob_land, ext, outline = make_robinson_background_and_diff(
        diff, geom, land, map_width=robinson_width
    )
    has_land = rob_land is not None
    if not has_land:
        rob_land = np.zeros(rob_diff.shape, dtype=np.uint8)
    return dict(boxes=boxes, lat=np.asarray(lat), our_lat=np.asarray(our_lat),
                bes_lat=np.asarray(bes_lat), scatter_x=x, scatter_y=y,
                rob_diff=rob_diff, rob_land=rob_land,
                rob_outline=outline, rob_extent=np.asarray(ext),
                has_land=np.asarray(int(has_land)),
                r2=np.asarray(stat["R2"]), rmse=np.asarray(stat["RMSE"]),
                mae=np.asarray(stat["MAE"]), bias=np.asarray(stat["Bias"]),
                n=np.asarray(stat["N"]))


def draw_cached_robinson(ax, ready, cmap, norm):
    """Draw from prewarped data only (no reprojection on plotting-only runs)."""
    from matplotlib.patches import Polygon
    from matplotlib.colors import ListedColormap

    ext = tuple(float(v) for v in ready["rob_extent"])
    xmin, xmax, ymin, ymax = ext
    earth_patch = Polygon(ready["rob_outline"], closed=True,
                          facecolor="#F8FAFB", edgecolor="#92A5AF",
                          linewidth=.55, zorder=0)
    ax.set_facecolor("white")
    ax.add_patch(earth_patch)
    if bool(int(ready["has_land"].item())):
        land = np.ma.masked_where(ready["rob_land"] != 1, ready["rob_land"])
        im_land = ax.imshow(land, origin="upper", extent=ext,
                            cmap=ListedColormap(["#DADDDC", "#DADDDC"]),
                            vmin=0, vmax=1, interpolation="nearest", zorder=1)
        im_land.set_clip_path(earth_patch)
    image = ax.imshow(np.ma.masked_invalid(ready["rob_diff"]),
                      origin="upper", extent=ext, cmap=cmap,
                      norm=norm, interpolation="nearest",
                      rasterized=True, zorder=2)
    image.set_clip_path(earth_patch)
    ax.set_xlim(xmin - (xmax - xmin) * .004, xmax + (xmax - xmin) * .004)
    ax.set_ylim(ymin - (ymax - ymin) * .009, ymax + (ymax - ymin) * .009)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def load_local_pair(our_index, bes_index, name, lon, lat, size_deg,
                    pixels, cache_dir, refresh=False):
    """Read small local windows once; save compressed cached pairs for redesigns."""
    bbox = local_bbox(lon, lat, size_deg)
    # Reuse cached local arrays without even indexing native TIFF files.
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = "local_" + "".join(c if c.isalnum() else "_" for c in name) + ".npz"
    target = cache_dir / filename
    if target.exists() and not refresh:
        try:
            with np.load(target, allow_pickle=False) as data:
                our, bes = data["our"].copy(), data["bes"].copy()
            if our.shape == bes.shape and our.ndim == 2:
                if our.shape[1] != int(pixels):
                    say(f"[CACHE] {name}: saved local width {our.shape[1]} pixels "
                        f"(requested {pixels}). Reuse existing data for plot-only speed; "
                        "use --refresh-local for a new display resolution.")
                say(f"[CACHE] Local site reused without source TIFFs: {name}")
                return our, bes, bbox
        except Exception as exc:
            say(f"[CACHE] Local cache cannot be used for {name}: {exc}")
    if our_index is None or bes_index is None:
        raise FileNotFoundError(
            f"Local cached window missing: {target}. "
            "Run once without --plot-only to create it."
        )
    overlapping = [t for t in list(our_index) + list(bes_index) if intersect(t, bbox)]
    if not overlapping:
        say(f"[WARN] No source tiles overlap {name}")
    signature_parts = []
    for tile in overlapping:
        st = Path(tile.path).stat()
        signature_parts.append([tile.path, tile.shift, st.st_size, st.st_mtime_ns])
    signature = hashlib.sha256(json.dumps(
        [name, list(bbox), int(pixels), signature_parts], sort_keys=True
    ).encode()).hexdigest()[:20]
    west, east, south, north = bbox
    out_w = int(pixels)
    out_h = max(240, int(round(out_w * (north - south) / (east - west))))
    say(f"[READ] Local site: {name} ({out_w} x {out_h})")
    our = read_display_mosaic(our_index, bbox, out_w, out_h)
    bes = read_display_mosaic(bes_index, bbox, out_w, out_h)
    tmp = target.with_suffix(".npz.tmp")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, signature=np.array(signature), our=our, bes=bes)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return our, bes, bbox


def coordinate_ticks(low, high, include_center):
    """Keep the tick positions away from corners to separate exterior labels."""
    span = high - low
    center = (high + low) * 0.5
    # Prefer tenths of a degree. Use finer positions if the labels would
    # otherwise approach a corner or the center label too closely.
    target = 0.30 if include_center else 0.24
    limits = (0.25, 0.35) if include_center else (0.18, 0.29)
    for unit in (0.10, 0.05, 0.01, 0.005, 0.001):
        offset = round(span * target / unit) * unit
        if limits[0] - 1e-8 <= offset / span <= limits[1] + 1e-8:
            break
    else:
        offset = span * target
    values = [center - offset, center + offset]
    if include_center:
        values.insert(1, center)
    return values


def coordinate_labels(values, is_lon):
    """Set one consistent precision per axis, including hemisphere suffixes."""
    precision = next((p for p in range(1, 7)
                      if all(abs(t - round(t, p)) < 1e-8 for t in values)), 6)
    labels = []
    for value in values:
        if round(value, precision) == 0:
            labels.append("0\u00b0")
            continue
        if is_lon:
            suffix = "E" if value > 0 else "W"
        else:
            suffix = "N" if value > 0 else "S"
        labels.append(f"{abs(value):.{precision}f}\u00b0{suffix}")
    return labels


def apply_paper_style(plt):
    """Specify physical type sizes so the figure can be inserted at page width."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": TICK_PT, "font.weight": "normal",
        "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": AXIS_PT,
        "axes.labelweight": "normal", "axes.labelpad": 2.0,
        "axes.titleweight": "normal", "axes.edgecolor": "#61747B",
        "axes.linewidth": 0.56, "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "legend.fontsize": TICK_PT, "figure.facecolor": "white",
        "savefig.facecolor": "white", "figure.autolayout": False,
        "figure.constrained_layout.use": False, "savefig.bbox": None,
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 6,
    })


def axes_pt(fig, x, y, w, h):
    """Create an axes rectangle in typographic points, measured from bottom left."""
    width, height = fig.get_size_inches() * 72
    return fig.add_axes([x / width, y / height, w / width, h / height])


def heading(fig, x, baseline, letter, title):
    width, height = fig.get_size_inches() * 72
    options = dict(color=INK, ha="left", va="baseline")
    fig.text(x/width, baseline/height, letter, fontsize=LETTER_PT,
             fontweight="bold", **options)
    fig.text((x+14)/width, baseline/height, title, fontsize=TITLE_PT,
             fontweight="normal", **options)


def paper_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out", length=2.3, width=0.52, pad=2.4)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#DFE7E8", linewidth=0.46)
    ax.minorticks_off()


def style_colorbar(bar, label):
    """No unlabeled divisions, including on the logarithmic count scale."""
    from matplotlib.ticker import NullFormatter, NullLocator

    bar.outline.set_visible(False)
    bar.minorticks_off()
    axis = bar.ax.yaxis if bar.orientation == "vertical" else bar.ax.xaxis
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())
    bar.ax.tick_params(which="minor", length=0, width=0, bottom=False,
                       top=False, left=False, right=False)
    bar.ax.tick_params(which="major", length=2.0, width=0.52, pad=1.8,
                       labelsize=TICK_PT, direction="out", colors=INK)
    bar.set_label(label, fontsize=AXIS_PT, labelpad=1.8, color=INK)


def draw_boxes(ax, ready):
    groups = [g if len(g) else np.array([np.nan]) for g in ready["boxes"]]
    ax.boxplot(
        groups, widths=0.59, patch_artist=True, showfliers=False, zorder=3,
        medianprops=dict(color="#123C45", linewidth=1.12),
        whiskerprops=dict(color="#33878A", linewidth=0.75),
        capprops=dict(color="#33878A", linewidth=0.75),
        boxprops=dict(edgecolor="#33878A", facecolor="#CEE8E4", linewidth=0.83),
    )
    ax.axhline(0, color="#687F8C", lw=0.76, linestyle=(0, (4, 3)), zorder=2)
    ax.set_xticks(range(1, 1 + len(AGE_LABELS)))
    ax.set_xticklabels(AGE_LABELS, fontsize=7.65)
    ax.set(xlabel="Besnard age class (years)", ylabel=DIFF_LABEL)
    paper_axes(ax)


def format_stat(value, signed=False):
    if not np.isfinite(value):
        return "NA"
    text = f"{value:+.2f}" if signed else f"{value:.2f}"
    return text.replace("-", "\u2212")


def draw_density(fig, ax, cax, ready):
    """Display the original Pearson R-squared, including when reusing old caches."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext

    cmap = LinearSegmentedColormap.from_list(
        "forest_count", ["#E1F1EF", "#ABDCD6", "#64C2BB", "#2595A6",
                         "#24628B", "#172D51"], N=256)
    density = ax.hexbin(
        ready["scatter_x"], ready["scatter_y"], gridsize=72, mincnt=1,
        extent=(0, 300, 0, 300), cmap=cmap, norm=LogNorm(vmin=1),
        linewidths=0, rasterized=True, zorder=2,
    )
    ax.plot([0, 300], [0, 300], color="#445C68", lw=0.86,
            linestyle=(0, (4, 3)), zorder=3)
    ticks = np.arange(0, 301, 50)
    ax.set(xticks=ticks, yticks=ticks, xlim=(0, 300), ylim=(0, 300),
           xlabel="Besnard age (years)", ylabel="Our age (years)")
    paper_axes(ax, "both")
    stats = "\n".join([
        "R\u00b2 = " + format_stat(float(ready["r2"])),
        "RMSE = " + format_stat(float(ready["rmse"])),
        "MAE = " + format_stat(float(ready["mae"])),
        "Bias = " + format_stat(float(ready["bias"]), signed=True),
    ])
    ax.text(0.034, 0.962, stats, transform=ax.transAxes, ha="left", va="top",
            fontsize=STAT_PT, linespacing=1.19, color=INK, zorder=4,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.91,
                      edgecolor="none"))
    peak = int(np.max(density.get_array()))
    if peak == 1:
        density.set_clim(1, 10)
    major_ticks = 10.0 ** np.arange(math.floor(math.log10(max(peak, 1))) + 1)
    bar = fig.colorbar(density, cax=cax, orientation="vertical",
                       ticks=FixedLocator(major_ticks),
                       format=LogFormatterMathtext(base=10))
    style_colorbar(bar, "Count")


def draw_profiles(ax, ready):
    from matplotlib.ticker import FuncFormatter

    ax.plot(ready["our_lat"], ready["lat"], color="#00787F", lw=1.45,
            solid_capstyle="round", label="Our", zorder=4)
    ax.plot(ready["bes_lat"], ready["lat"], color="#C46735", lw=1.33,
            linestyle=(0, (4, 2.75)), label="Besnard", zorder=4)
    ax.axhline(0, color="#9CAFB8", lw=0.55)
    lo = float(np.nanmin(ready["lat"])) - 2.5
    hi = float(np.nanmax(ready["lat"])) + 2.5
    ax.set(xlim=(0, 300), ylim=(lo, hi), xticks=np.arange(0, 301, 50),
           xlabel="Mean forest age (years)", ylabel="Latitude")
    standard = [v for v in (-60, -30, 0, 30, 60, 80) if lo <= v <= hi]
    if len(standard) >= 2:
        ax.set_yticks(standard)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_lat_tick))
    paper_axes(ax, "both")
    # Keep the legend in the header to avoid obscuring high-latitude profiles.
    ax.legend(loc="lower right", bbox_to_anchor=(1.012, 1.050),
              frameon=False, ncol=2, handlelength=1.8, handletextpad=0.4,
              columnspacing=0.85, borderaxespad=0.0, borderpad=0.0)


def draw_difference(fig, ready, cmap, base, height):
    from matplotlib.colors import SymLogNorm

    ax = axes_pt(fig, RIGHT_COLUMN, base+5, PAIR_WIDTH, height-5)
    norm = SymLogNorm(linthresh=15, linscale=0.72, vmin=-120, vmax=120, base=10)
    image = draw_cached_robinson(ax, ready, cmap, norm=norm)
    ax.apply_aspect()
    area = ax.get_position()
    # Derive the bar width from the actual projected map, including its aspect.
    width = area.width * DIFF_BAR_FRACTION
    left = area.x0 + (area.width - width) / 2
    unit = 1.0 / (fig.get_figheight() * 72)
    cax = fig.add_axes([left, area.y0 - 9.0 * unit, width, 4.7 * unit])
    # Short end intervals on this nonlinear scale would crowd the labels.
    ticks = [-120, -40, -10, 0, 10, 40, 120]
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=ticks)
    bar.set_ticklabels([str(t).replace("-", "\u2212") for t in ticks])
    style_colorbar(bar, DIFF_LABEL)


def draw_global_section(fig, ready, diff_cmap, base):
    """Read left to right, then top to bottom."""
    lower_h, top_h = 106.0, 111.0
    top = base + lower_h + 46
    left = 44.0
    panel_w = MARGIN_LEFT + PAIR_WIDTH - left
    heading(fig, MARGIN_LEFT, top+top_h+8.5, "a", "Age-class differences")
    heading(fig, RIGHT_COLUMN, top+top_h+8.5, "b", "Map agreement")
    heading(fig, MARGIN_LEFT, base+lower_h+7.0, "c", "Latitudinal profiles")
    heading(fig, RIGHT_COLUMN, base+lower_h+7.0, "d", "Spatial differences")
    draw_boxes(axes_pt(fig, left, top, panel_w, top_h), ready)
    density_left = RIGHT_COLUMN + 22
    bar_left = PAGE_WIDTH - 39.5
    draw_density(fig, axes_pt(fig, density_left, top,
                              bar_left-density_left-7.5, top_h),
                 axes_pt(fig, bar_left, top, 5.2, top_h), ready)
    draw_profiles(axes_pt(fig, left, base, panel_w, lower_h), ready)
    draw_difference(fig, ready, diff_cmap, base, lower_h)


def add_outer_coordinates(ax, bbox):
    """Place shared coordinates outside the left-hand image of each pair."""
    west, east, south, north = bbox
    xs = coordinate_ticks(west, east, include_center=True)
    ys = coordinate_ticks(south, north, include_center=False)
    # Reserve enough space for the degree symbol and a hemisphere suffix.
    # Where three wide labels would touch, use the two outer positions.
    if max(map(len, coordinate_labels(xs, True))) >= 8:
        xs = [xs[0], xs[-1]]
    ax.set_xticks(xs)
    ax.set_yticks(ys)
    ax.set_xticklabels(coordinate_labels(xs, True))
    ax.set_yticklabels(coordinate_labels(ys, False), rotation=90, ha="right",
                       va="center", rotation_mode="default")
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", direction="out", length=1.95,
                   width=0.45, pad=1.65, labelsize=COORD_PT, colors=INK,
                   bottom=True, left=True, top=False, right=False,
                   labelbottom=True, labelleft=True, labeltop=False, labelright=False)


def draw_local_map(ax, data, bbox, product, cmap, norm, show_coords):
    west, east, south, north = bbox
    ax.set_facecolor("#EDF0EF")
    ax.imshow(np.ma.masked_invalid(data), origin="upper", extent=bbox,
              cmap=cmap, norm=norm, interpolation="nearest", aspect="auto",
              rasterized=True)
    ax.set(xlim=(west, east), ylim=(south, north), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color("#A4B5B4")
        spine.set_linewidth(0.42)
    ax.annotate(product, xy=(0, 1), xycoords="axes fraction",
                xytext=(3.9, -3.2), textcoords="offset points",
                ha="left", va="top", fontsize=PRODUCT_PT, fontweight="normal",
                color=INK, zorder=6,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white",
                          edgecolor="none", alpha=0.94))
    if show_coords:
        add_outer_coordinates(ax, bbox)


def draw_local_section(fig, age_cmap, our_index, bes_index, args):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    norm = Normalize(vmin=1, vmax=300)
    single_width = (PAIR_WIDTH - INNER_GAP)/2
    local_cache = args.output_dir / "cache" / "local_pairs"
    first_letter = "a" if args.local_only else "e"
    for i, (name, lon, lat, size_deg) in enumerate(SITE_DEFAULTS):
        row, side = divmod(i, 2)
        left = (MARGIN_LEFT, RIGHT_COLUMN)[side]
        y = BOTTOM_MAP + (3-row)*(MAP_H + ROW_GAP)
        heading(fig, left, y+MAP_H+4.0, chr(ord(first_letter)+i), name)
        our, bes, bbox = load_local_pair(our_index, bes_index, name, lon, lat,
                                         size_deg, args.local_pixels, local_cache,
                                         refresh=args.refresh_local)
        for j, (product, values) in enumerate((("Our", our), ("Besnard", bes))):
            x = left + j*(single_width + INNER_GAP)
            ax = axes_pt(fig, x, y, single_width, MAP_H)
            draw_local_map(ax, values, bbox, product, age_cmap, norm, j == 0)
    width = 266.0
    cax = axes_pt(fig, (PAGE_WIDTH - width)/2, 25.7, width, 5.6)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=age_cmap), cax=cax,
                       orientation="horizontal", ticks=[1, 50, 100, 150, 200, 250, 300])
    style_colorbar(bar, "Forest age (years)")


def save_figure(fig, base_path, dpi):
    """Preserve identical page bounds, with editable PDF text and raster maps."""
    for ext, options in ((".pdf", {}), (".png", {}),
                         (".tif", {"pil_kwargs": {"compression": "tiff_lzw"}})):
        path = base_path.with_suffix(ext)
        fig.savefig(path, facecolor="white", dpi=dpi, **options)
        say(f"[SAVED] {path}")


def write_summary(ready, base_path):
    csv_path = base_path.with_name(base_path.name + "_summary.csv")
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["comparison", "sampled_common_grid_cells", "Pearson_r_squared",
                         "RMSE_years", "MAE_years", "Bias_years", "includes_300"])
        writer.writerow(["our_vs_besnard", int(ready["n"]), float(ready["r2"]),
                         float(ready["rmse"]), float(ready["mae"]),
                         float(ready["bias"]), True])
    say(f"[SAVED] {csv_path}")


def compose_figure(ready, our_index, bes_index, args):
    """One canvas and one export pass, with optional single-section output."""
    plt, age_cmap, diff_cmap = setup_plots()
    local_top = BOTTOM_MAP + 4*MAP_H + 3*ROW_GAP
    global_base = 32.0 if args.global_only else local_top + 47.0
    page_height = local_top + 17.0 if args.local_only else global_base + 285.0
    stem = COMBINED_NAME
    if args.global_only:
        stem = "01_Global_Comparison_Composite"
    if args.local_only:
        stem = "02_Local_Comparisons"
    base_path = args.output_dir / stem
    fig = plt.figure(figsize=(PAGE_WIDTH/72, page_height/72), facecolor="white")
    try:
        if not args.local_only:
            draw_global_section(fig, ready, diff_cmap, global_base)
        if not args.global_only:
            draw_local_section(fig, age_cmap, our_index, bes_index, args)
        save_figure(fig, base_path, args.dpi)
        if not args.local_only:
            write_summary(ready, base_path)
    finally:
        plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Global and local forest-age comparison on one page")
    p.add_argument("--our-dir", type=Path, default=OUR_DEFAULT)
    p.add_argument("--besnard-dir", type=Path, default=BES_DEFAULT)
    p.add_argument("--land-shp", type=Path, default=LAND_DEFAULT)
    p.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    p.add_argument("--width", type=int, default=7200,
                   help="Global cached preview width; keep 7200 to reuse old cache")
    p.add_argument("--lat-min", type=float, default=-60.0)
    p.add_argument("--lat-max", type=float, default=85.0)
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--local-pixels", type=int, default=900)
    p.add_argument("--robinson-width", type=int, default=2100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--progress-every", type=int, default=25)
    p.add_argument("--besnard-pattern", default="*2020*mean*100m*.tif")
    p.add_argument("--plot-only", action="store_true",
                   help="Use saved global previews, plot-ready data, and local NPZ files only. No raw TIFFs.")
    p.add_argument("--refresh-plot-cache", action="store_true",
                   help="Recompute plot-ready statistics/map from cached global previews.")
    p.add_argument("--refresh", action="store_true",
                   help="Rebuild global previews from source TIFF files.")
    p.add_argument("--refresh-local", action="store_true",
                   help="Rebuild local paired windows from source TIFFs.")
    p.add_argument("--global-only", action="store_true")
    p.add_argument("--local-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.global_only and args.local_only:
        raise ValueError("Use only one of --global-only and --local-only")
    if args.plot_only and (args.refresh or args.refresh_local):
        raise ValueError("--plot-only cannot be combined with --refresh or --refresh-local")
    if not -90.0 <= args.lat_min < args.lat_max <= 90.0:
        raise ValueError("Check --lat-min and --lat-max")
    if not (360 <= args.width <= 20000 and 100 <= args.local_pixels <= 2400
            and 75 <= args.dpi <= 700 and 600 <= args.robinson_width <= 5000):
        raise ValueError("Invalid width/local-pixels/dpi/Robinson map size")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    say(f"[OUTPUT] {output}")
    say("[MODE] " + ("PLOT ONLY: never open raw TIFF files" if args.plot_only
                     else "Automatic cache-first; raw TIFFs only if needed"))

    ready = None
    our_index = None
    bes_index = None

    def get_indexes():
        nonlocal our_index, bes_index
        if our_index is None:
            say("[INDEX] Native age TIFF indices needed")
            our_index = build_index(args.our_dir, "*.tif")
            bes_index = build_index(args.besnard_dir, args.besnard_pattern)
        return our_index, bes_index

    if not args.local_only:
        geom = preview_geometry(args.width, args.lat_min, args.lat_max)
        ready_path = cache / f"global_plot_ready_v4_{geom.width}_{args.robinson_width}_{args.seed}.npz"
        source_stamp = None

        if not args.refresh:
            try:
                source_stamp = _preview_source_stamp(cache, geom)
                _, land_file = _cached_land_mask(cache, geom)
                signature = _ready_signature(source_stamp, land_file, geom,
                                              args.seed, args.robinson_width)
                if not args.refresh_plot_cache:
                    ready = _load_ready(ready_path, signature)
            except (FileNotFoundError, RuntimeError) as exc:
                say(f"[CACHE] Global preview not ready: {exc}")

        if ready is None:
            if args.refresh or source_stamp is None:
                if args.plot_only:
                    raise RuntimeError("Global preview unavailable for --plot-only. "
                                       "Run once without --plot-only to create it.")
                a_idx, b_idx = get_indexes()
                say(f"[GLOBAL] Building native previews: {geom.width} x {geom.height}")
                our = build_preview(a_idx, geom, cache, "our", refresh=args.refresh,
                                    progress_every=args.progress_every)
                bes = build_preview(b_idx, geom, cache, "besnard", refresh=args.refresh,
                                    progress_every=args.progress_every)
                source_stamp = _preview_source_stamp(cache, geom)
            else:
                say("[CACHE] Reading existing global .npy previews; no TIFF reads")
                our = _get_cached_preview(cache, "our", geom)
                bes = _get_cached_preview(cache, "besnard", geom)

            land, land_file = _cached_land_mask(cache, geom)
            if land is None:
                if args.plot_only:
                    say("[WARN] No cached land mask: gray land background unavailable. "
                        "Run once without --plot-only to generate it.")
                else:
                    land = build_land_mask(args.land_shp, geom, cache)
                    land, land_file = _cached_land_mask(cache, geom)
            signature = _ready_signature(source_stamp, land_file, geom,
                                          args.seed, args.robinson_width)
            ready = _prepare_ready(our, bes, land, geom, args.seed,
                                   args.robinson_width)
            _save_ready(ready_path, signature, ready)
            del our, bes

    if not args.global_only:
        # All eight local windows have already been cached by V3 if it ran once.
        local_cache = cache / "local_pairs"
        def local_file(name):
            fn = "local_" + "".join(c if c.isalnum() else "_" for c in name) + ".npz"
            return local_cache / fn
        missing_local = [name for name, *_ in SITE_DEFAULTS if not local_file(name).is_file()]
        if args.refresh_local or missing_local:
            if args.plot_only:
                raise FileNotFoundError(
                    "Plot-only mode requires all eight local NPZ caches. Missing: "
                    + ", ".join(missing_local)
                )
            get_indexes()
    compose_figure(ready, our_index, bes_index, args)
    say("[DONE] Figure exported as PDF, PNG and LZW TIFF")


if __name__ == "__main__":
    main()
