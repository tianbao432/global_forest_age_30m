#!/usr/bin/env python3
# -*- coding: ascii -*-
"""ESSD-style comparison of four regional forest-age maps with Our 2020 map.

One 4-row x 4-column figure, with shared legends and larger publication-ready labels.
Rows: Canada NTEMS 2019, China Cheng 2020, Finland Luke 2021,
      Sweden SLU 2025 (spruce-only by default; pine or species-selectable).
Columns: Reference | Our 2020 | Difference (Our - Reference) | Density.

Canada: treat NTEMS code 151 (>150 years) as 150, exclude non-forest
code 255 and other invalid codes, and cap Our valid ages at 150 years.
Use 0-150 axes, bins and identity line for Canada. The remaining panels
use 0-300 axes. All countries retain the original 1-year minimum age.
Compute agreement on all paired preview pixels before scatter sampling.
Both input rasters and cached raw ages retain their original values.

Outputs: 01_Four_Local_Age_Maps_Comparison.png/.tif
         01_Four_Local_Age_Maps_Comparison_metrics.csv
         01_Four_Local_Age_Maps_Comparison_diagnostics.csv

Data processing uses a country-wide regular EPSG:4326 preview, NOT all native
30-m pixels. Do not interpret metrics as independent validation accuracy.

Sweden SLU maps are age predictions CONDITIONAL ON TREE TYPE. To combine pine
and spruce appropriately provide a tree-species classification raster with
--sweden-mode species --sweden-species-map /path/to/forest_types.tif and
--pine-code 1 --spruce-code 2. Other forest types remain excluded.
It is scientifically invalid to average two different conditional predictions.

Cache: the first run creates cache/country_*_grid_*.npz files for plot only.
Future figure edits: --plot-only (does not index or open original TIFFs).
Cached redraws require NumPy, Matplotlib and Pillow. Reading TIFFs also
requires Rasterio. Display framing does not affect the data or summaries.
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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = Path("/data/global_carbon_sink/tianbao_age_mapping2020")
OUR_DEFAULT = ROOT / "fina_map_loss/map/tiles"
LOCAL_DEFAULT = ROOT / "Local_age_map"
OUT_DEFAULT = LOCAL_DEFAULT / "compare_four_maps"
SAMPLES_DEFAULT = 5000000
GRID_DEFAULT = 6000
AGE_MAX = 300.0
CANADA_AGE_MAX = 150.0
CANADA_OLD_CLASS = 151.0
CANADA_NODATA = 255.0
CANADA_AXIS_STEP = 50
DEFAULT_AXIS_STEP = 100
HEXBIN_GRIDSIZE = 20


@dataclass(frozen=True)
class TileInfo:
    path: str
    left: float
    bottom: float
    right: float
    top: float
    shift: float = 0.0


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    west: float
    east: float
    south: float
    north: float

    @property
    def transform(self):
        from rasterio.transform import from_bounds
        return from_bounds(self.west, self.south, self.east, self.north,
                           self.width, self.height)

    @property
    def extent(self):
        return (self.west, self.east, self.south, self.north)

    def dict(self):
        return dict(width=self.width, height=self.height,
                    west=self.west, east=self.east,
                    south=self.south, north=self.north)


def say(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + message, flush=True)


def discover(root: Path, sweden_mode: str, species_map: Path, canada_override=None):
    """Never guess a random TIFF from another subdirectory."""
    canada_dir = root / "Canada_NTEMS_2019" / "extracted"
    if canada_override is not None:
        if not canada_override.is_file():
            raise FileNotFoundError(f"Canada TIFF specified but not found: {canada_override}")
        canada = [canada_override]
    else:
        canada = sorted(canada_dir.rglob("*.tif")) if canada_dir.exists() else []
        if not canada:
            canada = sorted((root / "Canada_NTEMS_2019").glob("*.tif"))
    if not canada:
        raise FileNotFoundError("Canada NTEMS TIFF missing (extract the 2019 ZIP first)")

    # The Canadian NTEMS archive ships an age layer AND an approach layer.
    # The latter contains estimation-method codes, not stand ages.
    # Choose the exact age layer automatically, while still erroring on
    # ambiguous geographic subtiles or unexpected archive structures.
    if canada_override is None:
        exact = [p for p in canada if p.name.casefold() == "ca_forest_age_2019.tif"]
        if len(exact) == 1:
            canada = exact
            say(f"[CANADA] Selected forest age: {canada[0].name} (ignored approach TIFF)")
        elif len(exact) > 1:
            raise RuntimeError(
                "Several exact CA_forest_age_2019.tif copies were found. "
                "Specify --canada-tif with the intended file."
            )
        else:
            age_named = [p for p in canada
                         if "age" in p.name.casefold()
                         and "approach" not in p.name.casefold()]
            if age_named:
                canada = age_named
    if len(canada) > 1:
        names = ", ".join(p.name for p in canada[:12])
        say("[WARNING] Multiple Canadian age TIFFs: " + names)
        raise RuntimeError("Multiple Canadian age TIFF candidates; specify --canada-tif explicitly")

    china = root / "China_Cheng_2020" / "China_Forest_Age.tif"
    finland = root / "Finland_Luke_2021" / "ika_vmi1x_1721.tif"
    pine = root / "Sweden_SLU_2025" / "PINE_AGE_2025.tif"
    spruce = root / "Sweden_SLU_2025" / "SPRUCE_AGE_2025.tif"
    for p in (china, finland):
        if not p.is_file():
            raise FileNotFoundError(f"Required age TIFF not found: {p}")
    if sweden_mode == "species":
        if not (pine.exists() and spruce.exists()):
            raise FileNotFoundError("Species-mode requires BOTH Sweden pine and spruce TIFFs")
        if species_map is None or not species_map.is_file():
            raise FileNotFoundError("Sweden species-mode requires --sweden-species-map")
        sweden_main = spruce
        sweden_extra = pine
        label = "Sweden SLU 2025 (Pine/Spruce)"
    elif sweden_mode == "pine":
        if not pine.is_file():
            raise FileNotFoundError(str(pine))
        sweden_main, sweden_extra = pine, None
        label = "Sweden SLU 2025 (Pine)"
    else:
        if not spruce.is_file():
            raise FileNotFoundError(str(spruce))
        sweden_main, sweden_extra = spruce, None
        label = "Sweden SLU 2025 (Spruce)"
        if pine.is_file():
            say("[SWEDEN] Both pine and spruce present. Keeping spruce-only. "
                "To combine correctly, supply a tree species raster.")
    return [
        dict(id="Canada", label="Canada NTEMS 2019", year=2019,
             path=canada[0], extra=None),
        dict(id="China", label="China Cheng 2020", year=2020,
             path=china, extra=None),
        dict(id="Finland", label="Finland Luke 2021", year=2021,
             path=finland, extra=None),
        dict(id="Sweden", label=label, year=2025,
             path=sweden_main, extra=sweden_extra),
    ]


def index_our(folder):
    import rasterio

    paths = sorted(folder.rglob("*.tif"))
    if not paths:
        raise FileNotFoundError(f"No Our forest-age TIFF tiles: {folder}")
    tiles = []
    for i, p in enumerate(paths):
        with rasterio.open(p) as ds:
            if ds.crs is None or ds.crs.to_epsg() != 4326 or ds.count != 1:
                raise ValueError(f"Our tile must be single-band EPSG:4326: {p}")
            t = ds.transform
            if t.a <= 0 or t.e >= 0 or abs(t.b) > 1e-10 or abs(t.d) > 1e-10:
                raise ValueError(f"Unsupported rotated Our raster: {p}")
            b = ds.bounds
        for shift in (-360.0, 0.0, 360.0):
            left = max(-180.0, b.left + shift)
            right = min(180.0, b.right + shift)
            if right > left + 1e-10:
                tiles.append(TileInfo(str(p), left, b.bottom,
                                      right, b.top, shift))
        if (i + 1) % 250 == 0:
            say(f"[INDEX] {i + 1}/{len(paths)} Our TIFFs")
    say(f"[INDEX] {len(paths)} files, {len(tiles)} footprints")
    return tiles


def grid_for_dataset(path, grid_long):
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(path) as ds:
        if ds.crs is None:
            raise ValueError(f"Raster has no CRS: {path}")
        b = ds.bounds
        if ds.crs.to_epsg() == 4326:
            west, south, east, north = b.left, b.bottom, b.right, b.top
        else:
            west, south, east, north = transform_bounds(ds.crs, "EPSG:4326",
                                                       *b, densify_pts=21)
    west, east = max(-180.0, float(west)), min(180.0, float(east))
    south, north = max(-60.0, float(south)), min(85.0, float(north))
    if not (west < east and south < north):
        raise ValueError(f"No valid global footprint for {path}")
    sx, sy = east - west, north - south
    if sx >= sy:
        w, h = grid_long, max(160, round(grid_long * sy / sx))
    else:
        w, h = max(160, round(grid_long * sx / sy)), grid_long
    return Grid(int(w), int(h), west, east, south, north)


def warp_file(path, grid, resampling=None):
    """Read raw ages on exactly one common EPSG:4326 preview grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    if resampling is None:
        resampling = Resampling.nearest
    with rasterio.open(path) as ds:
        scale = float(ds.scales[0])
        offset = float(ds.offsets[0])
        with WarpedVRT(ds, crs="EPSG:4326", transform=grid.transform,
                       width=grid.width, height=grid.height,
                       dtype="float32", nodata=np.nan,
                       resampling=resampling) as vrt:
            a = vrt.read(1, masked=True).astype(np.float32).filled(np.nan)
    # WarpedVRT resamples source values; apply source scale and offset once.
    a = a * scale + offset
    a[~np.isfinite(a)] = np.nan
    return a


def read_our(index, grid):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds as win_from_bounds

    out = np.full((grid.height, grid.width), np.nan, np.float32)
    dx = (grid.east - grid.west) / grid.width
    dy = (grid.north - grid.south) / grid.height
    for tile in index:
        if (tile.right <= grid.west or tile.left >= grid.east or
            tile.top <= grid.south or tile.bottom >= grid.north):
            continue
        c0 = max(0, math.floor((tile.left - grid.west) / dx))
        c1 = min(grid.width, math.ceil((tile.right - grid.west) / dx))
        r0 = max(0, math.floor((grid.north - tile.top) / dy))
        r1 = min(grid.height, math.ceil((grid.north - tile.bottom) / dy))
        if c0 >= c1 or r0 >= r1:
            continue
        west = grid.west + c0 * dx
        east = grid.west + c1 * dx
        top = grid.north - r0 * dy
        bot = grid.north - r1 * dy
        with rasterio.open(tile.path) as ds:
            win = win_from_bounds(west - tile.shift, bot,
                                  east - tile.shift, top, ds.transform)
            raw = ds.read(1, window=win, out_shape=(r1-r0, c1-c0),
                          resampling=Resampling.nearest,
                          boundless=True, masked=True)
            vals = raw.astype(np.float32).filled(np.nan)
            vals = vals * float(ds.scales[0]) + float(ds.offsets[0])
        lon = west + (np.arange(c1 - c0) + .5) * dx
        lat = top - (np.arange(r1 - r0) + .5) * dy
        spatial = ((lon >= tile.left - 1e-10) &
                   (lon < tile.right - 1e-10))[None, :] & \
                  ((lat <= tile.top + 1e-10) &
                   (lat > tile.bottom - 1e-10))[:, None]
        dest = out[r0:r1, c0:c1]
        keep = (spatial & np.isfinite(vals) & (vals >= 1) &
                (vals <= AGE_MAX) & ~np.isfinite(dest))
        dest[keep] = vals[keep]
    return out


def read_sweden(product, grid, a):
    if a.sweden_mode != "species":
        return warp_file(product["path"], grid)
    spruce = warp_file(product["path"], grid)
    pine = warp_file(product["extra"], grid)
    codes = warp_file(a.sweden_species_map, grid)
    out = np.full(spruce.shape, np.nan, np.float32)
    ps = np.isfinite(codes) & (np.rint(codes).astype(np.float32) == a.pine_code)
    ss = np.isfinite(codes) & (np.rint(codes).astype(np.float32) == a.spruce_code)
    out[ps] = pine[ps]
    out[ss] = spruce[ss]
    return out


def valid_age(x):
    return np.isfinite(x) & (x >= 1) & (x <= AGE_MAX)


def prepare_comparison(rec):
    """Apply one comparison policy to maps, metrics, samples and diagnostics."""
    raw_ref, raw_our = rec["ref"], rec["our"]
    if raw_ref.shape != raw_our.shape:
        raise ValueError(f"Different raster shapes for {rec['code']}")

    if rec["code"] == "Canada":
        # Validate source codes before capping so NoData cannot become age 150.
        rv = (np.isfinite(raw_ref) & (raw_ref != CANADA_NODATA)
              & (((raw_ref >= 1) & (raw_ref <= CANADA_AGE_MAX))
                 | (raw_ref == CANADA_OLD_CLASS)))
        ov = valid_age(raw_our)
        mask = rv & ov
        ref = np.where(rv, raw_ref, np.nan).astype(np.float32, copy=False)
        our = np.where(ov, raw_our, np.nan).astype(np.float32, copy=False)
        n_old = np.count_nonzero(mask & (raw_ref == CANADA_OLD_CLASS))
        n_capped = np.count_nonzero(mask & (raw_our > CANADA_AGE_MAX))
        np.minimum(ref, CANADA_AGE_MAX, out=ref)
        np.minimum(our, CANADA_AGE_MAX, out=our)
        axis_max, axis_step = CANADA_AGE_MAX, CANADA_AXIS_STEP
        say(f"[CANADA] Paired NTEMS old class recoded: {n_old:,}. "
            f"Our paired ages capped: {n_capped:,}. Upper age: {axis_max:g}.")
    else:
        ref, our = raw_ref, raw_our
        mask = valid_age(ref) & valid_age(our)
        axis_max, axis_step = AGE_MAX, DEFAULT_AXIS_STEP

    # Source diagnostics use the valid comparison ages of each map separately.
    diagnostic = make_diagnostics(rec, ref, our)
    ref_map = np.where(mask, ref, np.nan)
    our_map = np.where(mask, our, np.nan)
    if mask.any() and (np.nanmax(ref_map) > axis_max or np.nanmax(our_map) > axis_max):
        raise ValueError(f"Ages exceed comparison limits for {rec['code']}")
    return ref_map, our_map, mask, axis_max, axis_step, diagnostic


def get_cached_arrays(path, id_expected=None):
    with np.load(path, allow_pickle=False) as z:
        metadata = json.loads(str(z["metadata"].item()))
        if id_expected and metadata["id"] != id_expected:
            raise ValueError(f"Cache country mismatch {path}")
        ref = z["ref"].astype(np.float32)
        our = z["our"].astype(np.float32)
    grid = Grid(**metadata["grid"])
    if ref.shape != our.shape or ref.shape != (grid.height, grid.width):
        raise ValueError(f"Corrupt age arrays in {path}")
    return ref, our, grid, metadata


def store_cached_arrays(path, ref, our, grid, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    try:
        with temporary.open("wb") as f:
            np.savez_compressed(f, ref=ref.astype(np.float32),
                                our=our.astype(np.float32),
                                metadata=np.asarray(json.dumps(metadata, ensure_ascii=True)))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def cache_path(root, country, grid_long):
    return root / "cache" / f"country_{country}_grid_{grid_long}.npz"


def raw_signature(product, args):
    paths = [product["path"]]
    if product["extra"] is not None:
        paths.append(product["extra"])
    if product["id"] == "Sweden" and args.sweden_mode == "species":
        paths.append(args.sweden_species_map)
    files = [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths]
    return hashlib.sha256(json.dumps(
        dict(files=files, mode=args.sweden_mode if product["id"] == "Sweden" else "none",
             codes=[args.pine_code, args.spruce_code],
             grid_long=args.grid_long), sort_keys=True).encode()).hexdigest()


def prepare_all(args):
    root = args.root
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    products = None
    if not args.plot_only:
        products = discover(root, args.sweden_mode, args.sweden_species_map, args.canada_tif)
    records = []
    index = None
    for i, code in enumerate(("Canada", "China", "Finland", "Sweden")):
        path = cache_path(out, code, args.grid_long)
        use_cache = path.exists() and not args.refresh_cache
        product = products[i] if products else None
        if use_cache:
            try:
                ref, our, grid, meta = get_cached_arrays(path, code)
                if product is not None and meta.get("source_signature") != raw_signature(product, args):
                    say(f"[CACHE] Input reference changed: {code}; rebuild required")
                    use_cache = False
                else:
                    say(f"[CACHE] {code}: {ref.shape}, no TIFF read")
            except Exception as exc:
                if args.plot_only:
                    raise RuntimeError(f"Cannot load plot-only cache: {path}: {exc}") from exc
                say(f"[CACHE] {code} invalid: {exc}; recomputing")
                use_cache = False
        if not use_cache:
            if args.plot_only:
                raise FileNotFoundError(
                    f"Plot cache missing: {path}. Run once without --plot-only.")
            assert product is not None
            grid = grid_for_dataset(product["path"], args.grid_long)
            say(f"[READ] {code}, grid {grid.width} x {grid.height}")
            if code == "Sweden":
                ref = read_sweden(product, grid, args)
            else:
                ref = warp_file(product["path"], grid)
            if index is None:
                index = index_our(args.our_dir)
            our = read_our(index, grid)
            meta = dict(id=code, label=product["label"], year=product["year"],
                        source_signature=raw_signature(product, args),
                        grid=grid.dict(),
                        sweden_mode=args.sweden_mode if code == "Sweden" else None,
                        ref_path=str(product["path"]))
            store_cached_arrays(path, ref, our, grid, meta)
            say(f"[CACHE WRITE] {path}")
        records.append(dict(code=code, ref=ref, our=our,
                            grid=grid, meta=meta, cache_file=str(path)))
    return records


def compute_metrics(x, y):
    # Pair-wise map agreement on preview pixels, NOT independent validation.
    good = valid_age(x) & valid_age(y)
    xv, yv = x[good].astype(np.float64), y[good].astype(np.float64)
    n = len(xv)
    if n == 0:
        return dict(n=n, r=np.nan, r2=np.nan, rmse=np.nan,
                    mae=np.nan, bias=np.nan)
    err = yv - xv
    obs_mean = xv.mean()
    ss_tot = np.sum((xv - obs_mean) ** 2)
    r = np.corrcoef(xv, yv)[0, 1] if np.std(xv) > 0 and np.std(yv) > 0 else np.nan
    return dict(n=n, r=float(r),
                r2=float(1.0 - np.sum(err * err) / ss_tot) if ss_tot > 0 else np.nan,
                rmse=float(np.sqrt(np.mean(err * err))),
                mae=float(np.mean(np.abs(err))),
                bias=float(np.mean(err)))


def make_diagnostics(rec, ref, our):
    grid = rec["grid"]
    raw_ref = rec["ref"]
    rv = valid_age(ref)
    ov = valid_age(our)
    pair = rv & ov
    n = ref.size
    fr = ref[rv]
    fo = our[ov]
    data = dict(id=rec["code"], year=rec["meta"]["year"],
                grid_width=grid.width, grid_height=grid.height,
                reference_valid=int(rv.sum()), our_valid=int(ov.sum()),
                paired_valid=int(pair.sum()),
                ref_valid_percent=round(100 * rv.sum() / n, 2),
                paired_percent=round(100 * pair.sum() / n, 2),
                ref_age300=int(np.count_nonzero(fr == 300)),
                our_age300=int(np.count_nonzero(fo == 300)),
                ref_age300_pct=round(100 * np.mean(fr == 300), 3) if len(fr) else 0.0,
                our_age300_pct=round(100 * np.mean(fo == 300), 3) if len(fo) else 0.0,
                ref_aged_above300=int(np.count_nonzero(np.isfinite(raw_ref) & (raw_ref > 300))),
                ref_aged_zero=int(np.count_nonzero(np.isfinite(raw_ref) & (raw_ref == 0))),
                ref_age_p95=float(np.percentile(fr, 95)) if len(fr) else np.nan,
                our_age_p95=float(np.percentile(fo, 95)) if len(fo) else np.nan)
    # Find potential vertical gaps in the paired mask, INCLUDING near 5-degree seams.
    frac_col = pair.mean(axis=0)
    col_latent = []
    for longitude in np.arange(math.ceil(grid.west / 5) * 5,
                               grid.east + 1e-9, 5):
        c = round((longitude - grid.west) * grid.width / (grid.east - grid.west))
        if 4 <= c < grid.width - 4:
            middle = np.mean(frac_col[c-1:c+2])
            adjacent = .5 * (np.mean(frac_col[max(0, c-8):c-3]) +
                            np.mean(frac_col[c+4:min(grid.width, c+9)]))
            if adjacent > .02 and middle < .4 * adjacent:
                col_latent.append(round(float(longitude), 2))
    data["possible_5deg_seam_lons"] = ",".join(map(str, col_latent))
    # Detect abrupt age discontinuities close to 5-degree tile edges in Our map.
    # This is a screening flag, not proof of a stitching error.
    jumps = []
    # Do NOT flag every 5-degree boundary simply because the preview grid
    # oversamples a coarse source or nearest-neighbor cells repeat. Compare
    # the boundary jump against nonzero jumps in nearby non-boundary columns.
    for longitude in np.arange(math.ceil(grid.west / 5) * 5,
                               grid.east + 1e-9, 5):
        c = round((longitude - grid.west) * grid.width / (grid.east - grid.west))
        if not (8 <= c < grid.width - 8):
            continue
        at_seam = ov[:, c-1] & ov[:, c]
        if np.count_nonzero(at_seam) < 25:
            continue
        seam_steps = np.abs(our[at_seam, c] - our[at_seam, c-1])
        seam_jump = float(np.median(seam_steps))
        neighborhood = []
        for d in (-6, -5, -4, -3, 3, 4, 5, 6):
            k = c + d
            valid_both = ov[:, k-1] & ov[:, k]
            if np.count_nonzero(valid_both) >= 25:
                neighbor_step = np.abs(our[valid_both, k] - our[valid_both, k-1])
                neighborhood.append(neighbor_step[neighbor_step > 0])
        if not neighborhood:
            continue
        neighborhood = np.concatenate(neighborhood)
        if neighborhood.size < 50:
            continue
        background_jump = float(np.percentile(neighborhood, 75))
        if seam_jump > max(45.0, 2.8 * background_jump):
            jumps.append(f"{longitude:g}:{seam_jump:.1f}")
    data["possible_5deg_age_jump_lons"] = ",".join(jumps)
    # Value spikes such as large 300-year counts can produce apparent vertical
    # bands in density scatters; show the top discrete value explicitly.
    if len(fr):
        integer_values, counts = np.unique(np.rint(fr).astype(np.int32), return_counts=True)
        top = int(np.argmax(counts))
        data["ref_most_common_age"] = int(integer_values[top])
        data["ref_most_common_pct"] = round(100.0 * float(counts[top]) / len(fr), 3)
    else:
        data["ref_most_common_age"] = None
        data["ref_most_common_pct"] = 0.0
    return data


def sample_pairs(ref, our, max_samples, seed):
    good_indices = np.flatnonzero((valid_age(ref) & valid_age(our)).ravel())
    if good_indices.size == 0:
        return np.array([]), np.array([])
    if max_samples and good_indices.size > max_samples:
        good_indices = np.random.default_rng(seed).choice(
            good_indices, max_samples, replace=False)
    return ref.ravel()[good_indices], our.ravel()[good_indices]


# Appearance settings use points for predictable spacing at any export DPI.
INK = "#162F40"
MUTED = "#455F70"
ACCENT = "#08756E"
MAP_BACKGROUND = "#ECEFEE"
MAP_FRAME = "#BCC9CC"
MAP_WIDTH = 260.0
ROW_HEIGHT = 200.0
MAP_GAP = 16.0
DENSITY_GAP = 70.0
ROW_GAP = 56.0
BAR_HEIGHT = 11.0
ZOOM_TO_SUPPORT = True
VIEW_PADDING = 0.035

# Fonts are defined in physical points, not pixels. Increase FONT_SCALE only
# when text size needs adjustment. Plot-only mode does NOT reread raw TIFFs.
FONT_SCALE = 1.0
PANEL_LETTER_COLOR = "#000000"

def fs(value):
    return float(value) * FONT_SCALE


def setup_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": fs(16.2),
        "axes.labelsize": fs(16.2),
        "axes.edgecolor": "#647D8B",
        "axes.linewidth": 0.86,
        "axes.labelcolor": INK,
        "axes.facecolor": "white",
        "xtick.labelsize": fs(14.5),
        "ytick.labelsize": fs(14.5),
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "text.color": INK,
        "figure.facecolor": "white",
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    })

    # The age and difference scales are linear in years. Emphasize common
    # ages and moderate deviations with color stops, without changing values.
    age = LinearSegmentedColormap.from_list("forest_age", [
        (0.00, "#EFD784"), (0.10, "#9ECD88"), (0.22, "#40AC84"),
        (0.35, "#118B83"), (0.52, "#11687E"), (0.72, "#2B4C7E"),
        (1.00, "#2E245C"),
    ], N=512)
    diff = LinearSegmentedColormap.from_list("age_difference", [
        (0.00, "#163D78"), (0.20, "#297BB4"), (0.36, "#70B5D6"),
        (0.45, "#BADCE9"), (0.50, "#EAE8E2"), (0.55, "#F6D3AB"),
        (0.64, "#EF9B62"), (0.80, "#D05737"), (1.00, "#882936"),
    ], N=513)
    density = LinearSegmentedColormap.from_list("paired_count", [
        "#E6F3F4", "#ADDCD8", "#56B9BE", "#2687AC",
        "#2A588F", "#183461", "#0E1D40",
    ], N=512)
    for cmap in (age, diff, density):
        cmap.set_bad((0, 0, 0, 0))
    return plt, age, diff, density


def map_view(grid, paired):
    """Trim empty margins only, with identical relative zoom in x and y."""
    if not ZOOM_TO_SUPPORT or not np.any(paired):
        return grid.extent

    cols = np.flatnonzero(paired.any(axis=0))
    rows = np.flatnonzero(paired.any(axis=1))
    u0, u1 = cols[0] / grid.width, (cols[-1] + 1) / grid.width
    v0, v1 = rows[0] / grid.height, (rows[-1] + 1) / grid.height
    # Allow a small blank margin even where valid data touch the raster edge.
    fraction = max(u1 - u0, v1 - v0) * (1.0 + 2.0 * VIEW_PADDING)
    left = (u0 + u1 - fraction) / 2
    top = (v0 + v1 - fraction) / 2
    dx = grid.east - grid.west
    dy = grid.north - grid.south
    return (grid.west + left * dx, grid.west + (left + fraction) * dx,
            grid.north - (top + fraction) * dy, grid.north - top * dy)


def geo_ticks(lo, hi, longitude):
    """Round the locations themselves so the coordinate labels stay accurate."""
    span = hi - lo
    power = 10.0 ** math.floor(math.log10(span))
    for scale in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01):
        step = scale * power
        first = round((lo + 0.18 * span) / step) * step
        last = round((hi - 0.18 * span) / step) * step
        if lo + 0.09 * span < first < last < hi - 0.09 * span and last - first > span * 0.44:
            break

    def fmt(value):
        if abs(value) < 1e-8:
            return "0\u00b0"
        if longitude:
            suffix = "E" if value > 0 else "W"
        else:
            suffix = "N" if value > 0 else "S"
        return f"{abs(value):g}\u00b0{suffix}"

    return [first, last], [fmt(first), fmt(last)]


def add_map(ax, arr, grid, view, cmap, norm, show_coords):
    """The first map gives the geographic coordinates for the entire row."""
    ax.set_facecolor(MAP_BACKGROUND)
    ax.imshow(np.ma.masked_invalid(arr), extent=grid.extent, origin="upper",
              cmap=cmap, norm=norm, interpolation="nearest", aspect="auto",
              rasterized=True, zorder=1)
    west, east, south, north = view
    ax.set(xlim=(west, east), ylim=(south, north))
    ax.minorticks_off()
    if show_coords:
        xticks, xlabels = geo_ticks(west, east, True)
        yticks, ylabels = geo_ticks(south, north, False)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels)
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, rotation=0, ha="right", va="center")
        ax.tick_params(direction="out", length=2.8, width=0.75, pad=3.0,
                       labelsize=fs(14.0), colors=MUTED, top=False, right=False)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(MAP_FRAME)
        spine.set_linewidth(0.65)


def add_density(ax, x, y, cmap, last_row, axis_max, axis_step):
    """One hexagon represents a bin of paired preview ages."""
    from matplotlib.patheffects import withStroke

    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#E1E9ED", linewidth=0.60)
    ticks = np.arange(0, axis_max + 0.5 * axis_step, axis_step)
    limits = (0, axis_max)
    ax.set(xticks=ticks, yticks=ticks, xlim=limits, ylim=limits)
    ax.set_aspect("equal", adjustable="box")
    ax.minorticks_off()
    ax.tick_params(direction="out", labelsize=fs(13.8), width=0.75, length=3.0,
                   pad=3.0, labelcolor=INK, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel("Our age (years)", fontsize=fs(15.5), labelpad=7)
    if last_row:
        ax.set_xlabel("Reference age (years)", fontsize=fs(15.5), labelpad=7)

    hb = None
    if len(x):
        if np.max(x) > axis_max or np.max(y) > axis_max:
            raise ValueError("Scatter values exceed the comparison range")
        hb = ax.hexbin(x, y, gridsize=HEXBIN_GRIDSIZE,
                       extent=(0, axis_max, 0, axis_max), mincnt=1,
                       linewidths=0, antialiased=False, cmap=cmap,
                       rasterized=True, zorder=2)
        ax.plot(limits, limits, lw=1.05, color="#516B7D",
                ls=(0, (5, 4)), zorder=3,
                path_effects=[withStroke(linewidth=2.1, foreground=(1, 1, 1, 0.68))])
    ax.set(xlim=limits, ylim=limits)
    return hb


def density_summary(ax, metrics):
    """Show statistics for all valid paired comparison pixels."""
    r = metrics["r"]
    bias = metrics["bias"]
    r_text = f"{r:.2f}" if np.isfinite(r) else "\u2014"
    bias_text = f"{bias:+.2f} yr" if np.isfinite(bias) else "\u2014"
    for pos, align, text in [(0, "left", f"r = {r_text}"),
                             (1, "right", f"Bias = {bias_text}")]:
        ax.annotate(text.replace("-", "\u2212"), xy=(pos, 1),
                    xycoords="axes fraction", xytext=(0, 11.0),
                    textcoords="offset points", va="baseline", ha=align,
                    color=INK, fontsize=fs(14.2), annotation_clip=False)


def add_scale(fig, center, width, y, cmap, norm, ticks, label):
    """Place only explicit major ticks on a horizontal color scale."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullFormatter, NullLocator

    fw, fh = fig.get_size_inches() * 72
    cax = fig.add_axes([(center - width / 2) / fw, y / fh, width / fw,
                        BAR_HEIGHT / fh])
    formatter = LogFormatterMathtext(base=10) if isinstance(norm, LogNorm) else None
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                       orientation="horizontal", ticks=FixedLocator(ticks),
                       format=formatter)
    bar.outline.set_visible(False)
    bar.minorticks_off()
    cax.xaxis.set_minor_locator(NullLocator())
    cax.xaxis.set_minor_formatter(NullFormatter())
    cax.tick_params(which="minor", length=0, width=0, bottom=False, top=False)
    cax.tick_params(which="major", direction="out", pad=3.0, length=3,
                    width=0.75, labelsize=fs(14.0), colors=INK)
    bar.set_label(label, fontsize=fs(15.2), labelpad=5, color=INK)


def row_heading(fig, rec, index, left, baseline):
    """Align the panel letter, country, data product and year on one baseline."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    fw, fh = fig.get_size_inches() * 72
    country = rec["code"]
    label = rec["meta"]["label"]
    detail = label[len(country):].strip() if label.startswith(country) else label
    font = FontProperties(family="DejaVu Sans", size=fs(18.6), weight="bold")
    width = TextToPath().get_text_width_height_descent(country, font, ismath=False)[0]
    common = dict(ha="left", va="baseline")
    fig.text(left / fw, baseline / fh, "abcd"[index], color=PANEL_LETTER_COLOR,
             fontsize=fs(22.0), fontweight="bold", **common)
    fig.text((left + 28) / fw, baseline / fh, country, fontproperties=font,
             color=INK, **common)
    fig.text((left + 28 + width + 12) / fw, baseline / fh, detail,
             fontsize=fs(16.6), color=MUTED, **common)


def draw(records, args):
    plt, age_cmap, diff_cmap, density_cmap = setup_plots()
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.lines import Line2D

    if len(records) != 4:
        raise ValueError("Four regional records are required")
    age_norm = Normalize(1, AGE_MAX)
    diff_norm = Normalize(-120, 120)
    widths = [MAP_WIDTH] * 3 + [ROW_HEIGHT]
    lefts = [55.0 + j * (MAP_WIDTH + MAP_GAP) for j in range(3)]
    lefts.append(lefts[2] + MAP_WIDTH + DENSITY_GAP)
    centers = [x + w / 2 for x, w in zip(lefts, widths)]
    fw = lefts[-1] + widths[-1] + 26
    bottom = 117.0
    top = bottom + 4 * ROW_HEIGHT + 3 * ROW_GAP
    fh = top + 78.0
    fig = plt.figure(figsize=(fw / 72, fh / 72), facecolor="white")
    for j, title in enumerate(("Reference", "Our map (2020)", "Difference", " ")):
        fig.text(centers[j] / fw, (top + 53) / fh, title, ha="center",
                 va="center", fontsize=fs(20.0), fontweight="bold", color=INK)
        fig.add_artist(Line2D([lefts[j] / fw, (lefts[j] + widths[j]) / fw],
                              [(top + 35) / fh] * 2, transform=fig.transFigure,
                              color="#BFCFD6", lw=0.86))

    hexbins = []
    metric_rows, diagnostic_rows = [], []
    for i, rec in enumerate(records):
        grid = rec["grid"]
        ref_map, our_map, mask, axis_max, axis_step, diagnostic = prepare_comparison(rec)
        diff_map = our_map - ref_map
        # Always recompute agreement, even on a --plot-only redraw.
        metrics = compute_metrics(ref_map, our_map)
        if metrics["n"] != diagnostic["paired_valid"] or metrics["n"] != int(mask.sum()):
            raise RuntimeError(f"Paired count mismatch for {rec['code']}")
        px, py = sample_pairs(ref_map, our_map, args.scatter_max, args.seed + i)
        y = top - ROW_HEIGHT - i * (ROW_HEIGHT + ROW_GAP)
        row_heading(fig, rec, i, lefts[0], y + ROW_HEIGHT + 13.0)
        axes = [fig.add_axes([left / fw, y / fh, w / fw, ROW_HEIGHT / fh])
                for left, w in zip(lefts, widths)]

        # Full-grid statistics and samples are independent of this display view.
        view = map_view(grid, mask)
        add_map(axes[0], ref_map, grid, view, age_cmap, age_norm, True)
        add_map(axes[1], our_map, grid, view, age_cmap, age_norm, False)
        add_map(axes[2], diff_map, grid, view, diff_cmap, diff_norm, False)
        hb = add_density(axes[3], px, py, density_cmap, i == 3, axis_max, axis_step)
        density_summary(axes[3], metrics)
        if hb is not None:
            hexbins.append(hb)

        metric_rows.append(dict(dataset=rec["meta"]["label"],
                                reference_year=rec["meta"]["year"],
                                valid_preview_pixels=metrics["n"],
                                pearson_r=metrics["r"],
                                R2=metrics["r2"], RMSE=metrics["rmse"],
                                MAE=metrics["mae"], Bias=metrics["bias"],
                                sampling_grid_long_side=args.grid_long,
                                scatter_display_points=len(px),
                                sweden_mode=rec["meta"].get("sweden_mode")))
        diagnostic_rows.append(diagnostic)
        say(f"[RESULT] {rec['code']}: paired={metrics['n']:,}, r={metrics['r']:.4f}, "
            f"R2={metrics['r2']:.4f}, RMSE={metrics['rmse']:.4f}, "
            f"MAE={metrics['mae']:.4f}, Bias={metrics['bias']:+.4f}")
        say(f"[SCATTER] {rec['code']}: range=0-{axis_max:g}, points={len(px):,}")
        if metrics["n"]:
            say(f"[AGE RANGE] {rec['code']}: "
                f"Reference={np.nanmin(ref_map):.1f}-{np.nanmax(ref_map):.1f}, "
                f"Our={np.nanmin(our_map):.1f}-{np.nanmax(our_map):.1f}")
        del ref_map, our_map, diff_map, mask, px, py

    # The same count has the same color in every density panel.
    peak = max((int(np.max(hb.get_array())) for hb in hexbins
                if hb.get_array().size), default=1)
    density_norm = LogNorm(vmin=1, vmax=max(2, peak))
    for hb in hexbins:
        hb.set_norm(density_norm)
    powers = [10 ** k for k in range(math.floor(math.log10(peak)) + 1)]

    bar_y = 56.0
    add_scale(fig, (centers[0] + centers[1]) / 2, 0.80 * (2 * MAP_WIDTH + MAP_GAP),
              bar_y, age_cmap, age_norm, [1, 50, 100, 150, 200, 250, 300],
              "Forest age (years)")
    add_scale(fig, centers[2], 0.86 * MAP_WIDTH, bar_y, diff_cmap, diff_norm,
              [-120, -60, 0, 60, 120], "Our \u2212 reference (years)")
    add_scale(fig, centers[3], 0.88 * ROW_HEIGHT, bar_y, density_cmap,
              density_norm, powers, "Count")


    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    png = out / "01_Four_Local_Age_Maps_Comparison.png"
    tif = out / "01_Four_Local_Age_Maps_Comparison.tif"
    fig.savefig(png, dpi=args.dpi, facecolor="white")
    fig.savefig(tif, dpi=args.dpi, facecolor="white", format="tiff",
                pil_kwargs=dict(compression="tiff_lzw"))
    plt.close(fig)
    say("[SAVED] " + str(png))
    say("[SAVED] " + str(tif))
    write_csv(out / "01_Four_Local_Age_Maps_Comparison_metrics.csv", metric_rows)
    write_csv(out / "01_Four_Local_Age_Maps_Comparison_diagnostics.csv", diagnostic_rows)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    say("[SAVED] " + str(path))


def parser():
    p=argparse.ArgumentParser(description=__doc__,
          formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--root",type=Path,default=LOCAL_DEFAULT)
    p.add_argument("--our-dir",type=Path,default=OUR_DEFAULT)
    p.add_argument("--out",type=Path,default=OUT_DEFAULT)
    p.add_argument("--grid-long",type=int,default=GRID_DEFAULT,
                   help="Country preview long dimension, larger value = more sampled pixels")
    p.add_argument("--scatter-max",type=int,default=SAMPLES_DEFAULT,
                   help="Maximum sample points for each national density scatter")
    p.add_argument("--dpi",type=int,default=350)
    p.add_argument("--font-scale",type=float,default=1.0,
                   help="Multiply the enlarged label fonts; try 1.1 or 1.2")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--plot-only",action="store_true",
                   help="Only cached country NPZs; never index or read raw TIFFs")
    p.add_argument("--refresh-cache",action="store_true")
    p.add_argument("--canada-tif",type=Path,default=None,
                   help="Explicit Canada NTEMS GeoTIFF when archive contains multiple TIFFs")
    p.add_argument("--sweden-mode",choices=["spruce","pine","species"],default="spruce")
    p.add_argument("--sweden-species-map",type=Path,default=None,
                   help="Species raster: pine-code vs spruce-code, same area as Sweden")
    p.add_argument("--pine-code",type=int,default=1)
    p.add_argument("--spruce-code",type=int,default=2)
    a=p.parse_args()
    if not(300 <= a.grid_long <= 10000 and 1000 <= a.scatter_max <= 5000000 and
           80 <= a.dpi <= 600 and 0.75 <= a.font_scale <= 1.5):
        p.error("Grid 300..10000, scatter 1000..5000000, dpi 80..600, font-scale 0.75..1.5")
    if a.plot_only and a.refresh_cache:
        p.error("--plot-only and --refresh-cache conflict")
    if a.sweden_mode == "species" and not a.sweden_species_map:
        p.error("--sweden-mode species needs --sweden-species-map")
    if a.pine_code == a.spruce_code:
        p.error("Pine and spruce codes must differ")
    return a


def main():
    global FONT_SCALE
    a=parser()
    FONT_SCALE = float(a.font_scale)
    a.root=a.root.expanduser().resolve()
    a.out=a.out.expanduser().resolve()
    a.our_dir=a.our_dir.expanduser().resolve()
    if a.sweden_species_map:
        a.sweden_species_map=a.sweden_species_map.expanduser().resolve()
    if a.canada_tif:
        a.canada_tif=a.canada_tif.expanduser().resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    say("[OUTPUT] " + str(a.out))
    say("[MODE] " + ("PLOT ONLY from NPZ" if a.plot_only else "CACHE FIRST"))
    say(f"[STYLE] Font scale: {FONT_SCALE:.2f} | panel letters: black")
    records=prepare_all(a)
    draw(records,a)
    say("[DONE] One 4x4 figure, PNG+TIFF and diagnostics.")


if __name__ == "__main__":
    main()
