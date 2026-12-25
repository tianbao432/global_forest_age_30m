#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Six-panel forest-age comparison. No model fitting.

Run python merge_validation_biome_all.py once, then use --plot-only to redraw.
Panels a-d use the original common 1-km cells without any changes.
Panels e-f use all valid observations per WWF biome. Each map is sampled
independently at the original plot coordinates. Only biome IDs can be assigned
by proximity. Never replace missing map ages with neighboring pixels.
The comparison of biome means is descriptive, not an independent validation.

N and N_Observed count valid observations. N_Our and N_Besnard are the
respective map denominators. N_Both is diagnostic only. N_Assigned includes
every located row, even an invalid observed age. N_Nearest counts valid
observations assigned to the nearest polygon. No sample sizes appear on the
figure. Legacy paired caches are deliberately isolated from this analysis.

Dependencies: numpy, pandas, matplotlib, pillow. For raw data also install
geopandas, shapely>=2.0, pyproj, rasterio, and a GeoPandas file reader.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import math
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("GDAL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
import numpy as np
import pandas as pd

ROOT = Path("/data/global_carbon_sink/tianbao_age_mapping2020")
AGE_TILES_DEFAULT = ROOT / "fina_map_loss/map/tiles"
PLOTS_DEFAULT = ROOT / "Ecoregions/data_pre/data/age_model_samples.csv"
BIOME_DEFAULT = Path("/data/global_mapping/union_bio/BIOME.shp")
RASTER_GLOB_DEFAULT = "Global_Forest_Age_2020_30m_Hansen_Besnard300_*.tif"

# WWF code 14 (mangroves) is retained as its own biome; exclude 98 and 99.
BIOME_NAMES = {
    1: "Tropical/subtropical moist broadleaf forests",
    2: "Tropical/subtropical dry broadleaf forests",
    3: "Tropical/subtropical coniferous forests",
    4: "Temperate broadleaf and mixed forests",
    5: "Temperate coniferous forests",
    6: "Boreal forests / Taiga",
    7: "Tropical/subtropical grasslands, savannas and shrublands",
    8: "Temperate grasslands, savannas and shrublands",
    9: "Flooded grasslands and savannas",
    10: "Montane grasslands and shrublands",
    11: "Tundra",
    12: "Mediterranean forests, woodlands and scrub",
    13: "Deserts and xeric shrublands",
    14: "Mangroves",
}
BIOME_SHORT = {
    1: "Tropical moist forest",
    2: "Tropical dry forest",
    3: "Tropical conifer forest",
    4: "Temperate broadleaf/mixed",
    5: "Temperate conifer forest",
    6: "Boreal forest",
    7: "Tropical savanna/shrubland",
    8: "Temperate grass/shrubland",
    9: "Flooded grassland",
    10: "Montane grassland",
    11: "Tundra and ice",
    12: "Mediterranean forest",
    13: "Desert/xeric shrubland",
    14: "Mangroves",
}

# The same biome always uses the same color in both panels and the legend.
BIOME_COLORS = {
    1:  "#147C56", 2:  "#E19A26", 3:  "#237EB8", 4:  "#A05EA6",
    5:  "#219BA8", 6:  "#294F5F", 7:  "#E35F3F", 8:  "#AB762C",
    9:  "#0DAF8D", 10: "#7957BB", 11: "#485BA9", 12: "#D04779",
    13: "#8C9C31", 14: "#994F38",
}

AGE_EDGES = [0, 30, 60, 90, 120, 150, np.inf]
AGE_LABELS = ['0\u201330', '30\u201360', '60\u201390', '90\u2013120', '120\u2013150', '>150']

GRID_CSV = ROOT / "validation_plot/Compare_Tianbao_Besnard/data/03_common_1km_grid_pairs.csv"
OUTPUT = ROOT / "validation_plot/Merge_validation_biome"
STEM = "01_Our_vs_Besnard_validation_biome"
PAIRS_NAME = "Plot_AGE_Observed_Our_Besnard_AllPlots.csv"
MEANS_NAME = "Biome_Mean_Age_Comparison_AllPlots.csv"
POINT_AREA = 54.0
INK = "#000000"
GRID = "#DEE6E9"
FRAME = "#516977"
MODEL_NAMES = ("Our map", "Besnard map")

LOG = logging.getLogger("age_plot_comparison")
TILE_REGEX = re.compile(r"_(\d{2}[NS]_\d{3}[EW])\.tif$", re.IGNORECASE)


def args_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--age-tiles", type=Path, default=AGE_TILES_DEFAULT)
    p.add_argument("--besnard-tiles", type=Path,
                   default=Path("/data/global_carbon_sink/Besnard_map/GAMI100/tiles_5deg_V2.0"))
    p.add_argument("--besnard-pattern", default="*2020*mean*100m*.tif",
                   help="Filename pattern for 2020 Besnard GeoTIFFs (case insensitive)")
    p.add_argument("--plots", type=Path, default=PLOTS_DEFAULT)
    p.add_argument("--biome", type=Path, default=BIOME_DEFAULT)
    p.add_argument("--output", "--out", dest="out", type=Path, default=OUTPUT)
    p.add_argument("--input", "--grid-input", dest="grid_input", type=Path, default=GRID_CSV)
    p.add_argument("--biome-input", type=Path, help="All-plot sampling table or biome mean CSV")
    p.add_argument("--bin-years", type=float, default=5.0,
                   help="Side of the square bins used for the count colors, in years")
    p.add_argument("--our-cache", type=Path, default=None,
                   help="Optional aligned Our-map table made by this all-plot script")
    p.add_argument("--tile-pattern", default=RASTER_GLOB_DEFAULT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--join-batch", type=int, default=80000)
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--max-observed-age", type=float, default=0,
                   help="Optional observed-age ceiling; 0 includes all valid positive ages")
    p.add_argument("--split-column", default="")
    p.add_argument("--split-value", default="")
    p.add_argument("--biome-field", default="")
    p.add_argument("--replot-only", "--plot-only", action="store_true",
                   help="Read only existing CSVs. No map or shapefile reads.")
    p.add_argument("--force-sample", action="store_true",
                   help="Rebuild sampled data, even if the combined cache exists")
    p.add_argument("--no-reuse-our", action="store_true",
                   help="Do not use an optional Our map extraction CSV")
    p.add_argument("--mean-point-size", type=float, default=POINT_AREA,
                   help="Scatter marker area in points squared")
    a = p.parse_args()
    if not (1 <= a.workers <= 32 and 1000 <= a.join_batch <= 500000 and
            80 <= a.dpi <= 1200 and a.max_observed_age >= 0 and
            4 <= a.mean_point_size <= 2000):
        p.error("Invalid worker/batch/dpi/age/point settings")
    if bool(a.split_column) != bool(a.split_value):
        p.error("--split-column and --split-value must be provided together")
    if a.force_sample and a.replot_only:
        p.error("--force-sample and --replot-only cannot be combined")
    if a.biome_input and a.force_sample:
        p.error("Choose either --biome-input or --force-sample")
    if not np.isfinite(a.bin_years) or a.bin_years <= 0:
        p.error("--bin-years must be finite and positive")
    return a


def read_matched(path):
    if not path.is_file():
        raise FileNotFoundError(f'No paired validation CSV: {path}')
    data = pd.read_csv(path, encoding='utf-8-sig', low_memory=False)
    data.columns = data.columns.str.strip()
    required = {'GRID_ID', 'REGION_ID', 'STATUS', 'Observed_AGE',
                'Tianbao_AGE', 'Besnard_AGE'}
    if required - set(data.columns):
        raise ValueError(f'Input missing fields: {sorted(required - set(data.columns))}')
    if data.empty:
        raise ValueError('Common-grid CSV is empty')
    matched = data.STATUS.astype('string').str.strip().eq('MATCHED').fillna(False)
    if not matched.all():
        raise ValueError('Input contains non-MATCHED cells: use 03_common_1km_grid_pairs.csv')
    if data.GRID_ID.isna().any() or data.GRID_ID.duplicated().any():
        raise ValueError('GRID_ID is missing or duplicated: one cell must have one row')
    data['REGION_ID'] = data.REGION_ID.astype('string').str.strip()
    if (data.REGION_ID.isna().any() or data.REGION_ID.eq('').any()
            or data.REGION_ID.eq('MIXED_REGION').any()):
        raise ValueError('Invalid or mixed REGION_ID in common-grid CSV')
    for key in ('Observed_AGE', 'Tianbao_AGE', 'Besnard_AGE'):
        data[key] = pd.to_numeric(data[key], errors='coerce')
    values = data[['Observed_AGE', 'Tianbao_AGE', 'Besnard_AGE']].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError('Common-grid CSV contains non-finite observed or mapped ages')
    if ((data.Observed_AGE <= 0).any() or (data.Tianbao_AGE < 1).any()
            or (data.Tianbao_AGE > 300).any() or (data.Besnard_AGE < 0).any()):
        raise ValueError('Common-grid CSV contains invalid physical ages')
    return data


def metrics(obs, mapped):
    x, y = np.asarray(obs, float), np.asarray(mapped, float)
    if len(x) != len(y) or len(x) == 0:
        raise ValueError('Empty or unequal paired observations')
    error = y - x
    ss = np.sum((x - x.mean()) ** 2)
    return dict(N=int(len(x)), R2=float(1 - np.sum(error ** 2) / ss) if ss > 0 else np.nan,
                RMSE=float(np.sqrt(np.mean(error ** 2))),
                MAE=float(np.mean(np.abs(error))), Bias=float(error.mean()))


def density_counts(x, y, width):
    grid = np.floor(np.column_stack((x, y)) / width).astype('int64')
    _, ids, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    return counts[np.ravel(ids)]


def common_scatter_limit(df):
    vals = df[['Observed_AGE', 'Tianbao_AGE', 'Besnard_AGE']].to_numpy(float)
    high = max(300., float(np.max(vals)))
    return max(300., math.ceil(high / 50) * 50) + 5.0


def detect_col(columns, names, kind):
    lookup = {str(c).strip().lower(): c for c in columns}
    for key in names:
        if key.lower() in lookup:
            return lookup[key.lower()]
    raise ValueError(f"Cannot detect {kind} column. Available columns: {list(columns)}")


def load_plots(a):
    if not a.plots.is_file():
        raise FileNotFoundError(f"Plot CSV missing: {a.plots}")
    header = pd.read_csv(a.plots, nrows=0, encoding="utf-8-sig")
    cols = list(header.columns)
    lon_col = detect_col(cols, ["Longitude", "lon", "long", "lng", "x", "lon_wgs84", "longitude_wgs84"], "longitude")
    lat_col = detect_col(cols, ["Latitude", "lat", "y", "lat_wgs84", "latitude_wgs84"], "latitude")
    age_col = detect_col(cols, ["AGE", "stand_age", "age_years", "age_mean", "plot_age"], "AGE")
    keep = [lon_col, lat_col, age_col]
    id_col = next((c for c in cols if c.strip().lower() in
                   ("source_row", "plot_id", "sample_id", "plotid", "sampleid")), None)
    if id_col not in keep and id_col is not None:
        keep.append(id_col)
    if a.split_column:
        split = detect_col(cols, [a.split_column], "split")
        if split not in keep:
            keep.append(split)
    else:
        split = None
    LOG.info("[CSV] Fields: Longitude=%s, Latitude=%s, AGE=%s", lon_col, lat_col, age_col)
    df = pd.read_csv(a.plots, encoding="utf-8-sig", usecols=keep, low_memory=False)
    df = df.rename(columns={lon_col: "Longitude", lat_col: "Latitude", age_col: "Observed_AGE"})
    df["CSV_ROW"] = np.arange(1, len(df)+1, dtype=np.int64)
    if split:
        filtered = df[split].astype(str).str.strip().str.lower() == a.split_value.strip().lower()
        LOG.info("[SPLIT] Select %s=%s: %s/%s rows", split, a.split_value,
                 int(filtered.sum()), len(df))
        df = df.loc[filtered].copy().reset_index(drop=True)
    for col in ("Longitude", "Latitude", "Observed_AGE"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Predicted_AGE"] = np.nan
    df["BIOME_ID"] = np.nan
    df["TIFF_TILE"] = ""
    df["STATUS"] = "PENDING"
    # Normalize only the two equivalent antimeridian longitudes.
    df.loc[df.Longitude.eq(180.), "Longitude"] = -180.
    x, y, age = df["Longitude"], df["Latitude"], df["Observed_AGE"]
    coord_ok = x.between(-180, 180, inclusive="left") & y.between(-90, 90)
    age_ok = np.isfinite(age) & age.gt(0) & (~age.isin([999, 9999, 99999]))
    if a.max_observed_age > 0:
        age_ok &= age.le(a.max_observed_age)
    df.loc[~coord_ok, "STATUS"] = "INVALID_COORD"
    df.loc[coord_ok & ~age_ok, "STATUS"] = "INVALID_OBSERVED_AGE"
    df["OBS_VALID"] = (coord_ok & age_ok).astype("int8")
    LOG.info("[CSV] Rows=%d | valid coordinates=%d | valid observations=%d",
             len(df), coord_ok.sum(), df.OBS_VALID.sum())
    if not df.OBS_VALID.any():
        raise ValueError("No valid plots after AGE and coordinate screening")
    return df, coord_ok


def biome_code_field(shp, hint=""):
    if hint:
        return detect_col(shp.columns, [hint], "Biome shapefile code")
    choices = ("BIOME_NUM", "BIOME", "BIOME_ID", "BIOME_NUMB", "BIOME_NU",
               "BIOME_CODE", "New_BIOME_ID", "BIOME14", "BIOME_NO", "biome_id")
    return detect_col([c for c in shp.columns if c != shp.geometry.name], choices,
                      "BIOME numeric code in shapefile (use --biome-field)")


class NearestBiome:
    """Find the nearest WWF boundary in metres, including holes and islands.

    Work on short pieces of the original WGS84 rings so large continental
    polygons do not have to be projected again for every offshore plot.
    The index only screens candidates. Distances use the WGS84 ellipsoid.
    """

    def __init__(self, polygons):
        import shapely as sh
        from pyproj import Geod

        self.geod = Geod(ellps="WGS84")
        rings, parents = sh.get_parts(sh.boundary(polygons.geometry.to_numpy()),
                                      return_index=True)
        ring_codes = polygons["_WWF_BIOME"].to_numpy(dtype=int)[parents]
        short = sh.get_num_coordinates(rings) <= 129
        parts = list(rings[short])
        codes = list(ring_codes[short])
        for ring, code in zip(rings[~short], ring_codes[~short]):
            xy = sh.get_coordinates(ring)
            for i in range(0, len(xy) - 1, 128):
                parts.append(sh.LineString(xy[i:i+129]))
                codes.append(code)
        self.tree = sh.STRtree(parts)
        self.codes = np.asarray(codes, dtype=np.int16)

    def nearest(self, lon, lat):
        import shapely as sh

        # A conservative angular radius using a lower bound on both WGS84
        # radii of curvature. Repeat across the antimeridian if necessary.
        radius = 1500.0
        while True:
            arc = min(math.pi, radius / 6330000.0)
            dy = math.degrees(arc)
            dx = (180.0 if abs(lat) + dy >= 90.0 else
                  math.degrees(math.asin(min(1., math.sin(arc) /
                                                 math.cos(math.radians(lat))))))
            centers = [lon]
            if lon - dx <= -180.0:
                centers.append(lon + 360.)
            if lon + dx >= 180.0:
                centers.append(lon - 360.)
            boxes = [sh.box(x-dx, lat-dy, x+dx, lat+dy) for x in centers]
            ids = np.unique(self.tree.query(boxes)[1])
            if ids.size:
                xy, owner = sh.get_coordinates(self.tree.geometries[ids], return_index=True)
                # Retain actual edges, never an artificial connector between rings.
                a, b = xy[:-1], xy[1:]
                near = np.zeros(len(a), dtype=bool)
                for x in centers:
                    near |= ((np.minimum(a[:, 0], b[:, 0]) <= x+dx) &
                             (np.maximum(a[:, 0], b[:, 0]) >= x-dx))
                near &= ((owner[:-1] == owner[1:]) &
                         (np.minimum(a[:, 1], b[:, 1]) <= lat+dy) &
                         (np.maximum(a[:, 1], b[:, 1]) >= lat-dy))
                if near.any():
                    codes = self.codes[ids[owner[:-1][near]]]
                    distances = self.edge_distances(lon, lat, a[near], b[near])
                    best = float(distances.min())
                    if best <= radius:
                        # Keep a unique assignment even when two boundaries tie.
                        return int(codes[distances <= best + 0.001].min()), best
            if radius >= 21000000.0:
                raise RuntimeError("No valid WWF polygon boundary found worldwide")
            radius = min(radius * 4.0, 21000000.0)

    def edge_distances(self, lon, lat, a, b):
        # Minimize point-to-edge distance along the original lon/lat segments.
        # Include both endpoints explicitly, in particular at polygon corners.
        xx = np.full(len(a), lon, dtype=float)
        yy = np.full(len(a), lat, dtype=float)
        delta = b - a

        def distance(u):
            p = a + delta * u[:, None]
            return np.asarray(self.geod.inv(xx, yy, p[:, 0], p[:, 1])[2])

        lo, hi = np.zeros(len(a)), np.ones(len(a))
        best = np.minimum(distance(lo), distance(hi))
        # Discard segments that cannot beat the closest endpoint.
        length_bound = np.abs(delta).sum(axis=1) * 112000.0
        possible = best - length_bound <= best.min() + 0.001
        if not possible.all():
            best[~possible] = np.inf
            a, delta, xx, yy = a[possible], delta[possible], xx[possible], yy[possible]
            lo, hi = lo[possible], hi[possible]
        phi = (math.sqrt(5.) - 1.) / 2.
        left, right = distance(hi - phi*(hi-lo)), distance(lo + phi*(hi-lo))
        iterations = max(1, math.ceil(math.log(max(1., length_bound[possible].max()/0.001))
                                      / -math.log(phi)))
        for _ in range(iterations):
            go_left = left <= right
            width = hi - lo
            lo, hi = (np.where(go_left, lo, hi - phi*width),
                      np.where(go_left, lo + phi*width, hi))
            step = distance(np.where(go_left, hi - phi*(hi-lo), lo + phi*(hi-lo)))
            left, right = np.where(go_left, step, right), np.where(go_left, left, step)
        best[possible] = np.minimum(best[possible], np.minimum(left, right))
        return best


def assign_biome(df, coordinate_mask, a):
    import geopandas as gpd
    import shapely as sh

    if not a.biome.is_file():
        raise FileNotFoundError(f"Biome shapefile missing: {a.biome}")
    LOG.info("[BIOME] Loading %s", a.biome)
    biome = gpd.read_file(a.biome)
    if biome.crs is None:
        raise ValueError("Biome shapefile has no CRS")
    code_col = biome_code_field(biome, a.biome_field)
    biome["_WWF_BIOME"] = pd.to_numeric(biome[code_col], errors="coerce")
    # Filter *polygons*, not samples. Codes 98 and 99 cannot take precedence
    # over valid polygons, and a point found only in them still gets a biome.
    geom = biome.geometry.name
    biome = biome.loc[biome["_WWF_BIOME"].isin(BIOME_NAMES) &
                      biome.geometry.notna(), ["_WWF_BIOME", geom]].copy()
    biome["_WWF_BIOME"] = biome["_WWF_BIOME"].astype(int)
    if biome.crs.to_epsg() != 4326:
        biome = biome.to_crs("EPSG:4326")
    invalid = ~biome.geometry.is_valid
    if invalid.any():
        biome.loc[invalid, geom] = sh.make_valid(biome.geometry[invalid].to_numpy())
    # Extract only polygonal parts after geometry repair.
    while biome.geom_type.isin(["GeometryCollection", "MultiPolygon"]).any():
        biome = biome.explode(ignore_index=True)
    biome = biome.loc[(biome.geom_type == "Polygon") & ~biome.geometry.is_empty]
    biome = biome.reset_index(drop=True)
    if biome.empty:
        raise ValueError(f"No valid WWF 1..14 polygons in field {code_col}")
    absent = sorted(set(BIOME_NAMES) - set(biome["_WWF_BIOME"]))
    if absent:
        LOG.warning("[BIOME] Source has no polygons for codes %s", absent)

    rows = np.flatnonzero(np.asarray(coordinate_mask, dtype=bool))
    lon, lat = df.Longitude.to_numpy(float), df.Latitude.to_numpy(float)
    codes = np.full(len(df), np.nan)
    dist = np.full(len(df), np.nan)
    method = np.full(len(df), "INVALID_COORD", dtype=object)
    for start in range(0, len(rows), a.join_batch):
        ids = rows[start:start+a.join_batch]
        pts = gpd.GeoDataFrame({"_IDX": ids},
                               geometry=gpd.points_from_xy(lon[ids], lat[ids]), crs=4326)
        hits = gpd.sjoin(pts, biome, how="inner", predicate="intersects")
        # A plot on a shared edge or in overlapping polygons counts once.
        winners = hits.groupby("_IDX", sort=False)["_WWF_BIOME"].min()
        idx = winners.index.to_numpy(dtype=int)
        codes[idx] = winners.to_numpy(dtype=int)
        dist[idx] = 0.
        method[idx] = "INTERSECTS"
        LOG.info("[BIOME] Checked %d/%d coordinates", start+len(ids), len(rows))

    missing = rows[~np.isfinite(codes[rows])]
    if len(missing):
        LOG.info("[BIOME] Searching for nearest valid polygons for %d plots", len(missing))
        nearest = NearestBiome(biome)
        # Repeated coordinates share only the search result, not a row count.
        known = {}
        for j, i in enumerate(missing, 1):
            key = (float(lon[i]), float(lat[i]))
            if key not in known:
                known[key] = nearest.nearest(*key)
            codes[i], dist[i] = known[key]
            method[i] = "NEAREST"
            if j % 5000 == 0:
                LOG.info("[BIOME] Nearest search %d/%d", j, len(missing))
        LOG.info("[BIOME] Nearest distances (m): median=%.1f, max=%.1f",
                 np.median(dist[missing]), np.max(dist[missing]))
    if not np.isin(codes[rows], list(BIOME_NAMES)).all():
        raise RuntimeError("Unassigned valid coordinates after nearest search")
    df["BIOME_ID"], df["BIOME_MATCH"], df["BIOME_DISTANCE_M"] = codes, method, dist
    LOG.info("[BIOME] Assigned=%d, direct=%d, nearest=%d, invalid coordinates=%d",
             len(rows), len(rows)-len(missing), len(missing), len(df)-len(rows))
    return df


def tile_code(lon, lat, tile_deg=5):
    # Map point to northern-left edge of 5-degree geographic tile.
    col = int(math.floor((lon+180) / tile_deg))
    row = int(math.floor((90-lat) / tile_deg))
    w = -180 + col * tile_deg
    n = 90 - row * tile_deg
    return f"{abs(n):02d}{'S' if n<0 else 'N'}_{abs(w):03d}{'W' if w<0 else 'E'}"


def tile_bounds_from_id(code):
    m = re.fullmatch(r"(\d{2})([NS])_(\d{3})([EW])", code, re.IGNORECASE)
    if not m:
        raise ValueError(f"Invalid TIFF ID {code}")
    north = int(m.group(1))*(-1 if m.group(2).upper()=="S" else 1)
    west = int(m.group(3))*(-1 if m.group(4).upper()=="W" else 1)
    return west, north


def index_age_tiles(a):
    if not a.age_tiles.is_dir():
        raise FileNotFoundError(f"Forest age tile directory missing: {a.age_tiles}")
    files = sorted(a.age_tiles.glob(a.tile_pattern))
    if not files:
        example = [p.name for p in list(a.age_tiles.glob("*.tif"))[:8]]
        raise FileNotFoundError(f"No final age tiles matched {a.tile_pattern!r}; examples={example}")
    index = {}
    for f in files:
        mt = TILE_REGEX.search(f.name)
        if not mt:
            raise ValueError(f"Unexpected final tile name: {f.name}")
        tid = mt.group(1).upper()
        if tid in index:
            raise RuntimeError(f"Duplicate tile ID {tid}: {f} and {index[tid]}")
        index[tid] = f
    LOG.info("[RASTER] Indexed %d final age tiles", len(index))
    return index


def sample_one_tile(code, path, ids, longs, lats):
    """One read per occupied compressed TIFF block; thread-local rasterio dataset."""
    import rasterio
    from rasterio.windows import Window

    ages = np.full(len(ids), np.nan, np.float32)
    with rasterio.open(path, sharing=False) as ds:
        if ds.count != 1 or ds.crs is None or ds.crs.to_epsg() != 4326:
            raise ValueError(f"Tile must have one age band, EPSG:4326: {path}")
        if ds.transform.b != 0 or ds.transform.d != 0 or ds.transform.a <= 0 or ds.transform.e >= 0:
            raise ValueError(f"Expected north-up geographic TIFF: {path}")
        west, north = tile_bounds_from_id(code)
        if abs(ds.bounds.left-west)>1e-6 or abs(ds.bounds.top-north)>1e-6:
            raise ValueError(f"Tile grid does not match filename {code}: bounds={ds.bounds}")
        col = np.floor((longs-ds.transform.c)/ds.transform.a).astype(np.int64)
        row = np.floor((ds.transform.f-lats)/(-ds.transform.e)).astype(np.int64)
        within = (row >= 0) & (row < ds.height) & (col >= 0) & (col < ds.width)
        if not np.any(within):
            return ids, ages, int(len(ids))
        local_ids = np.flatnonzero(within)
        row_valid, col_valid = row[within], col[within]
        blockh, blockw = ds.block_shapes[0]
        nbc = (ds.width + blockw - 1) // blockw
        blockkey = (row_valid // blockh) * nbc + (col_valid // blockw)
        order = np.argsort(blockkey, kind="stable")
        sortedkeys = blockkey[order]
        breaks = np.r_[0, np.flatnonzero(np.diff(sortedkeys)) + 1, len(order)]
        nodata = ds.nodata
        for i in range(len(breaks) - 1):
            locations = order[breaks[i]:breaks[i+1]]
            key = int(sortedkeys[breaks[i]])
            br, bc = divmod(key, nbc)
            r0, c0 = br*blockh, bc*blockw
            h, w = min(blockh, ds.height-r0), min(blockw, ds.width-c0)
            block = ds.read(1, window=Window(c0, r0, w, h), masked=True)
            vr, vc = row_valid[locations]-r0, col_valid[locations]-c0
            vals = np.asarray(block.data[vr, vc], dtype=np.float32)
            masks = np.ma.getmaskarray(block)[vr, vc]
            good = (~masks) & np.isfinite(vals) & (vals >= 0) & (vals <= 300)
            if nodata is not None and np.isfinite(nodata):
                good &= vals != float(nodata)
            good &= vals != 65535  # Guard for absent nodata tag in final map.
            ages[local_ids[locations[good]]] = vals[good]
    return ids, ages, int(np.count_nonzero(~within))


def extract_final_ages(df, tile_index, a):
    valid = df["BIOME_ID"].notna() & df["STATUS"].eq("PENDING")
    if not bool(valid.any()):
        raise ValueError("No valid observations with a biome ID")
    ids = np.flatnonzero(valid.to_numpy())
    lon, lat = df["Longitude"].to_numpy(dtype=float), df["Latitude"].to_numpy(dtype=float)
    tids = [tile_code(lon[i],lat[i]) for i in ids]
    df.iloc[ids, df.columns.get_loc("TIFF_TILE")] = tids
    found_ids, found_tiles = {}, {}
    for i, tid in zip(ids, tids):
        if tid not in tile_index:
            df.iat[i, df.columns.get_loc("STATUS")] = "MISSING_FINAL_TILE"
        else:
            found_ids.setdefault(tid,[]).append(i)
            found_tiles[tid] = tile_index[tid]
    LOG.info("[SAMPLE] %d valid-biome plots across %d available TIFF tiles; workers=%d",
             len(ids), len(found_ids), a.workers)
    if not found_ids:
        LOG.warning("[SAMPLE] No Our tiles cover these plots; keeping observed and Besnard values")
        return df
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {
            pool.submit(sample_one_tile, tid, found_tiles[tid], np.asarray(rows,dtype=np.int64),
                        lon[rows], lat[rows]): tid
            for tid,rows in found_ids.items()
        }
        for k,fut in enumerate(as_completed(futures),1):
            tid = futures[fut]
            try:
                rows, ages, outside = fut.result()
            except Exception as exc:
                raise RuntimeError(f"Failed sampling TIFF tile {tid}: {exc}") from exc
            df.iloc[rows, df.columns.get_loc("Predicted_AGE")] = ages
            df.iloc[rows, df.columns.get_loc("STATUS")] = np.where(np.isfinite(ages),"MATCHED","RASTER_NODATA")
            if k <= 3 or k%20 == 0 or k==len(futures):
                LOG.info("[SAMPLE] Tiles %d/%d | last=%s | valid points=%d/%d | outside=%d",
                         k,len(futures),tid,int(np.isfinite(ages).sum()),len(ages),outside)
    return df


@dataclass(frozen=True)
class BesnardTile:
    path: str
    left: float
    right: float
    bottom: float
    top: float
    shift: float = 0.0

    @property
    def key(self):
        return self.path + ":" + str(int(self.shift))


def shifted_geographic_tiles(path):
    """Normalize geographic tile bounds from either -180..180 or 0..360."""
    import rasterio

    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != 4326 or src.count != 1:
            raise ValueError(f"Expected single-band EPSG:4326 tile: {path}")
        if src.transform.a <= 0 or src.transform.e >= 0 or abs(src.transform.b) > 1e-10:
            raise ValueError(f"Unexpected raster transform: {path}")
        b = src.bounds
    out = []
    for shift in (-360.0, 0.0, 360.0):
        left = max(-180.0, float(b.left) + shift)
        right = min(180.0, float(b.right) + shift)
        if right > left + 1e-9:
            out.append(BesnardTile(str(path), left, right, float(b.bottom),
                                   float(b.top), shift))
    return out


def build_besnard_index(source, pattern):
    """Use raster headers, not assumptions about longitude/latitude filename codes."""
    if source.is_file():
        paths = [source]
    elif source.is_dir():
        paths = sorted(p for p in source.rglob("*.tif")
                       if fnmatch.fnmatch(p.name.casefold(), pattern.casefold()))
    else:
        raise FileNotFoundError(f"Besnard input missing: {source}")
    if not paths:
        examples = [p.name for p in list(source.rglob("*.tif"))[:15]] if source.is_dir() else []
        raise FileNotFoundError(f"No Besnard files for pattern {pattern}: {source}. "
                                f"Examples: {examples}")
    all_tiles = []
    for i, p in enumerate(paths, 1):
        all_tiles.extend(shifted_geographic_tiles(p))
        if i % 200 == 0:
            LOG.info("[BESNARD INDEX] %d/%d files", i, len(paths))
    LOG.info("[BESNARD INDEX] %d TIFFs, %d geographic footprints", len(paths), len(all_tiles))
    # Hashed 5 x 5 degree lookup (allows arbitrary TIFF extents and dateline splitting).
    catalog = defaultdict(list)
    for tile in all_tiles:
        x0 = max(0, int(math.floor((tile.left + 180.0) / 5.0)))
        x1 = min(71, int(math.floor((np.nextafter(tile.right, -np.inf) + 180.0) / 5.0)))
        y0 = max(0, int(math.floor((tile.bottom + 90.0) / 5.0)))
        y1 = min(35, int(math.floor((np.nextafter(tile.top, -np.inf) + 90.0) / 5.0)))
        for gx in range(x0, x1+1):
            for gy in range(y0, y1+1):
                catalog[(gx, gy)].append(tile)
    return catalog


def sample_besnard_tile(tile, ids, lons, lats):
    """Read each occupied TIFF block once and apply scale/offset + NoData."""
    import rasterio
    from rasterio.windows import Window

    out = np.full(len(ids), np.nan, dtype=np.float32)
    native_lon = np.asarray(lons, dtype=np.float64) - tile.shift
    lat = np.asarray(lats, dtype=np.float64)
    with rasterio.open(tile.path, sharing=False) as ds:
        t = ds.transform
        rows = np.floor((t.f - lat) / (-t.e)).astype(np.int64)
        cols = np.floor((native_lon - t.c) / t.a).astype(np.int64)
        inside = ((rows >= 0) & (rows < ds.height) &
                  (cols >= 0) & (cols < ds.width))
        if not inside.any():
            return ids, out
        positions = np.flatnonzero(inside)
        rr, cc = rows[inside], cols[inside]
        blockh, blockw = ds.block_shapes[0]
        nbc = (ds.width + blockw - 1) // blockw
        keys = (rr // blockh) * nbc + (cc // blockw)
        order = np.argsort(keys, kind="stable")
        ordered = keys[order]
        divisions = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1, len(order)]
        scale = float(ds.scales[0]) if ds.scales else 1.0
        offset = float(ds.offsets[0]) if ds.offsets else 0.0
        for j in range(len(divisions)-1):
            selection = order[divisions[j]:divisions[j+1]]
            k = int(ordered[divisions[j]])
            br, bc = divmod(k, nbc)
            r0, c0 = br * blockh, bc * blockw
            h, w = min(blockh, ds.height-r0), min(blockw, ds.width-c0)
            block = ds.read(1, window=Window(c0, r0, w, h), masked=True)
            vr, vc = rr[selection]-r0, cc[selection]-c0
            value = np.asarray(block.data[vr, vc], dtype=np.float64)
            masked = np.ma.getmaskarray(block)[vr, vc]
            phys = value * scale + offset
            good = (~masked & np.isfinite(phys) & (phys >= 1) & (phys <= 300))
            out[positions[selection[good]]] = phys[good].astype(np.float32)
    return ids, out


def add_besnard_ages(df, a):
    # Besnard sampling does not depend on Our map's coverage or age.
    df["Besnard_AGE"] = np.nan
    df["Besnard_STATUS"] = "NOT_ELIGIBLE"
    valid = df["OBS_VALID"].eq(1) & df.BIOME_ID.isin(BIOME_NAMES)
    ids = np.flatnonzero(valid.to_numpy())
    if ids.size == 0:
        raise ValueError("No valid observed plots for Besnard sampling")

    index = build_besnard_index(a.besnard_tiles, a.besnard_pattern)
    lon = df.Longitude.to_numpy(np.float64)
    lat = df.Latitude.to_numpy(np.float64)
    jobs = defaultdict(list)
    tiles = {}
    missed = []
    for i in ids:
        x, y = float(lon[i]), float(lat[i])
        gx = int(math.floor((x+180.0)/5.0))
        gy = int(math.floor((y+90.0)/5.0))
        found = None
        for tile in index.get((gx,gy), []):
            if tile.left - 1e-11 <= x < tile.right - 1e-11 and tile.bottom < y <= tile.top:
                found = tile
                break
        if found is None:
            missed.append(i)
            continue
        jobs[found.key].append(i)
        tiles[found.key] = found
    LOG.info("[BESNARD SAMPLE] %s eligible; %s in %s tiles; %s missing coverage",
             f"{len(ids):,}", f"{sum(len(v) for v in jobs.values()):,}",
             f"{len(jobs):,}", f"{len(missed):,}")
    result_array = np.full(len(df), np.nan, dtype=np.float64)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        future_lookup = {}
        for key, rows in jobs.items():
            rid = np.asarray(rows, dtype=np.int64)
            future = pool.submit(sample_besnard_tile, tiles[key], rid, lon[rid], lat[rid])
            future_lookup[future] = key
        for n_done, future in enumerate(as_completed(future_lookup), 1):
            key = future_lookup[future]
            try:
                rid, values = future.result()
            except Exception as exc:
                raise RuntimeError(f"Besnard sampling failed: {key}: {exc}") from exc
            result_array[rid] = values
            if n_done <= 3 or n_done % 30 == 0 or n_done == len(jobs):
                LOG.info("[BESNARD SAMPLE] %s/%s tiles | last valid %s/%s",
                         n_done, len(jobs), np.count_nonzero(np.isfinite(values)), len(values))
    df["Besnard_AGE"] = result_array
    df.loc[df.index[ids], "Besnard_STATUS"] = np.where(
        np.isfinite(result_array[ids]), "MATCHED", "BESNARD_NODATA")
    if missed:
        df.loc[df.index[missed], "Besnard_STATUS"] = "NO_BESNARD_TILE"
    return df


# Biome assignment and map availability are separate. Never move a raster sample.
def biome_stats(df):
    """Keep all valid observations. Compute each map mean independently."""
    valid = df["OBS_VALID"].eq(1)
    if not valid.any():
        raise ValueError("No valid observations in the input")
    if not df.loc[valid, "BIOME_ID"].isin(BIOME_NAMES).all():
        raise ValueError("At least one valid observation has no WWF biome")
    if "CSV_ROW" in df and df.CSV_ROW.duplicated().any():
        raise ValueError("Repeated source row in the biome cache")
    obs = df.loc[valid].copy()
    for col in ("Observed_AGE", "Predicted_AGE", "Besnard_AGE"):
        obs[col] = pd.to_numeric(obs[col], errors="coerce").astype(float)
    if not (np.isfinite(obs.Observed_AGE) & obs.Observed_AGE.gt(0)).all():
        raise ValueError("Invalid measured age marked as valid")
    our_ok = obs.STATUS.eq("MATCHED") & obs.Predicted_AGE.between(0, 300)
    bes_ok = obs.Besnard_STATUS.eq("MATCHED") & obs.Besnard_AGE.between(1, 300)
    obs["Predicted_AGE"] = obs.Predicted_AGE.where(our_ok)
    obs["Besnard_AGE"] = obs.Besnard_AGE.where(bes_ok)
    obs["_both"] = (our_ok & bes_ok).astype(int)
    obs["_nearest"] = obs.BIOME_MATCH.eq("NEAREST").astype(int)
    stats = obs.groupby("BIOME_ID", sort=True).agg(
        N=("Observed_AGE", "size"),
        N_Our=("Predicted_AGE", "count"),
        N_Besnard=("Besnard_AGE", "count"),
        N_Both=("_both", "sum"),
        N_Nearest=("_nearest", "sum"),
        Observed_mean=("Observed_AGE", "mean"),
        Our_mean=("Predicted_AGE", "mean"),
        Besnard_mean=("Besnard_AGE", "mean"))
    # Keep one row per WWF category, including categories without a valid map value.
    stats = stats.reindex(list(BIOME_NAMES)).rename_axis("BIOME_ID").reset_index()
    for key in ("N", "N_Our", "N_Besnard", "N_Both", "N_Nearest"):
        stats[key] = stats[key].fillna(0).astype("int64")
    stats["N_Observed"] = stats.N
    stats["N_Assigned"] = stats.BIOME_ID.map(df.BIOME_ID.value_counts()).fillna(0).astype("int64")
    stats["BIOME_NAME"] = stats.BIOME_ID.map(BIOME_NAMES)
    if int(stats.N.sum()) != int(valid.sum()) or int(stats.N_Assigned.sum()) != int(df.BIOME_ID.notna().sum()):
        raise RuntimeError("Plot accounting failed: expected exactly one biome per plot")
    return validate_means(stats)


def validate_means(table):
    """Reject legacy paired-only summaries and keep missing map means missing."""
    df = table.copy()
    counts = ["N_Assigned", "N_Observed", "N_Our", "N_Besnard", "N_Both", "N_Nearest"]
    fields = ["BIOME_ID"] + counts + ["Observed_mean", "Our_mean", "Besnard_mean"]
    missing = set(fields) - set(df.columns)
    if missing:
        raise ValueError("Not an all-plot summary. Regenerate from raw data. Missing: "
                         + ", ".join(sorted(missing)))
    for field in fields:
        df[field] = pd.to_numeric(df[field], errors="raise")
    if len(df) != 14 or set(df.BIOME_ID) != set(BIOME_NAMES):
        raise ValueError("Expected one row for each of the 14 WWF biome codes")
    if not np.isfinite(df[counts].to_numpy(float)).all() or (
            (df[counts] < 0) | (df[counts] % 1 != 0)).any().any():
        raise ValueError("Invalid sample sizes")
    df = df.astype({k: int for k in ["BIOME_ID"] + counts})
    df["N"] = df.N_Observed
    if (df.N > df.N_Assigned).any() or (df[["N_Our", "N_Besnard", "N_Nearest"]]
            .gt(df.N, axis=0)).any().any() or (df.N_Both > df[["N_Our", "N_Besnard"]].min(axis=1)).any():
        raise ValueError("Inconsistent biome sample sizes")
    for key in ("Observed", "Our", "Besnard"):
        present = df["N_" + key].gt(0)
        values = df[key + "_mean"]
        if not (values.notna() == present).all() or not np.isfinite(values[present]).all():
            raise ValueError("Mean and sample size disagree for " + key)
        if key == "Observed":
            if (values[present] <= 0).any():
                raise ValueError("Invalid observed mean")
        elif not values[present].between(0 if key == "Our" else 1, 300).all():
            raise ValueError("Invalid mapped mean for " + key)
    df["BIOME_NAME"] = df.BIOME_ID.map(BIOME_NAMES)
    return df.sort_values("BIOME_ID").reset_index(drop=True)


def read_biome_table(path):
    if not path.is_file():
        raise FileNotFoundError(f"Biome input not found: {path}")
    LOG.info("Reading all-plot biome data from %s", path)
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if "Observed_AGE" in df:
        required = {"OBS_VALID", "BIOME_MATCH", "BIOME_ID", "Predicted_AGE",
                    "Besnard_AGE", "STATUS", "Besnard_STATUS"}
        if not required.issubset(df.columns):
            raise ValueError("Legacy plot tables may lack independent samples. "
                             "Run once without --biome-input or --plot-only.")
        return biome_stats(df)
    return validate_means(df)


def input_signature(a):
    """Check all GIS inputs and options before reusing a complete all-plot cache."""
    def stamp(p):
        p = p.resolve()
        stat = p.stat()
        return [str(p), stat.st_size, stat.st_mtime_ns]

    outlines = [a.biome]
    if a.biome.suffix.lower() == ".shp":
        outlines.extend(p for p in a.biome.parent.glob(a.biome.stem + ".*")
                        if p.suffix.lower() in {".dbf", ".shx", ".prj", ".cpg"})
    ours = sorted(a.age_tiles.glob(a.tile_pattern))
    bes = ([a.besnard_tiles] if a.besnard_tiles.is_file() else
           sorted(p for p in a.besnard_tiles.rglob("*.tif")
                  if fnmatch.fnmatch(p.name.casefold(), a.besnard_pattern.casefold())))
    return {"version": "all-plots-1", "plots": stamp(a.plots),
            "polygons": [stamp(p) for p in sorted(outlines)],
            "our": [stamp(p) for p in ours], "besnard": [stamp(p) for p in bes],
            "field": a.biome_field, "age_limit": a.max_observed_age,
            "split": [a.split_column, a.split_value]}


def sample_all_plots(a):
    df, coord = load_plots(a)
    assign_biome(df, coord, a)
    # A legacy single-map cache may omit rows or have excluded offshore plots.
    # Only reuse an explicitly supplied complete sample table, in the same order.
    reused = False
    if a.our_cache and not a.no_reuse_our and not a.force_sample and a.our_cache.is_file():
        old = pd.read_csv(a.our_cache, encoding="utf-8-sig", low_memory=False)
        same = ["CSV_ROW", "Longitude", "Latitude", "Observed_AGE", "OBS_VALID"]
        take = ["STATUS", "Predicted_AGE", "TIFF_TILE"]
        usable = {"MATCHED", "RASTER_NODATA", "MISSING_FINAL_TILE"}
        if (set(same + take + ["BIOME_MATCH"]).issubset(old.columns) and
                len(old) == len(df) and all(np.array_equal(df[k].to_numpy(float),
                old[k].to_numpy(float), equal_nan=True) for k in same) and
                old.loc[df.OBS_VALID.eq(1), "STATUS"].isin(usable).all()):
            df[take] = old[take]
            reused = True
            LOG.info("[CACHE] Using aligned all-plot Our samples from %s", a.our_cache)
        else:
            LOG.warning("[CACHE] Ignoring incomplete or misaligned Our samples")
    if not reused:
        extract_final_ages(df, index_age_tiles(a), a)
    return add_besnard_ages(df, a)


def biome_data(a):
    if a.biome_input:
        return read_biome_table(a.biome_input)
    cache = a.out / "cache"
    plots_path = cache / PAIRS_NAME
    means_path = cache / MEANS_NAME
    manifest = cache / "Biome_AllPlots_inputs.json"
    if a.replot_only:
        for path in (means_path, plots_path):
            if path.is_file():
                return read_biome_table(path)
        raise FileNotFoundError("Run once without --plot-only to build the all-plot cache.")
    signature = input_signature(a)
    if a.our_cache and not a.no_reuse_our and not a.force_sample and a.our_cache.is_file():
        signature["our_cache"] = str(a.our_cache.resolve())
        signature["our_cache_modified"] = a.our_cache.stat().st_mtime_ns
    if not a.force_sample and manifest.is_file() and means_path.is_file() and plots_path.is_file():
        try:
            if json.loads(manifest.read_text(encoding="utf-8")) == signature:
                return read_biome_table(means_path)
        except (OSError, ValueError) as exc:
            LOG.warning("[CACHE] Rebuilding invalid cache: %s", exc)
    LOG.info("[SAMPLE] Reading all plots; paired-only caches are never reused")
    df = sample_all_plots(a)
    means = biome_stats(df)
    cache.mkdir(parents=True, exist_ok=True)
    for table, path in ((df, plots_path), (means, means_path)):
        temp = path.with_suffix(".csv.tmp")
        table.to_csv(temp, index=False, encoding="utf-8-sig", float_format="%.17g")
        temp.replace(path)
    temp = manifest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(signature, ensure_ascii=True), encoding="utf-8")
    temp.replace(manifest)
    return means


# Sizes in points at the intended two-column print width of about 180 mm.
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9.0, "font.weight": "normal",
    "axes.labelsize": 9.5, "axes.labelweight": "normal", "axes.labelcolor": INK,
    "axes.titleweight": "normal", "axes.edgecolor": FRAME, "axes.linewidth": 0.65,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.autolayout": False, "figure.constrained_layout.use": False,
}


def style_axes(ax, boxes=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.tick_params(which="major", length=2.6, width=0.65, pad=2.6, direction="out")
    ax.grid(which="major", axis="y" if boxes else "both", lw=0.48, color=GRID)


def heading(ax, letter, product):
    common = dict(xy=(0, 1), xycoords="axes fraction", textcoords="offset points",
                  ha="left", va="baseline", color=INK, annotation_clip=False,
                  clip_on=False)
    ax.annotate(letter, xytext=(0, 6.7), fontsize=12.8, weight="bold", **common)
    ax.annotate(product, xytext=(14, 6.7), fontsize=10.9, weight="normal", **common)


def score_label(ax, m, corner):
    def number(v):
        return f"{v:.2f}".replace("-", "\u2212") if np.isfinite(v) else "\u2014"
    report = "\n".join(f"{label} = {number(m[key])}" for label, key in
                       [("R\u00b2", "R2"), ("RMSE", "RMSE"), ("MAE", "MAE"), ("Bias", "Bias")])
    above = corner == "upper"
    ax.text(0.038 if above else 0.962, 0.966 if above else 0.034, report,
            transform=ax.transAxes, ha="left" if above else "right",
            va="top" if above else "bottom", multialignment="left",
            fontsize=8.6, linespacing=1.19, color=INK, zorder=6,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.90))


def free_corner(x, ys, limit):
    """Use one location for a pair of summaries, favoring open space."""
    top = sum(np.count_nonzero((x < 0.42*limit) & (y > 0.72*limit)) for y in ys)
    bottom = sum(np.count_nonzero((x > 0.58*limit) & (y < 0.28*limit)) for y in ys)
    return "upper" if top <= bottom else "lower"


def scatter_axes(ax, limit, level, first):
    style_axes(ax)
    base = 100 if limit <= 410 else (200 if limit <= 810 else 400)
    step = (50 if limit <= 250 else base)
    ticks = np.arange(0, limit + 1e-8, step)
    ax.set(xticks=ticks, yticks=ticks, xlim=(0, limit), ylim=(0, limit))
    ax.set_aspect("equal", adjustable="box")
    ax.plot([0, limit], [0, limit], color="#435D6E", ls=(0, (4.5, 3.5)),
            lw=0.85, zorder=3,
            path_effects=[withStroke(linewidth=1.65, foreground=(1, 1, 1, 0.72))])
    ax.set_xlabel(f"Observed {level} mean age (yr)", labelpad=3.0)
    if first:
        ax.set_ylabel(f"Mapped {level} mean age (yr)", labelpad=3.5)


def biome_points(ax, observed, mapped, biome_ids, area):
    """Draw signed residual stems from y=x to the true mapped biome means.

    At observed age x, the stem connects (x, x) and (x, y). The difference
    y - x is in years. The horizontal cap marks the point on the 1:1 line.
    No jitter or artificial minimum length is applied to small residuals.
    """
    palette = [BIOME_COLORS[int(b)] for b in biome_ids]
    # Paint every circle first, including its white edge. The residuals and
    # their caps must remain visible even inside a circle of the same color.
    dots = ax.scatter(observed, mapped, s=area, c=palette, linewidths=0.65,
                      edgecolors="white", zorder=4)
    dots.set_gid("biome_points")

    # Put shorter overlapping stems on top. Keep all data coordinates exact.
    order = np.argsort(-np.abs(mapped - observed), kind="stable")
    stem_colors = [palette[i] for i in order]
    stems = ax.vlines(observed[order], observed[order], mapped[order],
                      colors=stem_colors, linewidths=1.0, zorder=4.5)
    stems.set_capstyle("butt")
    stems.set_path_effects([withStroke(linewidth=1.85, foreground="white")])
    stems.set_gid("biome_residuals")
    # Put each cap's white outline below the stem and the colored cap above
    # it. The stem stays connected to the cap in PDF and raster exports.
    for i in order:
        if mapped[i] == observed[i]:
            continue
        x = observed[i]
        ax.plot([x], [x], marker="_", markersize=4.5, markeredgewidth=1.8,
                color="white", linestyle="none", zorder=4.25)
        ax.plot([x], [x], marker="_", markersize=3.7, markeredgewidth=1.0,
                color=palette[i], linestyle="none", zorder=5,
                gid=f"biome_cap_{i}")


def error_boxes(ax, observed, predicted, first):
    style_axes(ax, boxes=True)
    classes = pd.cut(observed, AGE_EDGES, labels=AGE_LABELS,
                     include_lowest=True, right=True)
    errors = predicted - observed
    groups, pos = [], []
    for i, label in enumerate(AGE_LABELS, 1):
        values = errors[np.asarray(classes == label)]
        if len(values):
            groups.append(values)
            pos.append(i)
    if not groups:
        raise ValueError("No valid age-class groups")
    edge = "#177E7A"
    bp = ax.boxplot(groups, positions=pos, widths=0.60, patch_artist=True,
                    showfliers=False, whis=1.5, zorder=3,
                    boxprops=dict(facecolor="#C5E6DF", edgecolor=edge, lw=0.90),
                    medianprops=dict(color="#122F3C", lw=1.25),
                    capprops=dict(color=edge, lw=0.90),
                    whiskerprops=dict(color=edge, lw=0.90))
    ax.axhline(0, color="#536A76", lw=0.85, linestyle=(0, (4, 3)), zorder=2)
    ax.set_xticks(np.arange(1, 7))
    ax.set_xticklabels(AGE_LABELS, fontsize=7.8)
    ax.set_xlim(0.52, 6.48)
    ax.set_xlabel("Observed age class (yr)", labelpad=3.0)
    if first:
        ax.set_ylabel("Mapped \u2212 observed (yr)", labelpad=3.5)
    ends = np.concatenate([w.get_ydata() for w in bp["whiskers"]])
    return min(0.0, float(ends.min())), max(0.0, float(ends.max()))


def count_scale(fig, rect, norm, cmap, peak):
    """Shared number of 1-km cells per age bin. Use only labeled ticks."""
    cax = fig.add_axes(rect)
    if peak == 1:
        cax.set_facecolor(cmap(0.0))
        cax.set(xticks=[], yticks=[0.5], yticklabels=["1"])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        for spine in cax.spines.values():
            spine.set_visible(False)
    else:
        ticks = np.unique(np.rint(np.geomspace(1, peak, min(5, peak))).astype(int))
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                           ticks=ticker.FixedLocator(ticks),
                           format=ticker.StrMethodFormatter("{x:.0f}"))
        bar.outline.set_visible(False)
        bar.minorticks_off()
    cax.yaxis.set_minor_locator(ticker.NullLocator())
    cax.yaxis.set_minor_formatter(ticker.NullFormatter())
    cax.tick_params(which="minor", length=0, width=0, left=False, right=False)
    cax.tick_params(which="major", length=2.4, width=0.6, pad=2, labelsize=8.1)
    cax.set_ylabel("Count", fontsize=9.0, labelpad=3.4)


def legend_plan(stats, width):
    """Size the legend before allocating the figure. Prefer larger type."""
    entries = [(int(r.BIOME_ID), BIOME_SHORT[int(r.BIOME_ID)])
               for r in stats.itertuples(index=False)]
    measure = TextToPath().get_text_width_height_descent
    for cols in range(min(3, len(entries)), 0, -1):
        for size in (8.5, 8.3, 8.1, 7.9, 7.7):
            font = FontProperties(family="DejaVu Sans", size=size)
            widths = [0.0] * cols
            for i, (_, text) in enumerate(entries):
                text_width = measure(text, font, ismath=False)[0]
                widths[i % cols] = max(widths[i % cols], text_width + 11.5)
            if sum(widths) + 7 * (cols - 1) <= width:
                return entries, size, widths
    raise ValueError("A biome label is too wide for the shared legend")


def draw_legend(fig, plan, fw, fh, top):
    entries, size, widths = plan
    ncols = len(widths)
    margin = 7.0
    gap = (fw - 2*margin - sum(widths)) / max(1, ncols - 1)
    starts = [margin]
    for width in widths[:-1]:
        starts.append(starts[-1] + width + gap)
    fig.text(margin/fw, top/fh, "WWF biome", ha="left", va="center", fontsize=9.4)
    fig.add_artist(Line2D([(margin+60)/fw, (fw-margin-126)/fw], [top/fh]*2,
                          transform=fig.transFigure, lw=0.6, color="#C4D2D7"))
    # Use one key for the two reference lines and the paired residual stems.
    x0 = fw - margin - 118
    fig.add_artist(Line2D([x0/fw, (x0+15)/fw], [top/fh]*2, ls=(0, (4, 3)),
                          color="#435D6E", lw=0.85, transform=fig.transFigure))
    fig.text((x0+19)/fw, top/fh, "1:1 line", va="center", fontsize=8.5)
    x1 = fw - margin - 44
    fig.add_artist(Line2D([x1/fw]*2, [(top-4)/fh, (top+3)/fh],
                          transform=fig.transFigure, color=FRAME, lw=1.15))
    for y0, marker, marker_size in ((top-4, "_", 4.0), (top+3, "o", 4.3)):
        fig.add_artist(Line2D([x1/fw], [y0/fh], transform=fig.transFigure,
                              color=FRAME, linestyle="none", marker=marker,
                              markersize=marker_size))
    fig.text((x1+6)/fw, top/fh, "Residual", va="center", fontsize=8.5)
    for i, (biome, text) in enumerate(entries):
        row, col = divmod(i, ncols)
        x = starts[col]
        y = top - 13.0 - 11.6 * row
        fig.add_artist(Line2D([(x+3.1)/fw], [y/fh], transform=fig.transFigure,
                              linestyle="none", marker="o", markersize=6.4,
                              markerfacecolor=BIOME_COLORS[biome],
                              markeredgecolor="white", markeredgewidth=0.5))
        fig.text((x+10)/fw, y/fh, text, fontsize=size, va="center", ha="left")


def make_figure(data, stats, args):
    x = data.Observed_AGE.to_numpy(float)
    ys = [data[k].to_numpy(float) for k in ("Tianbao_AGE", "Besnard_AGE")]
    density = [density_counts(x, y, args.bin_years) for y in ys]
    peak = max(int(z.max()) for z in density)
    norm = colors.LogNorm(vmin=1, vmax=max(2, peak))
    cmap = colors.LinearSegmentedColormap.from_list(
        "cell_density", ["#A4DBD7", "#3CB7A2", "#138893", "#27669E",
                         "#25437C", "#161E4C"], N=512)
    grid_limit = common_scatter_limit(data)
    bx = stats.Observed_mean.to_numpy(float)
    bys = [stats[k].to_numpy(float) for k in ("Our_mean", "Besnard_mean")]
    high = np.nanmax(np.concatenate([bx] + bys))
    bio_limit = max(200.0, math.ceil(high * 1.07 / 20) * 20)
    grid_corner = free_corner(x, ys, grid_limit)
    bio_corner = free_corner(bx, bys, bio_limit)

    # Keep both product columns fixed across the three levels of comparison.
    fw = 514.0
    lefts = (40.0, 276.0)
    side, box_h, gap = 198.0, 111.0, 47.0
    plan = legend_plan(stats, fw - 14)
    legend_rows = math.ceil(len(stats)/len(plan[2]))
    legend_top = 8.0 + (legend_rows-1)*11.6 + 13.0
    y_biome = legend_top + 35.5
    y_boxes = y_biome + side + gap
    y_grid = y_boxes + box_h + gap
    fh = y_grid + side + 21.0
    fig = plt.figure(figsize=(fw/72, fh/72), facecolor="white")
    def rect(l, b, w, h):
        return [l/fw, b/fh, w/fw, h/fh]

    axes = [[fig.add_axes(rect(l, y, side, height)) for l in lefts]
            for y, height in ((y_grid, side), (y_boxes, box_h), (y_biome, side))]
    scores, bounds = [], []
    for j, name in enumerate(MODEL_NAMES):
        top, mid, bottom = (row[j] for row in axes)
        for k, ax in enumerate((top, mid, bottom)):
            heading(ax, "abcdef"[2*k+j], name)

        scatter_axes(top, grid_limit, "1-km", j == 0)
        idx = np.argsort(density[j], kind="stable")
        top.scatter(x[idx], ys[j][idx], c=density[j][idx], cmap=cmap, norm=norm,
                    s=6.2, linewidths=0, rasterized=True, zorder=2)
        gm = metrics(x, ys[j])
        score_label(top, gm, grid_corner)
        bounds.append(error_boxes(mid, x, ys[j], j == 0))

        scatter_axes(bottom, bio_limit, "biome", j == 0)
        ok = np.isfinite(bx) & np.isfinite(bys[j])
        if ok.any():
            biome_points(bottom, bx[ok], bys[j][ok], stats.BIOME_ID.to_numpy()[ok],
                         args.mean_point_size)
            bm = metrics(bx[ok], bys[j][ok])
        else:
            bm = dict(N=0, R2=np.nan, RMSE=np.nan, MAE=np.nan, Bias=np.nan)
        if not ok.all():
            LOG.warning("[BIOME] %s: missing means for biome IDs %s", name,
                        stats.loc[~ok, "BIOME_ID"].tolist())
        score_label(bottom, bm, bio_corner)
        scores.extend([dict(panel="ab"[j], support="common_1km_grid", model=name, **gm),
                       dict(panel="ef"[j], support="biome_means", model=name, **bm)])

    # Both boxplots use the same zero line, tick spacing and visible whisker range.
    low = min(pair[0] for pair in bounds)
    high = max(pair[1] for pair in bounds)
    padding = max(8.0, (high - low)*0.08)
    limits = (low - padding, high + padding)
    ticks = ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 4, 5, 8, 10]).tick_values(*limits)
    for ax in axes[1]:
        ax.set_yticks(ticks[(ticks >= limits[0]) & (ticks <= limits[1])])
        ax.set_ylim(*limits)
    count_scale(fig, rect(lefts[1]+side+6, y_grid, 5, side), norm, cmap, peak)
    draw_legend(fig, plan, fw, fh, legend_top)
    return fig, pd.DataFrame(scores).sort_values("panel")


def main():
    args = args_parser()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    LOG.setLevel(logging.INFO)
    for field in ("grid_input", "out", "biome_input", "age_tiles", "besnard_tiles",
                  "plots", "biome", "our_cache"):
        path = getattr(args, field)
        if path is not None:
            setattr(args, field, path.expanduser())
    data = read_matched(args.grid_input)
    stats = biome_data(args)
    LOG.info("Grid cells: %d | Biomes: %d | Observed: %d | Our: %d | Besnard: %d | Nearest biome: %d",
             len(data), len(stats), stats.N_Observed.sum(), stats.N_Our.sum(),
             stats.N_Besnard.sum(), stats.N_Nearest.sum())
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig, scores = make_figure(data, stats, args)
        try:
            for ext in (".pdf", ".png", ".tif"):
                path = args.out / (STEM + ext)
                options = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == ".tif" else {}
                fig.savefig(path, facecolor="white", dpi=args.dpi,
                            bbox_inches="tight", pad_inches=0.07, **options)
                LOG.info("Saved %s", path)
        finally:
            plt.close(fig)
    scores.to_csv(args.out / "02_comparison_metrics.csv", index=False, encoding="utf-8-sig")
    residuals = stats[["BIOME_ID", "N", "Observed_mean", "Our_mean", "Besnard_mean",
                       "N_Observed", "N_Our", "N_Besnard", "N_Both", "N_Nearest", "N_Assigned"]].copy()
    residuals.insert(1, "BIOME_NAME", residuals.BIOME_ID.map(BIOME_NAMES))
    for product in ("Our", "Besnard"):
        residuals[f"{product}_residual_years"] = residuals[f"{product}_mean"] - residuals.Observed_mean
    residuals.to_csv(args.out / "03_biome_residuals.csv", index=False, encoding="utf-8-sig")
    LOG.info("Saved comparison metrics and signed biome residuals to %s", args.out)


if __name__ == "__main__":
    main()

