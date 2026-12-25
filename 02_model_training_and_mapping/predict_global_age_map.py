#!/usr/bin/env python3
"""All 155 regional models | 2020 age on 30-m CCI/GLAD tiles.

First fit all 155 models with 01_GLOBAL_155_XGB_train.py.
Read run_config.json, region_model_registry_input.csv and model_execution_status.csv.
Deploy LOCAL, POOLED and BIOME models in their original REGION_ID geometries.
This mapping script loads final models, never CV fold models.
Pixels outside the deployed REGION_ID boundaries remain NoData=0.

This is one self-contained mapping script. Run from a terminal in the V5 training
environment (Python >=3.10, rasterio >=1.4, shapely >=2, xgboost >=2, numpy).
  python -u 02_GLOBAL_155_Age30_map_ALIGNED.py --check-only
  python -u 02_GLOBAL_155_Age30_map_ALIGNED.py --probe --probe-lon 15 --probe-lat 5
  python -u 02_GLOBAL_155_Age30_map_ALIGNED.py --workers 2 --max-tiles 1
  python -u 02_GLOBAL_155_Age30_map_ALIGNED.py --workers 36 --threads 1 --resume
  python -u 02_GLOBAL_155_Age30_map_ALIGNED.py --verify-only

Input: completed CCI_AGB_30m_2020_*.tif files and matching V3 receipts.
A rerun adds new completed sources without invalidating unchanged outputs.
For an independent directory of already finalized TIFFs, --standalone-agb
relaxes receipt requirements and cannot certify global completeness.
GLAD/CCI grid origin (-180,90), 0.00025 degrees. No AGB interpolation.
Output: one UInt16 age band in years, rounded half up, 1..300, NoData=0.
The support is positive AGB (optionally intersected with a binary mask),
valid region membership and usable features. This is not a forest definition.
Predictors: single-band affine grids with a valid CRS. Read the original source
cell containing each target pixel center after transforming lon/lat to source CRS.
EPSG:4326 north-up predictors retain the original direct sampling fast path.
Confirm units and training semantics before production. No model refitting,
disturbance, GFAM, primary-forest assignment, or uncertainty calibration here.
The VRT is a view of completed tiles. Keep the output directory together.
"""
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "GDAL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import shutil
import sys
import csv
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing.util import Finalize
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window, bounds, transform
from rasterio.warp import transform as transform_coordinates, transform_bounds
import shapely as sh
import xgboost as xgb
ROOT = Path("/data/global_carbon_sink/tianbao_age_mapping2020")
ECO = ROOT / "Ecoregions"
BIOMES = set(range(1, 14))
MODE = "XGB/all_xgb"
VERSION = "v5-age-30m-2020-1.3-training-aligned-" + MODE
BASE = "Forest_Age_2020_30m_" + MODE.replace("/", "_")
STEP = 1.0 / 4000
MASTER = Affine(STEP, 0, -180, 0, -STEP, 90)
WGS84 = rio.crs.CRS.from_epsg(4326)
# Bound temporary memory and disk reads when a block crosses a projection seam.
TRANSFORM_BATCH = 262144
NATIVE_READ_LIMIT = 4000000
NATIVE_READ_BLOCK = 512
NODATA = 0
AGB_NAME = re.compile(r"CCI_AGB_30m_(2020_(?:\d{2}[NS]_\d{3}[EW]|AGB_ONLY_R\d{2}_C\d{2}))\.tif")
DEFAULT_AGB = ROOT / "CCI_AGB_30/RESOLVE2017_HIERARCHY_V3"

RASTER_DIR = Path("/data/global_mapping/models_V100/1km_traditional_bilinear_no_forestslip")
BIOCLIMATE_DIR = Path("/data/global_carbon_sink/tianbao_age_mapping2020/predictor/Bioclimate")
SOIL_DIR = Path("/data/global_carbon_sink/tianbao_age_mapping2020/predictor/soil")
TERRAIN_VPD_FEATURES = ("ELEV", "SLP", "TWI", "TRI", "VPD")

# Use the original WorldClim BIO1-BIO19 rasters directly.
BIOCLIMATE_NAMES = [
    'MAT', 'MDR', 'ISO', 'TS', 'MTWM', 'MTCM', 'TAR',
    'MTWeQ', 'MTDQ', 'MTWaQ', 'MTCQ', 'MAP', 'PWM', 'PDM', 'PS',
    'PWeQ', 'PDQ', 'PWaQ', 'PCQ',
]
BIOCLIMATE_FILES = {name: f'bio_{i}.tif' for i, name in enumerate(BIOCLIMATE_NAMES, 1)}
SOIL_FILES = {name: f'{name}_0-30cm_250m.tif'
              for name in ('SOC', 'PH', 'CEC', 'CLAY', 'SAND')}
def log(msg):
    print(msg, flush=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agb", "--agb-dir", type=Path, default=DEFAULT_AGB)
    p.add_argument("--regions", type=Path, default=ECO / "Ecoregions_plot/07_RESOLVE_Model_Regions.gpkg")
    p.add_argument("--layer", default="model_regions")
    p.add_argument("--models", type=Path, default=ECO / "XGB/all_xgb",
                   help="Global 155-model directory with run_config.json, registry, status and final model.json files")
    p.add_argument("--rasters", type=Path, default=RASTER_DIR,
                   help="Shared directory for ELEV, SLP, TWI, TRI and VPD: same-named .tif/.tiff files.")
    p.add_argument("--bio-dir", type=Path, default=BIOCLIMATE_DIR,
                   help="Original WorldClim BIO1-BIO19 directory (bio_1.tif ... bio_19.tif)")
    p.add_argument("--soil-dir", type=Path, default=SOIL_DIR,
                   help="Soil directory ({SOC,PH,CEC,CLAY,SAND}_0-30cm_250m.tif)")
    p.add_argument("--lc-raster", type=Path, default=Path("/data/global_carbon_sink/ESA_land_cover/ESA-CCI-LULC-300m-P1Y-2020-v2.1.1.tif"))
    p.add_argument("--raster-map", type=Path,
                   help="Explicit feature-to-path overrides. Automatic model maps do not override the terrain/VPD directory.")
    p.add_argument("--vpd-raster", type=Path,
                   help="Optional VPD file override. By default, read VPD.tif/.tiff from --rasters.")
    p.add_argument("--forest-mask", type=Path, help="Optional aligned binary 2020 forest GeoTIFF or VRT (0/1)")
    p.add_argument("--output", type=Path, default=ECO / "mapping" / ("Age_2020_30m_" + MODE))
    p.add_argument("--workers", type=int, default=36, help="Parallel CPU workers (default: 36, one XGBoost thread each)")
    p.add_argument("--threads", type=int, default=1, help="XGBoost threads per process")
    p.add_argument("--cache-mb", type=int, default=256, help="GDAL cache per process")
    p.add_argument("--model-cache", type=int, default=16, help="Maximum loaded models per worker")
    p.add_argument("--tile-deg", type=int, choices=[1, 2, 5, 10], default=2, help="Atomic child tile size, degrees")
    p.add_argument("--block-size", type=int, default=1024, help="In-memory square block edge")
    p.add_argument("--batch-size", type=int, default=150000)
    p.add_argument("--min-free-gib", type=float, default=100, help="Free disk reserve on output drive")
    p.add_argument("--agb-min", type=float, default=0, help="Strict lower bound on physical AGB density")
    p.add_argument("--allow-partial", action="store_true", help="Allow XGBoost missing routes if any selected feature is present")
    p.add_argument("--standalone-agb", action="store_true", help="For a separate frozen collection without V3 status files")
    p.add_argument("--max-tiles", type=int, default=0, help="Limit new output chunks per launch; 0 means no limit")
    p.add_argument("--progress-every", type=int, default=10)
    p.add_argument("--resume", action="store_true", help="Accepted for compatibility; safe resume is always enabled")
    p.add_argument("--integer", action="store_true", help="Integer output is always enabled")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--verify-only", action="store_true", help="Verify existing output hashes and accounting without new predictions")
    p.add_argument("--probe-lon", type=float)
    p.add_argument("--probe-lat", type=float)
    p.add_argument("--probe-size", type=int, default=512)
    a = p.parse_args()
    a.raster_map_explicit = a.raster_map is not None
    for k in ("agb", "models", "regions", "rasters", "bio_dir", "soil_dir", "lc_raster",
              "raster_map", "vpd_raster", "forest_mask", "output"):
        v = getattr(a, k)
        if v:
            setattr(a, k, v.expanduser().resolve())
    if a.raster_map is None:
        recorded = a.models / "raster_map.json"
        if recorded.is_file():
            a.raster_map = recorded.resolve()
    if a.raster_map:
        origin = "explicit" if a.raster_map_explicit else "training export (automatic)"
        log(f"[AUX-SOURCE] {origin}: {a.raster_map}")
        if not a.raster_map_explicit:
            log(f"[AUX-SOURCE] Terrain and VPD use the shared directory: {a.rasters}")
    require(a.output != a.agb and a.output != a.models, "Use a separate output directory")
    require(1 <= a.workers <= 64 and 1 <= a.threads <= 128 and a.cache_mb > 0 and a.model_cache >= 1,
            "Invalid worker, thread or cache settings")
    require(16 <= a.block_size <= 2048 and a.batch_size > 0 and 1 <= a.probe_size <= 2048 and
            a.max_tiles >= 0 and a.progress_every > 0, "Invalid block, batch, probe or progress settings")
    require(math.isfinite(a.agb_min) and a.agb_min >= 0 and math.isfinite(a.min_free_gib)
            and a.min_free_gib >= 0, "Bad AGB threshold or disk reserve")
    require((a.probe_lon is None) == (a.probe_lat is None), "Set both probe coordinates together")
    return a


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def file_id(path, hash_file=False):
    path = Path(path).resolve(strict=True)
    s = path.stat()
    result = [str(path), s.st_size, s.st_mtime_ns]
    if hash_file:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                h.update(chunk)
        result.append(h.hexdigest())
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_rows(path):
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rid = row["REGION_ID"].strip()
            require(re.fullmatch(r"REG_[0-9]{3,8}", rid) and rid not in out, f"Bad or repeated ID in {path}: {rid}")
            out[rid] = row
    return out


def number(x):
    v = float(x)
    require(v.is_integer(), f"Not an integer: {x}")
    return int(v)


def norm(x):
    return " ".join(str(x).split())


def connect_map(a):
    return sqlite3.connect(a.regions.resolve(strict=True).as_uri() + "?mode=ro", uri=True)


TRAINING_VERSIONS = {
    "regional-age-v5",
    "global155-once-tuned-fixed-rfecv-cv-v4-foldchecked",
}
REGION_IDS = tuple(f"REG_{i:03d}" for i in range(1, 156))


def _global_integer(value, label):
    """Use the mapper's integer parser without silently truncating counts."""
    try:
        return number(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label}: expected a finite integer, got {value!r}") from exc


def _global_feature_names(value, label):
    require(isinstance(value, list) and value
            and all(isinstance(s, str) and s.strip() for s in value)
            and len(set(value)) == len(value), f"{label}: invalid feature names")
    return value


def read_routes(a):
    """Verify the complete global training registry and preserve its 155 routes."""
    require(a.layer == "model_regions", "Global training uses the model_regions GPKG layer")
    registry_path = a.models / "region_model_registry_input.csv"
    status_path = a.models / "model_execution_status.csv"
    registry = read_rows(registry_path)
    status = read_rows(status_path)
    expected = set(REGION_IDS)
    require(set(registry) == expected,
            "Global mapping requires exactly REG_001 ... REG_155 in the model registry")
    require(set(status) == expected and all(row.get("FIT_STATUS") == "OK" for row in status.values()),
            "Global mapping requires 155 completed regions with FIT_STATUS=OK")
    registry_fields = {"REGION_ID", "REGION_NAME", "MODEL_LEVEL", "MODEL_BIOME",
                       "MODEL_TRAIN_N", "N_ASSIGNED"}
    require(all(registry_fields.issubset(row) for row in registry.values()),
            f"Missing required columns in {registry_path}")

    with closing(connect_map(a)) as db:
        layers = {row[0] for row in db.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features'")}
        require("model_regions" in layers, "GPKG is missing the model_regions feature layer")
        fields = {row[1].lower(): row[1] for row in db.execute('PRAGMA table_info("model_regions")')}
        geom = db.execute(
            "SELECT column_name,srs_id FROM gpkg_geometry_columns WHERE table_name=?",
            ("model_regions",)).fetchone()
        require(geom and geom[1] == 4326 and isinstance(geom[0], str)
                and re.fullmatch(r"\w+", geom[0]) and geom[0].lower() in fields,
                "Global mapping requires an existing model_regions geometry column in EPSG:4326")
        a.geom = geom[0]
        required = ("region_id", "region_name", "model_level", "biome_id",
                    "model_train_n", "n_assigned_valid")
        require(set(required).issubset(fields),
                f"GPKG model_regions is missing columns: {sorted(set(required) - set(fields))}")

        def q(name):
            return '"' + fields[name].replace('"', '""') + '"'

        columns = ", ".join(q(name) for name in required)
        rows = db.execute(f'SELECT {columns} FROM "model_regions" ORDER BY {q("region_id")}').fetchall()

    require(len(rows) == 155 and {row[0] for row in rows} == expected,
            "Expected exactly 155 distinct native REGION_ID records in model_regions")
    regions, models = {}, {}
    assigned_by_biome = {biome: 0 for biome in BIOMES}
    shared = []
    for rid, name, level, raw_biome, raw_train_n, raw_assigned_n in rows:
        require(rid in expected and level in ("LOCAL", "POOLED", "BIOME") and name is not None,
                f"{rid}: invalid native region ID, model level or region name in GPKG")
        biome = _global_integer(raw_biome, f"{rid} GPKG BIOME_ID")
        train_n = _global_integer(raw_train_n, f"{rid} GPKG MODEL_TRAIN_N")
        assigned_n = _global_integer(raw_assigned_n, f"{rid} GPKG N_ASSIGNED_VALID")
        require(biome in BIOMES and train_n >= 200 and assigned_n >= 0,
                f"{rid}: invalid global biome or sample counts")
        saved = registry[rid]
        require(saved["REGION_ID"] == rid and saved["REGION_NAME"] == str(name)
                and saved["MODEL_LEVEL"] == level
                and _global_integer(saved["MODEL_BIOME"], f"{rid} registry MODEL_BIOME") == biome
                and _global_integer(saved["MODEL_TRAIN_N"], f"{rid} registry MODEL_TRAIN_N") == train_n
                and _global_integer(saved["N_ASSIGNED"], f"{rid} registry N_ASSIGNED") == assigned_n,
                f"{rid}: training registry does not match model_regions")
        code = int(rid.split("_")[1])
        regions[rid] = dict(REGION_ID=rid, REGION_NAME=str(name), MODEL_LEVEL=level,
                            BIOME_ID=biome, MODEL_TRAIN_N=train_n,
                            N_ASSIGNED_VALID=assigned_n, ROUTE_CODE=code, USED_MODEL=rid)
        models[code] = rid
        assigned_by_biome[biome] += assigned_n
        if level == "BIOME":
            shared.append(biome)
    require(sorted(shared) == list(range(1, 14)),
            "Expected exactly one shared BIOME model for each biome 1 ... 13")
    for rid, row in regions.items():
        expected_n = (assigned_by_biome[row["BIOME_ID"]] if row["MODEL_LEVEL"] == "BIOME"
                      else row["N_ASSIGNED_VALID"])
        require(row["MODEL_TRAIN_N"] == expected_n,
                f"{rid}: global training pool count differs from the original LOCAL/POOLED/BIOME assignment")
    log("[ROUTES] 155 global model regions, including 13 shared BIOME models; original route codes preserved")
    return regions, models


def check_models(a, regions, models):
    """Match the native model checks in the global trainer's map export."""
    require(set(regions) == set(REGION_IDS)
            and models == {int(rid.split("_")[1]): rid for rid in REGION_IDS},
            "Global model routes must contain the complete original 155-region mapping")
    config_path = a.models / "run_config.json"
    config = read_json(config_path)
    require(isinstance(config, dict) and config.get("version") in TRAINING_VERSIONS,
            f"Unsupported global training configuration in {config_path}")
    candidate_features = _global_feature_names(config.get("features"), "run_config.json")
    region_identity = config.get("region_map")
    require(isinstance(region_identity, list) and len(region_identity) == 3
            and region_identity[-1] == file_id(a.regions, True)[-1],
            "The region GPKG differs from the global training run")
    # Hash the complete original config. Its historical input paths are provenance,
    # not a requirement to keep the training CSV installed on a mapping machine.
    signature = digest(config)
    specs, files = {}, []
    required = {"signature", "REGION_ID", "REGION_NAME", "MODEL_LEVEL", "MODEL_BIOME",
                "training_samples", "N_ASSIGNED", "n_estimators", "features", "model_sha256"}
    for code, rid in sorted(models.items()):
        meta, path = (a.models / rid / name for name in ("model_info.json", "model.json"))
        meta_identity, model_identity = file_id(meta, True), file_id(path, True)
        info = read_json(meta)
        require(isinstance(info, dict) and required.issubset(info),
                f"{rid}: incomplete global model_info.json")
        row = regions[rid]
        require(info["signature"] == signature and info["REGION_ID"] == rid
                and isinstance(info["REGION_NAME"], str)
                and norm(info["REGION_NAME"]) == norm(row["REGION_NAME"])
                and info["MODEL_LEVEL"] == row["MODEL_LEVEL"]
                and _global_integer(info["MODEL_BIOME"], f"{rid} model MODEL_BIOME") == row["BIOME_ID"]
                and _global_integer(info["training_samples"], f"{rid} model training_samples") == row["MODEL_TRAIN_N"]
                and _global_integer(info["N_ASSIGNED"], f"{rid} model N_ASSIGNED") == row["N_ASSIGNED_VALID"]
                and info["model_sha256"] == model_identity[-1],
                f"{rid}: inconsistent global model, registry or run metadata")
        fs = _global_feature_names(info["features"], rid)
        require(set(fs).issubset(candidate_features),
                f"{rid}: selected predictors are absent from run_config.json")
        booster = load_booster(path, fs, a.threads)
        require(booster.num_boosted_rounds() == _global_integer(info["n_estimators"], f"{rid} n_estimators"),
                f"{rid}: tree count differs from model_info.json")
        test_x = np.ones((1, len(fs)), dtype="float32")
        test = booster.predict(xgb.DMatrix(test_x, feature_names=fs, nthread=a.threads))
        require(test.shape == (1,) and np.isfinite(test[0]), f"{rid}: wrong scalar AGE model")
        direct = booster.inplace_predict(test_x, validate_features=False)
        require(direct.shape == test.shape and np.allclose(test, direct, rtol=1e-6, atol=1e-5),
                f"{rid}: inconsistent prediction APIs")
        specs[code] = (rid, fs)
        files.extend([meta_identity, model_identity])
        log(f"[MODEL] route={code:03d} {rid} level={row['MODEL_LEVEL']} "
            f"train={row['MODEL_TRAIN_N']} features={','.join(fs)}")
        if "AGB" not in fs:
            log(f"[WARN] {rid}: AGB used as support only (not selected in RFECV)")
    return specs, files, signature


def load_booster(path, features, threads):
    booster = xgb.Booster(params={"nthread": threads}, model_file=str(path))
    booster.set_param({"nthread": threads, "device": "cpu"})
    require(booster.feature_names == features and booster.num_features() == len(features),
            f"Feature names/order differ between model and model_info: {path}")
    return booster





def polygon_parts(g):
    if g.is_empty:
        return
    if g.geom_type == "Polygon":
        yield g
    elif g.geom_type in ("MultiPolygon", "GeometryCollection"):
        for child in g.geoms:
            yield from polygon_parts(child)


def decode(blob):
    require(blob and len(blob) > 8 and blob[:3] == b"GP\x00", "Invalid GeoPackage geometry header")
    flags = blob[3]
    env = (flags >> 1) & 7
    srs = int.from_bytes(blob[4:8], "little" if flags & 1 else "big", signed=True)
    require(env <= 4 and not (flags & 0x30) and srs == 4326, "Invalid, empty or non-WGS84 geometry")
    return sh.force_2d(sh.from_wkb(blob[8 + (0, 32, 48, 48, 64)[env]:]))


class Geography:
    """Read geometry once in the parent and send only intersecting parts to workers."""
    def __init__(self, a, regions):
        parts, labels, self.repairs = [], [], []
        with closing(connect_map(a)) as db:
            for rid, blob in db.execute(f'SELECT REGION_ID, "{a.geom}" FROM "{a.layer}" ORDER BY REGION_ID'):
                if rid not in regions:
                    continue
                g = decode(blob)
                if g.geom_type == "MultiPolygon":
                    pieces = sh.get_parts(g)
                else:
                    pieces = np.asarray(list(polygon_parts(g)), dtype=object)
                require(len(pieces) > 0, f"{rid}: missing polygon geometry")
                # Validate each disconnected surface separately. Rasterization unions
                # all parts with the same label, including mutual overlaps.
                bad = np.flatnonzero(~sh.is_valid(pieces))
                clean = list(pieces) if not len(bad) else list(pieces[sh.is_valid(pieces)])
                for i in bad:
                    note = [rid, int(i), sh.is_valid_reason(pieces[i])]
                    self.repairs.append(note)
                    log(f"[GEOMETRY] In-memory make_valid: {note}")
                    repaired = list(polygon_parts(sh.make_valid(pieces[i])))
                    require(repaired and all(p.is_valid for p in repaired), f"{rid}: geometry repair failed")
                    clean.extend(repaired)
                parts.extend(clean)
                labels.extend([regions[rid]["ROUTE_CODE"]] * len(clean))
        self.tree = sh.STRtree(parts)
        self.labels = np.array(labels, dtype="uint8")
        log(f"[GEOMETRY] {len(parts):,} polygon parts, {len(self.repairs)} in-memory repairs")

    def packet(self, win, master):
        left, bottom, right, top = bounds(win, master)
        ids = self.tree.query(sh.box(left, bottom, right, top))
        if not len(ids):
            return {}
        # A two-cell buffer keeps clipping edges outside the target grid.
        dx, dy = master.a * 2, -master.e * 2
        geoms = sh.clip_by_rect(self.tree.geometries[ids], left - dx, bottom - dy, right + dx, top + dy)
        ok = ~sh.is_empty(geoms)
        data = sh.to_wkb(geoms[ok])
        codes = self.labels[ids[ok]]
        return {int(b): data[codes == b].tolist() for b in np.unique(codes)}



def burn(packet, win, master):
    """Same-route overlaps are harmless. Conflicting routes become 255."""
    dims = int(win.height), int(win.width)
    shapes = []
    for code in sorted(packet):
        for geom in sh.from_wkb(packet[code]):
            if geom.is_empty:
                continue
            if not geom.is_valid:
                geom = sh.make_valid(geom)
            shapes.extend((p, code) for p in polygon_parts(geom) if not p.is_empty)
    if not shapes:
        return np.zeros(dims, dtype="uint8")
    kw = dict(out_shape=dims, transform=transform(win, master), all_touched=False,
              fill=0, dtype="uint8", skip_invalid=False)
    label = rasterize(shapes, **kw)
    if shapes[0][1] != shapes[-1][1]:
        low = rasterize(shapes[::-1], **kw)
        label[label != low] = 255
    return label


def find_named_raster(folder, name):
    if not folder or not folder.is_dir():
        return None
    matches = [p for p in folder.iterdir()
               if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
               and p.stem.casefold() == name.casefold()]
    require(len(matches) <= 1, f"Ambiguous source for {name} in {folder}. Specify --raster-map.")
    return matches[0] if matches else None


def find_sources(a, specs):
    extra = read_json(a.raster_map) if a.raster_map else {}
    require(isinstance(extra, dict) and "AGB" not in extra,
            "Use a JSON feature-to-path map. Set AGB separately via --agb.")
    names = sorted({f for b in specs for f in specs[b][1]} - {"AGB"})

    def mapped_path(name):
        value = extra[name]
        require(isinstance(value, str) and value.strip(), f"Invalid raster path for {name} in {a.raster_map}")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = a.raster_map.parent / path
        return path.resolve()

    files = {}
    for name in names:
        use_recorded = name in extra and (a.raster_map_explicit or name not in TERRAIN_VPD_FEATURES)
        if name == "VPD" and getattr(a, "vpd_raster", None):
            path = a.vpd_raster.expanduser().resolve()
            if use_recorded:
                require(path == mapped_path(name),
                        "Conflicting VPD paths in --vpd-raster and explicit --raster-map.")
        elif use_recorded:
            path = mapped_path(name)
        elif name in TERRAIN_VPD_FEATURES:
            path = find_named_raster(a.rasters, name)
        elif name in BIOCLIMATE_FILES:
            path = a.bio_dir / BIOCLIMATE_FILES[name]
        elif name in SOIL_FILES:
            path = a.soil_dir / SOIL_FILES[name]
        elif name == "ESA_LC" and a.lc_raster.is_file():
            path = a.lc_raster
        else:
            path = find_named_raster(a.rasters, name) or find_named_raster(a.bio_dir, name)
        if not path or not path.is_file():
            expected = path or a.rasters / f"{name}.tif"
            raise FileNotFoundError(f"No raster for {name}: {expected}. Check its directory or --raster-map.")
        files[name] = path.resolve()
    require(len(set(files.values())) == len(files), "Two model features use the same file. Check --raster-map.")
    return files


def raster_ids(ds, p):
    return [file_id(f) for f in sorted(set(ds.files + [str(p)])) if Path(f).is_file()]


def check_grid(ds, name):
    t = ds.transform
    require(ds.crs and ds.crs.to_epsg() == 4326 and ds.count == 1 and
            t.a > 0 and t.e < 0 and t.b == 0 and t.d == 0, f"{name}: require single-band north-up EPSG:4326")
    require(np.isfinite([ds.scales[0], ds.offsets[0]]).all() and ds.scales[0] != 0, f"Bad scale or offset: {name}")


def check_predictor_grid(ds, name):
    """Predictors may use projected/rotated grids; never guess missing metadata."""
    require(ds.count == 1,
            f"{name}: expected one predictor band, found {ds.count}. "
            f"Use the intended single-band predictor: {ds.name}")
    require(ds.crs is not None,
            f"{name}: missing CRS in {ds.name}. Restore the verified source CRS; "
            "do not assign EPSG:4326 to projected coordinates.")
    t = ds.transform
    require(ds.width > 0 and ds.height > 0 and
            np.isfinite(tuple(t)[:6]).all() and not t.is_degenerate,
            f"{name}: invalid or non-invertible affine grid: {t}; {ds.name}")
    require(np.isfinite(tuple(~t)[:6]).all(), f"{name}: nonfinite inverse affine: {ds.name}")
    require(np.isfinite([ds.scales[0], ds.offsets[0]]).all() and ds.scales[0] != 0,
            f"Bad scale or offset: {name}")


def wgs84_north_up(ds):
    t = ds.transform
    return (ds.crs == WGS84 and t.a > 0 and t.e < 0 and t.b == 0 and t.d == 0)


def predictor_overlap(ds, sources):
    """Conservative extent precheck. None means transformation is inconclusive."""
    raw_left, raw_bottom, raw_right, raw_top = ds.bounds
    left, right = sorted((raw_left, raw_right))
    bottom, top = sorted((raw_bottom, raw_top))
    shifts = (0, 360) if ds.crs.is_geographic and left >= 0 and right > 180 else (0,)
    unknown = False
    for s in sources.values():
        bb = bounds(Window(s["x"], s["y"], s["w"], s["h"]), MASTER)
        if ds.crs != WGS84:
            # Transform AGB footprints to the source CRS. An IGH source's full
            # rectangular bounds can include invalid projection coordinates.
            try:
                bb = transform_bounds(WGS84, ds.crs, *bb, densify_pts=21)
            except Exception:
                unknown = True
                continue
        x0, y0, x1, y1 = bb
        if not np.isfinite(bb).all() or x0 >= x1 or y0 >= y1:
            unknown = True
            continue
        if top > y0 and bottom < y1 and any(left < x1 + d and right > x0 + d for d in shifts):
            return True
    return None if unknown else False


def lattice(ds, name):
    check_grid(ds, name)
    x = round((ds.bounds.left + 180) * 4000)
    y = round((90 - ds.bounds.top) * 4000)
    require(0 <= x < x + ds.width <= 1440000 and 0 <= y < y + ds.height <= 720000,
            f"Outside world grid: {name}")
    w = Window(x, y, ds.width, ds.height)
    err = max(abs(a - b) for a, b in zip(bounds(w, MASTER), ds.bounds))
    require(err < 1e-8 and abs(ds.transform.a - STEP) < 1e-12 and
            abs(ds.transform.e + STEP) < 1e-12, f"Wrong resolution or shifted 30 m grid: {name}")
    return x, y


def source_location(name):
    if "AGB_ONLY" in name:
        y, x = map(int, re.findall(r"[RC](\d{2})", name))
        return x * 40000, y * 40000
    _, lat, lon = name.split("_")
    left = int(lon[:-1]) * (-1 if lon[-1] == "W" else 1)
    top = int(lat[:-1]) * (-1 if lat[-1] == "S" else 1)
    return (left + 180) * 4000, (90 - top) * 4000


def inventory(a):
    root, state = a.agb, a.agb / ".state"
    require(root.is_dir(), f"Missing AGB directory: {root}")
    invfile = root / "source_inventory.csv"
    managed = not a.standalone_agb
    expected, pending, sources, locations, runs = {}, [], {}, set(), set()
    if managed:
        require((state / "run.json").is_file() and invfile.is_file(),
                "Expected V3 .state/run.json and source_inventory.csv. For finalized TIFF copies only, use --standalone-agb.")
        meta = read_json(state / "run.json")
        run = meta["run"]
        with invfile.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                require(r["run"] == run and r["tile"] not in expected, "Mixed/duplicate AGB inventory")
                expected[r["tile"]] = int(r["valid"])
        expected = {k: v for k, v in expected.items() if v}
        require(expected, "No valid source tiles in inventory")
        runs.add(run)
    else:
        require(not (state / "run.json").exists(), "A V3 producer state exists. Omit --standalone-agb to respect its commits.")
        log("[WARN] Standalone mode: use frozen files. Full upstream coverage is unknown.")
    files = sorted(root.glob("CCI_AGB_30m_2020_*.tif"))
    for p in files:
        match = AGB_NAME.fullmatch(p.name)
        if not match:
            log(f"[SKIP] Not a recognized final AGB filename: {p.name}")
            continue
        name = match[1]
        receipt = None
        if managed:
            require(name in expected, f"AGB file absent from this valid-cell inventory: {p.name}")
            done = state / f"{name}.done.json"
            if not done.exists():
                pending.append(name)
                continue
            rec = read_json(done)
            require(rec["tile"] == name and rec["run"] == run and rec["bytes"] == p.stat().st_size
                    and rec["coarse_valid"] == expected[name], f"Wrong V3 receipt, bytes or source count: {name}")
            receipt = file_id(done, True)
        with rio.open(p) as ds:
            x, y = lattice(ds, p)
            require(x % 40000 == 0 and y % 40000 == 0 and (x, y) == source_location(name)
                    and (x, y) not in locations, f"Bad or repeated AGB origin: {name}")
            require(ds.width <= 40000 and ds.height <= 40000 and
                    (not managed or ds.shape == (40000, 40000)), f"Unexpected tile dimensions for {name}")
            tags = ds.tags()
            require(tags.get("CALIBRATION_SCOPE") != "SINGLE_TILE_PILOT", "Do not mix locally calibrated pilot AGB into production")
            if managed:
                require(tags.get("RUN_ID") == run and ds.dtypes[0] == "float32" and ds.nodata == -9999
                        and ds.scales[0] == 1 and ds.offsets[0] == 0, f"Unexpected V3 AGB type, scale or run: {name}")
            else:
                runs.add(tags.get("RUN_ID", "untagged"))
            locations.add((x, y))
            src = dict(name=name, path=str(p), x=x, y=y, w=ds.width, h=ds.height,
                       files=raster_ids(ds, p), receipt=receipt,
                       expected_valid=int(rec["valid_pixels"]) if managed and "valid_pixels" in rec else None)
            src["sig"] = digest(src)
            sources[name] = src
    require(len(runs) <= 1, "Mixed AGB runs")
    require(sources, f"No committed AGB TIFFs found under {root}. Wait for the first finished V3 tile.")
    missing = sorted(set(expected) - set(sources))
    up = dict(managed=managed, run=next(iter(runs)), available=len(sources),
              expected=len(expected) if managed else None, pending_commit=pending, missing_at_start=missing,
              inventory_complete_at_start=(not missing if managed else None))
    log(f"[AGB] {len(sources)} usable tiles, expected={up['expected']}, not ready={len(missing)}")
    if missing:
        log("[AGB] Partial snapshot. Rerun after upstream completion to append the other tiles.")
    return sources, up


def auxiliary(a, paths, sources):
    ids = {}
    files = dict(paths)
    if a.forest_mask:
        files["FOREST_MASK"] = a.forest_mask
    for name, path in files.items():
        with rio.open(path) as ds:
            # Print before validation so CRS/count/affine failures are diagnosable.
            log(f"[AUX-META] {name} crs={ds.crs} bands={ds.count} "
                f"shape={ds.height}x{ds.width} transform={tuple(ds.transform)[:6]} "
                f"nodata={ds.nodata} path={path}")
            if name == "FOREST_MASK":
                lattice(ds, name)
                require(ds.scales[0] == 1 and ds.offsets[0] == 0, "Mask values must be 0/1 without scaling")
            else:
                check_predictor_grid(ds, name)
            overlap = predictor_overlap(ds, sources)
            require(overlap is not False, f"No AGB overlap for {name}: {path}")
            if overlap is None:
                log(f"[AUX] {name}: extent transform inconclusive; coverage will be checked "
                    "at each pixel in the native source CRS.")
            ids[name] = raster_ids(ds, path)
            method = "direct_wgs84" if wgs84_north_up(ds) else "transform_to_native_crs"
            log(f"[AUX] {name} sampling={method} resolution={ds.res} "
                f"nodata={ds.nodata} scale={ds.scales[0]} offset={ds.offsets[0]} {path}")
    if not a.forest_mask:
        log("[WARN] Positive AGB is a support proxy. No independent 2020 forest mask was supplied.")
    return ids

def unchanged(ids):
    for entry in ids:
        require(file_id(entry[0]) == entry[:3], f"Input changed during processing: {entry[0]}")


def read_scaled(ds, win):
    z = ds.read(1, window=win, masked=True).astype("float32").filled(np.nan)
    z *= float(ds.scales[0])
    z += float(ds.offsets[0])
    z[~np.isfinite(z)] = np.nan
    return z


def _sample_wgs84_north_up(ds, x, y):
    """Read each auxiliary grid at most twice per block, even with multiple models."""
    t = ds.transform
    if ds.bounds.left >= 0 and ds.bounds.right > 180:
        x = np.mod(x, 360.)
    cols = np.floor((x - t.c) / t.a).astype(np.int64)
    rows = np.floor((y - t.f) / t.e).astype(np.int64)
    good_y = np.flatnonzero((rows >= 0) & (rows < ds.height))
    good_x = np.flatnonzero((cols >= 0) & (cols < ds.width))
    out = np.full((len(y), len(x)), np.nan, dtype="float32")
    if not good_x.size or not good_y.size:
        return out
    rr = rows[good_y]
    y0, y1 = int(rr.min()), int(rr.max()) + 1
    for ix in np.split(good_x, np.flatnonzero(np.diff(cols[good_x]) < 0) + 1):
        cc = cols[ix]
        x0, x1 = int(cc.min()), int(cc.max()) + 1
        require((x1 - x0) * (y1 - y0) <= 50000000, f"Reduce --block-size for {ds.name}")
        raw = read_scaled(ds, Window(x0, y0, x1 - x0, y1 - y0))
        out[np.ix_(good_y, ix)] = raw[np.ix_(rr - y0, cc - x0)]
    return out


def _native_coordinates(ds, x, y, coordinate_cache):
    """The optional cache belongs to one target block, shared across predictors."""
    key = ds.crs.to_wkt()
    if coordinate_cache is not None and key in coordinate_cache:
        return coordinate_cache[key]
    shape = (len(y), len(x))
    if ds.crs == WGS84:
        px, py = np.broadcast_arrays(np.asarray(x)[None, :], np.asarray(y)[:, None])
    else:
        longitude = np.tile(np.asarray(x, dtype="float64"), len(y))
        latitude = np.repeat(np.asarray(y, dtype="float64"), len(x))
        px = np.empty(longitude.size, dtype="float64")
        py = np.empty(latitude.size, dtype="float64")
        for start in range(0, longitude.size, TRANSFORM_BATCH):
            end = min(start + TRANSFORM_BATCH, longitude.size)
            try:
                tx, ty = transform_coordinates(WGS84, ds.crs,
                                               longitude[start:end], latitude[start:end])
            except Exception as exc:
                raise ValueError(f"Cannot transform WGS84 pixel centers to the CRS of {ds.name}: {exc}") from exc
            px[start:end], py[start:end] = tx, ty
        px, py = px.reshape(shape), py.reshape(shape)
    if coordinate_cache is not None:
        coordinate_cache[key] = (px, py)
    return px, py


def _read_native_cells(ds, rows, cols):
    """Read source cells in bounded windows, including across IGH interruptions."""
    values = np.empty(len(rows), dtype="float32")
    if not len(rows):
        return values

    def fill(indices):
        rr, cc = rows[indices], cols[indices]
        row0, row1 = int(rr.min()), int(rr.max()) + 1
        col0, col1 = int(cc.min()), int(cc.max()) + 1
        require((row1 - row0) * (col1 - col0) <= NATIVE_READ_LIMIT,
                f"Native read window exceeds memory limit: {ds.name}")
        raw = read_scaled(ds, Window(col0, row0, col1 - col0, row1 - row0))
        values[indices] = raw[rr - row0, cc - col0]

    area = (int(rows.max()) - int(rows.min()) + 1) * (int(cols.max()) - int(cols.min()) + 1)
    if area <= NATIVE_READ_LIMIT:
        fill(slice(None))
    else:
        # Adjacent target pixels can lie on different lobes of an interrupted
        # projection. Group by source grid blocks instead of reading the gap.
        blocks_across = (ds.width + NATIVE_READ_BLOCK - 1) // NATIVE_READ_BLOCK
        block_ids = (rows // NATIVE_READ_BLOCK) * blocks_across + cols // NATIVE_READ_BLOCK
        order = np.argsort(block_ids, kind="stable")
        cuts = np.flatnonzero(np.diff(block_ids[order])) + 1
        for indices in np.split(order, cuts):
            fill(indices)
    return values


def sample_grid(ds, x, y, coordinate_cache=None):
    """Read the original source cell containing each WGS84 target pixel center."""
    if wgs84_north_up(ds):
        return _sample_wgs84_north_up(ds, x, y)
    out = np.full((len(y), len(x)), np.nan, dtype="float32")
    if not out.size:
        return out
    px, py = _native_coordinates(ds, x, y, coordinate_cache)
    if ds.crs.is_geographic and ds.bounds.left >= 0 and ds.bounds.right > 180:
        px = np.mod(px, 360.)
    inverse = ~ds.transform
    with np.errstate(invalid="ignore", over="ignore"):
        cols = inverse.a * px + inverse.b * py + inverse.c
        rows = inverse.d * px + inverse.e * py + inverse.f
    good = (np.isfinite(cols) & np.isfinite(rows) &
            (cols >= 0) & (cols < ds.width) & (rows >= 0) & (rows < ds.height))
    positions = np.flatnonzero(good)
    if positions.size:
        # Test finite/range conditions before integer conversion.
        cc = np.floor(cols.ravel()[positions]).astype("int64")
        rr = np.floor(rows.ravel()[positions]).astype("int64")
        out.ravel()[positions] = _read_native_cells(ds, rr, cc)
    return out


def age_integer(v):
    require(v.ndim == 1 and np.isfinite(v).all(), "Nonfinite or non-scalar model output")
    return np.clip(np.floor(v.astype("float64") + 0.5), 1, 300).astype("uint16")


def reconcile(s):
    require(s["cells"] == s["invalid_agb"] + s["below_or_zero"] + s["positive_agb"], "AGB accounting error")
    require(s["positive_agb"] == sum(s[k] for k in ("mask_excluded", "outside_regions", "conflict", "eligible")),
            "Support accounting error")
    require(s["eligible"] == s["predicted"] + s["missing_excluded"], "Eligibility accounting error")
    require(s["predicted"] == sum(v for k, v in s.items() if k.startswith("used_REG_")), "Route accounting error")


class Runtime:
    def __init__(self, a, specs, paths):
        self.stack = ExitStack()
        self.a, self.specs = a, specs
        self.stack.enter_context(rio.Env(GDAL_CACHEMAX=a.cache_mb * 1024**2, GDAL_NUM_THREADS="1"))
        self.sources = {name: self.stack.enter_context(rio.open(p)) for name, p in paths.items()}
        self.mask = self.stack.enter_context(rio.open(a.forest_mask)) if a.forest_mask else None
        self.boosters = OrderedDict()
        self.agb = None
        self.stack.callback(self.close_agb)

    def close_agb(self):
        if self.agb is not None:
            self.agb.close()
            self.agb = None

    def open(self, src):
        if self.agb is None or self.agb.name != src["path"]:
            self.close_agb()
            self.agb = rio.open(src["path"])

    def model(self, code):
        rid, fs = self.specs[code]
        if code not in self.boosters:
            self.boosters[code] = load_booster(self.a.models / rid / "model.json", fs, self.a.threads)
            if len(self.boosters) > self.a.model_cache:
                self.boosters.popitem(last=False)
        self.boosters.move_to_end(code)
        return self.boosters[code]

    def predict(self, win, labels, stats):
        a = self.a
        agb = read_scaled(self.agb, win)
        finite = np.isfinite(agb)
        require(not np.any(finite & (agb < 0)), f"Unmasked negative biomass in {self.agb.name}. Check NoData.")
        ok = finite & (agb > a.agb_min)
        stats["cells"] += agb.size
        stats["invalid_agb"] += int((~finite).sum())
        stats["below_or_zero"] += int((finite & ~ok).sum())
        stats["positive_agb"] += int(ok.sum())
        out = np.zeros(agb.shape, "uint16")
        if not ok.any():
            return out
        t = self.agb.transform
        x = t.c + (win.col_off + np.arange(int(win.width), dtype="float64") + 0.5) * t.a
        y = t.f + (win.row_off + np.arange(int(win.height), dtype="float64") + 0.5) * t.e
        if self.mask:
            mask = sample_grid(self.mask, x, y)
            require(not np.any(np.isfinite(mask) & (mask != 0) & (mask != 1)), "Forest mask must be 0, 1 or NoData")
            stats["mask_excluded"] += int((ok & (mask != 1)).sum())
            ok &= mask == 1
        stats["outside_regions"] += int((ok & (labels == 0)).sum())
        stats["conflict"] += int((ok & (labels == 255)).sum())
        ok &= (labels != 0) & (labels != 255)
        if not ok.any():
            return out
        features = {"AGB": agb.ravel()}
        coordinate_cache = {}  # Discard after this block; reuse common soil CRS transforms.
        for raw in np.unique(labels[ok]):
            code = int(raw)
            rid, fs = self.specs[code]
            idx = np.flatnonzero(ok & (labels == raw))
            stats["eligible"] += len(idx)
            stats["eligible_" + rid] += len(idx)
            for name in fs:
                if name not in features:
                    features[name] = sample_grid(self.sources[name], x, y, coordinate_cache).ravel()
            for start in range(0, len(idx), a.batch_size):
                pos = idx[start:start + a.batch_size]
                arr = np.empty((len(pos), len(fs)), "float32")
                for j, name in enumerate(fs):
                    arr[:, j] = features[name][pos]
                present = np.isfinite(arr)
                nvalid = present.sum(axis=1)
                for j, n in enumerate((~present).sum(axis=0)):
                    if n:
                        stats["missing_" + fs[j]] += int(n)
                keep = nvalid > 0 if a.allow_partial else nvalid == len(fs)
                stats["missing_excluded"] += int((~keep).sum())
                stats["partial_used"] += int((keep & (nvalid < len(fs))).sum())
                if not keep.any():
                    continue
                if not keep.all():
                    arr, pos = arr[keep], pos[keep]
                # Model feature names and order were checked twice against model_info.json.
                v = self.model(code).inplace_predict(arr, missing=np.nan, validate_features=False)
                require(v.shape == (len(pos),), f"{rid}: wrong prediction shape")
                ages = age_integer(v)
                stats["raw_below_1"] += int((v < 1).sum())
                stats["raw_above_300"] += int((v > 300).sum())
                stats["predicted"] += len(pos)
                stats["used_" + rid] += len(pos)
                out.ravel()[pos] = ages
        return out


@contextmanager
def run_lock(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "mapping.lock").open("a+b") as fp:
        if os.name == "nt":
            import msvcrt
            if fp.tell() == 0:
                fp.write(b"0")
                fp.flush()
            fp.seek(0)
            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def atomic_csv(p, records):
    if not records:
        return
    tmp = p.with_suffix(".csv.tmp")
    keys = list(dict.fromkeys(k for r in records for k in r))
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(p)


def windows(w, h, size):
    for y in range(0, h, size):
        for x in range(0, w, size):
            yield Window(x, y, min(w - x, size), min(h - y, size))


def shifted(win, local):
    return Window(win.col_off + local.col_off, win.row_off + local.row_off, local.width, local.height)


def build_jobs(a, sources, geo):
    jobs = []
    for src in sources.values():
        for win in windows(src["w"], src["h"], a.tile_deg * 4000):
            x, y = src["x"] + win.col_off, src["y"] + win.row_off
            key = f'{src["name"]}_r{int(win.row_off):05d}_c{int(win.col_off):05d}'
            whole = Window(x, y, win.width, win.height)
            # Selected-region mapping: skip source tiles without any selected GPKG geometry.
            if geo.tree.query(sh.box(*bounds(whole, MASTER))).size:
                jobs.append((key, src, win, whole))
    return jobs


def paths_for(a, key):
    stem = a.output / "state" / key
    tif = a.output / "tiles" / f"{BASE}_{key}.tif"
    return tif, stem.with_suffix(".json"), stem.with_suffix(".pending.json"), stem.with_suffix(".partial.tif")


def ensure_space(a):
    # Reserve worst-case temporary output per active worker, in addition to the user reserve.
    scratch = 2.2 * (4000 * a.tile_deg) ** 2 * a.workers
    free = shutil.disk_usage(a.output).free
    require(free > a.min_free_gib * 1024**3 + scratch,
            f"Low output space: {free / 1024**3:.2f} GiB. Free space and rerun. Completed tiles are retained.")


def job_sig(a, job):
    key, src, _, whole = job
    return digest([a.sig, src["sig"], key, list(whole.flatten())])


def verify_tile(p, whole, signature, hist, deep):
    with rio.open(p) as ds:
        require(ds.count == 1 and ds.dtypes[0] == "uint16" and ds.nodata == 0 and
                ds.crs.to_epsg() == 4326 and ds.width == whole.width and ds.height == whole.height and
                ds.transform.almost_equals(transform(whole, MASTER), precision=1e-10) and
                ds.tags().get("AGE_SIG") == signature, f"Incompatible output: {p}")
        if deep:
            observed = np.zeros(301, dtype="int64")
            for w in windows(ds.width, ds.height, 1024):
                z = ds.read(1, window=w)
                require(z.max() <= 300, f"Age exceeds 300: {p}")
                observed += np.bincount(z.ravel(), minlength=301)
            require(np.array_equal(observed, hist), f"Output histogram mismatch: {p}")


def saved(a, job, deep=False):
    key, src, win, whole = job
    p, done, pending, tmp = paths_for(a, key)
    if not done.exists() and not pending.exists():
        require(not p.exists(), f"Output without a commit record: {p}. Inspect before continuing.")
        return None
    recovering = not done.exists()
    rec = read_json(pending if recovering else done)
    require(rec["signature"] == job_sig(a, job) and rec["key"] == key,
            f"Different AGB tile or configuration for {key}. Use a fresh output directory.")
    stats = Counter(rec["counts"])
    reconcile(stats)
    require(sum(rec["hist"]) == whole.width * whole.height == stats["cells"]
            and sum(rec["hist"][1:]) == stats["predicted"], f"Corrupt counts: {key}")
    if stats["predicted"]:
        if recovering and not p.exists() and tmp.exists():
            require(file_id(tmp, True)[-1] == rec["sha256"], f"Interrupted TIFF is damaged: {tmp}")
            tmp.replace(p)
        require(p.is_file() and p.stat().st_size == rec["bytes"], f"Missing or incomplete result: {p}")
        if deep or recovering or p.stat().st_mtime_ns != rec["mtime_ns"]:
            require(file_id(p, True)[-1] == rec["sha256"], f"Output hash mismatch: {p}")
            verify_tile(p, whole, rec["signature"], rec["hist"], True)
    else:
        require(not p.exists(), f"Unexpected nonempty result: {p}")
    if recovering:
        pending.replace(done)
    return rec


def init_worker(a, specs, paths):
    global RUNTIME
    RUNTIME = Runtime(a, specs, paths)
    Finalize(None, RUNTIME.stack.close, exitpriority=10)


def run_tile(payload):
    job, packet = payload
    key, src, win, whole = job
    rt = RUNTIME
    a = rt.a
    p, done, pending, tmp = paths_for(a, key)
    require(not any(f.exists() for f in (p, done, pending)), f"Unexpected existing commit: {key}")
    ensure_space(a)
    unchanged(src["files"])
    rt.open(src)
    signature = job_sig(a, job)
    counts, hist = Counter(), np.zeros(301, "int64")
    labels = burn(packet, whole, MASTER)
    grid = transform(win, rt.agb.transform)
    require(grid.almost_equals(transform(whole, MASTER), precision=1e-10), f"Misaligned source: {key}")
    with rio.open(tmp, "w", driver="GTiff", width=win.width, height=win.height,
                  count=1, dtype="uint16", nodata=NODATA, crs="EPSG:4326", transform=grid,
                  compress="DEFLATE", predictor=2, zlevel=4, tiled=True, blockxsize=512,
                  blockysize=512, bigtiff="IF_SAFER", sparse_ok=False, num_threads="1") as ds:
        ds.set_band_description(1, "Predicted_forest_age_2020_years")
        ds.set_band_unit(1, "years")
        ds.update_tags(AGE_SIG=signature, MODEL_ROUTE=MODE, AGE_YEAR="2020", ROUNDING="half_up_clamp_1_300",
                       AGB_SOURCE=Path(src["path"]).name, AGB_UNITS="Mg/ha", TRAIN_SIG=a.training_sig,
                       MASK="binary_and_AGB" if a.forest_mask else "AGB_support", PRODUCT="initial_model_prediction")
        for local in windows(win.width, win.height, a.block_size):
            sub = labels[local.toslices()]
            ages = rt.predict(shifted(win, local), sub, counts)
            hist += np.bincount(ages.ravel(), minlength=301)
            if np.any(ages):
                ds.write(ages, 1, window=local)
    unchanged(src["files"])
    reconcile(counts)
    require(hist.sum() == win.width * win.height == counts["cells"] and hist[1:].sum() == counts["predicted"],
            f"Prediction or histogram mismatch for {key}")
    rec = dict(key=key, signature=signature, counts=dict(counts), hist=hist.tolist(), bytes=0,
               source=src["name"], grid=list(whole.flatten()))
    if counts["predicted"]:
        verify_tile(tmp, whole, signature, hist, True)
        _, size, mtime, sha = file_id(tmp, True)
        rec.update(bytes=size, mtime_ns=mtime, sha256=sha)
        write_json(pending, rec)
        tmp.replace(p)
        pending.replace(done)
    else:
        tmp.unlink()
        write_json(done, rec)
    return rec


def results(a, specs, paths, geo, todo):
    if not todo:
        return
    n = min(len(todo), a.workers)
    if n == 1:
        init_worker(a, specs, paths)
        try:
            for job in todo:
                yield run_tile((job, geo.packet(job[3], MASTER)))
        finally:
            RUNTIME.stack.close()
        return
    pool = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"),
                               initializer=init_worker, initargs=(a, specs, paths))
    active = {}
    i = 0
    try:
        while active or i < len(todo):
            while i < len(todo) and len(active) < n + 1:
                job = todo[i]
                active[pool.submit(run_tile, (job, geo.packet(job[3], MASTER)))] = job[0]
                i += 1
            done, _ = wait(active, timeout=60, return_when=FIRST_COMPLETED)
            if not done:
                log(f"[BUSY] {len(active)} outstanding jobs. Free disk: {shutil.disk_usage(a.output).free / 1024**3:.1f} GiB.")
            for fut in done:
                key = active.pop(fut)
                try:
                    yield fut.result()
                except Exception as e:
                    raise RuntimeError(f"Failed at {key}: {e}") from e
    finally:
        for fut in active:
            fut.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def build_vrt(a, records):
    # The world lattice is a view. No global age array or resampling is needed.
    out = a.output / f"{BASE}_available.vrt"
    rows = [r for r in records if r["counts"].get("predicted", 0)]
    if not rows:
        return None
    root = ET.Element("VRTDataset", rasterXSize="1440000", rasterYSize="720000")
    ET.SubElement(root, "SRS", dataAxisToSRSAxisMapping="2,1").text = rio.crs.CRS.from_epsg(4326).to_wkt()
    ET.SubElement(root, "GeoTransform").text = "-180,0.00025,0,90,0,-0.00025"
    band = ET.SubElement(root, "VRTRasterBand", dataType="UInt16", band="1")
    ET.SubElement(band, "Description").text = "Predicted_forest_age_2020_years"
    ET.SubElement(band, "NoDataValue").text = "0"
    ET.SubElement(band, "UnitType").text = "years"
    for r in rows:
        x, y, w, h = map(int, r["grid"])
        item = ET.SubElement(band, "SimpleSource")
        path = paths_for(a, r["key"])[0].relative_to(a.output).as_posix()
        ET.SubElement(item, "SourceFilename", relativeToVRT="1").text = path
        ET.SubElement(item, "SourceBand").text = "1"
        ET.SubElement(item, "SrcRect", xOff="0", yOff="0", xSize=str(w), ySize=str(h))
        ET.SubElement(item, "DstRect", xOff=str(x), yOff=str(y), xSize=str(w), ySize=str(h))
    tmp = out.with_suffix(".new.vrt")
    ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True)
    with rio.open(tmp) as ds:
        require(ds.count == 1 and ds.dtypes[0] == "uint16" and ds.transform == MASTER and ds.nodata == 0,
                "Invalid VRT metadata")
        for r in (rows[0], rows[-1]):
            x, y, w, h = map(int, r["grid"])
            with rio.open(paths_for(a, r["key"])[0]) as source:
                test = Window(0, 0, min(w, 256), min(h, 256))
                require(np.array_equal(ds.read(1, window=shifted(Window(x, y, w, h), test)), source.read(1, window=test)),
                        "VRT placement differs from TIFF")
    tmp.replace(out)
    return out.name


def report(a, jobs, records, sources, up, specs):
    rows = sorted(records.values(), key=lambda r: r["key"])
    agg, area = Counter(), Counter()
    seen = Counter()
    hist = np.zeros(301, "int64")
    for r in rows:
        agg.update(r["counts"])
        hist += r["hist"]
        area[r["source"]] += r["counts"]["cells"]
        seen[r["source"]] += r["counts"]["cells"] - r["counts"]["invalid_agb"]
    reconcile(agg)
    for k, s in sources.items():
        if area[k] == s["w"] * s["h"] and s["expected_valid"] is not None:
            require(seen[k] == s["expected_valid"], f"Decoded AGB support differs from V3 valid_pixels: {k}")
    require(sum(hist[1:]) == agg["predicted"], "Output count differs from model count")
    complete = len(records) == len(jobs)
    vrt = build_vrt(a, rows)
    for k in ("cells", "invalid_agb", "below_or_zero", "positive_agb", "outside_regions", "mask_excluded",
              "conflict", "eligible", "missing_excluded", "partial_used", "raw_below_1", "raw_above_300", "predicted"):
        agg.setdefault(k, 0)
    out = dict(signature=a.sig, mode=MODE, upstream=up, chunks_planned=len(jobs), chunks_done=len(rows),
               complete_for_snapshot=complete, complete_for_v3_inventory=complete and up["inventory_complete_at_start"],
               nonempty_tiffs=sum(r["bytes"] > 0 for r in rows), tif_gib=sum(r["bytes"] for r in rows) / 1024**3,
               vrt=vrt, pixels=dict(agg), predicted_cells=int(hist[1:].sum()),
               support_fraction=agg["predicted"]/agg["positive_agb"] if agg["positive_agb"] else None,
               product="Initial model age, years, UInt16, 1..300, NoData=0",
               coverage_note="Computational completeness refers to current sources. Inspect positive-AGB exclusions and the forest definition.")
    atomic_csv(a.output / "age_histogram.csv", [dict(age_years=i, cells=int(hist[i])) for i in range(1, 301)])
    atomic_csv(a.output / "model_coverage.csv", [
        dict(route=k, model=rid, uses_agb=int("AGB" in fs), eligible=agg["eligible_" + rid],
             predicted=agg["used_" + rid], missing_excluded=agg["eligible_" + rid] - agg["used_" + rid])
        for k, (rid, fs) in specs.items()])
    atomic_csv(a.output / "tiles.csv", [
        dict(chunk=r["key"], source=r["source"], bytes=r["bytes"],
             **{k: r["counts"].get(k, 0) for k in ("cells", "invalid_agb", "below_or_zero", "positive_agb",
                "mask_excluded", "outside_regions", "conflict", "eligible", "missing_excluded",
                "partial_used", "predicted", "raw_below_1", "raw_above_300")}) for r in rows])
    write_json(a.output / "summary.json", out)
    log(f"[SUMMARY] {len(rows)}/{len(jobs)} chunks; predicted={agg['predicted']:,}, "
        f"outside={agg['outside_regions']:,}, conflict={agg['conflict']:,}, excluded_missing={agg['missing_excluded']:,}; "
        f"V3 inventory complete={out['complete_for_v3_inventory']}")
    if vrt:
        log(f"[VIEW] {a.output / vrt}")
    if not agg["predicted"]:
        log("[WARN] No predicted pixels in the completed chunks. No mosaic was created.")


def mapping(a, specs, paths, geo, regions, manifest, sources, up):
    jobs = build_jobs(a, sources, geo)
    require(jobs, "No AGB source tile overlaps the deployed model regions")
    log(f"[JOBS] {len(jobs)} source chunks intersect deployed region footprints")
    require(len(jobs) == len({j[0] for j in jobs}), "Duplicate output tile ID")
    with run_lock(a.output):
        folders = [a.output / "tiles", a.output / "state"]
        for folder in folders:
            folder.mkdir(exist_ok=True)
        record = a.output / "manifest.json"
        if record.exists():
            old = read_json(record)
            require(old["signature"] == a.sig, "Model, geography, environment, output policy or AGB run changed. Use a new --output.")
            for key, stamp in old["sources"].items():
                require(key in sources and sources[key]["sig"] == stamp["sig"],
                        f"Previously registered AGB changed or disappeared: {key}. Use a separate output directory.")
        else:
            require(not a.verify_only and not any(any(f.iterdir()) for f in folders), "Missing manifest or untracked results")
        if not a.verify_only:
            write_json(record, dict(signature=a.sig, inputs=manifest, sources=sources,
                       geometry_repairs=geo.repairs, source_snapshot=up))
            atomic_csv(a.output / "routes.csv", [
                dict(**r, FEATURES="|".join(specs[r["ROUTE_CODE"]][1]),
                     USES_AGB=int("AGB" in specs[r["ROUTE_CODE"]][1])) for r in regions.values()])
            atomic_csv(a.output / "agb_inventory.csv", [
                dict(tile=s["name"], path=s["path"], signature=s["sig"], width=s["w"], height=s["h"])
                for s in sources.values()])
        records, todo = {}, []
        for job in jobs:
            rec = saved(a, job, deep=a.verify_only)
            if rec is None:
                todo.append(job)
            else:
                records[job[0]] = rec
        log(f"[RESUME] {len(records)}/{len(jobs)} valid commits; {len(todo)} remaining")
        if a.verify_only:
            report(a, jobs, records, sources, up, specs)
            log(f"[VERIFY] Full hashes and frequencies checked on {len(records)} commits. Unprocessed chunks: {len(todo)}.")
            return
        if a.max_tiles:
            todo = todo[:a.max_tiles]
        if todo:
            ensure_space(a)
        started = time.monotonic()
        if todo:
            write_json(a.output / "progress.json", dict(signature=a.sig, done=len(records), planned=len(jobs), state="running"))
        for i, rec in enumerate(results(a, specs, paths, geo, todo), 1):
            records[rec["key"]] = rec
            if i == 1 or i % a.progress_every == 0 or i == len(todo):
                elapsed = time.monotonic() - started
                log(f"[MAP] {len(records)}/{len(jobs)} {rec['key']} predicted={rec['counts'].get('predicted',0):,} "
                    f"elapsed={elapsed/60:.1f} min; disk={shutil.disk_usage(a.output).free/1024**3:.1f} GiB")
                write_json(a.output / "progress.json", dict(signature=a.sig, done=len(records), planned=len(jobs),
                           last_chunk=rec["key"], elapsed_seconds=elapsed, state="running"))
        for src in sources.values():
            unchanged(src["files"])
        unchanged(manifest["models"] + manifest["training_files"] + [manifest["regions"]])
        if manifest["raster_map"] is not None:
            unchanged([manifest["raster_map"]])
        for ids in manifest["rasters"].values():
            unchanged(ids)
        report(a, jobs, records, sources, up, specs)
        status = "snapshot_finished" if len(records) == len(jobs) else "batch_limit"
        write_json(a.output / "progress.json", dict(signature=a.sig, done=len(records), planned=len(jobs), state=status))
        if up["missing_at_start"] or len(records) < len(jobs):
            log("[PARTIAL] Rerun without --max-tiles after AGB generation finishes. Completed tiles are reused.")


def probe(a, specs, paths, geo, sources):
    rt = Runtime(a, specs, paths)
    best = None
    try:
        for s in sources.values():
            rt.open(s)
            if a.probe_lon is not None:
                row, col = rt.agb.index(a.probe_lon, a.probe_lat)
                if not (0 <= col < s["w"] and 0 <= row < s["h"]):
                    continue
                centers = [(col, row)]
            else:
                centers = [(int(s["w"]*x), int(s["h"]*y)) for x,y in
                           ((.5,.5),(.25,.25),(.75,.75),(.75,.25),(.25,.75))]
            for col, row in centers:
                w, h = min(a.probe_size, s["w"]), min(a.probe_size, s["h"])
                win = Window(max(0, min(s["w"] - w, col - w//2)), max(0, min(s["h"] - h, row - h//2)), w, h)
                whole = shifted(Window(s["x"], s["y"], s["w"], s["h"]), win)
                label = burn(geo.packet(whole, MASTER), whole, MASTER)
                stats = Counter()
                out = rt.predict(win, label, stats)
                reconcile(stats)
                valid = out[out > 0]
                best = (s["name"], win, stats)
                if valid.size:
                    log(f"[PROBE] {s['name']} {win} UInt16 age {valid.min()}..{valid.max()} yr. {dict(stats)}")
                    return
            if a.probe_lon is not None:
                break
    finally:
        rt.stack.close()
    require(best is not None, "Probe is outside the available AGB tiles")
    raise ValueError(f"No valid probe predictions. Last window: {best}. Specify a forest location with --probe-lon/--probe-lat.")


def main():
    a = parse()
    require(sys.version_info >= (3, 10) and tuple(map(int, rio.__version__.split(".")[:2])) >= (1, 4)
            and int(sh.__version__.split(".")[0]) >= 2 and int(xgb.__version__.split(".")[0]) >= 2,
            "Need Python >=3.10, rasterio >=1.4, shapely >=2, XGBoost >=2")
    log(f"[START] {VERSION} | xgboost={xgb.__version__}, rasterio={rio.__version__}, shapely={sh.__version__}")
    sources, up = inventory(a)
    regions, models = read_routes(a)
    specs, files, a.training_sig = check_models(a, regions, models)
    paths = find_sources(a, specs)
    ids = auxiliary(a, paths, sources)
    geo = Geography(a, regions)
    training_files = [file_id(a.models / name, True) for name in
                      ("run_config.json", "region_model_registry_input.csv", "model_execution_status.csv")]
    manifest = dict(version=VERSION, training_signature=a.training_sig, models=files, rasters=ids,
                    regions=file_id(a.regions, True), layer=a.layer, registry=file_id(a.models / "region_model_registry_input.csv", True),
                    training_files=training_files,
                    raster_map=file_id(a.raster_map, True) if a.raster_map else None,
                    agb_directory=str(a.agb), agb_run=up["run"], managed=up["managed"],
                    allow_partial=a.allow_partial, agb_min=a.agb_min, tile_deg=a.tile_deg,
                    grid="WGS84 0.00025 degrees (-180,90)", rounding="half_up_clamp_1_300", nodata=NODATA,
                    sampling="cell_containing_target_center_native_crs_v1", rasterio=rio.__version__, gdal=rio.__gdal_version__,
                    xgboost=xgb.__version__, shapely=sh.__version__, geos=sh.geos_version_string, numpy=np.__version__)
    a.sig = digest(manifest)
    no_agb = [rid for rid, fs in specs.values() if "AGB" not in fs]
    log(f"[READY] mode={MODE}, GLOBAL models={len(specs)}, AGB selected by {len(specs)-len(no_agb)}; "
        f"missing={'partial' if a.allow_partial else 'complete'}, signature={a.sig[:16]}, output={a.output}")
    if a.check_only:
        log("[CHECK] All 155 LOCAL/POOLED/BIOME model contracts, geometry and feature order passed.")
    elif a.probe:
        probe(a, specs, paths, geo, sources)
    else:
        mapping(a, specs, paths, geo, regions, manifest, sources, up)


if __name__ == "__main__":
    mp.freeze_support()
    main()
