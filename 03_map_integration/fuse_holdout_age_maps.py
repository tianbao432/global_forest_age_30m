#!/usr/bin/env python3
# -*- coding: ascii -*-
"""Merge selected-holdout model ages with POSITIVE prepared Hansen ages.

Rule inside the valid model footprint:
    Hansen age 1..19 -> use Hansen age.
    Hansen age 0 or NoData -> keep the original model age.
Outside the valid model footprint, keep NoData.

Inputs must be aligned EPSG:4326 rasters at 0.00025 degrees. Hansen band 1
must already contain ages for 2020, NOT raw loss-year codes. A second band,
when present, is the status band from the prepared Hansen product.

Outputs: same tile filenames/grid, UInt16, NoData=0, valid ages 1..300.
Only numpy and rasterio are required. No gdal Python package is needed.
"""

import os

for _name in ("GDAL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


ROOT = Path("/data/global_carbon_sink/tianbao_age_mapping2020")
MODEL_DIR = ROOT / "Ecoregions/mapping/Age_2020_30m_regions155_selected_holdout/tiles"
HANSEN_DIR = ROOT / "hansen_age/tiles"
OUT_DIR = ROOT / "Ecoregions/mapping/fina_selected_holdout"
VRT_NAME = "Forest_Age_2020_30m_selected_holdout_Hansen.vrt"
VERSION = "selected-holdout-positive-hansen-v1.0"
STEP = 0.00025
NODATA = 0
COUNT_KEYS = (
    "model_valid", "from_model", "from_hansen", "hansen_zero_ignored",
    "model_nodata", "final_valid",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + message, flush=True)


def atomic_text(path, text):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def file_stamp(path):
    # External masks and auxiliary metadata can change without changing the TIFF.
    items = []
    for candidate in (path, Path(str(path) + ".msk"), Path(str(path) + ".aux.xml")):
        if candidate.exists():
            s = candidate.stat()
            items.append((str(candidate), s.st_size, s.st_mtime_ns))
    return tuple(items)


@dataclass(frozen=True)
class Tile:
    path: str
    x: int
    y: int
    width: int
    height: int
    transform: tuple
    bands: int
    policy: str
    stamp: tuple

    @property
    def right(self):
        return self.x + self.width

    @property
    def bottom(self):
        return self.y + self.height


def intersects(a, b):
    return (a.x < b.right and a.right > b.x and
            a.y < b.bottom and a.bottom > b.y)


def find_tiffs(folder):
    require(folder.is_dir(), "Input directory does not exist: " + str(folder))
    files = sorted(p.resolve() for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
                   and not p.name.startswith("."))
    require(files, "No TIFF files found: " + str(folder))
    return files


def check_source_summary(folder, kind, file_count):
    root = folder.parent if folder.name == "tiles" else folder
    path = root / "summary.json"
    if not path.is_file():
        log(kind + ": no source summary; using the listed TIFF files.")
        return
    info = json.loads(path.read_text(encoding="utf-8"))
    for key in ("complete_for_snapshot", "complete"):
        if key in info:
            require(info[key] is True, kind + " source is incomplete: " + str(path))
    if kind == "Model" and "nonempty_tiffs" in info:
        require(int(info["nonempty_tiffs"]) == file_count,
                "Model TIFF count differs from its summary.json")
    if kind == "Hansen":
        require(int(info.get("reference_year", 2020)) == 2020,
                "Hansen ages must refer to 2020")
        if "tiles_finished" in info and "tiles_planned" in info:
            require(info["tiles_finished"] == info["tiles_planned"],
                    "Hansen source tiles are not all complete")


def inspect_tile(path, kind):
    before = file_stamp(path)
    with rasterio.open(path) as src:
        require(src.crs is not None and src.crs.to_epsg() == 4326,
                kind + " must use EPSG:4326: " + str(path))
        require(src.count == 1 if kind == "Model" else src.count in (1, 2),
                "Unexpected number of bands: " + str(path))
        require(all(v == 1 for v in src.scales) and all(v == 0 for v in src.offsets),
                "Scaled rasters are not supported; supply ages in years: " + str(path))
        require(np.dtype(src.dtypes[0]).kind in "uif",
                "Raster must contain numeric ages: " + str(path))
        t = src.transform
        x, y = round((t.c + 180) / STEP), round((90 - t.f) / STEP)
        error = max(abs(t.a - STEP) * src.width, abs(t.e + STEP) * src.height,
                    abs(t.b) * src.height, abs(t.d) * src.width,
                    abs(t.c - (-180 + x * STEP)), abs(t.f - (90 - y * STEP)))
        require(error < STEP * 1e-4 and 0 <= x < x + src.width <= 1440000
                and 0 <= y < y + src.height <= 720000,
                "Raster is not on the aligned 0.00025-degree grid: " + str(path))
        maximum = 300 if kind == "Model" else 19
        require(src.nodata is None or not 1 <= src.nodata <= maximum,
                "NoData conflicts with valid positive ages: " + str(path))
        policy = src.tags().get("POLICY", "").lower()
        if kind == "Hansen" and src.count == 2:
            require(src.nodata == 65535,
                    "Prepared two-band Hansen input must use NoData=65535: " + str(path))
            require(policy in ("", "age0", "nodata"),
                    "Unknown Hansen POLICY: " + str(path))
        result = Tile(str(path), x, y, src.width, src.height, tuple(t)[:6],
                      src.count, policy, before)
    require(before == file_stamp(path), "Input changed while being inspected: " + str(path))
    return result


def check_nonoverlap(tiles, kind):
    for i, tile in enumerate(tiles):
        for other in tiles[i + 1:]:
            require(not intersects(tile, other),
                    kind + " tiles overlap; remove duplicate versions: "
                    + tile.path + " | " + other.path)


def read_valid_band(src, band, window):
    arr = src.read(band, window=window, masked=True)
    data = np.asarray(arr.data)
    valid = ~np.ma.getmaskarray(arr) & np.isfinite(data)
    # A dataset mask can override GDAL's NoData mask; enforce both explicitly.
    nodata = src.nodatavals[band - 1]
    if nodata is not None:
        valid &= data != nodata
    return data, valid


def read_age(src, window, kind):
    data, valid = read_valid_band(src, 1, window)
    limit = 300 if kind == "Model" else 19
    values = data[valid]
    require(not np.any((values < 0) | (values > limit))
            and np.all(values == np.rint(values)),
            kind + " contains non-integer or out-of-range ages: " + src.name)
    return data, valid


def read_hansen(src, tile, window):
    age, valid = read_age(src, window, "Hansen")
    if tile.bands == 2:
        status, status_valid = read_valid_band(src, 2, window)
        values = status[status_valid]
        require(np.all((values >= 0) & (values <= 5) & (values == np.rint(values))),
                "Invalid Hansen status band: " + tile.path)
        positive = valid & (age > 0)
        zero = valid & (age == 0)
        require(not np.any(positive & (~status_valid | (status != 2)))
                and not np.any(zero & (~status_valid | (status != 3)))
                and not np.any(status_valid & (status == 2) & ~positive),
                "Hansen age/status bands disagree: " + tile.path)
        event2020 = status_valid & (status == 3)
        if tile.policy == "age0":
            require(not np.any(event2020 & ~zero), "Missing Hansen 2020 age0: " + tile.path)
        elif tile.policy == "nodata":
            require(not np.any(event2020 & valid), "Unexpected Hansen 2020 age: " + tile.path)
    return age, valid


def input_unchanged(tiles):
    for tile in tiles:
        require(file_stamp(Path(tile.path)) == tile.stamp,
                "An input changed during this run. Finish the source run, then retry: " + tile.path)


def tile_signature(model, refs):
    payload = [VERSION, asdict(model), [asdict(h) for h in refs]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("ascii")).hexdigest()


def cached_counts(path, model, signature):
    try:
        if any(Path(str(path) + suffix).exists() for suffix in (".msk", ".aux.xml")):
            return None
        with rasterio.open(path) as src:
            if not (src.count == 1 and src.dtypes[0] == "uint16" and src.nodata == NODATA
                    and src.crs.to_epsg() == 4326 and src.width == model.width
                    and src.height == model.height and tuple(src.transform)[:6] == model.transform
                    and src.scales == (1.0,) and src.offsets == (0.0,)
                    and src.tags().get("MERGE_SIGNATURE") == signature):
                return None
            counts = json.loads(src.tags()["MERGE_COUNTS"])
            if not (all(isinstance(counts[k], int) and counts[k] >= 0 for k in COUNT_KEYS)
                    and counts["from_model"] + counts["from_hansen"] == counts["final_valid"]
                    and counts["final_valid"] == counts["model_valid"]
                    and counts["model_valid"] + counts["model_nodata"] == model.width * model.height):
                return None
            src.read(1, window=Window(0, 0, min(16, src.width), min(16, src.height)))
            return counts
    except (OSError, ValueError, KeyError, TypeError, AttributeError, rasterio.errors.RasterioError):
        return None


def merge_tile(model, refs, out_dir, block_size, overwrite):
    out = Path(out_dir) / "tiles" / Path(model.path).name
    signature = tile_signature(model, refs)
    input_unchanged([model] + refs)
    counts = None if overwrite else cached_counts(out, model, signature)
    if counts is not None:
        return dict(tile=out.name, reused=True, **counts)

    tmp = out.with_name("." + out.stem + "." + str(os.getpid()) + ".part.tif")
    counts = dict.fromkeys(COUNT_KEYS, 0)
    try:
        with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024, GDAL_NUM_THREADS="1"), ExitStack() as stack:
            source = stack.enter_context(rasterio.open(model.path))
            readers = [(h, stack.enter_context(rasterio.open(h.path))) for h in refs]
            profile = dict(driver="GTiff", width=model.width, height=model.height,
                           count=1, dtype="uint16", crs=source.crs, transform=source.transform,
                           nodata=NODATA, tiled=True, blockxsize=256, blockysize=256,
                           compress="DEFLATE", predictor=2, zlevel=4, BIGTIFF="IF_SAFER")
            dst = stack.enter_context(rasterio.open(tmp, "w", **profile))
            dst.set_band_description(1, "Forest age in 2020 (years)")
            for row in range(0, model.height, block_size):
                height = min(block_size, model.height - row)
                for col in range(0, model.width, block_size):
                    width = min(block_size, model.width - col)
                    window = Window(col, row, width, height)
                    age, valid = read_age(source, window, "Model")
                    keep = valid & (age >= 1)
                    result = np.zeros((height, width), dtype=np.uint16)
                    result[keep] = age[keep].astype(np.uint16)
                    hansen = np.zeros_like(result)
                    zero = np.zeros(result.shape, dtype=bool)
                    if np.any(keep):
                        gx, gy = model.x + col, model.y + row
                        for h, src in readers:
                            left, top = max(gx, h.x), max(gy, h.y)
                            right, bottom = min(gx + width, h.right), min(gy + height, h.bottom)
                            if left >= right or top >= bottom:
                                continue
                            hw = Window(left - h.x, top - h.y, right - left, bottom - top)
                            ha, hv = read_hansen(src, h, hw)
                            area = np.s_[top - gy:bottom - gy, left - gx:right - gx]
                            positive = hv & (ha > 0)
                            target = hansen[area]
                            target[positive] = ha[positive].astype(np.uint16)
                            zero[area] |= hv & (ha == 0)
                    replace = keep & (hansen > 0)
                    result[replace] = hansen[replace]
                    dst.write(result, 1, window=window)
                    n_model, n_hansen = int(keep.sum()), int(replace.sum())
                    counts["model_valid"] += n_model
                    counts["from_model"] += n_model - n_hansen
                    counts["from_hansen"] += n_hansen
                    counts["hansen_zero_ignored"] += int((keep & zero & ~replace).sum())
                    counts["model_nodata"] += keep.size - n_model
                    counts["final_valid"] += int(np.count_nonzero(result))
            require(counts["final_valid"] == counts["model_valid"]
                    == counts["from_model"] + counts["from_hansen"],
                    "Output footprint/count invariant failed: " + model.path)
            dst.update_tags(MERGE_VERSION=VERSION, MERGE_SIGNATURE=signature,
                            MERGE_COUNTS=json.dumps(counts, sort_keys=True),
                            MODEL_SOURCE=model.path, HANSEN_AGE_BAND="1",
                            YEAR="2020", UNITS="years", HANSEN_ZERO="ignored; retain model",
                            RULE="Positive Hansen age overrides within valid model footprint",
                            NODATA_SEMANTICS="0=NoData; valid ages=1..300")
        input_unchanged([model] + refs)
        require(cached_counts(tmp, model, signature) == counts,
                "Output validation failed: " + str(tmp))
        os.replace(tmp, out)
        # A previous external mask/auxiliary file must not affect the new TIFF.
        for suffix in (".msk", ".aux.xml", ".ovr"):
            Path(str(out) + suffix).unlink(missing_ok=True)
        return dict(tile=out.name, reused=False, **counts)
    finally:
        tmp.unlink(missing_ok=True)


def write_vrt(out_dir, tiles):
    left, top = min(t.x for t in tiles), min(t.y for t in tiles)
    right, bottom = max(t.right for t in tiles), max(t.bottom for t in tiles)
    root = ET.Element("VRTDataset", rasterXSize=str(right - left), rasterYSize=str(bottom - top))
    ET.SubElement(root, "SRS").text = rasterio.crs.CRS.from_epsg(4326).to_wkt()
    ET.SubElement(root, "GeoTransform").text = ", ".join(map(str, (
        -180 + left * STEP, STEP, 0, 90 - top * STEP, 0, -STEP)))
    band = ET.SubElement(root, "VRTRasterBand", dataType="UInt16", band="1")
    ET.SubElement(band, "Description").text = "Forest age in 2020 (years)"
    ET.SubElement(band, "NoDataValue").text = str(NODATA)
    for tile in tiles:
        source = ET.SubElement(band, "ComplexSource")
        ET.SubElement(source, "SourceFilename", relativeToVRT="1").text = (
            "tiles/" + Path(tile.path).name)
        ET.SubElement(source, "SourceBand").text = "1"
        ET.SubElement(source, "SrcRect", xOff="0", yOff="0",
                      xSize=str(tile.width), ySize=str(tile.height))
        ET.SubElement(source, "DstRect", xOff=str(tile.x - left), yOff=str(tile.y - top),
                      xSize=str(tile.width), ySize=str(tile.height))
        ET.SubElement(source, "NODATA").text = str(NODATA)
    path = out_dir / VRT_NAME
    atomic_text(path, ET.tostring(root, encoding="unicode"))
    with rasterio.open(path) as src:
        require(src.nodata == NODATA and src.count == 1, "VRT validation failed")


def write_reports(out_dir, records, planned, complete, model_dir, hansen_dir):
    records = sorted(records, key=lambda r: r["tile"])
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=("tile", "reused") + COUNT_KEYS)
    writer.writeheader()
    writer.writerows(records)
    atomic_text(out_dir / "tile_report.csv", text.getvalue())
    summary = dict(
        version=VERSION, reference_year=2020,
        complete=complete, complete_for_snapshot=complete,
        chunks_done=len(records), chunks_planned=planned, output_tiffs=len(records),
        model_dir=str(model_dir), hansen_dir=str(hansen_dir),
        tile_directory="tiles", vrt=VRT_NAME, nodata=NODATA,
        valid_age_range=[1, 300], hansen_override_age_range=[1, 19],
        hansen_zero="ignored; original model retained",
        footprint="valid model pixels only",
        totals={k: sum(r[k] for r in records) for k in COUNT_KEYS},
    )
    atomic_text(out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")


def run(args):
    model_files = find_tiffs(args.model_dir)
    hansen_files = find_tiffs(args.hansen_dir)
    require(args.out_dir != args.model_dir and args.out_dir != args.hansen_dir
            and args.out_dir / "tiles" != args.model_dir
            and args.out_dir / "tiles" != args.hansen_dir,
            "Output must be separate from both input directories")
    check_source_summary(args.model_dir, "Model", len(model_files))
    check_source_summary(args.hansen_dir, "Hansen", len(hansen_files))
    log("Inspecting source grids...")
    models = [inspect_tile(p, "Model") for p in model_files]
    hansen = [inspect_tile(p, "Hansen") for p in hansen_files]
    check_nonoverlap(models, "Model")
    check_nonoverlap(hansen, "Hansen")
    planned = len(models)
    output_tiles = args.out_dir / "tiles"
    output_tiles.mkdir(parents=True, exist_ok=True)
    require(output_tiles.resolve() not in (args.model_dir, args.hansen_dir),
            "Output tiles directory must not point to an input directory")
    names = {p.name for p in model_files}
    extras = [p.name for p in output_tiles.iterdir()
              if p.suffix.lower() in (".tif", ".tiff") and not p.name.startswith(".")
              and p.name not in names]
    require(not extras, "Output contains unrelated/old tiles. Move these before running: "
            + ", ".join(extras[:5]))
    jobs = [(m, [h for h in hansen if intersects(m, h)]) for m in models]
    log("Model tiles: {} | Hansen tiles: {} | workers: {}".format(
        planned, len(hansen), min(args.workers, planned)))
    log("Hansen age 0 is ignored; the valid model footprint is preserved.")
    records = []
    write_reports(args.out_dir, records, planned, False, args.model_dir, args.hansen_dir)

    def record(row):
        records.append(row)
        log("[{}/{}] {} | Hansen={} | model={} | zero ignored={} | {}".format(
            len(records), planned, row["tile"], row["from_hansen"], row["from_model"],
            row["hansen_zero_ignored"], "reused" if row["reused"] else "written"))
        write_reports(args.out_dir, records, planned, False, args.model_dir, args.hansen_dir)

    if args.workers == 1:
        for model, refs in jobs:
            record(merge_tile(model, refs, args.out_dir, args.block_size, args.overwrite))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, planned),
                                 mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(merge_tile, model, refs, args.out_dir,
                                   args.block_size, args.overwrite) for model, refs in jobs]
            try:
                for future in as_completed(futures):
                    record(future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    input_unchanged(models + hansen)
    require(find_tiffs(args.model_dir) == model_files and find_tiffs(args.hansen_dir) == hansen_files,
            "Input tile inventory changed during the run; rerun after sources finish")
    write_vrt(args.out_dir, models)
    write_reports(args.out_dir, records, planned, True, args.model_dir, args.hansen_dir)
    log("DONE: " + str(args.out_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--hansen-dir", type=Path, default=HANSEN_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--overwrite", action="store_true", help="Rebuild even matching completed tiles")
    args = parser.parse_args()
    require(args.workers >= 1 and args.block_size >= 16, "workers >= 1 and block-size >= 16 required")
    for key in ("model_dir", "hansen_dir", "out_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # The target system is Ubuntu. Prevent concurrent writers to this output.
    import fcntl
    with (args.out_dir / ".merge.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another merge is already writing to " + str(args.out_dir)) from exc
        run(args)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print("\n[ERROR] " + (str(exc) or "Interrupted"), file=sys.stderr, flush=True)
        sys.exit(1)
