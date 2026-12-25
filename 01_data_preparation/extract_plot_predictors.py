#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract raster predictors for forest-age plots.

To add or remove a predictor, edit FEATURES below. All plot rows and all
original columns (including REGION_ID and REGION_NAME) are preserved.

By default, an existing plot AGB column is retained. Use --agb-raster to
replace it with remotely sensed AGB for consistent training/prediction data.
The 19 bioclimatic predictors always come from unmodified WorldClim bio_1.tif
through bio_19.tif, and the five soil predictors from the named 0-30 cm
SoilGrids TIFFs. Their established model feature names (MAT, MAP, SOC, etc.)
are retained. Other predictors use the previous lookup/table fallback rules.
Use --prefer-table to prioritize existing columns for those other predictors.

An invalid raster cell is first sampled normally, then filled from the
nearest valid raster pixel. Search starts within --nearest-radius pixels and
expands as needed up to --max-nearest-radius. Nearby out-of-extent sample
coordinates can also be matched. Distances and failures are audited.
Rows, REGION_ID, and all original columns are preserved.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# 1. Configuration: edit this list to add/remove predictors
# ============================================================
BASE = Path("/data/global_carbon_sink/tianbao_age_mapping2020/Ecoregions/data_pre/")
RASTER_DIR = Path('/data/global_mapping/models_V100/1km_traditional_bilinear_no_forestslip')
BIOCLIMATE_DIR = Path('/data/global_carbon_sink/tianbao_age_mapping2020/predictor/Bioclimate')
SOIL_DIR = Path('/data/global_carbon_sink/tianbao_age_mapping2020/predictor/soil')

# Keep the existing XGBoost field names; take values directly from the
# original WorldClim BIO1-BIO19 rasters (no derived/resampled BIO products).
BIOCLIMATE_NAMES = [
    'MAT', 'MDR', 'ISO', 'TS', 'MTWM', 'MTCM', 'TAR',
    'MTWeQ', 'MTDQ', 'MTWaQ', 'MTCQ', 'MAP', 'PWM', 'PDM', 'PS',
    'PWeQ', 'PDQ', 'PWaQ', 'PCQ',
]
BIOCLIMATE_FILES = {name: f'bio_{i}.tif' for i, name in enumerate(BIOCLIMATE_NAMES, 1)}
SOIL_FILES = {name: f'{name}_0-30cm_250m.tif'
              for name in ('SOC', 'PH', 'CEC', 'CLAY', 'SAND')}

FEATURES = [
    # Above-ground biomass
    'AGB',

    # Bioclimatic variables (BIO1-BIO19)
    'MAT', 'MDR', 'ISO', 'TS',
    'MTWM', 'MTCM', 'TAR',
    'MTWeQ', 'MTDQ', 'MTWaQ', 'MTCQ',
    'MAP', 'PWM', 'PDM', 'PS',
    'PWeQ', 'PDQ', 'PWaQ', 'PCQ',

    # Soil properties
    'SOC', 'PH', 'CEC', 'CLAY', 'SAND',

    # Topographic variables
    'ELEV', 'SLP', 'TWI', 'TRI','VPD'
]


# ============================================================
# 2. Raster lookup: exact filenames for BIO and soil predictors
# ============================================================
def locate_raster(name, args, overrides):
    """Find one raster: explicit JSON override, then canonical sources."""
    if name in overrides:
        path = Path(overrides[name]).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'Raster mapped for {name} not found: {path}')
        return path

    if name == 'AGB' and args.agb_raster is not None:
        path = args.agb_raster.expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'AGB raster not found: {path}')
        return path

    if name in BIOCLIMATE_FILES:
        path = args.bioclimate_dir.expanduser() / BIOCLIMATE_FILES[name]
        if not path.is_file():
            raise FileNotFoundError(f'WorldClim raster for {name} not found: {path}')
        return path

    if name in SOIL_FILES:
        path = args.soil_dir.expanduser() / SOIL_FILES[name]
        if not path.is_file():
            raise FileNotFoundError(f'Soil raster for {name} not found: {path}')
        return path

    # Keep the original generic lookup for terrain and optional predictors.
    folders = [args.raster_dir]
    if args.bio_dir is not None and args.bio_dir != args.raster_dir:
        folders.append(args.bio_dir)

    stems = list(dict.fromkeys([name, name.lower(), name.upper()]))
    extensions = ['.tif', '.tiff', '.TIF', '.TIFF']
    for folder in folders:
        for stem in stems:
            for ext in extensions:
                path = folder / (stem + ext)
                if path.is_file():
                    return path
    return None


def read_tile(src, window):
    """Read a raster window, masking NoData and applying band scale/offset."""
    values = src.read(1, window=window, masked=True).astype('float64').filled(np.nan)
    values = values * float(src.scales[0]) + float(src.offsets[0])
    values[~np.isfinite(values)] = np.nan
    return values


# ============================================================
# 3. Sample points; fill missing raster cells locally
# ============================================================
def _nearest_valid_pixel(src, row, col, initial_radius, max_radius):
    """Find nearest finite pixel center, expanding a clipped source-grid window.

    Search distance uses source raster *pixel coordinates*, not geographic km.
    NoData is never interpolated. The final candidate is rejected when farther
    than max_radius source pixels from the actual (possibly out-of-bounds) point.
    """
    from rasterio.windows import Window

    if not np.isfinite(row) or not np.isfinite(col):
        return np.nan, np.nan

    center_r = int(np.clip(np.floor(row), 0, src.height - 1))
    center_c = int(np.clip(np.floor(col), 0, src.width - 1))

    radius = max(1, int(initial_radius))
    limit = max(radius, int(max_radius))
    radii = [radius]
    while radii[-1] < limit:
        radii.append(min(limit, max(radii[-1] + 1, radii[-1] * 2)))

    best_val = np.nan
    best_dist = np.inf
    for r in radii:
        r0, r1 = max(0, center_r - r), min(src.height, center_r + r + 1)
        c0, c1 = max(0, center_c - r), min(src.width, center_c + r + 1)
        if r0 >= r1 or c0 >= c1:
            continue
        tile = read_tile(src, Window(c0, r0, c1 - c0, r1 - r0))
        good_r, good_c = np.nonzero(np.isfinite(tile))
        if good_r.size:
            # Measure from the *plot location*, not from the source cell corner.
            distance_sq = ((good_r + r0 + 0.5 - row) ** 2 +
                           (good_c + c0 + 0.5 - col) ** 2)
            nearest = int(np.argmin(distance_sq))
            d = float(np.sqrt(distance_sq[nearest]))
            if d < best_dist:
                best_dist = d
                best_val = float(tile[good_r[nearest], good_c[nearest]])

        # All pixels outside the current square are at least ~r pixels away
        # from a point inside its central cell.  A buffer of 2 cells handles
        # fractional coordinates and avoids a premature stop near the border.
        inside_original = (0 <= row < src.height and 0 <= col < src.width)
        if inside_original and np.isfinite(best_val) and best_dist <= r - 2:
            break

    if np.isfinite(best_val) and best_dist <= limit + 0.75:
        return np.float32(best_val), np.float32(best_dist)
    return np.nan, np.nan


def sample_raster(path, lon, lat, radius=3, max_radius=512):
    """Read exact raster pixels efficiently and fill remaining gaps by nearest.

    Returns (values, n_filled, distances_pixels):
    distances=0 for direct samples, >0 for nearest fills, NaN for unmatched.
    """
    import rasterio
    from pyproj import Transformer

    result = np.full(len(lon), np.nan, dtype=np.float32)
    distance_pixels = np.full(len(lon), np.nan, dtype=np.float32)
    filled = 0
    if not len(lon):
        return result, filled, distance_pixels

    with rasterio.open(path) as src:
        if src.crs is None or src.count != 1:
            raise ValueError(f'Raster must be one-band and georeferenced: {path}')
        if src.width <= 0 or src.height <= 0:
            raise ValueError(f'Raster has invalid dimensions: {path}')

        x, y = Transformer.from_crs(
            'EPSG:4326', src.crs, always_xy=True
        ).transform(lon, lat)
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if src.crs.is_geographic and src.bounds.left >= 0 and src.bounds.right > 180:
            x = np.mod(x, 360.0)

        col, row = (~src.transform) * (x, y)
        col = np.asarray(col, dtype=np.float64)
        row = np.asarray(row, dtype=np.float64)
        finite = np.isfinite(row) & np.isfinite(col)
        valid = np.flatnonzero(
            finite & (row >= 0) & (row < src.height) &
            (col >= 0) & (col < src.width)
        )

        # Fast bulk read: group points by physical TIFF block.
        if len(valid):
            rr = np.floor(row[valid]).astype(np.int64)
            cc = np.floor(col[valid]).astype(np.int64)
            bh, bw = src.block_shapes[0]
            block_cols = math.ceil(src.width / bw)
            block_ids = (rr // bh) * block_cols + cc // bw
            order = np.argsort(block_ids, kind='stable')
            borders = np.r_[0, np.flatnonzero(np.diff(block_ids[order])) + 1, len(order)]
            for start, end in zip(borders[:-1], borders[1:]):
                pick = order[start:end]
                block_row, block_col = divmod(int(block_ids[pick[0]]), block_cols)
                win = src.block_window(1, block_row, block_col)
                tile = read_tile(src, win)
                vals = tile[rr[pick] - int(win.row_off),
                            cc[pick] - int(win.col_off)]
                dst = valid[pick]
                result[dst] = vals.astype(np.float32)
                distance_pixels[dst[np.isfinite(vals)]] = 0.0

        # A few remaining missing cells are searched with successively wider
        # windows. This also handles plot points just outside raster bounds.
        missing = np.flatnonzero(finite & ~np.isfinite(result))
        for i in missing:
            value, dist = _nearest_valid_pixel(
                src, row[i], col[i], radius, max_radius
            )
            if np.isfinite(value):
                result[i] = value
                distance_pixels[i] = dist
                filled += 1

    return result, filled, distance_pixels


def to_numeric(values):
    return pd.to_numeric(values, errors='coerce').replace(
        [np.inf, -np.inf], np.nan
    ).astype('float32')


# ============================================================
# 4. Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plots', type=Path,
                        default=BASE / '01_Samples_with_REGION_ID.csv')
    parser.add_argument('--raster-dir', type=Path, default=RASTER_DIR)
    parser.add_argument('--bioclimate-dir', type=Path, default=BIOCLIMATE_DIR,
                        help='Original WorldClim BIO1-BIO19 TIFF directory')
    parser.add_argument('--soil-dir', type=Path, default=SOIL_DIR,
                        help='Original SoilGrids 0-30 cm TIFF directory')
    parser.add_argument('--bio-dir', type=Path,
                        help='Optional extra folder for predictors outside BIO1-BIO19 and soil')
    parser.add_argument('--agb-raster', type=Path,
                        help='Replace plot AGB with values sampled from this raster')
    parser.add_argument('--raster-map', type=Path,
                        help='JSON map: predictor short name -> exact TIFF path')
    parser.add_argument('--prefer-table', action='store_true',
                        help='Use existing table values before searching rasters')
    parser.add_argument('--nearest-radius', type=int, default=3,
                        help='Initial search radius in source raster pixels')
    parser.add_argument('--max-nearest-radius', type=int, default=512,
                        help='Maximum search distance in source raster pixels')
    parser.add_argument('--warn-nearest-radius', type=int, default=20,
                        help='Flag long-distance nearest fills in audit CSV')
    parser.add_argument('--output', type=Path,
                        default=BASE / 'data' / 'age_model_samples.csv')
    args = parser.parse_args()

    if not FEATURES or len(FEATURES) != len(set(FEATURES)):
        parser.error('FEATURES must be a non-empty list without duplicates')
    reserved = {'AGE', 'Longitude', 'Latitude', 'csv_row'}
    if reserved.intersection(FEATURES):
        parser.error('Do not include AGE, Longitude, Latitude or csv_row in FEATURES')
    if not 0 <= args.nearest_radius <= 20:
        parser.error('--nearest-radius must be between 0 and 20')
    if args.max_nearest_radius < max(1, args.nearest_radius) or args.max_nearest_radius > 4096:
        parser.error('--max-nearest-radius must be >= initial radius and <= 4096')
    if args.warn_nearest_radius < 0:
        parser.error('--warn-nearest-radius must be >= 0')
    if not args.plots.is_file():
        raise FileNotFoundError(f'Plot table not found: {args.plots}')

    df = pd.read_csv(args.plots, low_memory=False)
    required = {'AGE', 'Longitude', 'Latitude'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing required columns: {sorted(required - set(df.columns))}')

    if 'csv_row' not in df.columns:
        df.insert(0, 'csv_row', np.arange(len(df), dtype=np.int64) + 2)
    if df['csv_row'].isna().any() or df['csv_row'].duplicated().any():
        raise ValueError('csv_row must contain unique, non-missing values')

    for col in ('AGE', 'Longitude', 'Latitude'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    valid_xy = (
        df['Longitude'].between(-180, 180) &
        df['Latitude'].between(-90, 90)
    ).to_numpy()
    valid_rows = np.flatnonzero(valid_xy)
    lon = df.iloc[valid_rows]['Longitude'].to_numpy(dtype=float)
    lat = df.iloc[valid_rows]['Latitude'].to_numpy(dtype=float)

    overrides = {}
    if args.raster_map is not None:
        overrides = json.loads(args.raster_map.read_text(encoding='utf-8'))
        if not isinstance(overrides, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in overrides.items()
        ):
            raise ValueError('--raster-map must contain a JSON object of string paths')

    print(f'[INPUT] {args.plots} | rows={len(df):,}', flush=True)
    print(f'[FEATURES] {len(FEATURES)}: {", ".join(FEATURES)}', flush=True)
    print(f'[COORDINATES] valid={len(valid_rows):,}/{len(df):,}', flush=True)

    audit = []
    pixel_match_audit = []

    def record_pixel_matches(name, global_indices, distances):
        # Only nearest-filled or still-unmatched raster values need an audit row.
        needs_record = np.flatnonzero(~np.isfinite(distances) | (distances > 0))
        for j in needs_record:
            k = int(global_indices[j])
            distance = float(distances[j])
            pixel_match_audit.append({
                'csv_row': df.iloc[int(k)]['csv_row'],
                'REGION_ID': df.iloc[int(k)].get('REGION_ID', ''),
                'Longitude': float(df.iloc[int(k)]['Longitude']),
                'Latitude': float(df.iloc[int(k)]['Latitude']),
                'FEATURE': name,
                'MATCH_METHOD': 'NEAREST' if np.isfinite(distance) else 'UNMATCHED',
                'NEAREST_DISTANCE_PIXELS': float(distance) if np.isfinite(distance) else np.nan,
                'REVIEW_DISTANCE': bool(np.isfinite(distance) and
                                        distance > args.warn_nearest_radius),
            })

    for i, name in enumerate(FEATURES, start=1):
        # BIO/soil are deliberately read from the canonical TIFFs even if an
        # old table column exists: avoid silently reusing obsolete predictors.
        force_raster = (name in overrides or name in BIOCLIMATE_FILES or
                        name in SOIL_FILES or
                        (name == 'AGB' and args.agb_raster is not None))
        from_table = (
            name in df.columns and not force_raster and
            (args.prefer_table or name == 'AGB')
        )
        filled = 0
        raster = None

        if from_table:
            values = to_numeric(df[name])
            mode = 'table'
            # Keep original plot-level AGB untouched unless explicitly
            # overridden. Other predictors can fill missing table entries.
            if name != 'AGB':
                missing = np.flatnonzero(values.isna().to_numpy() & valid_xy)
                if len(missing):
                    raster = locate_raster(name, args, overrides)
                    if raster is not None:
                        replacements, filled, dist_px = sample_raster(
                            raster,
                            df.iloc[missing]['Longitude'].to_numpy(dtype=float),
                            df.iloc[missing]['Latitude'].to_numpy(dtype=float),
                            args.nearest_radius, args.max_nearest_radius,
                        )
                        record_pixel_matches(name, missing, dist_px)
                        good = np.isfinite(replacements)
                        values.iloc[missing[good]] = replacements[good]
                        mode = 'table + raster gap fill'
        else:
            raster = locate_raster(name, args, overrides)
            if raster is None:
                if name not in df.columns or force_raster:
                    raise FileNotFoundError(
                        f'No source for {name}: missing table column and TIFF. '
                        'Check --raster-dir, --bio-dir or --raster-map.'
                    )
                values, mode = to_numeric(df[name]), 'table fallback'
            else:
                sampled, filled, dist_px = sample_raster(
                    raster, lon, lat, args.nearest_radius,
                    args.max_nearest_radius
                )
                record_pixel_matches(name, valid_rows, dist_px)
                whole = np.full(len(df), np.nan, dtype=np.float32)
                whole[valid_rows] = sampled
                values, mode = pd.Series(whole, index=df.index), 'raster'

        df[name] = to_numeric(values)
        item = {
            'feature': name, 'source': mode,
            'raster': str(raster) if raster is not None else '',
            'valid_count': int(df[name].notna().sum()),
            'still_missing': int(df[name].isna().sum()),
            'nearest_filled': filled,
            'max_nearest_radius_pixels': args.max_nearest_radius,
        }
        audit.append(item)
        print(
            f'[{i:02d}/{len(FEATURES):02d}] {name}: {mode}; '
            f'valid={item["valid_count"]:,}; nearest-filled={filled:,}; '
            f'still-missing={item["still_missing"]:,}',
            flush=True,
        )

    # All original plot metadata, including new ecoregion identifiers, remains.
    # Selected model predictors are placed last in the exact FEATURES order.
    export_cols = [col for col in df.columns if col not in FEATURES] + FEATURES
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + '.tmp')
    df[export_cols].to_csv(temp, index=False, float_format='%.8g')
    temp.replace(args.output)

    # Sidecar nearest-match audit: no changes to original sample CSV structure.
    audit_path = args.output.with_suffix('.nearest_audit.csv')
    audit_columns = ['csv_row', 'REGION_ID', 'Longitude', 'Latitude',
                     'FEATURE', 'MATCH_METHOD', 'NEAREST_DISTANCE_PIXELS',
                     'REVIEW_DISTANCE']
    pd.DataFrame(pixel_match_audit, columns=audit_columns).to_csv(
        audit_path, index=False, float_format='%.8g'
    )

    manifest = args.output.with_suffix('.features.json')
    manifest.write_text(json.dumps({
        'input': str(args.plots),
        'output': str(args.output),
        'n_rows': len(df),
        'features': FEATURES,
        'feature_sources': audit,
        'nearest_audit_csv': str(audit_path),
        'max_nearest_radius_pixels': args.max_nearest_radius,
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'[DONE] {args.output}', flush=True)
    print(f'[MANIFEST] {manifest}', flush=True)
    print(f'[NEAREST AUDIT] {audit_path}; rows={len(pixel_match_audit):,}', flush=True)
    print(f'[ROWS] {len(df):,} | [FEATURES] {len(FEATURES)} | '
          f'[NEAREST-FILLED] {sum(x["nearest_filled"] for x in audit):,}', flush=True)
    if any(entry['still_missing'] for entry in audit):
        print('[WARNING] Some values remain missing. Check invalid plot coordinates, table-only AGB, '
              'and the nearest-audit CSV. Increase --max-nearest-radius if appropriate.', flush=True)
    if 'AGB' in FEATURES and args.agb_raster is None and 'AGB' not in overrides \
            and 'AGB' in pd.read_csv(args.plots, nrows=0).columns:
        print('[NOTE] AGB comes from the plot table, not ESA CCI raster.', flush=True)


if __name__ == '__main__':
    main()
