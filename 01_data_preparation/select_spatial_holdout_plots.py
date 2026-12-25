#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Spatially blocked 2020 forest-age holdout - Python conversion of R design.

Input (default):
  /data/global_carbon_sink/tianbao_age_mapping2020/Ecoregions/data_pre/
      01_Samples_with_REGION_ID.csv
  Preferred registry: validation_plot/test/02_Region_Model_Registry.csv
  Automatic fallback if missing: Ecoregions/Ecoregions_plot/07_RESOLVE_Model_Regions.gpkg

Three key outputs:
  TRAIN: /data/global_carbon_sink/tianbao_age_mapping2020/Ecoregions/data_pre/
         01_MODEL_selected_regions.csv
  TEST:  /data/global_carbon_sink/tianbao_age_mapping2020/validation_plot/
         02_VALIDATION_year2020.csv
  BUFFER: /data/global_carbon_sink/tianbao_age_mapping2020/validation_plot/test/
          03_BUFFER_excluded_samples.csv
Other audit tables, settings, summary and PNG plots are written under test/.

The main rules reproduce the supplied R program:
  * EPSG:6933 100-km fixed block grid and 1-km diagnostic grid;
  * all eligible year-2020 observations in a chosen region-owned block are TEST;
  * the whole chosen block is excluded ONLY for its owner region;
  * all eligible non-TEST observations within a 20-km great-circle distance
    of any TEST observation are excluded from TRAIN globally;
  * preserve >=200 and >=70% of eligible TRAIN observations in each selected
    LOCAL/POOLED region; up to 3 separated test blocks per selected region;
  * 24 heuristic search starts and 2 drop/refill local improvement passes;
  * evaluate selection solely with sample counts / geography (not AGE errors).

TRAIN and TEST keep exactly the input file's column names and order. The script
never fits an XGBoost model. After a new split, selected-region models MUST be
refitted exclusively from this new TRAIN file before evaluating TEST maps.

Dependencies: numpy, pandas, scipy, pyproj, matplotlib. geopandas optional for
regional polygon outlines in the geographic overview figure.

Examples:
  python -u 01_spatial_holdout_2020_python.py
  python -u 01_spatial_holdout_2020_python.py --no-figures
  python -u 01_spatial_holdout_2020_python.py --manual-regions REG_037,REG_053
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path('/data/global_carbon_sink/tianbao_age_mapping2020')
SAMPLES = ROOT / 'Ecoregions/data_pre/01_Samples_with_REGION_ID.csv'
REGISTRY = ROOT / 'validation_plot/test/02_Region_Model_Registry.csv'
GPKG = ROOT / 'Ecoregions/Ecoregions_plot/07_RESOLVE_Model_Regions.gpkg'
OUT_TRAIN = ROOT / 'Ecoregions/data_pre/01_MODEL_selected_regions.csv'
OUT_TEST = ROOT / 'validation_plot/02_VALIDATION_year2020.csv'
OUT_OTHER = ROOT / 'validation_plot/test'
EARTH_KM = 6371.0088
AGE_BINS = [-np.inf, 30, 60, 90, 120, 150, np.inf]
AGE_LABELS = ['0-30', '30-60', '60-90', '90-120', '120-150', '>150']
COLORS = {'TRAIN': '#91A9AE', 'TEST': '#C17D34',
          'EXCLUDED_BLOCK': '#BCA6B9', 'EXCLUDED_BUFFER': '#BA6866'}


def say(message, *args):
    stamp = datetime.now().strftime('%H:%M:%S')
    print(f'[{stamp}] ' + (message % args if args else message), flush=True)


def fail(message):
    raise ValueError(message)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input', type=Path, default=SAMPLES)
    p.add_argument('--registry', type=Path, default=REGISTRY,
                   help='155-region registry CSV in validation_plot/test; use --gpkg if absent')
    p.add_argument('--gpkg', type=Path, default=GPKG,
                   help='Model-region GPKG: registry fallback when CSV absent; optional plot overlay')
    p.add_argument('--train-out', type=Path, default=OUT_TRAIN)
    p.add_argument('--test-out', type=Path, default=OUT_TEST)
    p.add_argument('--other-out', type=Path, default=OUT_OTHER)
    p.add_argument('--test-year', type=int, default=2020)
    p.add_argument('--regions-to-select', type=int, default=8)
    p.add_argument('--blocks-per-region', type=int, default=3)
    p.add_argument('--min-blocks-target', type=int, default=2)
    p.add_argument('--search-starts', type=int, default=24)
    p.add_argument('--local-search-passes', type=int, default=2)
    p.add_argument('--block-km', type=float, default=100.)
    p.add_argument('--core-margin-km', type=float, default=0.)
    p.add_argument('--buffer-km', type=float, default=20.)
    p.add_argument('--min-block-separation-km', type=float, default=150.)
    p.add_argument('--min-region-all-plots', type=int, default=500)
    p.add_argument('--min-region-2020-plots', type=int, default=15)
    p.add_argument('--min-test-core-per-block', type=int, default=1)
    p.add_argument('--min-candidate-blocks', type=int, default=2)
    p.add_argument('--min-train-absolute', type=int, default=200)
    p.add_argument('--min-train-retain-frac', type=float, default=.70)
    p.add_argument('--max-regions-per-biome', type=int, default=2)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--manual-regions', default='',
                   help='Comma-separated predeclared REGION_IDs; still subject to all eligibility rules')
    p.add_argument('--max-display-train-points', type=int, default=50000)
    p.add_argument('--nn-query-chunk', type=int, default=50000)
    p.add_argument('--no-figures', action='store_true')
    p.add_argument('--dpi', type=int, default=260)
    a = p.parse_args()
    for key in ('input', 'registry', 'gpkg', 'train_out', 'test_out', 'other_out'):
        setattr(a, key, getattr(a, key).expanduser().resolve())
    a.manual_regions = tuple(dict.fromkeys(x.strip() for x in a.manual_regions.split(',') if x.strip()))
    if not (a.block_km > 2 * a.core_margin_km >= 0 and a.buffer_km >= 0
            and a.min_block_separation_km >= 0 and a.regions_to_select >= 1
            and a.blocks_per_region >= 1 and a.min_blocks_target >= 1
            and a.search_starts >= 1 and a.local_search_passes >= 0
            and a.nn_query_chunk >= 1 and a.min_train_absolute >= 1
            and 0 < a.min_train_retain_frac <= 1
            and a.min_region_all_plots >= 1 and a.min_region_2020_plots >= 1
            and a.min_candidate_blocks >= 1 and a.min_test_core_per_block >= 1
            and a.max_regions_per_biome >= 1 and a.max_display_train_points >= 1
            and 72 <= a.dpi <= 1200):
        p.error('Invalid spatial, region-selection, search or figure settings.')
    if len({a.input, a.registry, a.train_out, a.test_out}) != 4:
        p.error('Input, registry, TRAIN and TEST files must have distinct paths.')
    for path in (a.train_out, a.test_out):
        if a.other_out == path or a.other_out in path.parents:
            p.error('TRAIN and TEST must be outside the audit/test output directory.')
    return a


def numeric(series):
    return pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)


def eligible_bool(series):
    return series.astype('string').str.strip().str.lower().isin(
        ['true', 't', 'yes', 'y', '1', '1.0']).to_numpy(dtype=bool)


def to_xyz(lon, lat):
    lon = np.deg2rad(np.asarray(lon, dtype=float))
    lat = np.deg2rad(np.asarray(lat, dtype=float))
    return np.column_stack((np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon), np.sin(lat)))


def chord_for_km(km):
    return 2 * math.sin(km / (2 * EARTH_KM))


def chord_to_km(chord):
    return 2 * EARTH_KM * np.arcsin(np.clip(np.asarray(chord) / 2, 0, 1))


def query_nearest_km(all_xyz, query_idx, ref_idx, chunk):
    query_idx = np.asarray(query_idx, dtype=np.int64)
    ref_idx = np.asarray(ref_idx, dtype=np.int64)
    if len(query_idx) == 0:
        return np.empty(0, dtype=float)
    if len(ref_idx) == 0:
        fail('Nearest-neighbor reference set is empty.')
    reference = np.unique(all_xyz[ref_idx], axis=0)
    tree = cKDTree(reference)
    out = np.empty(len(query_idx), dtype=float)
    for i in range(0, len(query_idx), chunk):
        piece = slice(i, min(i + chunk, len(query_idx)))
        chords = tree.query(all_xyz[query_idx[piece]], k=1, eps=0, workers=1)[0]
        out[piece] = chord_to_km(chords)
    return out


def read_registry(a):
    """Use the original registry CSV, or recover the 155 rows from the model GPKG.

    This is metadata-only retrieval; the region geometries do not affect
    holdout assignments. The fallback respects the same REG_001..REG_155
    route, MODEL_LEVEL and BIOME_ID as the model-region layer.
    """
    if a.registry.is_file():
        say('Reading model-region registry CSV: %s', a.registry)
        registry = pd.read_csv(a.registry, dtype=str, keep_default_na=False,
                               encoding='utf-8-sig', low_memory=False)
        a.registry_source = str(a.registry)
        return registry

    say('[REGISTRY] CSV is absent: %s', a.registry)
    if not a.gpkg.is_file():
        raise FileNotFoundError(
            f'No region registry CSV: {a.registry}\n'
            f'No model-region GeoPackage: {a.gpkg}\n'
            'Specify an existing registry using --registry, or an existing '
            'model-region GeoPackage using --gpkg.')

    say('[REGISTRY] Falling back to GPKG layer model_regions: %s', a.gpkg)
    with sqlite3.connect(a.gpkg.resolve().as_uri() + '?mode=ro', uri=True) as db:
        layers = {r[0] for r in db.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features'")}
        if 'model_regions' not in layers:
            raise ValueError(f'GeoPackage missing model_regions layer; available: {sorted(layers)}')
        cols = {r[1].lower(): r[1] for r in db.execute('PRAGMA table_info("model_regions")')}
        required = ('region_id', 'model_level', 'biome_id')
        missing = [c for c in required if c not in cols]
        if missing:
            raise ValueError(f'GeoPackage model_regions missing fields: {missing}')
        def quoted(c):
            return '"' + cols[c].replace('"', '""') + '"'
        name_expr = (quoted('region_name') if 'region_name' in cols
                     else quoted('region_id'))
        query = (f'SELECT {quoted("region_id")} AS REGION_ID, '
                 f'{name_expr} AS REGION_NAME, '
                 f'{quoted("model_level")} AS MODEL_LEVEL, '
                 f'{quoted("biome_id")} AS BIOME_ID '
                 f'FROM "model_regions"')
        registry = pd.read_sql_query(query, db)
    # Match the CSV reader schema to retain all current validation checks.
    registry = registry.fillna('').astype(str)
    a.registry_source = str(a.gpkg) + ':model_regions'
    say('[REGISTRY] Recovered %d model-region rows from GPKG.', len(registry))
    return registry


def load_inputs(a):
    if not a.input.is_file():
        raise FileNotFoundError(f'Missing input sample CSV: {a.input}')
    say('Reading input samples: %s', a.input)
    # All columns are deliberately read as strings: exported TRAIN and TEST
    # retain the input fields, their values, SOURCE_ROW, and original order.
    raw = pd.read_csv(a.input, dtype=str, keep_default_na=False,
                      encoding='utf-8-sig', low_memory=False)
    raw.columns = raw.columns.str.strip()
    if raw.columns.duplicated().any():
        fail('Duplicate source column names after trimming whitespace.')
    required = {'SOURCE_ROW', 'Latitude', 'Longitude', 'AGE', 'year', 'REGION_ID',
                'MODEL_LEVEL', 'MODEL_BIOME', 'TRAINING_ELIGIBLE'}
    if required - set(raw.columns):
        fail('Input is missing columns: ' + ', '.join(sorted(required - set(raw.columns))))
    ids = raw.SOURCE_ROW.astype(str).str.strip()
    if ids.eq('').any() or ids.duplicated().any():
        fail('SOURCE_ROW must be nonempty and globally unique; it is never renumbered.')
    if raw.empty:
        fail('Source sample CSV contains no observations.')

    registry = read_registry(a)
    registry.columns = registry.columns.str.strip()
    reg_cols = {'REGION_ID', 'MODEL_LEVEL', 'BIOME_ID'}
    if reg_cols - set(registry):
        fail('Region registry missing: ' + ', '.join(sorted(reg_cols - set(registry))))
    registry['REGION_ID'] = registry.REGION_ID.astype(str).str.strip()
    registry['MODEL_LEVEL'] = registry.MODEL_LEVEL.astype(str).str.upper().str.strip()
    if 'REGION_NAME' not in registry:
        registry['REGION_NAME'] = registry['REGION_ID']
    registry['BIOME_ID'] = pd.to_numeric(registry.BIOME_ID, errors='coerce')
    if (len(registry) != 155 or registry.REGION_ID.eq('').any()
            or registry.REGION_ID.duplicated().any()
            or not registry.BIOME_ID.notna().all()):
        fail('Region registry must list 155 unique, nonempty REGION_IDs with BIOME_ID.')
    if not registry.MODEL_LEVEL.isin(['LOCAL', 'POOLED', 'BIOME']).all():
        fail('Unsupported MODEL_LEVEL values in registry.')

    lat = numeric(raw.Latitude)
    lon = numeric(raw.Longitude)
    age = numeric(raw.AGE)
    year = numeric(raw.year)
    biome = numeric(raw.MODEL_BIOME)
    region = raw.REGION_ID.astype(str).str.strip().to_numpy()
    level = raw.MODEL_LEVEL.astype(str).str.upper().str.strip().to_numpy()
    eligible = (eligible_bool(raw.TRAINING_ELIGIBLE) & np.isfinite(age) & (age > 0)
                & ~np.isin(age, [999, 9999, 99999])
                & np.isfinite(lat) & np.isfinite(lon)
                & (lat >= -85) & (lat <= 85) & (lon >= -180) & (lon <= 180))
    year2020 = eligible & np.isfinite(year) & (year >= 2018) & (year <= 2020)
    if not eligible.any():
        fail('No eligible plot observations.')
    if not year2020.any():
        fail(f'No eligible observations with year={a.test_year}.')
    missing = set(region[eligible]) - set(registry.REGION_ID)
    if missing:
        fail('Eligible plots refer to unknown REGION_ID values: ' + repr(sorted(missing)[:20]))
    # As in R, check ID presence, and protect the regional-model route as a QA step.
    reg_level = registry.set_index('REGION_ID').MODEL_LEVEL.to_dict()
    invalid_level = [k for k in np.unique(region[eligible])
                     if not np.all(level[eligible & (region == k)] == reg_level[k])]
    if invalid_level:
        fail('Eligible plot MODEL_LEVEL disagrees with region registry: ' + repr(invalid_level[:20]))
    if np.any(~np.isfinite(biome[eligible])):
        fail('Eligible plots have missing MODEL_BIOME values.')
    reg_biome = registry.set_index('REGION_ID').BIOME_ID.to_dict()
    bad_biome = [rid for rid in np.unique(region[eligible])
                 if not np.all(biome[eligible & (region == rid)] == reg_biome[rid])]
    if bad_biome:
        fail('Eligible MODEL_BIOME disagrees with registry: ' + repr(bad_biome[:20]))

    src = raw.ref.astype(str).str.strip().to_numpy() if 'ref' in raw else np.full(len(raw), 'UNKNOWN')
    area = np.full(len(raw), 'Other', dtype=object)
    area[np.isin(src, ['America_NFI', 'Canada', 'Canada0_NFI', 'Mexico_NFI'])] = 'North America'
    area[np.isin(src, ['France_NFI', 'Germany_NFI', 'Netherlands_NFI',
                         'Span_NFI', 'Spain_NFI', 'Sweden'])] = 'Europe'
    area[src == 'China_NFI'] = 'China'
    area[(area == 'Other') & (lat >= 10) & (lat < 75) & (lon >= -171) & (lon < -50)] = 'North America'
    area[(area == 'Other') & (lat >= 35) & (lat < 72) & (lon >= -15) & (lon <= 45)] = 'Europe'
    area[(area == 'Other') & (lat >= 18) & (lat < 55) & (lon >= 73) & (lon < 136)] = 'China'
    say('Rows=%s; eligible=%s; eligible year=%s: %s',
        f'{len(raw):,}', f'{eligible.sum():,}', a.test_year, f'{year2020.sum():,}')
    return raw, registry, dict(lon=lon, lat=lat, age=age, year=year, biome=biome,
                               region=region, level=level, eligible=eligible,
                               year2020=year2020, src=src, area=area)


def make_blocks(d, a):
    say('Projecting all eligible observations to EPSG:6933 ...')
    n = len(d['lon'])
    ei = np.flatnonzero(d['eligible'])
    x, y = Transformer.from_crs('EPSG:4326', 'EPSG:6933', always_xy=True).transform(
        d['lon'][ei], d['lat'][ei])
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        fail('EPSG:6933 coordinate transform returned nonfinite positions.')
    side = a.block_km * 1000
    bx = np.floor(x / side).astype('int64')
    by = np.floor(y / side).astype('int64')
    ux = x - bx * side
    uy = y - by * side
    core = np.minimum.reduce((ux, side - ux, uy, side - uy)) >= a.core_margin_km * 1000
    gx = np.floor(x / 1000).astype('int64')
    gy = np.floor(y / 1000).astype('int64')
    block_str = np.char.add(np.char.add(bx.astype(str), '_'), by.astype(str))
    grid1km = np.char.add(np.char.add(gx.astype(str), '_'), gy.astype(str))
    block_id = np.full(n, '', dtype=object)
    grid_id = np.full(n, '', dtype=object)
    in_core = np.zeros(n, dtype=bool)
    block_x = np.full(n, -1000000, dtype=np.int64)
    block_y = np.full(n, -1000000, dtype=np.int64)
    block_id[ei] = block_str
    grid_id[ei] = grid1km
    in_core[ei] = core
    block_x[ei], block_y[ei] = bx, by
    coord_xyz = np.full((n, 3), np.nan, dtype='float64')
    coord_xyz[ei] = to_xyz(d['lon'][ei], d['lat'][ei])
    d.update(block_id=block_id, grid_id=grid_id, in_core=in_core,
             bx=block_x, by=block_y, xyz=coord_xyz)
    say('Projected eligible samples: %s', f'{len(ei):,}')
    return ei


def region_and_block_stats(d, registry, a, eligible_idx):
    say('Counting regional and spatial-block candidate statistics ...')
    w = pd.DataFrame(dict(REGION_ID=d['region'][eligible_idx],
                          BLOCK_ID=d['block_id'][eligible_idx],
                          BX=d['bx'][eligible_idx], BY=d['by'][eligible_idx],
                          GRID_1KM=d['grid_id'][eligible_idx],
                          year2020=d['year2020'][eligible_idx],
                          IN_CORE=d['in_core'][eligible_idx],
                          AGE=d['age'][eligible_idx],
                          source=d['src'][eligible_idx],
                          AREA=d['area'][eligible_idx]), index=eligible_idx)
    w['AGE_GROUP'] = pd.cut(w['AGE'], AGE_BINS, labels=AGE_LABELS)
    work_year = w.loc[w.year2020]
    work_core = work_year.loc[work_year.IN_CORE]
    all_stats = w.groupby('REGION_ID', sort=False).agg(
        N_all_eligible=('AGE', 'size'),
        N_spatial_blocks=('BLOCK_ID', 'nunique'),
        N_AGE_over150_all=('AGE', lambda x: int((x > 150).sum())),
        N_sources=('source', 'nunique')).reset_index()
    year_stats = work_year.groupby('REGION_ID', sort=False).agg(
        N_year2020=('AGE', 'size'), N_core2020=('IN_CORE', 'sum'),
        N_age_groups2020=('AGE_GROUP', 'nunique'),
        N_2020_over150=('AGE', lambda x: int((x > 150).sum())),
        Median_lon=('AGE', 'size')).reset_index()
    # The year_stats median geographic positions are used only as diagnostics.
    lon_meds = (pd.DataFrame({'REGION_ID': d['region'][np.flatnonzero(d['year2020'])],
                              'Longitude': d['lon'][np.flatnonzero(d['year2020'])],
                              'Latitude': d['lat'][np.flatnonzero(d['year2020'])]})
                .groupby('REGION_ID')[['Longitude','Latitude']].median())
    year_stats = year_stats.drop(columns='Median_lon').merge(
        lon_meds.rename(columns={'Longitude': 'Median_lon', 'Latitude': 'Median_lat'}),
        left_on='REGION_ID', right_index=True, how='left')
    area_count = (work_year.groupby(['REGION_ID', 'AREA'], sort=False, observed=True).size()
                  .reset_index(name='N'))
    area_count = area_count.sort_values(['REGION_ID', 'N', 'AREA'],
                                        ascending=[True, False, True], kind='stable')
    primary_area = area_count.drop_duplicates('REGION_ID')[['REGION_ID', 'AREA']]

    group_keys = ['REGION_ID', 'BLOCK_ID']
    all_block = w.groupby(group_keys, observed=True, sort=False).agg(
        N_all_in_block=('AGE', 'size'),
        N_source_types=('source', 'nunique'),
        BX=('BX', 'first'), BY=('BY', 'first')).reset_index()
    core_block = work_core.groupby(group_keys, observed=True, sort=False).agg(
        N_2020_core=('AGE', 'size'), N_2020_cells_1km=('GRID_1KM', 'nunique'),
        N_age_groups_core=('AGE_GROUP', 'nunique'),
        N_old_core=('AGE', lambda x: int((x > 150).sum()))).reset_index()
    blocks = all_block.merge(core_block, on=group_keys, how='left', validate='one_to_one')
    for c in ('N_2020_core', 'N_2020_cells_1km', 'N_age_groups_core', 'N_old_core'):
        blocks[c] = blocks[c].fillna(0).astype(int)
    reg = registry[['REGION_ID', 'REGION_NAME', 'MODEL_LEVEL', 'BIOME_ID']].copy()
    reg = reg.merge(all_stats, how='left', on='REGION_ID')
    reg = reg.merge(year_stats, how='left', on='REGION_ID')
    reg = reg.merge(primary_area, how='left', on='REGION_ID')
    for c in ('N_all_eligible', 'N_spatial_blocks', 'N_AGE_over150_all', 'N_sources',
              'N_year2020', 'N_core2020', 'N_age_groups2020', 'N_2020_over150'):
        reg[c] = reg[c].fillna(0).astype(int)
    reg['AREA'] = reg.AREA.fillna('No 2020 observations')
    blocks = blocks.merge(reg[['REGION_ID', 'N_all_eligible', 'MODEL_LEVEL', 'BIOME_ID']],
                          on='REGION_ID', how='left', validate='many_to_one')
    blocks['Block_fraction_region'] = blocks.N_all_in_block / blocks.N_all_eligible.clip(lower=1)
    blocks['Is_candidate'] = (
        (blocks.N_2020_core >= a.min_test_core_per_block)
        & (blocks.Block_fraction_region <= (1 - a.min_train_retain_frac) + 1e-12)
        & (blocks.N_all_eligible - blocks.N_all_in_block >= a.min_train_absolute))
    num_blocks = blocks.loc[blocks.Is_candidate].groupby('REGION_ID').agg(
        N_candidate_blocks=('BLOCK_ID', 'size'),
        N_core_plots_in_candidate_blocks=('N_2020_core', 'sum')).reset_index()
    reg = reg.merge(num_blocks, how='left', on='REGION_ID')
    for c in ('N_candidate_blocks', 'N_core_plots_in_candidate_blocks'):
        reg[c] = reg[c].fillna(0).astype(int)
    reg['Eligible_region'] = (reg.MODEL_LEVEL.isin(['LOCAL', 'POOLED'])
                              & (reg.N_all_eligible >= a.min_region_all_plots)
                              & (reg.N_year2020 >= a.min_region_2020_plots)
                              & (reg.N_candidate_blocks >= a.min_candidate_blocks))
    reg['Reason'] = np.select([
        ~reg.MODEL_LEVEL.isin(['LOCAL','POOLED']),
        reg.N_all_eligible < a.min_region_all_plots,
        reg.N_year2020 < a.min_region_2020_plots,
        reg.N_candidate_blocks < a.min_candidate_blocks],
        ['Shared BIOME model: excluded from pilot', 'Too few training samples',
         'Too few 2020 observations', 'Insufficient candidate core blocks'],
        default='Eligible')
    reg['Base_score'] = np.round(
        np.log1p(reg.N_core_plots_in_candidate_blocks)
        + .55 * np.log1p(reg.N_candidate_blocks)
        + .10 * np.log1p(reg.N_all_eligible), 5)
    reg = reg.sort_values(['Eligible_region', 'Base_score', 'REGION_ID'],
                          ascending=[False, False, True], kind='stable').reset_index(drop=True)
    candidates = reg.loc[reg.Eligible_region].copy()
    say('Qualified LOCAL/POOLED regions: %d / %d', len(candidates), len(reg))
    if candidates.empty:
        fail('No region meets regional sample and block thresholds.')
    return w, reg, blocks, candidates


def choose_regions(candidates, a, rng):
    say('Selecting representative regions (geography/BIOME/sample counts, not errors) ...')
    selected = []
    def next_region(area=None):
        pool = candidates.loc[~candidates.REGION_ID.isin(selected)].copy()
        if area is not None:
            pool = pool.loc[pool.AREA.eq(area)].copy()
        if pool.empty:
            return None
        selected_biomes = candidates.loc[candidates.REGION_ID.isin(selected), 'BIOME_ID'].tolist()
        counts = {biome: selected_biomes.count(biome) for biome in set(selected_biomes)}
        pool['_used_biome'] = pool.BIOME_ID.map(counts).fillna(0).astype(int)
        pool = pool.loc[pool._used_biome < a.max_regions_per_biome].copy()
        if pool.empty:
            return None
        selected_areas = set(candidates.loc[candidates.REGION_ID.isin(selected), 'AREA'])
        pool['_diversity'] = (pool.Base_score + (pool._used_biome == 0) * 3.0
                              + (~pool.AREA.isin(selected_areas)) * 1.6
                              + rng.uniform(0, .0001, size=len(pool)))
        pool = pool.sort_values(['_diversity', 'REGION_ID'], ascending=[False, True])
        return str(pool.iloc[0].REGION_ID)

    if a.manual_regions:
        missing = sorted(set(a.manual_regions) - set(candidates.REGION_ID))
        if missing:
            fail('Manual REGION_IDs fail candidate rules: ' + repr(missing))
        selected = list(a.manual_regions)
    else:
        for area, required in (('North America', 2), ('Europe', 2)):
            for _ in range(min(required, len(candidates.loc[candidates.AREA == area]))):
                if len(selected) >= a.regions_to_select:
                    break
                rid = next_region(area)
                if rid is None:
                    break
                selected.append(rid)
        while len(selected) < a.regions_to_select:
            rid = next_region()
            if rid is None:
                break
            selected.append(rid)
    if not selected:
        fail('Representative region selection produced no eligible models.')
    if len(selected) < 5:
        say('WARNING: Fewer than five regions meet the design constraints.')
    sel = candidates.set_index('REGION_ID').loc[selected].reset_index()
    sel['Selection_order'] = np.arange(1, len(sel) + 1)
    say('Selected %d LOCAL/POOLED models: %s', len(sel), ', '.join(selected))
    for row in sel.itertuples():
        say('  %s  BIOME=%s  %s  eligible=%d  2020=%d  candidate_blocks=%d',
            row.REGION_ID, int(row.BIOME_ID), row.AREA,
            row.N_all_eligible, row.N_year2020, row.N_candidate_blocks)
    return selected, sel


@dataclass
class SearchState:
    chosen: list = field(default_factory=list)
    removed: np.ndarray | None = None
    loss: np.ndarray | None = None
    tests: np.ndarray | None = None
    cells: np.ndarray | None = None
    blocks: np.ndarray | None = None


class Problem:
    def __init__(self, cand, costs, test_rows, row_region, budgets,
                 blocks_per_region, min_blocks, nrows, block_km, min_separation_km):
        self.cand = cand.reset_index(drop=True).copy()
        self.costs = [np.asarray(c, dtype=np.int64) for c in costs]
        self.test_rows = [np.asarray(x, dtype=np.int64) for x in test_rows]
        self.row_region = np.asarray(row_region, dtype=np.int32)
        self.budgets = np.asarray(budgets, dtype=np.int64)
        self.k = len(budgets)
        self.n = len(cand)
        self.nrows = nrows
        self.max_blocks = blocks_per_region
        self.min_blocks = min_blocks
        self.rid = cand.Region_order.to_numpy(dtype=np.int32)
        self.test_n = np.array([len(x) for x in test_rows], dtype=np.int64)
        self.cell_n = cand.N_2020_cells_1km.to_numpy(dtype=np.int64)
        self.conflicts = [set() for _ in range(self.n)]
        self.by_region = [np.flatnonzero(self.rid == r) for r in range(self.k)]
        for group in self.by_region:
            coords = cand.iloc[group][['BX','BY']].to_numpy(dtype=float)
            if len(group) < 2:
                continue
            for loc, j in enumerate(group):
                distance = np.hypot(coords[:,0]-coords[loc,0],
                                    coords[:,1]-coords[loc,1]) * block_km
                self.conflicts[j].update(int(group[u]) for u in np.flatnonzero(
                    (distance < min_separation_km) & (group != j)))
        for j in range(self.n):
            for other in self.conflicts[j]:
                self.conflicts[other].add(j)

    def state(self, chosen=()):
        chosen = list(map(int, chosen))
        if len(set(chosen)) != len(chosen) or any(j < 0 or j >= self.n for j in chosen):
            fail('Invalid candidate indices in holdout search.')
        removed = np.zeros(self.nrows, dtype=bool)
        blocks = np.zeros(self.k, dtype=np.int64)
        tests = np.zeros(self.k, dtype=np.int64)
        cells = np.zeros(self.k, dtype=np.int64)
        for j in chosen:
            removed[self.costs[j]] = True
            r = self.rid[j]
            blocks[r] += 1
            tests[r] += self.test_n[j]
            cells[r] += self.cell_n[j]
            if self.conflicts[j].intersection(chosen):
                fail('Optimizer state contains conflicting test blocks.')
        code = self.row_region[removed]
        loss = np.bincount(code[code >= 0], minlength=self.k)
        if np.any(loss > self.budgets) or np.any(blocks > self.max_blocks):
            fail('Optimizer state exceeds retention or block-count constraints.')
        return SearchState(chosen, removed, loss, tests, cells, blocks)

    def score(self, state):
        return (int((state.tests > 0).sum()), int((state.blocks >= self.min_blocks).sum()),
                *map(int, np.sort(state.tests)), int(state.cells.sum()), -int(state.loss.sum()))

    def add_info(self, j, state):
        r = self.rid[j]
        if state.blocks[r] >= self.max_blocks or j in state.chosen:
            return None
        if self.conflicts[j].intersection(state.chosen):
            return None
        costs = self.costs[j]
        new = costs[~state.removed[costs]]
        code = self.row_region[new]
        delta = np.bincount(code[code >= 0], minlength=self.k)
        if np.any(state.loss + delta > self.budgets):
            return None
        return new, delta, len(new)

    def add(self, j, info, state):
        new, delta, _ = info
        state.chosen.append(j)
        state.removed[new] = True
        state.loss += delta
        r = self.rid[j]
        state.blocks[r] += 1
        state.tests[r] += self.test_n[j]
        state.cells[r] += self.cell_n[j]
        return state


def greedy(problem, rng, initial=(), mode='count', jitter=False):
    state = problem.state(initial)
    factor = rng.uniform(.95, 1.05, size=problem.n) if jitter else np.ones(problem.n)
    tie_order = (rng.permutation(problem.k) if jitter else np.arange(problem.k))
    unavailable = np.zeros(problem.n, dtype=bool)
    unavailable[state.chosen] = True
    while True:
        region_order = sorted(range(problem.k),
                              key=lambda r: (min(state.blocks[r], problem.min_blocks),
                                             state.tests[r], tie_order[r], r))
        picked = False
        for r in region_order:
            if state.blocks[r] >= problem.max_blocks:
                continue
            best_key = None
            best_index = None
            best_info = None
            for j in problem.by_region[r]:
                if unavailable[j]:
                    continue
                info = problem.add_info(int(j), state)
                if info is None:
                    unavailable[j] = True
                    continue
                total = info[2]
                gain = problem.test_n[j]
                penalty = max(1, total)
                val = (gain if mode == 'count' else
                       gain / penalty if mode == 'efficiency' else
                       gain / math.sqrt(penalty))
                key = (-val * factor[j], -gain, -problem.cell_n[j], total, int(j))
                if best_key is None or key < best_key:
                    best_key, best_index, best_info = key, int(j), info
            if best_index is not None:
                problem.add(best_index, best_info, state)
                unavailable[best_index] = True
                picked = True
                break
        if not picked:
            break
    return state


def search(problem, a, rng):
    say('Optimizing %d candidate blocks with %d multistarts ...',
        problem.n, a.search_starts)
    modes = ('count', 'efficiency', 'compromise')
    best = problem.state()
    best_score = problem.score(best)
    trace = []
    for i in range(a.search_starts):
        mode = modes[i % 3]
        trial = greedy(problem, rng, mode=mode, jitter=(i >= 3))
        score = problem.score(trial)
        improved = score > best_score
        if improved:
            best, best_score = trial, score
        trace.append(dict(Start=i+1, Mode=mode, Jitter=i>=3,
                          Covered_regions=int((trial.tests>0).sum()),
                          Replicated_regions=int((trial.blocks>=a.min_blocks_target).sum()),
                          Minimum_TEST=int(trial.tests.min()),
                          Total_TEST=int(trial.tests.sum()),
                          Total_cells=int(trial.cells.sum()),
                          Training_rows_removed=int(trial.loss.sum()),
                          Improved_best=improved))
        say('[SEARCH %d/%d] %s TEST=%s best=%s', i+1, a.search_starts, mode,
            '/'.join(map(str, trial.tests)), '/'.join(map(str, best.tests)))
    improvement_count = 0
    for pas in range(a.local_search_passes):
        changed = False
        for drop in list(best.chosen):
            if drop not in best.chosen:
                continue
            initial = [j for j in best.chosen if j != drop]
            for mode in modes:
                trial = greedy(problem, rng, initial=initial, mode=mode, jitter=False)
                score = problem.score(trial)
                if np.all(trial.tests >= best.tests) and score > best_score:
                    best, best_score = trial, score
                    improvement_count += 1
                    changed = True
                    say('[REFINE pass=%d] TEST=%s', pas+1, '/'.join(map(str, best.tests)))
                    break
        if not changed:
            break
    verified = problem.state(best.chosen)
    if (not np.array_equal(verified.removed, best.removed)
            or not np.array_equal(verified.loss, best.loss)
            or not np.array_equal(verified.tests, best.tests)
            or not np.array_equal(verified.cells, best.cells)
            or not np.array_equal(verified.blocks, best.blocks)):
        fail('Final optimizer state failed independent recomputation.')
    if np.any(verified.tests <= 0):
        fail('Search failed to select at least one 2020 TEST plot in each selected region.')
    say('Optimized TEST=%d, test cells=%d, selected blocks=%d, refine improvements=%d',
        int(verified.tests.sum()), int(verified.cells.sum()),
        len(verified.chosen), improvement_count)
    return verified, pd.DataFrame(trace), improvement_count


def choose_test_blocks(w, d, reg, selected_ids, selected_regions, blocks, a, rng, eligible_idx):
    say('Preparing candidate blocks and global 20-km buffer costs ...')
    cand = blocks.loc[(blocks.Is_candidate) & blocks.REGION_ID.isin(selected_ids)].copy()
    cand['Region_order'] = cand.REGION_ID.map({rid: i for i, rid in enumerate(selected_ids)})
    cand = cand.sort_values(['Region_order', 'N_2020_core', 'BLOCK_ID'],
                            ascending=[True, False, True], kind='stable').reset_index(drop=True)
    w = w.copy()
    # Groupby.indices returns POSITIONS in w; the index is original source row.
    own_group = w.groupby(['REGION_ID', 'BLOCK_ID'], sort=False).indices
    core_mask = w.year2020.to_numpy(dtype=bool) & w.IN_CORE.to_numpy(dtype=bool)
    core_w = w.iloc[np.flatnonzero(core_mask)]
    test_group = core_w.groupby(['REGION_ID', 'BLOCK_ID'], sort=False).indices
    eligible_xyz = d['xyz'][eligible_idx]
    candidate_tests, candidate_costs = [], []
    radius = chord_for_km(a.buffer_km)
    for j, r in enumerate(cand.itertuples(index=False), 1):
        pair = (r.REGION_ID, r.BLOCK_ID)
        own_rows = w.index.to_numpy(dtype=np.int64)[own_group[pair]]
        test_rows = core_w.index.to_numpy(dtype=np.int64)[test_group[pair]]
        if len(test_rows) == 0:
            fail('An eligible candidate block contains no year-2020 test observations.')
        if a.buffer_km == 0:
            cost = np.unique(np.concatenate([own_rows, test_rows]))
        else:
            # Match the R implementation: a tight 3-D unit-sphere bounding
            # cube removes distant points BEFORE an exact nearest-neighbor
            # query. Unlike collecting neighbor lists for every TEST point,
            # this has bounded memory even in very dense inventory clusters.
            refs = np.unique(d['xyz'][test_rows], axis=0)
            lower = refs.min(axis=0) - radius - 1e-12
            upper = refs.max(axis=0) + radius + 1e-12
            possible = np.flatnonzero(np.all(
                (eligible_xyz >= lower) & (eligible_xyz <= upper), axis=1))
            near_rows = eligible_idx[possible]
            if len(near_rows):
                nearest = query_nearest_km(d['xyz'], near_rows, test_rows,
                                           a.nn_query_chunk)
                near_rows = near_rows[nearest < a.buffer_km]
            cost = np.unique(np.concatenate([own_rows, test_rows, near_rows]))
        candidate_tests.append(test_rows)
        candidate_costs.append(cost)
        if j == 1 or j % 25 == 0 or j == len(cand):
            say('Buffer costs %d / %d region-block candidates', j, len(cand))

    rtot = selected_regions.set_index('REGION_ID').loc[selected_ids].N_all_eligible.to_numpy(dtype=np.int64)
    minimum_train = np.maximum(a.min_train_absolute,
                               np.ceil(a.min_train_retain_frac * rtot - 1e-9).astype('int64'))
    budgets = rtot - minimum_train
    if np.any(budgets < 0):
        fail('A selected region cannot meet its minimum number of TRAIN samples.')
    row_code = np.full(len(d['region']), -1, dtype=np.int32)
    for k, rid in enumerate(selected_ids):
        row_code[d['region'] == rid] = k
    single_ok = []
    for cost in candidate_costs:
        rc = row_code[cost]
        counts = np.bincount(rc[rc >= 0], minlength=len(selected_ids))
        single_ok.append(bool(np.all(counts <= budgets)))
    keep = np.flatnonzero(single_ok)
    say('Single-block feasible with GLOBAL buffer: %d / %d', len(keep), len(cand))
    cand = cand.iloc[keep].reset_index(drop=True)
    candidate_tests = [candidate_tests[i] for i in keep]
    candidate_costs = [candidate_costs[i] for i in keep]
    missing_regions = set(selected_ids) - set(cand.REGION_ID)
    if missing_regions:
        fail('No feasible buffered TEST block for: ' + ', '.join(sorted(missing_regions))
             + '. No TRAIN/TEST CSVs were written.')
    problem = Problem(cand, candidate_costs, candidate_tests, row_code, budgets,
                      a.blocks_per_region, a.min_blocks_target,
                      len(d['region']), a.block_km, a.min_block_separation_km)
    result, trace, improvements = search(problem, a, rng)
    chosen = cand.iloc[result.chosen].copy()
    chosen = chosen.sort_values(['Region_order', 'N_2020_core', 'BLOCK_ID'],
                                ascending=[True, False, True], kind='stable').reset_index(drop=True)
    chosen['Test_block_order'] = chosen.groupby('REGION_ID', sort=False).cumcount() + 1
    return problem, result, chosen, trace, improvements, minimum_train, budgets


def final_split(d, selected_ids, problem, result, chosen, a):
    say('Recomputing the final spatial split and verifying exact distance guards ...')
    n = len(d['lon'])
    eligible_idx = np.flatnonzero(d['eligible'])
    test_idx = np.unique(np.concatenate([problem.test_rows[j] for j in result.chosen]))
    if len(test_idx) == 0 or not np.all(d['year2020'][test_idx]):
        fail('The final TEST index is empty or includes observations not from 2020.')
    if not set(d['region'][test_idx]).issubset(selected_ids):
        fail('TEST contains a nonselected region.')
    own_pairs = set(zip(chosen.REGION_ID.astype(str), chosen.BLOCK_ID.astype(str)))
    eligible_pairs = np.array(list(zip(d['region'][eligible_idx], d['block_id'][eligible_idx])),
                              dtype=object)
    own_mask = np.fromiter((tuple(pair) in own_pairs for pair in eligible_pairs),
                           dtype=bool, count=len(eligible_idx))
    own_rows = eligible_idx[own_mask]
    split = np.full(n, 'NOT_ELIGIBLE', dtype=object)
    split[eligible_idx] = 'TRAIN'
    split[own_rows] = 'EXCLUDED_BLOCK'
    split[test_idx] = 'TEST'
    non_test = eligible_idx[split[eligible_idx] != 'TEST']
    distances = np.full(n, np.nan, dtype=float)
    distances[test_idx] = 0
    distances[non_test] = query_nearest_km(d['xyz'], non_test, test_idx,
                                           a.nn_query_chunk)
    in_buffer = np.zeros(n, dtype=bool)
    in_buffer[non_test] = distances[non_test] < a.buffer_km
    split[(split == 'TRAIN') & in_buffer] = 'EXCLUDED_BUFFER'
    actual_removed = np.flatnonzero(d['eligible'] & (split != 'TRAIN'))
    expected_removed = np.flatnonzero(result.removed)
    if not np.array_equal(actual_removed, expected_removed):
        missing = np.setdiff1d(expected_removed, actual_removed)
        extra = np.setdiff1d(actual_removed, expected_removed)
        fail(f'Global candidate union != final split; missing={len(missing)}, extra={len(extra)}')
    if np.any((split == 'TEST') & in_buffer) or np.any((split == 'TRAIN') & in_buffer):
        fail('A TEST or TRAIN row was classified inside the 20-km exclusion buffer.')
    if np.any(split[own_rows][~np.isin(own_rows, test_idx)] != 'EXCLUDED_BLOCK'):
        fail('Owning-region whole-block exclusion is inconsistent.')
    train_idx = np.flatnonzero(split == 'TRAIN')
    near_train = query_nearest_km(d['xyz'], test_idx, train_idx, a.nn_query_chunk)
    if np.any(near_train < a.buffer_km - 1e-7):
        fail('Final nearest TRAIN plot violates global great-circle BUFFER_KM.')
    say('Actual nearest TEST-to-TRAIN distance: min=%.3f km median=%.3f km',
        float(near_train.min()), float(np.median(near_train)))
    d.update(split=split, dist_to_test=distances, in_buffer=in_buffer)
    return test_idx, train_idx, own_pairs, float(near_train.min()), float(np.median(near_train))


def audit_counts(d, selected_ids, selected_regions, chosen, minimum_train, problem, result):
    rows = []
    for k, rid in enumerate(selected_ids):
        all_region = d['eligible'] & (d['region'] == rid)
        tr = all_region & (d['split'] == 'TRAIN')
        te = all_region & (d['split'] == 'TEST')
        excluded = all_region & np.isin(d['split'], ['EXCLUDED_BLOCK', 'EXCLUDED_BUFFER'])
        buff = all_region & d['in_buffer']
        n_total = int(all_region.sum())
        train_n = int(tr.sum())
        test_n = int(te.sum())
        n_excluded = int(excluded.sum())
        if train_n + test_n + n_excluded != n_total:
            fail(f'{rid}: TRAIN + TEST + excluded does not equal eligible total.')
        if test_n != int(result.tests[k]) or train_n < minimum_train[k]:
            fail(f'{rid}: optimizer counts or minimum TRAIN checks disagree.')
        info = selected_regions.set_index('REGION_ID').loc[rid]
        rows.append(dict(REGION_ID=rid, REGION_NAME=info.REGION_NAME,
                         MODEL_LEVEL=info.MODEL_LEVEL, BIOME_ID=int(info.BIOME_ID),
                         AREA=info.AREA, N_all_eligible=n_total,
                         N_year2020=int((all_region & d['year2020']).sum()),
                         N_candidate_blocks=int(info.N_candidate_blocks),
                         TRAIN_after_exclusions=train_n, TEST_2020=test_n,
                         TEST_cells_1km=len(set(d['grid_id'][te])),
                         EXCLUDED=n_excluded,
                         EXCLUDED_BLOCK=int((all_region & (d['split']=='EXCLUDED_BLOCK')).sum()),
                         EXCLUDED_BUFFER=int((all_region & (d['split']=='EXCLUDED_BUFFER')).sum()),
                         BUFFER_samples=int(buff.sum()),
                         AGE_groups_test=int(len(np.unique(pd.cut(
                             d['age'][te], AGE_BINS, labels=AGE_LABELS)))),
                         TRAIN_minimum=int(minimum_train[k]),
                         TRAIN_retained_pct=round(100*train_n/n_total,2),
                         TEST_retained_2020_pct=round(100*test_n / max(1,(all_region & d['year2020']).sum()),2),
                         Selected_test_blocks=int((chosen.REGION_ID == rid).sum()),
                         Model_viable=True))
    result_table = pd.DataFrame(rows)
    if (result_table.Selected_test_blocks > problem.max_blocks).any():
        fail('Selected block cap violated in final audit.')
    if (result_table.Selected_test_blocks < problem.min_blocks).any():
        say('WARNING: some selected regions have fewer than the preferred %d separated TEST blocks.',
            problem.min_blocks)
    return result_table.sort_values('TEST_2020', ascending=False, kind='stable')


def atomic_csv(frame, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{dest.stem}_', suffix='.csv.tmp', dir=dest.parent)
    os.close(fd)
    try:
        frame.to_csv(tmp_name, index=False, encoding='utf-8-sig', na_rep='')
        os.replace(tmp_name, dest)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def atomic_text(text, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f'.{dest.stem}_', suffix='.tmp', dir=dest.parent)
    os.close(fd)
    try:
        Path(tmp).write_text(text, encoding='utf-8')
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)


def export_all(raw, d, selected_ids, selected_regions, chosen, trace, audit,
               a, minimum_distance, median_distance, improvements, problem, result,
               region_stats, blocks):
    say('Preparing TRAIN/TEST/BUFFER exports with original input fields ...')
    selected_mask = np.isin(d['region'], selected_ids)
    tr = np.flatnonzero(d['eligible'] & selected_mask & (d['split'] == 'TRAIN'))
    te = np.flatnonzero(d['split'] == 'TEST')
    buf = np.flatnonzero(d['in_buffer'])
    own = set(zip(chosen.REGION_ID.astype(str), chosen.BLOCK_ID.astype(str)))
    if not len(tr) or not len(te):
        fail('TRAIN or TEST empty; refusing to export an incomplete split.')
    if np.intersect1d(tr, te).size or np.intersect1d(tr, buf).size or np.intersect1d(te, buf).size:
        fail('TRAIN/TEST/buffer indices intersect; refusing export.')
    train = raw.iloc[tr].copy()
    test = raw.iloc[te].copy()
    buffer = raw.iloc[buf].copy()
    buffer['HOLDOUT_SPLIT'] = d['split'][buf]
    buffer['DIST_TO_TEST_KM'] = d['dist_to_test'][buf]
    buffer['IN_SELECTED_BLOCK'] = [((d['region'][i],d['block_id'][i]) in own) for i in buf]
    buffer['REGION_SELECTED'] = np.isin(d['region'][buf], selected_ids)
    selected_physical_blocks = set(chosen.BLOCK_ID.astype(str))
    # TRAIN in another region's physical TEST block is deliberately retained
    # unless that row also falls within the global great-circle buffer.
    retained_other_block = sum(
        d['split'][i] == 'TRAIN' and d['block_id'][i] in selected_physical_blocks
        and (d['region'][i], d['block_id'][i]) not in own
        for i in np.flatnonzero(d['eligible']))
    say("Retained TRAIN inside another region's physical TEST block: %s",
        f'{retained_other_block:,}')
    expected_extra = ['HOLDOUT_SPLIT','DIST_TO_TEST_KM','IN_SELECTED_BLOCK','REGION_SELECTED']
    if set(expected_extra) & set(raw.columns):
        fail('Source fields conflict with reserved buffer-audit fields.')
    if list(train.columns) != list(raw.columns) or list(test.columns) != list(raw.columns):
        fail('Source column names/order were changed in TRAIN or TEST.')
    # This additional table documents excluded block rows that are outside
    # the 20-km buffer (and thus absent from the actual buffer CSV).
    extra_block = np.flatnonzero((d['split'] == 'EXCLUDED_BLOCK') & ~d['in_buffer'])
    outside = raw.iloc[extra_block].copy()
    outside['HOLDOUT_SPLIT'] = 'EXCLUDED_BLOCK'
    outside['IN_SELECTED_BLOCK'] = True
    outside['DIST_TO_TEST_KM'] = d['dist_to_test'][extra_block]
    # Explicitly document every removed eligible row across ALL regions.
    excl = np.flatnonzero(d['eligible'] & np.isin(d['split'], ['EXCLUDED_BLOCK','EXCLUDED_BUFFER']))
    excluded_all = raw.iloc[excl].copy()
    excluded_all['HOLDOUT_SPLIT'] = d['split'][excl]
    excluded_all['DIST_TO_TEST_KM'] = d['dist_to_test'][excl]
    excluded_all['IN_GEO_BUFFER'] = d['in_buffer'][excl]
    excluded_all['REGION_SELECTED'] = np.isin(d['region'][excl], selected_ids)
    names = [a.train_out, a.test_out, a.other_out / '03_BUFFER_excluded_samples.csv']
    if len(set(names)) != len(names):
        fail('Output filenames overlap.')
    a.other_out.mkdir(parents=True, exist_ok=True)
    summary_path = a.other_out / 'split_design_summary.txt'
    atomic_text('INCOMPLETE: new spatial holdout export started.\n', summary_path)
    atomic_csv(train, a.train_out)
    say('TRAIN saved: %s (%s rows)', a.train_out, f'{len(train):,}')
    atomic_csv(test, a.test_out)
    say('TEST saved: %s (%s rows)', a.test_out, f'{len(test):,}')
    atomic_csv(buffer, a.other_out / '03_BUFFER_excluded_samples.csv')
    atomic_csv(outside, a.other_out / '04_EXCLUDED_BLOCK_outside_buffer.csv')
    atomic_csv(excluded_all, a.other_out / '05_ALL_excluded_nonTEST_samples.csv')
    atomic_csv(audit, a.other_out / 'selected_region_split_audit.csv')
    atomic_csv(chosen, a.other_out / 'selected_test_blocks.csv')
    atomic_csv(trace, a.other_out / 'heuristic_search_trace.csv')
    atomic_csv(region_stats, a.other_out / 'all_region_candidate_summary.csv')
    atomic_csv(blocks, a.other_out / 'all_region_block_summary.csv')
    manifest = dict(version='python-holdout-region155-2020-v1',
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    source_csv=str(a.input), region_registry=a.registry_source,
                    train_csv=str(a.train_out), test_csv=str(a.test_out),
                    buffer_csv=str(a.other_out / '03_BUFFER_excluded_samples.csv'),
                    input_rows=len(raw), eligible_rows=int(d['eligible'].sum()),
                    eligible_2020_rows=int(d['year2020'].sum()),
                    selected_regions=list(selected_ids),
                    selected_blocks=len(chosen), selected_TEST_plots=len(te),
                    selected_TEST_1km_cells=int(audit.TEST_cells_1km.sum()),
                    selected_TRAIN_plots=len(tr), global_TRAIN_remaining=int((d['split']=='TRAIN').sum()),
                    buffer_nonTEST_plots=len(buf),
                    excluded_block_outside_buffer=len(extra_block),
                    retained_train_inside_other_region_test_blocks=int(retained_other_block),
                    nearest_train_km=minimum_distance, median_train_km=median_distance,
                    search_local_improvements=improvements,
                    settings={key: (str(value) if isinstance(value, Path) else value)
                              for key, value in vars(a).items()},
                    notes=[
                        'A 100-km block is an EPSG:6933 projected square; not geodesic 100 km.',
                        'A 20-km great-circle nearest-neighbor exclusion applies globally to all eligible plots.',
                        'Only selected-region TRAIN plots are exported. Global nonselected TRAIN is not in the TRAIN CSV.',
                        'Only selected-region eligible year-2020 plots are in TEST.',
                        'Whole selected test blocks are excluded for their owning region only.',
                        'The buffer CSV consists of ALL eligible non-TEST rows within the actual 20-km buffer.',
                        'Whole-block excluded rows outside the buffer are separately audited.',
                        'TRAIN and TEST contain only original source columns, unchanged and in original order.',
                        'All models and 30-m age maps must be retrained/recreated from this TRAIN before TEST evaluation.',
                        'The heuristic maximizes a lexicographic sample/coverage objective; it is not globally optimal.',
                        'This procedure alone does not establish independence of old existing maps.']
                    )
    atomic_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                a.other_out / 'split_manifest.json')
    lines = [
        'COMPLETE - SPATIALLY BLOCKED 2020 FOREST-AGE VALIDATION DESIGN',
        '=' * 70,
        f'Source CSV: {a.input}',
        f'Total input rows: {len(raw):,}',
        f'Training-eligible rows: {int(d["eligible"].sum()):,}',
        f'Eligible {a.test_year} rows: {int(d["year2020"].sum()):,}',
        f'Selected region models: {", ".join(selected_ids)}',
        f'Selected test blocks: {len(chosen):,}',
        f'TRAIN rows written (selected regions only): {len(tr):,}',
        f'TEST rows written (selected year-{a.test_year} plots): {len(te):,}',
        f'Buffer (non-TEST) rows: {len(buf):,}',
        f'Excluded whole-block rows outside actual buffer: {len(extra_block):,}',
        f'Globally remaining eligible TRAIN rows: {int((d["split"]=="TRAIN").sum()):,}',
        f'Retained TRAIN inside other-region TEST block: {retained_other_block:,}',
        f'Block width (EPSG:6933 projected): {a.block_km:g} km',
        f'Test core margin: {a.core_margin_km:g} km',
        f'Minimum nominal block-center separation: {a.min_block_separation_km:g} km',
        f'Great-circle TRAIN/TEST buffer: {a.buffer_km:g} km',
        f'Minimum TRAIN per selected region: {a.min_train_absolute}',
        f'Minimum TRAIN fraction per region: {100*a.min_train_retain_frac:g}%',
        f'Actual nearest TRAIN plot: min={minimum_distance:.6f} km; median={median_distance:.6f} km',
        f'Search starts={a.search_starts}, local passes={a.local_search_passes}, improvements={improvements}',
        'TRAIN and TEST retain the original input fields and SOURCE_ROW IDs.',
        'BUFFER rows are NON-TEST eligible samples within the actual distance guard.',
        'Own-block rows outside the 20-km guard are not buffer rows.',
        'A new split REQUIRES new training and map prediction before independent TEST evaluation.',
        '', 'FINAL SELECTED REGION COUNTS', audit.to_string(index=False),
        '', 'SELECTED TEST REGION-BLOCK PAIRS',
        chosen[['REGION_ID', 'BLOCK_ID', 'N_2020_core',
                'N_2020_cells_1km', 'Test_block_order']].to_string(index=False),
    ]
    atomic_text('\n'.join(lines) + '\n', summary_path)
    say('Saved audit summary and tables in %s', a.other_out)
    return audit, chosen


def plotting_styles():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#334E5A', 'axes.labelcolor': '#172D39',
        'xtick.color': '#172D39', 'ytick.color': '#172D39',
        'savefig.facecolor': 'white'})


def save_png(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    say('[FIGURE] %s', path)


def draw_figures(d, a, selected_ids, selected_regions, audit, chosen, regstats):
    if a.no_figures:
        return
    plotting_styles()
    fig_dir = a.other_out / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    train_all = np.flatnonzero(d['split'] == 'TRAIN')
    if len(train_all) > a.max_display_train_points:
        train_plot = rng.choice(train_all, a.max_display_train_points, replace=False)
    else:
        train_plot = train_all
    tests = np.flatnonzero(d['split'] == 'TEST')

    # 15: World overview and the projected equal-area test blocks.
    fig, ax = plt.subplots(figsize=(15, 7.8), facecolor='white')
    ax.scatter(d['lon'][train_plot], d['lat'][train_plot], s=.3, c='#A8B9BD',
               alpha=.45, linewidths=0, rasterized=True, label='TRAIN (display subset)')
    if a.gpkg.exists():
        try:
            import geopandas as gpd
            geo = gpd.read_file(a.gpkg, layer='model_regions')
            if 'REGION_ID' in geo:
                geo = geo.loc[geo.REGION_ID.astype(str).isin(selected_ids)]
                if not geo.empty:
                    geo = geo.to_crs('EPSG:4326')
                    geo.boundary.plot(ax=ax, edgecolor='#637E86', linewidth=.55, zorder=2)
        except Exception as exc:
            say('Optional region polygon layer not plotted: %s', str(exc)[:180])
    to_ll = Transformer.from_crs('EPSG:6933', 'EPSG:4326', always_xy=True)
    for row in chosen.itertuples():
        side = 1000 * a.block_km
        cx, cy = int(row.BX) * side, int(row.BY) * side
        perim = np.linspace(0, side, 14)
        ex = np.r_[cx+perim, np.full_like(perim, cx+side), cx+perim[::-1], np.full_like(perim, cx)]
        ey = np.r_[np.full_like(perim, cy), cy+perim, np.full_like(perim, cy+side), cy+perim[::-1]]
        ll, lt = to_ll.transform(ex, ey)
        ax.fill(ll, lt, facecolor='#C17D34', alpha=.10, edgecolor='#A86B2D', lw=.7, zorder=2)
    ax.scatter(d['lon'][tests], d['lat'][tests], s=3.0, c='#A96028', alpha=.75,
               linewidths=0, rasterized=True, label='TEST 2020', zorder=3)
    ax.set(xlim=(-180,180), ylim=(-60,85), xlabel='Longitude', ylabel='Latitude',
           title='Region-specific spatial holdout design (year 2020)')
    ax.legend(loc='lower left', frameon=False)
    ax.grid(color='#E5EAEC', alpha=.7, linewidth=.5)
    save_png(fig, fig_dir/'15_GLOBAL_selected_regions_and_test_blocks.png', a.dpi)

    # 16: Availability of 2020 observations in selected model regions.
    sp = selected_regions.copy().sort_values('N_year2020')
    categories = {'North America':'#39837F','Europe':'#6793B0',
                  'China':'#D09A4F','Other':'#9D8F96','No 2020 observations':'#B7BEC3'}
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, len(sp)*.55)), facecolor='white')
    ax.barh(sp.REGION_ID, sp.N_year2020, color=[categories.get(x,'#87969B') for x in sp.AREA])
    for y, value in enumerate(sp.N_year2020):
        ax.text(value + max(1, sp.N_year2020.max() * .012), y, str(int(value)), va='center', fontsize=9)
    ax.set_xlim(0, max(1, sp.N_year2020.max())*1.22)
    ax.set(xlabel='Eligible year-2020 plot count', title='Candidate 2020 observations in selected regions')
    save_png(fig, fig_dir/'16_SELECTED_region_2020_sample_counts.png', a.dpi)

    # 17: Facets with all selected-region eligible TRAIN/TEST/exclusion plots.
    selected_idx = np.flatnonzero(d['eligible'] & np.isin(d['region'], selected_ids))
    ncol = 4
    nrow = int(math.ceil(len(selected_ids)/ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, max(3.9, nrow*3.4)), squeeze=False)
    for j, rid in enumerate(selected_ids):
        ax = axes.ravel()[j]
        indices = selected_idx[d['region'][selected_idx] == rid]
        for key in ('TRAIN','EXCLUDED_BLOCK','EXCLUDED_BUFFER','TEST'):
            ids = indices[d['split'][indices] == key]
            if len(ids):
                ax.scatter(d['lon'][ids], d['lat'][ids], s=2 if key=='TRAIN' else 5,
                           color=COLORS[key], alpha=.65 if key=='TRAIN' else .85,
                           linewidths=0, rasterized=True, label=key)
        ax.set_title(rid, fontweight='bold', loc='left')
        ax.set(xlabel='Longitude',ylabel='Latitude')
        ax.tick_params(labelsize=8)
        ax.grid(color='#E6EAED', linewidth=.4)
    for ax in axes.ravel()[len(selected_ids):]:
        ax.axis('off')
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0],color=c,marker='o',ls='',label=k)
               for k,c in COLORS.items()]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(.5,-.01))
    fig.suptitle('TRAIN / TEST / excluded observations by selected model region',
                 fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout(rect=(0,.06,1,.97))
    save_png(fig, fig_dir/'17_FACET_region_train_test_locations.png', a.dpi)

    # 18: AGE group frequencies in TEST observations.
    table = pd.DataFrame({'REGION_ID':d['region'][tests],
                          'AGE_GROUP':pd.cut(d['age'][tests], AGE_BINS, labels=AGE_LABELS)})
    counts = (table.groupby(['REGION_ID','AGE_GROUP'],observed=False).size()
              .unstack('AGE_GROUP', fill_value=0).reindex(index=selected_ids,columns=AGE_LABELS,fill_value=0))
    fig,ax = plt.subplots(figsize=(11.5,6), facecolor='white')
    bottom = np.zeros(len(selected_ids))
    palette = ['#367E78','#569A86','#91BA91','#D0C982','#E3A65B','#9B6D7C']
    for age_group,color in zip(AGE_LABELS,palette):
        values=counts[age_group].to_numpy()
        ax.bar(selected_ids,values,bottom=bottom,color=color,label=age_group,width=.75)
        bottom += values
    ax.set(xlabel='REGION_ID',ylabel='TEST plot count',
           title='Observed forest-age groups in 2020 spatial TEST plots')
    ax.legend(title='Observed AGE',frameon=False,ncol=6,loc='upper center',
              bbox_to_anchor=(.5,-.13),fontsize=8)
    ax.tick_params(axis='x',labelrotation=30)
    fig.tight_layout()
    save_png(fig,fig_dir/'18_TEST_2020_age_group_coverage.png',a.dpi)

    # 19: Regional split counts.
    sp = audit.set_index('REGION_ID').loc[selected_ids].iloc[::-1]
    fig,ax = plt.subplots(figsize=(10.5,max(5.2,len(selected_ids)*.67)), facecolor='white')
    baseline = np.zeros(len(sp))
    for col,name,color in [('TRAIN_after_exclusions','TRAIN',COLORS['TRAIN']),
                           ('TEST_2020','TEST',COLORS['TEST']),
                           ('EXCLUDED','EXCLUDED','#BA6866')]:
        vals=sp[col].to_numpy(float)
        ax.barh(sp.index, vals, left=baseline, height=.72, label=name, color=color)
        baseline += vals
    ax.set(xlabel='Eligible plot records',title='Final spatial holdout counts in selected regions')
    ax.legend(loc='lower right', frameon=False)
    save_png(fig,fig_dir/'19_SELECTED_region_split_counts.png',a.dpi)

    # 20: All-regions year-2020 coverage, top 30.
    summary = regstats.sort_values('N_year2020',ascending=False).head(30).iloc[::-1]
    fig,ax=plt.subplots(figsize=(10.5,10),facecolor='white')
    ax.barh(summary.REGION_ID,summary.N_year2020,
            color=np.where(summary.Eligible_region,'#408979','#ADBEC3'))
    ax.set(xlabel='2020 plot records',title='Top 30 regions by eligible 2020 AGE observations')
    save_png(fig,fig_dir/'20_TOP30_region_2020_coverage.png',a.dpi)


def main():
    a = parse_args()
    begin = time.monotonic()
    rng = np.random.default_rng(a.seed)
    raw, registry, d = load_inputs(a)
    eligible_idx = make_blocks(d, a)
    w, region_stats, block_stats, candidates = region_and_block_stats(
        d, registry, a, eligible_idx)
    selected_ids, selected_regions = choose_regions(candidates, a, rng)
    problem, best, chosen, trace, improvements, minimum_train, budgets = choose_test_blocks(
        w, d, region_stats, selected_ids, selected_regions, block_stats, a, rng, eligible_idx)
    test_idx, train_idx, own_pairs, min_dist, median_dist = final_split(
        d, selected_ids, problem, best, chosen, a)
    audit = audit_counts(d, selected_ids, selected_regions, chosen, minimum_train, problem, best)
    say('Final selected-region TRAIN/TEST/EXCLUDED counts:')
    print(audit[['REGION_ID','N_all_eligible','TRAIN_after_exclusions','TEST_2020',
                 'TEST_cells_1km','BUFFER_samples','EXCLUDED','Selected_test_blocks',
                 'TRAIN_retained_pct']].to_string(index=False),flush=True)
    export_all(raw, d, selected_ids, selected_regions, chosen, trace, audit,
               a, min_dist, median_dist, improvements, problem, best,
               region_stats, block_stats)
    draw_figures(d, a, selected_ids, selected_regions, audit, chosen, region_stats)
    say('Complete in %.1f minutes; outputs: TRAIN=%s, TEST=%s, audit=%s',
        (time.monotonic()-begin)/60, a.train_out, a.test_out, a.other_out)


if __name__ == '__main__':
    main()
