#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train selected LOCAL/POOLED regional XGBoost models using all eligible TRAIN rows.

The input age_model_samples_validation.csv is treated as the complete modeling
TRAIN table. No independent TEST file is read, split, checked or evaluated.
This script only computes internal Random K-fold and spatial K-means K-fold CV
using the TRAIN rows (as in the main global regional-training script).

Each region uses 20 random parameter combinations and RFECV with three-fold
inner CV by default; random/spatial outer CV use 10 folds. In the default
'fixed' mode, feature/parameter selection uses the full regional TRAIN pool,
so the resulting OOF scores are internal estimates, not truly independent or
strictly nested validation. The final model uses every eligible regional row.

The selected_models.json registry and the original model output paths are
preserved for downstream map scripts and for resuming a partial existing run.

  python -u validation_xgb_trainonly.py --check-only
  python -u validation_xgb_trainonly.py --resume
"""
import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import zlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
import sklearn
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold, RandomizedSearchCV
from xgboost import XGBRegressor
import xgboost as xgb

ROOT = Path('/data/global_carbon_sink/tianbao_age_mapping2020')
ECO = ROOT / 'Ecoregions'
TRAIN_CSV = ECO / 'data_pre/data/age_model_samples_validation.csv'
MAP_MODELS = ECO / 'XGB/validation_map_models'
MAP_REGIONS = ECO / 'Ecoregions_plot/07_RESOLVE_Model_Regions.gpkg'
MANIFEST = 'selected_models.json'
REGISTRY = 'region_model_registry_input.csv'
STATUS = 'model_execution_status.csv'
CONFIG = 'run_config.json'
REGION_IDS = tuple(f'REG_{i:03d}' for i in range(1, 156))
REGISTRY_COLUMNS = ['REGION_ID', 'REGION_NAME', 'MODEL_LEVEL', 'MODEL_BIOME',
                    'MODEL_TRAIN_N', 'N_ASSIGNED']
FEATURES = [
    'AGB', 'MAT', 'MDR', 'ISO', 'TS', 'MTWM', 'MTCM', 'TAR',
    'MTWeQ', 'MTDQ', 'MTWaQ', 'MTCQ', 'MAP', 'PWM', 'PDM', 'PS',
    'PWeQ', 'PDQ', 'PWaQ', 'PCQ', 'SOC', 'PH', 'CEC', 'CLAY',
    'SAND', 'ELEV', 'SLP', 'TWI', 'TRI','VPD'
]

# Edit this search space and the --trials setting to control the search.
SEARCH_SPACE = {
    'n_estimators': [400, 600, 800],
    'max_depth': [3, 4, 5, 6, 8, 10],
    'learning_rate': [0.01, 0.02, 0.03, 0.05, 0.08],
    'min_child_weight': [1, 3, 5, 10, 15],
    'subsample': [0.65, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.65, 0.8, 0.9, 1.0],
    'reg_lambda': [0.5, 1.0, 3.0, 10.0, 20.0],
    'reg_alpha': [0.0, 0.1, 0.5, 1.0, 3.0],
}
VERSION = 'selected-holdout-regional-age-v5'
LEGACY = 'selected-holdout-once-tuned-fixed-rfecv-cv-v4-foldchecked'
METHODS = ('random', 'kmeans')
LABELS = {'random': 'Random CV', 'kmeans': 'Spatial K-means CV'}


def add_training_options(parser):
    """Keep the training defaults together for both the CLI and the run log."""
    cv = parser.add_argument_group('Model selection and validation')
    cv.add_argument('--cv-mode', choices=['fixed', 'nested'], default='fixed',
                    help='Select settings once per region or repeat selection in each outer fold')
    cv.add_argument('--trials', type=int, default=20, help='Random parameter combinations per search')
    cv.add_argument('--inner-folds', type=int, default=3, help='Folds for both search and RFECV')
    cv.add_argument('--rfe-step', type=int, default=2, help='Predictors removed per RFECV step')
    cv.add_argument('--min-features', type=int, default=5, help='Minimum predictors retained by RFECV')
    cv.add_argument('--folds', type=int, default=10, help='Folds for each evaluation method')
    cv.add_argument('--min-samples', type=int, default=200)
    cv.add_argument('--seed', type=int, default=42)
    cv.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    cv.add_argument('--threads', type=int, default=12)


def log(message):
    print(message, flush=True)


def csv_save(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    table.to_csv(temp, index=False)
    temp.replace(path)


def json_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path):
    s = path.stat()
    return [str(path.resolve()), int(s.st_size), sha256(path)]


def scores(observed, predicted):
    a, b = np.asarray(observed, float), np.asarray(predicted, float)
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good], b[good]
    if len(a) == 0:
        return dict(N=0, R2=np.nan, RMSE=np.nan, MAE=np.nan, Bias=np.nan, r=np.nan)
    e = b - a
    sst = np.sum((a - a.mean()) ** 2)
    corr = np.corrcoef(a, b)[0, 1] if len(a) > 1 and a.std() > 0 and b.std() > 0 else np.nan
    return dict(N=len(a), R2=1 - np.sum(e**2) / sst if sst > 0 else np.nan,
                RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(np.abs(e)),
                Bias=np.mean(e), r=corr)


# Training data and region assignment


def read_region_map(path, mapping=False):
    """Read only GPKG attributes; use the full original R model routing."""
    if not path.is_file():
        raise FileNotFoundError(f'Model-region GPKG not found: {path}')
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        layers = {r[0] for r in db.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features'")}
        if 'model_regions' not in layers:
            raise ValueError(f'GPKG missing model_regions layer: {sorted(layers)}')
        fields = {r[1].lower(): r[1] for r in db.execute('PRAGMA table_info("model_regions")')}
        if mapping:
            geom = db.execute("SELECT column_name,srs_id FROM gpkg_geometry_columns "
                              "WHERE table_name='model_regions'").fetchone()
            if (not geom or geom[1] != 4326 or not re.fullmatch(r'\w+', geom[0])
                    or geom[0].lower() not in fields):
                raise ValueError('The mapper requires model_regions geometry in EPSG:4326')
        required = ('region_id', 'model_level', 'biome_id',
                    'region_name', 'model_train_n', 'n_assigned_valid')
        if set(required) - set(fields):
            raise ValueError(f'GPKG missing columns {sorted(set(required) - set(fields))}')
        def q(name):
            return '"' + fields[name].replace('"', '""') + '"'
        columns = ', '.join(f'{q(field)} AS {alias}' for field, alias in [
            ('region_id', 'REGION_ID'), ('region_name', 'REGION_NAME'),
            ('model_level', 'MODEL_LEVEL'), ('biome_id', 'MODEL_BIOME'),
            ('model_train_n', 'MODEL_TRAIN_N'),
            ('n_assigned_valid', 'N_ASSIGNED')])
        registry = pd.read_sql_query(f'SELECT {columns} FROM "model_regions"', db)
    if mapping and (not registry.REGION_ID.isin(REGION_IDS).all()
                    or not registry.MODEL_LEVEL.isin(['LOCAL', 'POOLED', 'BIOME']).all()
                    or registry.REGION_NAME.isna().any()):
        raise ValueError('Invalid native ID, level or name in model_regions')
    registry['REGION_ID'] = registry.REGION_ID.astype(str).str.strip()
    registry['REGION_NAME'] = registry.REGION_NAME.astype(str)
    registry['MODEL_LEVEL'] = registry.MODEL_LEVEL.astype(str).str.upper().str.strip()
    for key in ('MODEL_BIOME', 'MODEL_TRAIN_N', 'N_ASSIGNED'):
        values = pd.to_numeric(registry[key], errors='raise')
        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(f'Expected integer {key} in model_regions')
        registry[key] = values.astype(int)
    if (len(registry) != 155 or registry.REGION_ID.duplicated().any() or
            set(registry.REGION_ID) != set(REGION_IDS)):
        raise ValueError('Expected exactly REG_001 ... REG_155 in model_regions')
    if not registry.MODEL_LEVEL.isin(['LOCAL', 'POOLED', 'BIOME']).all():
        raise ValueError('Unsupported MODEL_LEVEL in model_regions')
    shared = registry.loc[registry.MODEL_LEVEL.eq('BIOME'), 'MODEL_BIOME'].tolist()
    if sorted(shared) != list(range(1, 14)):
        raise ValueError('Expected exactly one shared BIOME model for each BIOME 1..13')
    return registry.sort_values('REGION_ID').reset_index(drop=True)


def read_data(args, features):
    if not args.input.is_file():
        raise FileNotFoundError(f'Input sample CSV not found: {args.input}')
    d = pd.read_csv(args.input, encoding='utf-8-sig', low_memory=False)
    needed = {'SOURCE_ROW', 'REGION_ID', 'MODEL_LEVEL', 'MODEL_BIOME',
              'AGE', 'Longitude', 'Latitude'} | set(features)
    if needed - set(d):
        raise ValueError(f'Input missing columns: {sorted(needed - set(d))}')
    ids = pd.to_numeric(d.SOURCE_ROW, errors='raise')
    if ids.isna().any() or (ids % 1 != 0).any():
        raise ValueError('SOURCE_ROW must contain integer identifiers')
    d['SOURCE_ROW'] = ids.astype('int64')
    if d.SOURCE_ROW.duplicated().any() or (d.SOURCE_ROW <= 0).any():
        raise ValueError('SOURCE_ROW must be unique and positive')
    for key in ['AGE', 'Longitude', 'Latitude', 'MODEL_BIOME', *features]:
        d[key] = pd.to_numeric(d[key], errors='coerce').replace([np.inf, -np.inf], np.nan)
    d['REGION_ID'] = d.REGION_ID.astype('string').str.strip()
    d['MODEL_LEVEL'] = d.MODEL_LEVEL.astype('string').str.upper().str.strip()
    valid = (d.AGE.gt(0) & (~d.AGE.isin([999, 9999, 99999])) &
             d.Longitude.between(-180, 180) & d.Latitude.between(-90, 90) &
             d.REGION_ID.notna() & d.MODEL_LEVEL.notna() &
             d.MODEL_BIOME.between(1, 13) & d.MODEL_BIOME.mod(1).eq(0) &
             d[features].notna().any(axis=1))
    if 'TRAINING_ELIGIBLE' in d:
        valid &= d.TRAINING_ELIGIBLE.astype(str).str.strip().str.lower().isin(
            ['true', 't', '1', '1.0', 'yes', 'y'])
    d = d.loc[valid].copy().reset_index(drop=True)
    if d.empty:
        raise ValueError('No eligible plot observations')
    d.MODEL_BIOME = d.MODEL_BIOME.astype('int16')

    registry = read_region_map(args.region_map)
    merged = d[['REGION_ID', 'MODEL_LEVEL', 'MODEL_BIOME']].drop_duplicates().merge(
        registry, on='REGION_ID', how='left', suffixes=('_plot', '_registry'))
    if (merged.MODEL_LEVEL_registry.isna().any() or
            (merged.MODEL_LEVEL_plot != merged.MODEL_LEVEL_registry).any() or
            (merged.MODEL_BIOME_plot != merged.MODEL_BIOME_registry).any()):
        raise ValueError('Sample REGION_ID / MODEL_LEVEL / BIOME differs from registry')
    return d, registry


def region_pools(samples, registry, args):
    """Use all eligible CSV rows in each LOCAL/POOLED model region."""
    available = set(samples.REGION_ID.astype(str))
    chosen_ids = args.regions if args.regions is not None else available
    if not chosen_ids.issubset(available):
        raise ValueError(f'--regions absent from TRAIN CSV: {sorted(chosen_ids - available)}')
    chosen = registry.loc[registry.REGION_ID.isin(chosen_ids)].copy()
    if len(chosen) != len(chosen_ids):
        raise ValueError('Some TRAIN REGION_IDs do not exist in the 155-region GPKG')
    if not len(chosen):
        raise ValueError('No selected LOCAL/POOLED regions with TRAIN records')
    for r in chosen.itertuples(index=False):
        if r.MODEL_LEVEL not in ('LOCAL', 'POOLED'):
            raise ValueError(f'{r.REGION_ID}: BIOME shared fallback needs an entire '
                             'globally filtered BIOME pool, not selected-region CSV')
        assigned_n = int(samples.REGION_ID.eq(r.REGION_ID).sum())
        if assigned_n < args.min_samples or assigned_n > r.N_ASSIGNED:
            raise ValueError(f'{r.REGION_ID}: invalid TRAIN size N={assigned_n}; '
                             f'original N={r.N_ASSIGNED} in GPKG; minimum={args.min_samples}')
    # Keep the original 155-row registry intact. Model and CV accounting
    # use all eligible rows in the selected regions' TRAIN CSV.
    counts = samples.groupby('REGION_ID', observed=True).size()
    chosen['MODEL_TRAIN_N'] = chosen.REGION_ID.map(counts).astype(int)
    chosen['N_ASSIGNED'] = chosen.MODEL_TRAIN_N
    return chosen.reset_index(drop=True)


def geographic_groups(pool, k, seed):
    lat = np.deg2rad(pool.Latitude.to_numpy(float))
    lon = np.deg2rad(pool.Longitude.to_numpy(float))
    xyz = np.column_stack((np.cos(lat) * np.cos(lon),
                           np.cos(lat) * np.sin(lon), np.sin(lat)))
    if len(np.unique(np.round(xyz, 9), axis=0)) < k:
        raise ValueError('Fewer distinct geographic positions than K-means folds')
    with threadpool_limits(limits=1):
        groups = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(xyz)
    if len(np.unique(groups)) != k:
        raise ValueError('K-means returned fewer than k nonempty groups')
    return groups


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# Selection and final model fitting


def regressor(args, seed, params):
    return XGBRegressor(objective='reg:squarederror', tree_method='hist',
                        device=args.device, n_jobs=args.threads, random_state=seed,
                        importance_type='total_gain', verbosity=1, **params)


def cpu_data_prediction(model, data):
    """Use CPU inference on CPU pandas/numpy data, retaining GPU training.

    This avoids the XGBoost warning that a GPU-trained booster was given CPU
    data for inplace_predict. Only the fitted booster's prediction device is
    changed, *after training*. Training device (--device) is unchanged.
    """
    if model.get_params().get('device') == 'cuda':
        model.get_booster().set_param({'device': 'cpu'})
    return model.predict(data)


def cpu_data_neg_rmse(estimator, X, y):
    """Same scoring objective as sklearn's neg_root_mean_squared_error."""
    prediction = cpu_data_prediction(estimator, X)
    return -float(np.sqrt(np.mean((np.asarray(prediction) - np.asarray(y)) ** 2)))


def select_settings(train, features, args, seed):
    """Use only the supplied training rows for every selection step."""
    usable = [f for f in features if train[f].nunique(dropna=True) > 1]
    if not usable or train.AGE.nunique() < 2:
        raise ValueError('Selection requires variable predictors and ages')
    if len(train) < args.inner_folds:
        raise ValueError('Not enough training rows for inner CV')
    x, y = train[usable], train.AGE.to_numpy(float)
    inner = KFold(n_splits=args.inner_folds, shuffle=True, random_state=seed)
    base = regressor(args, seed, {})
    search = RandomizedSearchCV(
        base, SEARCH_SPACE, n_iter=args.trials, cv=inner, random_state=seed,
        scoring=cpu_data_neg_rmse, n_jobs=1, refit=False, error_score='raise')
    search.fit(x, y)
    params = search.best_params_
    selected = usable
    if len(usable) > args.min_features:
        selector = RFECV(base.set_params(**params), step=args.rfe_step,
                         min_features_to_select=args.min_features, cv=inner,
                         scoring=cpu_data_neg_rmse, n_jobs=1)
        selector.fit(x, y)
        selected = [f for f, keep in zip(usable, selector.support_) if keep]
    return dict(features=selected, best_params=params,
                inner_search_RMSE=-float(search.best_score_))


def fit_model(train, settings, args, seed):
    return regressor(args, seed, settings['best_params']).fit(
        train[settings['features']], train.AGE.to_numpy(float))


def verified_model(folder, signature, row):
    """Load a native Booster and verify its relationship to the region."""
    info = load_json(folder / 'model_info.json')
    path = folder / 'model.json'
    if (info['signature'] != signature or info['REGION_ID'] != row.REGION_ID
            or ' '.join(info['REGION_NAME'].split()) != ' '.join(str(row.REGION_NAME).split())
            or info['training_samples'] != row.MODEL_TRAIN_N
            or info['N_ASSIGNED'] != row.N_ASSIGNED or info['n_assigned'] != row.N_ASSIGNED
            or info['MODEL_LEVEL'] != row.MODEL_LEVEL or info['MODEL_BIOME'] != row.MODEL_BIOME
            or info['model_sha256'] != sha256(path)):
        raise ValueError(f'Inconsistent model or run metadata: {folder}')
    booster = xgb.Booster(model_file=str(path))
    names = info['features']
    if (not isinstance(names, list) or not names or
            not all(isinstance(s, str) and s.strip() for s in names)
            or len(set(names)) != len(names) or booster.num_features() != len(names)
            or booster.feature_names != names or
            booster.num_boosted_rounds() != int(info['n_estimators'])):
        raise ValueError(f'Invalid feature order or number of trees: {folder}')
    return info, booster


def final_model(pool, row, features, args, signature, seed):
    """Select settings on the regional training pool and save the final native Booster."""
    rid = row.REGION_ID
    folder = args.output / rid
    folder.mkdir(parents=True, exist_ok=True)
    path, meta = folder / 'model.json', folder / 'model_info.json'
    if not (args.resume and meta.is_file() and path.is_file()):
        choice = select_settings(pool, features, args, seed)
        model = fit_model(pool, choice, args, seed)
        tmp = folder / 'model.tmp.json'
        model.get_booster().save_model(str(tmp))
        tmp.replace(path)
        policy = ('Train-only selection within each outer fold' if args.cv_mode == 'nested'
                  else 'Full-pool selection before CV; non-nested')
        info = dict(signature=signature, REGION_ID=rid, REGION_NAME=str(row.REGION_NAME),
                    MODEL_LEVEL=str(row.MODEL_LEVEL), MODEL_BIOME=int(row.MODEL_BIOME),
                    training_samples=len(pool), N_ASSIGNED=len(pool), n_assigned=len(pool),
                    n_estimators=int(choice['best_params']['n_estimators']),
                    **choice, cv_selection_policy=policy, model_sha256=sha256(path))
        json_save(info, meta)
    return verified_model(folder, signature, row)


# Model verification and map export


def manifest_rows(config, manifest, registry):
    """Match selected TRAIN counts to the registry without replacing full-data counts."""
    if config.get('version') not in (VERSION, LEGACY):
        raise ValueError('Expected a spatial holdout run configuration')
    if manifest.get('complete') is not True or manifest.get('signature') != digest(config):
        raise ValueError('Missing, incomplete or incompatible selected model manifest')
    if (manifest['training_sha256'] != config['input'][-1]
            or manifest['region_sha256'] != config['region_map'][-1]
            or manifest['training_csv'] != config['input'][0]
            or manifest['region_map'] != config['region_map'][0]):
        raise ValueError('Inconsistent TRAIN or region metadata')
    records = manifest['models']
    ids = [r['REGION_ID'] for r in records]
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(REGION_IDS):
        raise ValueError('Invalid or duplicate selected region IDs')
    requested = config.get('selected_regions') or config['arguments'].get('regions')
    if requested and set(ids) != set(requested):
        raise ValueError('Incomplete selected model inventory')
    selected = registry.loc[registry.REGION_ID.isin(ids)].copy()
    if len(selected) != len(ids) or not selected.MODEL_LEVEL.isin(['LOCAL', 'POOLED']).all():
        raise ValueError('Only selected LOCAL/POOLED models can be deployed')
    counts = {r['REGION_ID']: r['training_samples'] for r in records}
    train_n = selected.REGION_ID.map(counts)
    if (train_n <= 0).any() or (train_n > selected.N_ASSIGNED).any():
        raise ValueError('Invalid selected TRAIN sample counts')
    selected['N_ASSIGNED'] = selected['MODEL_TRAIN_N'] = train_n
    return selected.reset_index(drop=True)


def check_mapping_export(folder, region_path, manifest=None):
    """Audit the files required by the selected-region mapping script."""
    config = load_json(folder / CONFIG)
    for_deployment = manifest is None
    if for_deployment:
        manifest = load_json(folder / MANIFEST)
    registry = read_region_map(region_path, mapping=for_deployment)
    chosen = manifest_rows(config, manifest, registry)
    if (region_path.resolve() != Path(manifest['region_map']).resolve()
            or sha256(region_path) != manifest['region_sha256']
            or sha256(manifest['training_csv']) != manifest['training_sha256']):
        raise ValueError('The region map or TRAIN CSV differs from the original run')
    if (chosen.MODEL_TRAIN_N < 200).any():
        message = 'The mapping script requires at least 200 TRAIN samples per model'
        if for_deployment:
            raise ValueError(message)
        log(f'Pilot models only. {message}.')
    status = pd.read_csv(folder / STATUS, encoding='utf-8-sig', keep_default_na=False)
    if sorted(status.REGION_ID) != sorted(chosen.REGION_ID) or not status.FIT_STATUS.eq('OK').all():
        raise ValueError('Wait for all selected TRAIN models to finish')
    record_by_id = {r['REGION_ID']: r for r in manifest['models']}
    signature = manifest['signature']
    used = set()
    for row in chosen.itertuples(index=False):
        rid = row.REGION_ID
        info, booster = verified_model(folder / rid, signature, row)
        if info != record_by_id[rid]:
            raise ValueError(f'{rid}: model_info.json differs from selected_models.json')
        fs = info['features']
        if not set(fs).issubset(config['features']):
            raise ValueError(f'{rid}: predictors absent from run_config.json')
        # Match the mapper's CPU DMatrix and in-place prediction tests.
        booster.set_param({'device': 'cpu', 'nthread': 1})
        x = np.ones((1, len(fs)), dtype='float32')
        pred = booster.predict(xgb.DMatrix(x, feature_names=fs, nthread=1))
        direct = booster.inplace_predict(x, validate_features=False)
        if (pred.shape != (1,) or not np.isfinite(pred[0])
                or not np.allclose(pred, direct, rtol=1e-6, atol=1e-5)):
            raise ValueError(f'{rid}: invalid scalar predictions for mapping')
        used.update(fs)
    log(f'Model checks passed: {len(chosen)} selected regions, {len(used)} distinct predictors.')
    return config, used


def export_raster_paths(folder, config, used):
    """Use only traceable raster paths. The mapper manages AGB separately."""
    table = Path(config['input'][0])
    manifest = table.with_suffix('.features.json')
    names = used - {'AGB'}
    if not names:
        return
    if not manifest.is_file():
        return
    try:
        audit = load_json(manifest)
        if Path(audit['output']).resolve() != table.resolve():
            raise ValueError('The predictor manifest describes a different sample table')
        items = {entry['feature']: entry for entry in audit['feature_sources']}
        paths = {}
        for feature in sorted(names):
            entry = items[feature]
            raster = Path(entry['raster']).expanduser()
            if entry['source'] != 'raster' or not raster.is_absolute():
                raise ValueError(f'{feature} has no unique absolute training raster path')
            paths[feature] = str(raster)
        if len(set(paths.values())) != len(paths):
            raise ValueError('Duplicate training raster paths')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        log(f'Cannot infer all predictor paths: {exc}. Check --raster-map manually.')
        return
    json_save(paths, folder / 'raster_map.json')
    log('Raster paths exported. Use --raster-map with the mapper and verify the raster metadata.')


def export_for_map(source, target, region_path):
    """Stage an existing run, verify the staged files, then publish together."""
    if source == target or source in target.parents or target in source.parents:
        raise ValueError('Use separate source and destination directories')
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f'Preserving existing models in {target}. Archive the previous run or choose another --output.')
    manifest = load_json(source / MANIFEST)
    config = load_json(source / CONFIG)
    registry = pd.read_csv(source / REGISTRY, encoding='utf-8-sig', keep_default_na=False)
    chosen = manifest_rows(config, manifest, registry)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.map_export_', dir=target.parent) as tmp:
        stage = Path(tmp) / 'models'
        stage.mkdir()
        for name in (CONFIG, REGISTRY, STATUS, MANIFEST):
            shutil.copy2(source / name, stage / name)
        for rid in chosen.REGION_ID:
            (stage / rid).mkdir()
            for name in ('model.json', 'model_info.json'):
                shutil.copy2(source / rid / name, stage / rid / name)
        config, used = check_mapping_export(stage, region_path)
        export_raster_paths(stage, config, used)
        stage.rename(target)


def importance_table(info, booster, features):
    """Normalize split gain within one final mapping model, never across folds."""
    selected = set(info['features'])
    raw = booster.get_score(importance_type='total_gain')
    if not set(raw) <= selected <= set(features):
        raise ValueError(f'Unknown feature in {info["REGION_ID"]}')
    gains = np.array([raw.get(f, 0.) for f in features], dtype=float)
    if not np.isfinite(gains).all() or np.any(gains < 0):
        raise ValueError('Invalid XGBoost gain')
    pct = 100. * gains / gains.sum() if gains.sum() > 0 else np.full(len(gains), np.nan)
    table = pd.DataFrame(dict(REGION_ID=info['REGION_ID'], feature=features,
                              selected=[f in selected for f in features],
                              total_gain=gains, relative_gain_pct=pct))
    return table.sort_values(['total_gain', 'selected'], ascending=False, kind='stable')


# Random and spatial cross-validation


def outer_splits(pool, method, folds, seed):
    if method == 'random':
        splits = list(KFold(n_splits=folds, shuffle=True, random_state=seed).split(pool))
    else:
        labels = geographic_groups(pool, folds, seed + 100)
        splits = [(np.flatnonzero(labels != j), np.flatnonzero(labels == j))
                  for j in range(folds)]
    tested = np.concatenate([te for _, te in splits])
    if not np.array_equal(np.sort(tested), np.arange(len(pool))):
        raise RuntimeError(f'Invalid {method} fold coverage')
    return splits


def predict_fold(train, test, info, features, args, method, fold, seed):
    """Reuse the feature list and parameters in fixed mode, always refit the trees."""
    rid = info['REGION_ID']
    path = args.output / 'checkpoints' / rid / f'{method}_{fold:02d}.json'
    train_hash = hashlib.sha256(train.SOURCE_ROW.to_numpy().tobytes()).hexdigest()
    key = digest([info['signature'], info['model_sha256'], rid, method, fold,
                  train_hash, test.SOURCE_ROW.tolist()])
    saved = load_json(path) if args.resume and path.is_file() else {}
    if saved.get('key') != key:
        settings = info
        if args.cv_mode == 'nested':
            settings = select_settings(train, features, args, seed)
        model = fit_model(train, settings, args, seed)
        prediction = cpu_data_prediction(model, test[settings['features']])
        saved = dict(key=key, predictions=prediction.tolist())
        if args.cv_mode == 'nested':
            saved['selection'] = settings
        json_save(saved, path)
    result = np.asarray(saved['predictions'], dtype=float)
    if result.shape != (len(test),) or not np.isfinite(result).all():
        raise RuntimeError(f'Invalid predictions in {path}')
    return result


def evaluate(pool, info, features, args, seed):
    """Obtain one out-of-fold prediction for each assigned TRAIN plot per method."""
    rid = info['REGION_ID']
    if not pool.REGION_ID.eq(rid).all() or info['MODEL_LEVEL'] not in ('LOCAL', 'POOLED'):
        raise ValueError(f'{rid}: invalid holdout training pool')
    ids = pool.SOURCE_ROW.to_numpy()
    predictions, diagnostics = {}, []
    for method in METHODS:
        batches = []
        splits = outer_splits(pool, method, args.folds, seed)
        for fold, (tr, te) in enumerate(splits, 1):
            if len(tr) + len(te) != len(pool) or np.intersect1d(tr, te).size:
                raise RuntimeError(f'Invalid split in {rid}, {method}, fold {fold}')
            diag = dict(REGION_ID=rid, method=method, fold=fold, N_pool=len(pool),
                        N_train=len(tr), N_test=len(te), N_scored_test=len(te))
            if len(tr) < max(30, args.inner_folds + 2):
                raise ValueError(f'Too few training rows in {rid}, {method}, fold {fold}')
            seed_fold = seed + (1000 if method == 'random' else 2000) + fold
            part = pool.iloc[te]
            pred = predict_fold(pool.iloc[tr], part, info, features, args, method, fold, seed_fold)
            keep = ['SOURCE_ROW', 'REGION_ID', 'MODEL_BIOME', 'Longitude', 'Latitude', 'year']
            batch = part[[c for c in keep if c in part]].copy()
            batch['observed_AGE'] = part.AGE.to_numpy(float)
            batch['predicted_AGE'] = pred
            batch['fold'] = fold
            batches.append(batch)
            metrics = scores(batch.observed_AGE, pred)
            metrics.pop('N')
            diagnostics.append(dict(**diag, status='OK', **metrics))
        combined = pd.concat(batches, ignore_index=True)
        if (combined.SOURCE_ROW.duplicated().any()
                or set(combined.SOURCE_ROW) != set(ids)):
            raise RuntimeError(f'{rid}: incomplete or duplicate {method} predictions')
        predictions[method] = combined
    return predictions, pd.DataFrame(diagnostics)


# Figures and evaluation tables


INK, MUTED, RULE = '#192F3D', '#465E69', '#DCE5E7'
TEAL = '#147C77'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
    'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelsize': 7.4, 'ytick.labelsize': 7.4, 'axes.axisbelow': True,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'savefig.facecolor': 'white',
})


def save_figure(fig, stem, dpi):
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(stem.with_suffix('.png'), dpi=dpi)
    finally:
        plt.close(fig)


def number(value, fmt='.2f'):
    return format(value, fmt) if np.isfinite(value) else 'NA'


def bin_counts(x, y, width):
    """Count all paired observations in fixed, zero-anchored age bins."""
    xy = np.floor(np.column_stack((x, y)) / width).astype(np.int64)
    _, indices, counts = np.unique(xy, axis=0, return_inverse=True, return_counts=True)
    return counts[np.ravel(indices)]


def paired_scatter(frames, title, stem, args, density):
    """Plot all observations for density, using identical axes and color limits."""
    x = frames['random'].observed_AGE.to_numpy(float)
    ys = [frames[m].predicted_AGE.to_numpy(float) for m in METHODS]
    lower = min(0., x.min(), *(y.min() for y in ys))
    upper = max(x.max(), *(y.max() for y in ys))
    span = max(10., upper - lower)
    ticks = ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lower, upper)
    lo, hi = lower - .015 * span, upper + .035 * span
    ticks = ticks[(ticks >= lo) & (ticks <= hi)]
    ix = np.arange(len(x))
    if not density and args.plot_max and len(x) > args.plot_max:
        ix = np.random.default_rng(args.seed).choice(len(x), args.plot_max, replace=False)
    if density:
        counts = [bin_counts(x, y, args.bin_years) for y in ys]
        peak = int(max(c.max() for c in counts))
        cmap = colors.ListedColormap(plt.get_cmap('viridis')(np.linspace(.12, .96, 256)))
        norm = colors.LogNorm(vmin=1, vmax=max(2, peak))

    w, h = (7.30 if density else 6.78), 4.23
    fig = plt.figure(figsize=(w, h))
    side, base = 2.73, .53
    lefts = (.64, 3.80)
    fig.text(.64/w, 3.995/h, str(title), fontsize=8.2, color=MUTED, va='center')
    fig.add_artist(plt.Line2D([.64/w, 6.53/w], [3.845/h]*2,
                              transform=fig.transFigure, color=RULE, lw=.8))
    fig.add_artist(plt.Line2D([5.80/w, 6.04/w], [3.995/h]*2,
                              transform=fig.transFigure, color=INK, ls=(0, (4, 3)), lw=.9))
    fig.text(6.10/w, 3.995/h, '1:1 line', fontsize=7.6, va='center', color=MUTED)

    for i, method in enumerate(METHODS):
        left = lefts[i]
        ax = fig.add_axes([left/w, base/h, side/w, side/h])
        y = ys[i]
        stat = scores(x, y)
        fig.text(left/w, 3.635/h, f'({chr(97+i)})  {LABELS[method]}',
                 fontsize=10.2, va='center')
        summary = (f'R\u00b2 {number(stat["R2"], ".3f")}    '
                   f'RMSE {number(stat["RMSE"], ".1f")} yr    MAE {number(stat["MAE"], ".1f")} yr')
        fig.text(left/w, 3.402/h, summary, fontsize=7.8, color=MUTED, va='center')
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect='equal',
               xlabel='Observed forest age (years)', xticks=ticks, yticks=ticks)
        if i == 0:
            ax.set_ylabel('Predicted forest age (years)')
        ax.grid(color=RULE, lw=.48, alpha=.75)
        size = float(np.clip(230 / np.sqrt(len(ix)), 1.65, 12))
        if density:
            z = counts[i]
            order = np.argsort(z, kind='stable')
            ax.scatter(x[order], y[order], s=size, c=z[order], cmap=cmap, norm=norm,
                       linewidths=0, rasterized=True, zorder=2)
        else:
            ax.scatter(x[ix], y[ix], color=TEAL, s=size, linewidths=0,
                       alpha=float(np.clip(18/np.sqrt(len(ix)), .12, .67)), rasterized=True)
        ax.plot([lo, hi], [lo, hi], color=INK, ls=(0, (4, 3)), lw=.9, zorder=3)
    if density:
        cax = fig.add_axes([6.73/w, base/h, .098/w, side/h])
        if peak == 1:
            cax.set_facecolor(cmap(0.))
            cax.set(xticks=[], yticks=[.5], yticklabels=['1'])
            cax.yaxis.tick_right()
        else:
            values = np.unique(np.rint(np.geomspace(1, peak, min(5, peak))).astype(int))
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
            bar.set_ticks(values, labels=[f'{v:,}' for v in values])
            bar.ax.minorticks_off()
            bar.outline.set_visible(False)
            bar.ax.tick_params(length=2, pad=2, labelsize=7.2)
        fig.text(6.91/w, 3.55/h, 'Plots per\nbin', ha='center', va='center', fontsize=7.4)
        width = f'{args.bin_years:g}'
        fig.text(6.91/w, 3.35/h, f'{width}\u00d7{width} yr', ha='center', fontsize=6.8, color=MUTED)
    save_figure(fig, stem, args.dpi)


def importance_chart(table, stem, dpi):
    part = table.loc[table.selected].sort_values('total_gain', ascending=True)
    rid = part.REGION_ID.iloc[0]
    h = max(2.6, .235 * len(part) + 1.13)
    fig = plt.figure(figsize=(4.20, h))
    ax = fig.add_axes([.71/4.2, .47/h, 3.24/4.2, (h-.99)/h])
    fig.text(.71/4.2, 1-.27/h, f'{rid}   |   Final model', fontsize=10, weight='bold')
    pct = part.relative_gain_pct.to_numpy(float)
    if np.isfinite(pct).any():
        highest = pct.max()
        ax.barh(part.feature, pct, height=.64, color=TEAL, zorder=2)
        ax.set_xlim(0, highest*1.23)
        for i, v in enumerate(pct):
            label = '<0.1' if 0 < v < .05 else f'{v:.1f}'
            ax.text(v + highest*.017, i, label, fontsize=7.3, va='center')
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.tick_params(axis='y', length=0, labelsize=8.0)
        ax.grid(axis='x', color=RULE, lw=.48)
        ax.set_xlabel('Share of total split gain (%)')
        ax.margins(y=.04)
    else:
        ax.axis('off')
        ax.text(.5, .5, 'No positive split gain', ha='center', va='center', transform=ax.transAxes)
    save_figure(fig, stem, dpi)


def check_frames(frames, chosen, folds, source_ids=None):
    """Align panels by plot ID and reject missing, duplicate or unpaired data."""
    expected = dict(zip(chosen.REGION_ID, chosen.N_ASSIGNED))
    reference = None
    for method in METHODS:
        frame = frames[method].sort_values('SOURCE_ROW').reset_index(drop=True)
        cols = ['SOURCE_ROW', 'REGION_ID', 'MODEL_BIOME', 'observed_AGE']
        if (frame[cols].isna().any().any() or frame.SOURCE_ROW.duplicated().any()
                or not np.isfinite(frame[['observed_AGE', 'predicted_AGE']].to_numpy(float)).all()
                or not frame.fold.isin(range(1, folds + 1)).all()
                or frame.REGION_ID.value_counts().to_dict() != expected):
            raise ValueError(f'Invalid {method} out-of-fold records')
        if source_ids is not None and set(frame.SOURCE_ROW) != source_ids:
            raise ValueError(f'Unexpected plot identities in {method} CV')
        if reference is not None and not reference.equals(frame[cols]):
            raise ValueError('Random and spatial CV must use the same plots and observations')
        reference = frame[cols]
        frames[method] = frame


def save_diagnostics(detail, expected_n, folds, out):
    """Keep fold checks in the original CSVs and out of the console."""
    totals = (detail.groupby(['method', 'fold'], as_index=False)
              .agg(N_train=('N_train', 'sum'), N_test=('N_test', 'sum'),
                   N_scored_test=('N_scored_test', 'sum'), N_total=('N_pool', 'sum')))
    if (len(totals) != 2 * folds or not (
            (totals.N_train + totals.N_test == expected_n)
            & totals.N_total.eq(expected_n)
            & totals.N_test.eq(totals.N_scored_test)).all()):
        raise RuntimeError('Selected-region fold totals do not match all TRAIN records')
    csv_save(detail, out / 'fold_diagnostics.csv')
    csv_save(totals, out / 'fold_partition_totals.csv')


def save_method_metrics(rows, method, chosen, out):
    """Keep the original region and biome summaries available to downstream users."""
    fields = ['N', 'R2', 'RMSE', 'MAE', 'Bias', 'r']
    metrics = pd.DataFrame([r for r in rows if r['method'] == method])
    regional = metrics.loc[metrics.scope.eq('REGION_ID'), ['group', *fields]]
    region = chosen[['REGION_ID', 'MODEL_LEVEL', 'MODEL_BIOME']].rename(
        columns={'MODEL_BIOME': 'BIOME_ID'})
    regional = region.merge(regional.rename(columns={'group': 'REGION_ID'}), on='REGION_ID')
    overall = metrics.loc[metrics.scope.eq('overall'), fields].copy()
    overall['REGION_ID'], overall['MODEL_LEVEL'], overall['BIOME_ID'] = 'SELECTED_REGIONS', 'AGGREGATED', np.nan
    csv_save(pd.concat([regional, overall], ignore_index=True),
             out / f'{method}_metrics_by_region_and_global.csv')
    biome = metrics.loc[metrics.scope.eq('MODEL_BIOME'), ['group', *fields]]
    csv_save(biome.rename(columns={'group': 'BIOME_ID'}), out / f'{method}_metrics_by_biome.csv')


def write_report(frames, chosen, models, args):
    out = args.output / 'evaluation'
    figures = args.output / 'figures'
    settings, importance = [], []
    for info, table in models:
        settings.append({k: info[k] for k in ('REGION_ID', 'MODEL_LEVEL', 'MODEL_BIOME',
                         'training_samples', 'N_ASSIGNED', 'inner_search_RMSE')} |
                        info['best_params'] | {'n_features': len(info['features']),
                                                'features': ';'.join(info['features'])})
        importance.append(table)
    csv_save(pd.DataFrame(settings), out / 'final_model_settings.csv')
    csv_save(pd.concat(importance, ignore_index=True), out / 'final_model_importance.csv')

    overall = 'SELECTED_REGIONS'
    rows = []
    for method, frame in frames.items():
        def metric(part, scope, group):
            return dict(method=method, cv_mode=args.cv_mode, scope=scope, group=group,
                        **scores(part.observed_AGE, part.predicted_AGE))
        summary = metric(frame, 'overall', overall)
        rows.append(summary)
        for col in ('REGION_ID', 'MODEL_BIOME'):
            rows.extend(metric(part, col, key) for key, part in frame.groupby(col))
        save_method_metrics(rows, method, chosen, out)
        log(f'{LABELS[method]}  R2={number(summary["R2"], ".3f")}  '
            f'RMSE={number(summary["RMSE"])} yr  MAE={number(summary["MAE"])} yr')
    csv_save(pd.DataFrame(rows), out / 'cv_metrics.csv')

    def plot_pair(data, title, stem):
        paired_scatter(data, title, figures / 'density' / stem, args, True)

    if len(chosen) > 1:
        plot_pair(frames, 'Selected regions', overall)
    if args.figures == 'all' or len(chosen) == 1:
        for info, table in models:
            rid = info['REGION_ID']
            subset = {key: f.loc[f.REGION_ID.eq(rid)] for key, f in frames.items()}
            plot_pair(subset, rid, rid)
            importance_chart(table, figures / 'variable_importance' / rid, args.dpi)
    json_save(dict(cv_mode=args.cv_mode, folds=args.folds, regions=len(chosen),
                   source_run=str(args.from_run or args.output), dpi=args.dpi,
                   bin_width_years=args.bin_years, scatter_draw_limit=args.plot_max,
                   density='Raw plot count per square bin, common log color scale within each pair',
                   importance='Final fitted Booster total_gain normalized within model',
                   scoring='One out-of-fold prediction per selected TRAIN plot per method',
                   bias='Predicted minus observed, in years'),
              out / 'report_metadata.json')


def select_regions(registry, ids):
    if not ids:
        return registry
    missing = ids - set(registry.REGION_ID)
    if missing:
        raise ValueError(f'Unknown regions: {sorted(missing)}')
    return registry.loc[registry.REGION_ID.isin(ids)].copy()


def report_from_run(args):
    """Use archived OOF predictions and final Boosters without retraining."""
    src = args.from_run
    config = load_json(src / CONFIG)
    if config.get('version') not in (LEGACY, VERSION):
        raise ValueError('Unsupported run_config.json version')
    if args.output == src or src in args.output.parents:
        raise ValueError('Use a separate output directory for the new report')
    opts = config['arguments']
    args.cv_mode = opts.get('cv_mode', 'fixed')
    args.folds = int(opts['folds'])
    args.seed = int(opts['seed'])
    signature = digest(config)
    manifest = load_json(src / MANIFEST)
    registry = pd.read_csv(src / REGISTRY, encoding='utf-8-sig', keep_default_na=False,
                           dtype={'REGION_NAME': str})
    available = manifest_rows(config, manifest, registry)
    records = {r['REGION_ID']: r for r in manifest['models']}
    chosen = select_regions(available, args.regions)
    frames = {}
    for method in METHODS:
        path = src / 'evaluation' / f'{method}_OOF_predictions.csv'
        frame = pd.read_csv(path, encoding='utf-8-sig')
        frames[method] = frame.loc[frame.REGION_ID.isin(chosen.REGION_ID)].copy()
    check_frames(frames, chosen, args.folds)
    models = []
    for row in chosen.itertuples(index=False):
        info, booster = verified_model(src / row.REGION_ID, signature, row)
        if info != records[row.REGION_ID]:
            raise ValueError(f'{row.REGION_ID}: inconsistent selected model metadata')
        models.append((info, importance_table(info, booster, config['features'])))
    set_output(args, 'report_config.json',
               dict(source=str(src), signature=signature, regions=chosen.REGION_ID.tolist()))
    announce(args, len(chosen))
    write_report(frames, chosen, models, args)


# Run management and command line


def set_output(args, filename, config):
    folder = args.output
    path = folder / filename
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if load_json(path) != config:
            raise ValueError(f'Incompatible settings in {folder}. '
                             'Archive the previous run or choose another --output.')
    elif any(folder.iterdir()):
        raise ValueError(f'Unrecognized output directory: {folder}. Use an empty folder.')
    json_save(config, path)


def run_config(args, features):
    """Record all inputs that can affect the fitted models or the fold predictions."""
    keys = ('seed', 'folds', 'inner_folds', 'trials', 'rfe_step', 'min_features',
            'min_samples', 'threads', 'device', 'cv_mode')
    options = {key: getattr(args, key) for key in keys}
    options['regions'] = sorted(args.regions) if args.regions else None
    packages = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, xgboost=xgb.__version__)
    return dict(version=VERSION, input=file_identity(args.input), region_map=file_identity(args.region_map),
                features=features, search_space=SEARCH_SPACE, packages=packages, arguments=options)


def announce(args, count):
    label = 'Fixed settings' if args.cv_mode == 'fixed' else 'Nested selection'
    unit = 'model' if count == 1 else 'models'
    message = f'{count} {unit} | {label} | {args.folds}-fold random and spatial CV'
    if not args.from_run:
        message += f' | {args.trials} candidates x {args.inner_folds} inner folds'
    log(message)


def train(args, features):
    """Fit every selected model on its complete TRAIN pool, then run internal CV."""
    samples, registry = read_data(args, features)
    chosen = region_pools(samples, registry, args)
    if args.check_only:
        log(f'TRAIN input checks passed: {len(chosen)} selected regions.')
        return
    config = run_config(args, features)
    config['selected_regions'] = chosen.REGION_ID.tolist()
    config['test'] = None  # Keep the original config signature compatible with no-TEST runs.
    signature = digest(config)
    manifest_path = args.output / MANIFEST
    if manifest_path.exists() and load_json(manifest_path).get('signature') != signature:
        raise ValueError('Archive the previous holdout run before reusing this directory.')
    set_output(args, CONFIG, config)
    # A partial training run must never be treated as a finished map run.
    json_save(dict(version=VERSION, complete=False, signature=signature), manifest_path)
    csv_save(registry[REGISTRY_COLUMNS], args.output / REGISTRY)
    announce(args, len(chosen))
    parts, models, diagnostics, status = {m: [] for m in METHODS}, [], [], []
    for i, row in enumerate(chosen.itertuples(index=False), 1):
        rid = row.REGION_ID
        seed = args.seed + zlib.crc32(rid.encode('utf-8')) % 100000
        # All rows in each LOCAL/POOLED pool belong to the selected region.
        mask = samples.REGION_ID.eq(rid)
        pool = samples.loc[mask].reset_index(drop=True)
        log(f'[{i}/{len(chosen)}] {rid}')
        try:
            info, booster = final_model(pool, row, features, args, signature, seed)
            tables, diag = evaluate(pool, info, features, args, seed)
            models.append((info, importance_table(info, booster, features)))
            for method in METHODS:
                parts[method].append(tables[method])
            diagnostics.append(diag)
            status.append(dict(REGION_ID=rid, FIT_STATUS='OK'))
        except Exception as exc:
            status.append(dict(REGION_ID=rid, FIT_STATUS='FAILED', ERROR=str(exc)))
            raise RuntimeError(f'{rid}: {exc}') from exc
        finally:
            csv_save(pd.DataFrame(status), args.output / STATUS)
    frames = {m: pd.concat(parts[m], ignore_index=True) for m in METHODS}
    expected = set(samples.loc[samples.REGION_ID.isin(chosen.REGION_ID), 'SOURCE_ROW'])
    check_frames(frames, chosen, args.folds, expected)
    out = args.output / 'evaluation'
    for m in METHODS:
        csv_save(frames[m], out / f'{m}_OOF_predictions.csv')
    save_diagnostics(pd.concat(diagnostics, ignore_index=True), len(expected), args.folds, out)
    write_report(frames, chosen, models, args)
    deploy = dict(
        version=VERSION, complete=True, signature=signature,
        training_csv=str(args.input), training_sha256=config['input'][-1],
        region_map=str(args.region_map), region_sha256=config['region_map'][-1],
        test_csv=None, test_sha256=None,  # Legacy manifest fields; no TEST is used.
        candidate_features=features, search_space=SEARCH_SPACE,
        models=[info for info, _ in models])
    saved, used = check_mapping_export(args.output, args.region_map, manifest=deploy)
    export_raster_paths(args.output, saved, used)
    json_save(deploy, manifest_path)


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input', type=Path, default=TRAIN_CSV)
    p.add_argument('--region-map', type=Path, default=MAP_REGIONS)
    p.add_argument('--output', type=Path, help=f'Regional TRAIN model directory. Default: {MAP_MODELS}')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--export-for-map', type=Path, metavar='RUN',
                      help='Export completed models to the map directory without retraining')
    mode.add_argument('--check-export', type=Path, metavar='RUN',
                      help='Verify a selected-region holdout model directory and exit')
    mode.add_argument('--from-run', type=Path, help='Replot a complete v4 or v5 run without training')
    mode.add_argument('--check-only', action='store_true', help='Check inputs and region sample counts')
    add_training_options(p)
    p.add_argument('--exclude-features', default='', help='Example: TWI,TRI')
    p.add_argument('--regions', default='', help='Comma-separated IDs, e.g. REG_001,REG_005')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--plot-max', type=int, default=0,
                   help='Retained for command compatibility; density figures use all plots.')
    p.add_argument('--bin-years', type=float, default=5., help='Width on both axes of density bins')
    p.add_argument('--dpi', type=int, default=450, help='PNG resolution')
    p.add_argument('--figures', choices=['all', 'summary'], default='all',
                   help='Summary skips regional figures in multi-region runs')
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    args.regions = {x.strip() for x in args.regions.split(',') if x.strip()} or None
    args.region_map = args.region_map.expanduser().resolve()
    if args.check_export or args.export_for_map:
        if args.regions:
            p.error('Export and audit use all models in selected_models.json')
        if args.check_export:
            check_mapping_export(args.check_export.expanduser().resolve(), args.region_map)
        else:
            target = (args.output or MAP_MODELS).expanduser().resolve()
            export_for_map(args.export_for_map.expanduser().resolve(), target, args.region_map)
            log(f'Mapping models: {target}')
        return
    if (not 72 <= args.dpi <= 1200 or args.plot_max < 0
            or not np.isfinite(args.bin_years) or args.bin_years <= 0):
        p.error('Require 72..1200 dpi, nonnegative plot-max and positive bin-years')
    if args.from_run:
        args.from_run = args.from_run.expanduser().resolve()
        default = args.from_run.with_name(args.from_run.name + '_report')
    else:
        default = MAP_MODELS
    args.output = (args.output or default).expanduser().resolve()
    if args.from_run:
        report_from_run(args)
    else:
        if (min(args.folds, args.inner_folds) < 2 or args.threads < 1 or args.seed < 0
                or min(args.trials, args.rfe_step, args.min_features, args.min_samples) < 1
                or args.trials > int(np.prod([len(v) for v in SEARCH_SPACE.values()]))):
            p.error('Invalid seed, threads, fold count, sample size, trials or RFECV settings')
        excluded = {x.strip() for x in args.exclude_features.split(',') if x.strip()}
        if excluded - set(FEATURES):
            p.error(f'Unknown excluded predictors: {sorted(excluded - set(FEATURES))}')
        features = [f for f in FEATURES if f not in excluded]
        if not features:
            p.error('Keep at least one predictor')
        args.input = args.input.expanduser().resolve()
        train(args, features)
    if not args.check_only:
        log(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
