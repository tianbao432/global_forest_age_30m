#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train regional XGBoost models and evaluate every training-pool observation.

Select parameters and predictors once per model using the original 3-fold
search/RFECV. Refit each of 10 random and 10 geographic K-means folds.
Run 03_XGB_visualization.py afterwards to draw the saved results.

  python -u 01_GLOBAL_155_XGB_train.py --check-only
  python -u 01_GLOBAL_155_XGB_train.py --resume
"""
import argparse
import gc
import hashlib
import json
import re
import sqlite3
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold, RandomizedSearchCV
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

ROOT = Path('/data/global_carbon_sink/tianbao_age_mapping2020')
ECO = ROOT / 'Ecoregions'
TRAIN_CSV = ECO / 'data_pre/data/age_model_samples.csv'
MAP_MODELS = ECO / 'XGB/all_xgb'
MAP_REGIONS = ECO / 'Ecoregions_plot/07_RESOLVE_Model_Regions.gpkg'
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
    'SAND', 'ELEV', 'SLP', 'TWI', 'TRI','VPD',
]

# Edit this search space and the --trials setting to control the search.
SEARCH_SPACE = {
    'n_estimators': [400,600, 800],
    'max_depth': [3, 4, 5, 6, 8, 10],
    'learning_rate': [0.01, 0.02, 0.03, 0.05, 0.08],
    'min_child_weight': [1, 3, 5, 10, 15],
    'subsample': [0.65, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.65, 0.8, 0.9, 1.0],
    'reg_lambda': [0.5, 1.0, 3.0, 10.0, 20.0],
    'reg_alpha': [0.0, 0.1, 0.5, 1.0, 3.0],
}
VERSION = 'regional-age-v6-fullpool'
EVALUATION_VERSION = 'full-training-pool-v1'
FOLDS = 10
METHODS = ('random', 'kmeans')
LABELS = {'random': 'Random CV', 'kmeans': 'Spatial K-means CV'}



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
    if mapping:
        assigned = registry.groupby('MODEL_BIOME').N_ASSIGNED.transform('sum')
        required_n = registry.N_ASSIGNED.where(registry.MODEL_LEVEL.ne('BIOME'), assigned)
        bad = (~registry.MODEL_BIOME.between(1, 13) | registry.MODEL_TRAIN_N.lt(200)
               | registry.N_ASSIGNED.lt(0) | registry.MODEL_TRAIN_N.ne(required_n))
        if bad.any():
            raise ValueError(f'Invalid mapping pool counts: {registry.loc[bad, "REGION_ID"].tolist()}')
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

    registry = read_region_map(args.region_map, mapping=args.regions in (None, set(REGION_IDS)))
    merged = d[['REGION_ID', 'MODEL_LEVEL', 'MODEL_BIOME']].drop_duplicates().merge(
        registry, on='REGION_ID', how='left', suffixes=('_plot', '_registry'))
    if (merged.MODEL_LEVEL_registry.isna().any() or
            (merged.MODEL_LEVEL_plot != merged.MODEL_LEVEL_registry).any() or
            (merged.MODEL_BIOME_plot != merged.MODEL_BIOME_registry).any()):
        raise ValueError('Sample REGION_ID / MODEL_LEVEL / BIOME differs from registry')
    return d, registry


def region_pools(samples, registry, args):
    """Recreate R LOCAL/POOLED/BIOME pools and verify GPKG counts."""
    local = samples.groupby('REGION_ID', observed=True).size().to_dict()
    biome = samples.groupby('MODEL_BIOME', observed=True).size().to_dict()
    chosen = registry if args.regions is None else registry[registry.REGION_ID.isin(args.regions)]
    if chosen.empty:
        raise ValueError('No requested regions in the GPKG')
    errors = []
    for r in chosen.itertuples(index=False):
        assigned_n = int(local.get(r.REGION_ID, 0))
        pool_n = (int(biome.get(r.MODEL_BIOME, 0)) if r.MODEL_LEVEL == 'BIOME'
                  else assigned_n)
        if assigned_n != r.N_ASSIGNED or pool_n != r.MODEL_TRAIN_N:
            errors.append(f'{r.REGION_ID}: CSV assigned/train={assigned_n}/{pool_n}, '
                          f'GPKG assigned/train={r.N_ASSIGNED}/{r.MODEL_TRAIN_N}')
        if pool_n < args.min_samples or assigned_n == 0:
            errors.append(f'{r.REGION_ID}: insufficient samples, assigned={assigned_n}, pool={pool_n}')
    if errors:
        raise ValueError('Region pool mismatch or insufficient observations:\n' + '\n'.join(errors[:20]))
    return chosen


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


def regressor(args, seed, params):
    return XGBRegressor(objective='reg:squarederror', tree_method='hist',
                        device=args.device, n_jobs=args.threads, random_state=seed,
                        importance_type='total_gain', verbosity=1, **params)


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
        scoring='neg_root_mean_squared_error', n_jobs=1, refit=False, error_score='raise')
    search.fit(x, y)
    params = search.best_params_
    selected = usable
    if len(usable) > args.min_features:
        selector = RFECV(base.set_params(**params), step=args.rfe_step,
                         min_features_to_select=args.min_features, cv=inner,
                         scoring='neg_root_mean_squared_error', n_jobs=1)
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
            or info['N_ASSIGNED'] != row.N_ASSIGNED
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
    folder = args.output / row.REGION_ID
    folder.mkdir(parents=True, exist_ok=True)
    path, meta = folder / 'model.json', folder / 'model_info.json'
    if args.resume and meta.is_file() and path.is_file():
        log(f'{row.REGION_ID} | reuse verified final model')
    else:
        choice = select_settings(pool, features, args, seed)
        model = fit_model(pool, choice, args, seed)
        temp = folder / 'model.tmp.json'
        model.get_booster().save_model(str(temp))
        temp.replace(path)
        info = dict(signature=signature, REGION_ID=row.REGION_ID,
                    REGION_NAME=str(row.REGION_NAME), MODEL_LEVEL=str(row.MODEL_LEVEL),
                    MODEL_BIOME=int(row.MODEL_BIOME), training_samples=len(pool),
                    N_ASSIGNED=int(row.N_ASSIGNED),
                    n_estimators=int(choice['best_params']['n_estimators']),
                    **choice, model_sha256=sha256(path))
        json_save(info, meta)
        del model
    return verified_model(folder, signature, row)


def check_mapping_export(folder, region_path):
    """Check all mapper inputs before treating a 155-region run as complete."""
    config = load_json(folder / CONFIG)
    if config['region_map'][-1] != sha256(region_path):
        raise ValueError('The region GeoPackage differs from the training run')
    signature = digest(config)
    registry = read_region_map(region_path, mapping=True)
    saved = pd.read_csv(folder / REGISTRY, encoding='utf-8-sig', keep_default_na=False,
                        dtype={'REGION_ID': str, 'REGION_NAME': str})
    saved = saved[REGISTRY_COLUMNS].sort_values('REGION_ID').reset_index(drop=True)
    if not saved.eq(registry[REGISTRY_COLUMNS]).all().all() or len(saved) != 155:
        raise ValueError(f'{REGISTRY} does not match model_regions')
    status = pd.read_csv(folder / STATUS, encoding='utf-8-sig', keep_default_na=False)
    if (sorted(status.REGION_ID) != list(REGION_IDS) or not status.FIT_STATUS.eq('OK').all()):
        raise ValueError('Mapping needs 155 distinct completed regions with FIT_STATUS=OK')

    used = set()
    for row in registry.itertuples(index=False):
        rid = row.REGION_ID
        info, booster = verified_model(folder / rid, signature, row)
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
    log(f'Model checks passed: 155 regions, {len(used)} distinct predictors.')
    return config, used


def export_raster_paths(folder, config, used):
    """Use only traceable raster paths. The mapper manages AGB separately."""
    table = Path(config['input'][0])
    manifest = table.with_suffix('.features.json')
    names = used - {'AGB'}
    if not names:
        return
    if not manifest.is_file():
        log(f'No predictor manifest at {manifest}. Verify the mapper raster paths.')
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
    log('Raster paths exported. Use --raster-map with the mapper and verify EPSG:4326.')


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


def predict_fold(train, test, info, args, method, fold, seed):
    path = args.output / 'checkpoints' / info['REGION_ID'] / f'{method}_{fold:02d}.json'
    train_hash = hashlib.sha256(train.SOURCE_ROW.to_numpy().tobytes()).hexdigest()
    key = digest([info['signature'], info['model_sha256'], info['REGION_ID'], method,
                  fold, train_hash, test.SOURCE_ROW.tolist()])
    saved = load_json(path) if args.resume and path.is_file() else {}
    if saved.get('key') != key or set(saved) != {'key', 'predictions'}:
        model = fit_model(train, info, args, seed)
        model.get_booster().set_param({'device': 'cpu'})
        prediction = model.predict(test[info['features']])
        saved = dict(key=key, predictions=prediction.tolist())
        json_save(saved, path)
        del model
    result = np.asarray(saved['predictions'], dtype=float)
    if result.shape != (len(test),) or not np.isfinite(result).all():
        raise RuntimeError(f'Invalid predictions in {path}')
    return result


def evaluate(pool, info, args, seed):
    """Predict every held-out row, including the whole pool of each BIOME model."""
    rid = info['REGION_ID']
    predictions, diagnostics = {}, []
    columns = ['SOURCE_ROW', 'REGION_ID', 'MODEL_BIOME', 'Longitude', 'Latitude']
    if 'year' in pool.columns:
        columns.append('year')
    for method in METHODS:
        batches = []
        for fold, (tr, te) in enumerate(outer_splits(pool, method, FOLDS, seed), 1):
            if (not len(te) or len(tr) + len(te) != len(pool)
                    or np.intersect1d(tr, te).size):
                raise RuntimeError(f'Invalid split: {rid}/{method}/{fold}')
            if len(tr) < max(30, args.inner_folds + 2):
                raise ValueError(f'Too few training rows: {rid}/{method}/{fold}')
            seed_fold = seed + (1000 if method == 'random' else 2000) + fold
            part = pool.iloc[te]
            pred = predict_fold(pool.iloc[tr], part, info, args, method, fold, seed_fold)
            batch = part[columns].copy()
            batch.insert(0, 'MODEL_REGION_ID', rid)
            batch['observed_AGE'] = part.AGE.to_numpy(float)
            batch['predicted_AGE'] = pred
            batch['fold'] = fold
            batches.append(batch)
            metric = scores(batch.observed_AGE, pred)
            metric.pop('N')
            diagnostics.append(dict(REGION_ID=rid, method=method, fold=fold,
                                    N_train=len(tr), N_test=len(te), N_scored_test=len(te),
                                    status='OK', **metric))
        combined = pd.concat(batches, ignore_index=True).sort_values('SOURCE_ROW').reset_index(drop=True)
        if (len(combined) != len(pool) or combined.SOURCE_ROW.duplicated().any()
                or set(combined.SOURCE_ROW) != set(pool.SOURCE_ROW)
                or combined.fold.nunique() != FOLDS):
            raise RuntimeError(f'{rid}: incomplete or duplicate {method} predictions')
        predictions[method] = combined
    keys = ['MODEL_REGION_ID', 'SOURCE_ROW', 'REGION_ID', 'MODEL_BIOME', 'observed_AGE']
    if not predictions['random'][keys].equals(predictions['kmeans'][keys]):
        raise RuntimeError(f'{rid}: random and K-means observations differ')
    return predictions, pd.DataFrame(diagnostics)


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


def select_regions(registry, ids):
    if not ids:
        return registry
    missing = ids - set(registry.REGION_ID)
    if missing:
        raise ValueError(f'Unknown regions: {sorted(missing)}')
    return registry.loc[registry.REGION_ID.isin(ids)].copy()


def run_config(args, features):
    keys = ('seed', 'inner_folds', 'trials', 'rfe_step', 'min_features',
            'min_samples', 'threads', 'device')
    options = {key: getattr(args, key) for key in keys}
    options.update(folds=FOLDS, regions=sorted(args.regions) if args.regions else None)
    packages = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, xgboost=xgb.__version__)
    return dict(version=VERSION, input=file_identity(args.input),
                region_map=file_identity(args.region_map), features=features,
                search_space=SEARCH_SPACE, packages=packages, arguments=options)


def prepare_run(args, features):
    """Keep a compatible saved configuration intact so model signatures stay valid."""
    proposed = run_config(args, features)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / CONFIG
    if path.is_file():
        if not args.resume:
            raise ValueError(f'Existing run: {args.output}. Continue with --resume.')
        saved = load_json(path)
        fields = ('input', 'region_map', 'features', 'search_space', 'packages')
        compatible = (saved.get('version') in (VERSION, 'regional-age-v5')
                      and all(saved.get(k) == proposed[k] for k in fields)
                      and all(saved.get('arguments', {}).get(k) == v
                              for k, v in proposed['arguments'].items()))
        if not compatible:
            raise ValueError('Saved data or training settings differ. Use the original options '
                             'with --resume, or choose another --output.')
        return saved
    if any(args.output.iterdir()):
        raise ValueError(f'Unrecognized output directory without {CONFIG}: {args.output}')
    json_save(proposed, path)
    return proposed


def write_tables(frames, chosen, models, model_metrics, diagnostics, args, config):
    out = args.output / 'evaluation'
    settings, importance = [], []
    for info, table in models:
        settings.append({k: info[k] for k in ('REGION_ID', 'MODEL_LEVEL', 'MODEL_BIOME',
                         'training_samples', 'N_ASSIGNED', 'inner_search_RMSE')} |
                        info['best_params'] | {'n_features': len(info['features']),
                                              'features': ';'.join(info['features'])})
        importance.append(table)
    csv_save(pd.DataFrame(settings), out / 'final_model_settings.csv')
    csv_save(pd.concat(importance, ignore_index=True), out / 'final_model_importance.csv')
    rows = list(model_metrics)
    overall = 'GLOBAL' if len(chosen) == 155 else 'SELECTED_REGIONS'
    for method, frame in frames.items():
        csv_save(frame, out / f'{method}_OOF_predictions.csv')
        summary = dict(method=method, scope='overall', group=overall,
                       **scores(frame.observed_AGE, frame.predicted_AGE))
        rows.append(summary)
        for col, scope in [('REGION_ID', 'ASSIGNED_REGION'), ('MODEL_BIOME', 'MODEL_BIOME')]:
            for key, part in frame.groupby(col):
                rows.append(dict(method=method, scope=scope, group=key,
                                 **scores(part.observed_AGE, part.predicted_AGE)))
        log(f'{LABELS[method]} | unique assigned N={summary["N"]:,} | '
            f'R2={summary["R2"]:.3f} | RMSE={summary["RMSE"]:.2f} | MAE={summary["MAE"]:.2f}')
    csv_save(pd.DataFrame(rows), out / 'cv_metrics.csv')
    csv_save(pd.concat(diagnostics, ignore_index=True), out / 'fold_diagnostics.csv')
    return dict(evaluation_version=EVALUATION_VERSION, complete=True, signature=digest(config),
                folds=FOLDS, regions=chosen.REGION_ID.tolist())


def train(args, features):
    samples, registry = read_data(args, features)
    select_regions(registry, args.regions)
    chosen = region_pools(samples, registry, args)
    log(f'Models={len(chosen)} | training-pool records per method={chosen.MODEL_TRAIN_N.sum():,} | '
        f'unique assigned records={chosen.N_ASSIGNED.sum():,}')
    if args.check_only:
        log('Input and region counts passed.')
        return
    config = prepare_run(args, features)
    signature = digest(config)
    csv_save(registry[REGISTRY_COLUMNS], args.output / REGISTRY)
    out = args.output / 'evaluation'
    json_save(dict(evaluation_version=EVALUATION_VERSION, complete=False,
                   signature=signature, folds=FOLDS, regions=chosen.REGION_ID.tolist()),
              out / 'report_metadata.json')
    log(f'{args.trials} candidates x {args.inner_folds} inner folds | '
        f'{FOLDS}-fold random and K-means evaluation of every training-pool row')
    parts, models, diagnostics, model_metrics = {m: [] for m in METHODS}, [], [], []
    status = chosen[['REGION_ID']].reset_index(drop=True).copy()
    status['FIT_STATUS'], status['ERROR'] = 'PENDING', ''
    csv_save(status, args.output / STATUS)
    for i, row in enumerate(chosen.itertuples(index=False)):
        rid = row.REGION_ID
        seed = args.seed + zlib.crc32(rid.encode('utf-8')) % 100000
        mask = (samples.MODEL_BIOME.eq(row.MODEL_BIOME) if row.MODEL_LEVEL == 'BIOME'
                else samples.REGION_ID.eq(rid))
        pool = samples.loc[mask].reset_index(drop=True)
        log(f'[{i+1}/{len(chosen)}] {rid} | training/CV={len(pool):,} | assigned={row.N_ASSIGNED:,}')
        try:
            info, booster = final_model(pool, row, features, args, signature, seed)
            models.append((info, importance_table(info, booster, features)))
            del booster
            tables, diag = evaluate(pool, info, args, seed)
            for method, full in tables.items():
                csv_save(full, out / 'regions' / rid / f'{method}.csv')
                model_metrics.append(dict(method=method, scope='REGION_ID', group=rid,
                                          **scores(full.observed_AGE, full.predicted_AGE)))
                assigned = full.loc[full.REGION_ID.eq(rid)].drop(columns='MODEL_REGION_ID').copy()
                parts[method].append(assigned)
            diagnostics.append(diag)
            status.loc[i, 'FIT_STATUS'] = 'OK'
            del pool, tables, full
        except BaseException as exc:
            status.loc[i, ['FIT_STATUS', 'ERROR']] = ['FAILED', str(exc)]
            raise
        finally:
            csv_save(status, args.output / STATUS)
            gc.collect()
    frames = {m: pd.concat(parts[m], ignore_index=True) for m in METHODS}
    expected = set(samples.loc[samples.REGION_ID.isin(chosen.REGION_ID), 'SOURCE_ROW'])
    check_frames(frames, chosen, FOLDS, expected)
    metadata = write_tables(frames, chosen, models, model_metrics, diagnostics, args, config)
    if len(chosen) == 155:
        saved, used = check_mapping_export(args.output, args.region_map)
        export_raster_paths(args.output, saved, used)
    json_save(metadata, out / 'report_metadata.json')
    log(f'Training and evaluation saved: {args.output}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--input', type=Path, default=TRAIN_CSV)
    p.add_argument('--region-map', type=Path, default=MAP_REGIONS)
    p.add_argument('--output', type=Path)
    p.add_argument('--regions', default='', help='Optional region IDs separated by commas')
    p.add_argument('--exclude-features', default='')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--inner-folds', type=int, default=3)
    p.add_argument('--rfe-step', type=int, default=2)
    p.add_argument('--min-features', type=int, default=5)
    p.add_argument('--min-samples', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--threads', type=int, default=12)
    args = p.parse_args()
    args.regions = {v.strip() for v in args.regions.split(',') if v.strip()} or None
    if args.regions and not args.regions <= set(REGION_IDS):
        p.error('Unknown region IDs')
    if (args.inner_folds < 2 or not 0 <= args.seed < 2**32-200000
            or min(args.trials, args.rfe_step, args.min_features, args.min_samples, args.threads) < 1
            or args.trials > int(np.prod([len(v) for v in SEARCH_SPACE.values()]))):
        p.error('Invalid seed, threads, sample size, trials or selection settings')
    excluded = {v.strip() for v in args.exclude_features.split(',') if v.strip()}
    if excluded - set(FEATURES):
        p.error(f'Unknown predictors: {sorted(excluded-set(FEATURES))}')
    features = [f for f in FEATURES if f not in excluded]
    if not features:
        p.error('Keep at least one predictor')
    pilot = args.regions is not None and args.regions != set(REGION_IDS)
    default = ECO / 'XGB/all_xgb_pilot_fixed' if pilot else MAP_MODELS
    args.output = (args.output or default).expanduser().resolve()
    if pilot and args.output == MAP_MODELS.resolve():
        p.error('A pilot must use a separate output directory')
    args.input = args.input.expanduser().resolve()
    args.region_map = args.region_map.expanduser().resolve()
    train(args, features)


if __name__ == '__main__':
    main()
