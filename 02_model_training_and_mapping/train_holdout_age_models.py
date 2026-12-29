#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train selected LOCAL/POOLED XGBoost models and evaluate every eligible TRAIN row.

This standalone script includes all training, evaluation and export functions.
Only the TRAIN CSV is read. Final models and selected_models.json preserve the
selected-region mapper interface. Evaluate every training-pool observation with
10-fold random and geographic K-means CV, using the original selection settings.
Use 03_XGB_visualization.py afterwards to draw the saved results.

  python -u 02_XGB_validation.py --check-only
  python -u 02_XGB_validation.py --resume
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
TRAIN_CSV = ECO / 'data_pre/data/age_model_samples_validation.csv'
ALL_XGB_MODELS = ECO / 'XGB/all_xgb'
MAP_MODELS = ECO / 'XGB/validation_map_models'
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
VERSION = 'selected-holdout-regional-age-v5'
COMPATIBLE_VERSION = 'selected-holdout-regional-age-v6-fullpool'
MANIFEST = 'selected_models.json'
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


def read_data(args, features, mapping=None):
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

    if mapping is None:
        mapping = args.regions in (None, set(REGION_IDS))
    registry = read_region_map(args.region_map, mapping=mapping)
    merged = d[['REGION_ID', 'MODEL_LEVEL', 'MODEL_BIOME']].drop_duplicates().merge(
        registry, on='REGION_ID', how='left', suffixes=('_plot', '_registry'))
    if (merged.MODEL_LEVEL_registry.isna().any() or
            (merged.MODEL_LEVEL_plot != merged.MODEL_LEVEL_registry).any() or
            (merged.MODEL_BIOME_plot != merged.MODEL_BIOME_registry).any()):
        raise ValueError('Sample REGION_ID / MODEL_LEVEL / BIOME differs from registry')
    return d, registry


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


def fit_model(train, settings, args, seed):
    return regressor(args, seed, settings['best_params']).fit(
        train[settings['features']], train.AGE.to_numpy(float))


def verify_native_model(folder, signature, row):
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


def prepare_run(args, features, proposed=None, compatible_versions=('regional-age-v6-fullpool',)):
    """Keep a compatible saved configuration intact so model signatures stay valid."""
    if proposed is None:
        proposed = run_config(args, features)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / CONFIG
    if path.is_file():
        if not args.resume:
            raise ValueError(f'Existing run: {args.output}. Continue with --resume.')
        saved = load_json(path)
        fields = set(proposed) - {'version', 'arguments'}
        compatible = (saved.get('version') in (proposed['version'], *compatible_versions)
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


def run_models(args, features, samples, registry, chosen, config, model_func=None):
    """Fit models, evaluate full training pools and export the saved results."""
    model_func = model_func or final_model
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
            info, booster = model_func(pool, row, features, args, signature, seed)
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
    return metadata, models


def region_pools(samples, registry, args):
    """Keep the original registry counts; adjust only the selected TRAIN rows."""
    available = set(samples.REGION_ID.astype(str))
    ids = args.regions if args.regions is not None else available
    if not ids.issubset(available):
        raise ValueError(f'--regions absent from TRAIN CSV: {sorted(ids-available)}')
    chosen = registry.loc[registry.REGION_ID.isin(ids)].copy()
    if not len(chosen) or len(chosen) != len(ids):
        raise ValueError('Selected TRAIN regions do not match the 155-region GPKG')
    counts = samples.groupby('REGION_ID', observed=True).size()
    for row in chosen.itertuples(index=False):
        if row.MODEL_LEVEL not in ('LOCAL', 'POOLED'):
            raise ValueError(f'{row.REGION_ID}: selected TRAIN models must be LOCAL or POOLED')
        n = int(counts[row.REGION_ID])
        if n < args.min_samples or n > row.N_ASSIGNED:
            raise ValueError(f'{row.REGION_ID}: TRAIN N={n}; original N={row.N_ASSIGNED}; '
                             f'minimum={args.min_samples}')
    chosen['MODEL_TRAIN_N'] = chosen.REGION_ID.map(counts).astype(int)
    chosen['N_ASSIGNED'] = chosen.MODEL_TRAIN_N
    return chosen.reset_index(drop=True)


def cpu_data_prediction(model, data):
    if model.get_params().get('device') == 'cuda':
        model.get_booster().set_param({'device': 'cpu'})
    return model.predict(data)


def cpu_data_neg_rmse(estimator, X, y):
    prediction = cpu_data_prediction(estimator, X)
    return -float(np.sqrt(np.mean((np.asarray(prediction)-np.asarray(y)) ** 2)))


def select_settings(train, features, args, seed):
    """Preserve the selected-training script's CPU prediction scorer."""
    usable = [f for f in features if train[f].nunique(dropna=True) > 1]
    if not usable or train.AGE.nunique() < 2 or len(train) < args.inner_folds:
        raise ValueError('Selection requires enough samples and variable predictors/ages')
    x, y = train[usable], train.AGE.to_numpy(float)
    inner = KFold(n_splits=args.inner_folds, shuffle=True, random_state=seed)
    base = regressor(args, seed, {})
    search = RandomizedSearchCV(
        base, SEARCH_SPACE, n_iter=args.trials, cv=inner, random_state=seed,
        scoring=cpu_data_neg_rmse, n_jobs=1, refit=False, error_score='raise')
    search.fit(x, y)
    params, selected = search.best_params_, usable
    if len(usable) > args.min_features:
        selector = RFECV(base.set_params(**params), step=args.rfe_step,
                              min_features_to_select=args.min_features, cv=inner,
                              scoring=cpu_data_neg_rmse, n_jobs=1)
        selector.fit(x, y)
        selected = [f for f, keep in zip(usable, selector.support_) if keep]
    return dict(features=selected, best_params=params,
                inner_search_RMSE=-float(search.best_score_))


def verified_model(folder, signature, row):
    info, booster = verify_native_model(folder, signature, row)
    if info.get('n_assigned') != row.N_ASSIGNED:
        raise ValueError(f'{row.REGION_ID}: incompatible selected-model sample count')
    return info, booster


def final_model(pool, row, features, args, signature, seed):
    folder = args.output / row.REGION_ID
    folder.mkdir(parents=True, exist_ok=True)
    path, meta = folder / 'model.json', folder / 'model_info.json'
    if args.resume and meta.is_file() and path.is_file():
        log(f'{row.REGION_ID} | reuse verified selected TRAIN model')
    else:
        choice = select_settings(pool, features, args, seed)
        model = fit_model(pool, choice, args, seed)
        temp = folder / 'model.tmp.json'
        model.get_booster().save_model(str(temp))
        temp.replace(path)
        info = dict(signature=signature, REGION_ID=row.REGION_ID,
                    REGION_NAME=str(row.REGION_NAME), MODEL_LEVEL=str(row.MODEL_LEVEL),
                    MODEL_BIOME=int(row.MODEL_BIOME), training_samples=len(pool),
                    N_ASSIGNED=len(pool), n_assigned=len(pool),
                    n_estimators=int(choice['best_params']['n_estimators']),
                    **choice, model_sha256=sha256(path))
        json_save(info, meta)
        del model
    return verified_model(folder, signature, row)


def manifest_rows(config, manifest, registry):
    if config.get('version') not in (VERSION, COMPATIBLE_VERSION):
        raise ValueError('Expected a selected TRAIN run configuration')
    if manifest.get('complete') is not True or manifest.get('signature') != digest(config):
        raise ValueError('Incomplete or incompatible selected model manifest')
    if (manifest['training_sha256'] != config['input'][-1]
            or manifest['region_sha256'] != config['region_map'][-1]
            or manifest['training_csv'] != config['input'][0]
            or manifest['region_map'] != config['region_map'][0]):
        raise ValueError('Inconsistent TRAIN or region metadata')
    records = manifest['models']
    ids = [r['REGION_ID'] for r in records]
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(REGION_IDS):
        raise ValueError('Invalid or duplicate selected region IDs')
    if set(ids) != set(config['selected_regions']):
        raise ValueError('Incomplete selected model inventory')
    chosen = registry.loc[registry.REGION_ID.isin(ids)].copy()
    if len(chosen) != len(ids) or not chosen.MODEL_LEVEL.isin(['LOCAL', 'POOLED']).all():
        raise ValueError('Selected models must be LOCAL or POOLED')
    counts = chosen.REGION_ID.map({r['REGION_ID']: r['training_samples'] for r in records})
    if counts.isna().any() or (counts <= 0).any() or (counts > chosen.N_ASSIGNED).any():
        raise ValueError('Invalid selected TRAIN sample counts')
    chosen['MODEL_TRAIN_N'] = chosen['N_ASSIGNED'] = counts.astype(int)
    return chosen.reset_index(drop=True)


def check_mapping_export(folder, region_path, manifest):
    """Verify native models and the original full registry before completing the manifest."""
    config = load_json(folder / CONFIG)
    registry = read_region_map(region_path, mapping=False)
    chosen = manifest_rows(config, manifest, registry)
    if (region_path.resolve() != Path(manifest['region_map']).resolve()
            or sha256(region_path) != manifest['region_sha256']
            or sha256(manifest['training_csv']) != manifest['training_sha256']):
        raise ValueError('TRAIN CSV or region map changed during the run')
    original = pd.read_csv(folder / REGISTRY, encoding='utf-8-sig', keep_default_na=False,
                           dtype={'REGION_ID': str, 'REGION_NAME': str})
    original = original[REGISTRY_COLUMNS].sort_values('REGION_ID').reset_index(drop=True)
    if len(original) != 155 or not original.equals(registry[REGISTRY_COLUMNS]):
        raise ValueError('The saved registry must retain all original 155-region counts')
    status = pd.read_csv(folder / STATUS, encoding='utf-8-sig', keep_default_na=False)
    if sorted(status.REGION_ID) != sorted(chosen.REGION_ID) or not status.FIT_STATUS.eq('OK').all():
        raise ValueError('Selected TRAIN models have not all completed')
    if chosen.MODEL_TRAIN_N.lt(200).any():
        log('Pilot models only: mapping requires at least 200 TRAIN samples per model.')
    records, used = {r['REGION_ID']: r for r in manifest['models']}, set()
    for row in chosen.itertuples(index=False):
        info, booster = verified_model(folder / row.REGION_ID, manifest['signature'], row)
        if info != records[row.REGION_ID] or not set(info['features']) <= set(config['features']):
            raise ValueError(f'{row.REGION_ID}: model metadata differs from the selected manifest')
        booster.set_param({'device': 'cpu', 'nthread': 1})
        x = np.ones((1, len(info['features'])), dtype='float32')
        prediction = booster.predict(xgb.DMatrix(x, feature_names=info['features'], nthread=1))
        direct = booster.inplace_predict(x, validate_features=False)
        if (prediction.shape != (1,) or not np.isfinite(prediction).all()
                or not np.allclose(prediction, direct, rtol=1e-6, atol=1e-5)):
            raise ValueError(f'{row.REGION_ID}: invalid scalar predictions for mapping')
        used.update(info['features'])
    log(f'Model checks passed: {len(chosen)} selected regions, {len(used)} predictors.')
    return config, used


def save_selected_tables(out, chosen):
    """Retain the selected script's fold totals and region/biome CSV filenames."""
    detail = pd.read_csv(out / 'fold_diagnostics.csv', float_precision='round_trip')
    detail['N_pool'] = detail.N_train + detail.N_test
    totals = (detail.groupby(['method', 'fold'], as_index=False)
              .agg(N_train=('N_train', 'sum'), N_test=('N_test', 'sum'),
                   N_scored_test=('N_scored_test', 'sum'), N_total=('N_pool', 'sum')))
    expected_n = int(chosen.MODEL_TRAIN_N.sum())
    if (len(totals) != 2 * FOLDS or not ((totals.N_train + totals.N_test == expected_n)
            & totals.N_total.eq(expected_n) & totals.N_test.eq(totals.N_scored_test)).all()):
        raise RuntimeError('Selected-region fold totals do not match all TRAIN records')
    csv_save(detail, out / 'fold_diagnostics.csv')
    csv_save(totals, out / 'fold_partition_totals.csv')
    metrics = pd.read_csv(out / 'cv_metrics.csv', dtype={'group': str}, float_precision='round_trip')
    fields = ['N', 'R2', 'RMSE', 'MAE', 'Bias', 'r']
    for method in METHODS:
        table = metrics.loc[metrics.method.eq(method)]
        regional = table.loc[table.scope.eq('REGION_ID'), ['group', *fields]]
        region = chosen[['REGION_ID', 'MODEL_LEVEL', 'MODEL_BIOME']].rename(columns={'MODEL_BIOME': 'BIOME_ID'})
        regional = region.merge(regional.rename(columns={'group': 'REGION_ID'}), on='REGION_ID')
        overall = table.loc[table.scope.eq('overall'), fields].copy()
        overall['REGION_ID'], overall['MODEL_LEVEL'], overall['BIOME_ID'] = 'SELECTED_REGIONS', 'AGGREGATED', np.nan
        csv_save(pd.concat([regional, overall], ignore_index=True),
                      out / f'{method}_metrics_by_region_and_global.csv')
        biome = table.loc[table.scope.eq('MODEL_BIOME'), ['group', *fields]].rename(columns={'group': 'BIOME_ID'})
        biome['BIOME_ID'] = pd.to_numeric(biome.BIOME_ID, errors='raise').astype(int)
        csv_save(biome, out / f'{method}_metrics_by_biome.csv')


def train(args, features):
    samples, registry = read_data(args, features, mapping=False)
    chosen = region_pools(samples, registry, args)
    log(f'Selected models={len(chosen)} | all eligible TRAIN rows={chosen.MODEL_TRAIN_N.sum():,}')
    if args.check_only:
        log('TRAIN input and selected-region counts passed.')
        return
    proposed = run_config(args, features)
    proposed.update(version=VERSION, selected_regions=chosen.REGION_ID.tolist())
    config = prepare_run(args, features, proposed=proposed,
                              compatible_versions=(COMPATIBLE_VERSION,))
    if config.get('selected_regions') != chosen.REGION_ID.tolist():
        raise ValueError('Selected regions differ from the saved training run')
    signature = digest(config)
    manifest_path = args.output / MANIFEST
    if manifest_path.exists() and load_json(manifest_path).get('signature') != signature:
        raise ValueError('Selected-model manifest belongs to a different training configuration')
    json_save(dict(version=config['version'], complete=False, signature=signature), manifest_path)
    metadata, models = run_models(args, features, samples, registry, chosen, config,
                                       model_func=final_model)
    out = args.output / 'evaluation'
    save_selected_tables(out, chosen)
    manifest = dict(version=config['version'], complete=True, signature=signature,
                    training_csv=config['input'][0], training_sha256=config['input'][-1],
                    region_map=config['region_map'][0], region_sha256=config['region_map'][-1],
                    test_csv=None, test_sha256=None,
                    candidate_features=features, search_space=SEARCH_SPACE,
                    models=[info for info, _ in models])
    saved, used = check_mapping_export(args.output, args.region_map, manifest)
    export_raster_paths(args.output, saved, used)
    json_save(manifest, manifest_path)
    json_save(metadata, out / 'report_metadata.json')
    log(f'Selected TRAIN models and evaluation saved: {args.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input', type=Path, default=TRAIN_CSV)
    parser.add_argument('--region-map', type=Path, default=MAP_REGIONS)
    parser.add_argument('--output', type=Path, default=MAP_MODELS)
    parser.add_argument('--regions', default='', help='Optional LOCAL/POOLED IDs separated by commas')
    parser.add_argument('--exclude-features', default='')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--inner-folds', type=int, default=3)
    parser.add_argument('--rfe-step', type=int, default=2)
    parser.add_argument('--min-features', type=int, default=5)
    parser.add_argument('--min-samples', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=12)
    args = parser.parse_args()
    args.regions = {v.strip() for v in args.regions.split(',') if v.strip()} or None
    if args.regions and not args.regions <= set(REGION_IDS):
        parser.error('Unknown region IDs')
    if (args.inner_folds < 2 or not 0 <= args.seed < 2**32-200000
            or min(args.trials, args.rfe_step, args.min_features, args.min_samples, args.threads) < 1
            or args.trials > int(np.prod([len(v) for v in SEARCH_SPACE.values()]))):
        parser.error('Invalid seed, threads, sample size, trials or selection settings')
    excluded = {v.strip() for v in args.exclude_features.split(',') if v.strip()}
    if excluded - set(FEATURES):
        parser.error(f'Unknown predictors: {sorted(excluded-set(FEATURES))}')
    features = [f for f in FEATURES if f not in excluded]
    if not features:
        parser.error('Keep at least one predictor')
    args.input, args.region_map, args.output = [p.expanduser().resolve()
                                               for p in (args.input, args.region_map, args.output)]
    if args.output == ALL_XGB_MODELS.resolve():
        parser.error('Selected TRAIN models require a separate directory from all_xgb')
    train(args, features)


if __name__ == '__main__':
    main()
