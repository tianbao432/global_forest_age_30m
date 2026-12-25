#!/usr/bin/env python3
"""CCI AGB 2020 -> GLAD grid. RESOLVE ECO_ID -> BIOME_NUM -> global -> flat prior.

Python 3.10+; numpy, numba, rasterio, shapely>=2, fiona, psutil.
Run --stage zones, --stage self-test and --stage check before production.
The density output stays single-band. A separate UInt8 QA raster uses the
original coarse grid. Never substitute the QA raster for a forest mask.
One 1-degree block per sampled window. Five spatial folds; no buffer.
Candidate powers are evaluated by a coarse-scale proxy and a synthetic
3x3-to-1 allocation check on CCI. Outer folds redo all tuning and routing.
Mass closure and cross-scale checks do not validate actual fine-scale accuracy.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
          'NUMEXPR_NUM_THREADS','GDAL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k] = '1'

import argparse
import atexit
import csv
if os.name == 'nt':
    import msvcrt
else:
    import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from copy import copy
from functools import lru_cache
from pathlib import Path

import fiona
import numpy as np
import psutil
import rasterio as rio
import shapely
from fiona.transform import transform_geom
try:
    from numba import njit
    JIT=True
except ImportError:
    JIT=False
    def njit(*args,**kwargs):
        return lambda func:func
from rasterio.crs import CRS
from rasterio.enums import MaskFlags
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import shape

# ----------------------- User settings -----------------------
BASE = Path('/data/global_carbon_sink/tianbao_age_mapping2020')
AGB = BASE / 'CCAGB2020/ESACCI-BIOMASS-L4-AGB-MERGED-100m-2020-fv6.0.tif'
HEIGHT = BASE / 'GLAD_Forest_Height/2020'
BIOME = BASE / 'Ecoregions/Ecoregions_zone/Ecoregions2017.shp'
# Keep every prior run separate because the allocation policy changes values.
OUT = BASE / 'CCI_AGB_30' / 'RESOLVE2017_HIERARCHY_V3'
VERSION = 'cci-glad-2020-eco-biome-spatial-v3.0'
N_ECO = 846
N_BIO = 14
NZ = N_ECO+N_BIO+1
AGE_HASH = '4ac83b909a7abeed51ee7d16b2bc06c43c761ec622217ce4093b0de0b67c8544'
FINE, COARSE = 1/4000, 1/1125
TILE, CTILE = 40000, 11250
GIB = 1024**3
NODATA = -9999.0
CRS84 = CRS.from_epsg(4326)
POWERS = np.arange(1,7,dtype=np.float64)/2
FOLDS = 5
# Sufficient statistics for through-origin regression and held-out metrics.
STAT_NAMES = ('n','sum_x2','sum_xy','sum_y2','sum_x','sum_y','scale_n','scale_sse','uniform_sse','scale_sae')
# Regional quality is on positive original CCI parents, assigned by coarse center.
DIAG_NAMES = ('missing_height_source_Mg','uniform_parent_n','uniform_parent_source_Mg',
              'global_model_parent_n','guard_relaxed_parent_n','private_uniform_fallback_n',
              'outside_biome_parent_n')
# Audits compare the saved Float32 densities using full coarse-cell area.
ABS_TOL, REL_TOL = 1e-5, 2e-7
WORK = {}

# Official 2020 height index snapshot: 261 names, checked before production.
# Numbers are west/east longitudes, in units of 10 degrees.
# https://gladxfer.umd.edu/users/Potapov/GLCLUC2020/Forest_height_2020/
GLAD_INDEX = {
 '00N': '0 1 2 3 4 -4 -5 -6 -7 -8 9 -9 10 11 12 13 14 15 16',
 '10N': '0 1 -1 2 -2 3 4 5 -5 -6 7 -7 8 -8 9 -9 10 11 12 13',
 '10S': '1 2 3 4 -4 5 -5 -6 -7 -8 11 12 13 14 15 16 17',
 '20N': '0 1 -1 2 -2 3 4 5 -6 7 -7 8 -8 9 -9 10 -10 11 -11 12 -16',
 '20S': '1 2 3 4 -5 -6 -7 -8 11 12 13 14 15 16',
 '30N': '0 1 -1 2 -2 3 4 5 6 7 8 -8 9 -9 10 -10 11 -11 12 -12 13 -16 -17',
 '30S': '1 2 3 -6 -7 -8 11 12 13 14 15 17',
 '40N': '0 1 -1 2 -2 3 4 5 6 7 8 -8 9 -9 10 -10 11 -11 12 -12 13 -13 14',
 '40S': '-7 -8 14 16 17',
 '50N': '0 1 -1 2 3 4 5 6 -6 7 -7 8 -8 9 -9 10 -10 11 -11 12 -12 13 -13 14 15',
 '50S': '-7 -8',
 '60N': '0 1 -1 2 -2 3 4 5 6 -6 7 -7 8 -8 9 -9 10 -10 11 -11 12 -12 13 -13 14 -14 15 -15 16 -16 17 -17 -18',
 '70N': '0 1 2 3 4 5 6 7 -7 8 -8 9 -9 10 -10 11 -11 12 -12 13 -13 14 -14 15 -15 16 -16 17 -17',
 '80N': '1 2 3 7 8 9 10 11 12 13 -13 14 -14 15 -15 16 -16 -17',
}

def official_names():
    return {f'2020_{lat}_{abs(i)*10:03d}{"W" if i<0 else "E"}'
            for lat, values in GLAD_INDEX.items() for i in map(int, values.split())}


def log(s):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), s, flush=True)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for key, default in [('agb',AGB),('heights',HEIGHT),('biome',BIOME),('out',OUT)]:
        p.add_argument('--'+key,type=Path,default=default)
    p.add_argument('--field',default='BIOME_NUM',help='RESOLVE numeric biome field')
    p.add_argument('--min-blocks',type=int,default=5,help='Distinct sampled one-degree blocks for a candidate')
    p.add_argument('--min-folds',type=int,default=3,help='Minimum occupied spatial folds for a candidate')
    p.add_argument('--min-scale',type=int,default=90,help='Minimum tested coarse cells in complete synthetic 3x3 groups')
    p.add_argument('--min-r2',type=float,default=0.,help='Strict lower limit on inner pooled OOF proxy R2')
    p.add_argument('--se-mult',type=float,default=1.,help='Paired fold error margin, in heuristic standard errors')
    p.add_argument('--allow-missing-heights',action='store_true',help='Explicitly permit absent height files; use a flat prior and record coverage')
    p.add_argument('--qa',action=argparse.BooleanOptionalAction,default=True,help='Separate QA rasters on original parent grid')
    p.add_argument('--band',type=int,help='AGB band; required when source has multiple bands')
    p.add_argument('--zero-valid',action='store_true',help='Explicitly override a zero nodata tag; preserve separate dataset mask')
    p.add_argument('--height-zero-missing',action='store_true',help='Treat zero heights as missing, rather than valid zero signal')
    p.add_argument('--height-manifest',type=Path,help='Optional replacement inventory: one tile filename per line; default official 261')
    p.add_argument('--pilot-tile',help='Test exactly one existing GLAD tile (stem or .tif name); local-only calibration and source scan, separate output')
    p.add_argument('--stage',choices=['zones','check','fit','run','verify','self-test'],default='run')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--ram-gib',type=float,default=400,help='Soft total memory budget, in GiB')
    p.add_argument('--reserve-gib',type=float,default=150,help='Minimum free disk after current tasks')
    p.add_argument('--block',type=int,choices=[1024,2048,4096,8192],default=4096)
    p.add_argument('--samples',type=int,default=100,help='1..100 distinct spatial blocks per 10-degree GLAD tile')
    p.add_argument('--sample-size',type=int,default=640,help='Multiple of 32 GLAD pixels')
    p.add_argument('--min-train',type=int,default=200)
    p.add_argument('--seed',type=int,default=2020)
    p.add_argument('--max-height',type=float,default=120)
    p.add_argument('--guard',type=float,default=1000,help='Soft upper density guard; exact conservation takes precedence; 0 disables')
    p.add_argument('--compression',choices=['ZSTD','DEFLATE'],default='ZSTD')
    p.add_argument('--level',type=int,default=3)
    p.add_argument('--limit',type=int,default=0,help='Limit new output tiles only, after global inventory and calibration')
    p.add_argument('--report-every',type=int,default=5,help='Refresh summary and regional reports every N newly completed tiles')
    p.add_argument('--verify-inputs',action='store_true',help='Read all GLAD blocks during check (slow)')
    p.add_argument('--verify',action='store_true',help='Full independent read-back and coarse audit of completed outputs')
    p.add_argument('--allow-partial-agb',action='store_true',help='Permit explicitly intended regional AGB inputs')
    a=p.parse_args()
    require(a.workers>=1 and a.ram_gib>0 and a.reserve_gib>=0 and a.samples>0 and
            64<=a.sample_size<=2048 and a.sample_size%32==0 and a.min_train>0 and
            a.limit>=0 and a.report_every>=1 and a.max_height>0 and a.guard>=0 and 1<=a.level<=9,
            'Invalid resource / sampling / compression parameters')
    require(1<=a.samples<=100 and 2<=a.min_folds<=4 and a.min_blocks>=2 and a.min_scale>=9
            and math.isfinite(a.min_r2) and a.min_r2<1 and math.isfinite(a.se_mult) and a.se_mult>=0,
            'Invalid spatial support, skill or selection threshold')
    for k in ('agb','heights','biome','out'):
        setattr(a,k,getattr(a,k).expanduser().resolve())
    if a.pilot_tile:
        a.pilot_tile=Path(a.pilot_tile.strip()).stem.upper()
        require(a.pilot_tile in official_names(),f'Unknown official pilot tile: {a.pilot_tile}')
        require(not a.height_manifest,'--pilot-tile and --height-manifest are mutually exclusive')
        require(a.limit in (0,1),'--pilot-tile already restricts output to one tile')
        if a.out==OUT.resolve():
            a.out=(BASE/'CCI_AGB_30'/'RESOLVE2017_PILOT_V3'/a.pilot_tile).resolve()
    return a


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))


def fsync_file(p):
    with open(p,'r+b' if os.name=='nt' else 'rb') as f:
        os.fsync(f.fileno())


def fsync_dir(p):
    if os.name=='nt': return
    fd=os.open(str(p),os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def dump(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
    fsync_dir(p.parent)


def signature(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()[:24]


def stamp(p):
    s=p.stat()
    return [str(p),s.st_size,s.st_mtime_ns]


def check_input_stamps(c):
    for path,size,mtime in c['stamps']:
        require(stamp(Path(path))==[path,size,mtime],f'Input changed during run: {path}; stop and use a new run signature')


def raster_stamps(p):
    paths={str(p)}
    with rio.open(p) as ds:
        paths.update(ds.files)
    for suffix in ('.msk','.aux.xml','.ovr'):
        if Path(str(p)+suffix).exists(): paths.add(str(p)+suffix)
    return sorted(stamp(Path(f)) for f in paths if Path(f).is_file())


@contextmanager
def exclusive(path):
    with path.open('a+b') as f:
        try:
            if os.name=='nt':
                if f.tell()==0: f.write(b'0'); f.flush()
                f.seek(0)
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e: raise RuntimeError(f'Another process is using {path}') from e
        yield


def northup(ds):
    t=ds.transform
    require(ds.crs==CRS84 and t.a>0 and t.e<0 and abs(t.b)<1e-12 and abs(t.d)<1e-12,
            f'Expected north-up EPSG:4326: {ds.name}, {ds.crs}, {t}')


def lattice(v, label):
    i=round(v)
    require(abs(v-i)<=1e-5,f'{label} not aligned to the verified common grid: {v:.12f}; no implicit reprojection')
    return int(i)


def intcode(x):
    try:
        v=float(x)
        return int(v) if math.isfinite(v) and v.is_integer() else -1
    except (ValueError,TypeError):
        return -1


def zone_info(properties,field):
    v={k.upper():x for k,x in properties.items()}
    e=intcode(v.get('ECO_ID')); b=intcode(v.get(field.upper()))
    name=str(v.get('ECO_NAME') or '').strip()
    norm=re.sub('[^a-z0-9]','',name.lower())
    if e<=0 or b in (98,99) or norm in ('rockandice','rockice','lake','inlandwater'):
        return 0,0,name
    require(1<=e<=N_ECO and 1<=b<=N_BIO,f'Unexpected ECO_ID/BIOME_NUM: {e}/{b}')
    return e,b,name


def field_labels(a):
    parent=[0]*NZ
    names=['UNASSIGNED']+['']*N_ECO+[f'BIOME_{b:02d}' for b in range(1,15)]
    with fiona.open(a.biome,ignore_geometry=True) as src:
        require(src.crs_wkt or src.crs,'Missing RESOLVE CRS')
        fields={k.upper():k for k in src.schema['properties']}
        require({'ECO_ID','ECO_NAME',a.field.upper()}<=set(fields),'Need RESOLVE ECO_ID, ECO_NAME and BIOME_NUM')
        field=fields[a.field.upper()]
        excluded=0
        for ft in src:
            e,b,name=zone_info(ft.properties,field)
            if not e:
                excluded+=1
                continue
            require(parent[e] in (0,b),f'Conflicting biome for ECO_ID {e}')
            parent[e]=b; names[e]=name
    for b in range(1,15): parent[N_ECO+b]=b
    pairs=[(e,1 if b==14 else b) for e,b in enumerate(parent[1:N_ECO+1],1)]
    match=hashlib.sha256(str(pairs).encode()).hexdigest()==AGE_HASH
    log(f'RESOLVE: ECO_ID={sum(bool(x) for x in parent[1:N_ECO+1])}, excluded records={excluded}, age crosswalk match={match}')
    require(match and set(parent[1:N_ECO+1])==set(range(1,15)),
            'Unexpected RESOLVE crosswalk. Verify ECO_ID, the numeric biome field and the 2017 data version.')
    labels=[f'ECO_{e:03d}' for e in range(1,N_ECO+1)]+names[N_ECO+1:]
    return field,labels,parent,names


def inspect(a):
    field,labels,parent,names=field_labels(a)
    with rio.open(a.agb) as ds:
        northup(ds)
        require(ds.count==1 or a.band is not None,f'AGB contains {ds.count} bands; specify --band, not uncertainty')
        band=a.band or 1
        require(1<=band<=ds.count,'Invalid AGB band')
        require(not re.search(r'uncertaint|standard deviation|agb[_ -]?(sd|se)',ds.descriptions[band-1] or '',re.I),
                'Selected band looks like uncertainty rather than AGB')
        t=ds.transform
        # The CCI GeoTIFF stores decimal-rounded angular spacing. Bound the
        # deviation from the exact rational lattice at BOTH raster edges.
        # 1e-4 GLAD pixels is about 2.8 mm at the equator. No input resampling.
        grid_tol = 1e-4
        x=lattice((t.c+180)/COARSE,'AGB X origin'); y=lattice((90-t.f)/COARSE,'AGB Y origin')
        start_x = (t.c - (-180 + x*COARSE))/FINE
        start_y = ((90-t.f) - y*COARSE)/FINE
        drift_x = (t.a-COARSE)*ds.width/FINE
        drift_y = (-t.e-COARSE)*ds.height/FINE
        edge_error = max(abs(start_x), abs(start_y), abs(start_x+drift_x), abs(start_y+drift_y))
        require(edge_error <= grid_tol,
                f'CCI grid exceeds rounding tolerance: spacing={t.a:.16g}, {t.e:.16g}; '
                f'max edge error={edge_error:.9g} GLAD pixels > {grid_tol:g}; no implicit reprojection')
        log(f'CCI grid rounding: maximum edge error={edge_error:.9g} GLAD pixels; '
            f'tolerance={grid_tol:g}; exact rational lattice used for area calculations')
        rect=(x,y,x+ds.width,y+ds.height)
        require(0<=x<rect[2]<=405000 and 0<=y<rect[3]<=202500,'Source extends outside geographic domain')
        if not a.allow_partial_agb:
            require(x==0 and rect[2]==405000 and y<=11250 and rect[3]>=168750,
                    f'Unexpected global AGB extent {ds.bounds}; inspect source, or use --allow-partial-agb for an intentional subset')
        log(f'AGB {ds.width}x{ds.height}, band={band}, nodata={ds.nodatavals[band-1]}, scale={ds.scales[band-1]}, offset={ds.offsets[band-1]}, bounds={ds.bounds}')
        if ds.nodatavals[band-1]==0:
            log('AGB nodata=0: '+('explicit override enabled' if a.zero_valid else 'honored; use --zero-valid only if metadata confirms valid zeros'))
    paths=sorted(p for p in a.heights.iterdir() if p.is_file() and re.fullmatch(r'2020_\d{2}[NS]_\d{3}[EW]\.tiff?',p.name,re.I))
    if a.pilot_tile:
        paths=[p for p in paths if p.stem.upper()==a.pilot_tile]
        require(len(paths)==1,f'Pilot tile not found or duplicated: {a.pilot_tile} in {a.heights}')
        log(f'PILOT ONLY: {a.pilot_tile}; other GLAD files are not checked or read; local calibration, not global production')
    else:
        require(len({p.stem.upper() for p in paths})==len(paths),'Duplicate GLAD names')
        actual={p.stem.upper() for p in paths}
        expected=official_names() if not a.height_manifest else {Path(s.strip()).stem.upper() for s in a.height_manifest.read_text(encoding='utf-8-sig').splitlines() if s.strip() and not s.lstrip().startswith('#')}
        require(expected and (a.height_manifest or len(expected)==261),'Invalid reference GLAD inventory')
        require((actual==expected or (a.allow_missing_heights and actual<=expected)),
                f'GLAD inventory mismatch. Missing={sorted(expected-actual)}, extra={sorted(actual-expected)}. Check the upload or explicitly use --allow-missing-heights.')
        if actual!=expected: log(f'WARNING: missing height tiles: {sorted(expected-actual)}; missing heights have no fine-scale evidence')
    tiles={}; height_stamps=[]
    for p in paths:
        with rio.open(p) as ds:
            northup(ds); t=ds.transform
            require(ds.count==1 and ds.shape==(TILE,TILE) and abs(t.a-FINE)<1e-12 and abs(t.e+FINE)<1e-12,
                    f'Unexpected original GLAD tile geometry: {p}, {ds.shape}, {t}')
            x=lattice((t.c+180)/FINE,'GLAD X'); y=lattice((90-t.f)/FINE,'GLAD Y')
            require(x%TILE==0 and y%TILE==0 and 0<=x<1440000 and 0<=y<720000,'GLAD tile outside shared 10-degree lattice')
            key=(x//TILE,y//TILE)
            lon=key[0]*10-180; lat=90-key[1]*10
            canonical=f'2020_{abs(lat):02d}{"N" if lat>=0 else "S"}_{abs(lon):03d}{"E" if lon>=0 else "W"}'
            require(canonical==p.stem.upper(),f'Height name and geographic location disagree: {p} vs {canonical}')
            require(key not in tiles,f'Duplicate spatial tile: {p}')
            # Actual georeferencing, not a filename convention, defines the grid.
            if a.verify_inputs:
                for _,win in ds.block_windows(1): ds.read(1,window=win)
            tiles[key]=dict(name=p.stem,path=str(p),x=x,y=y,w=TILE,h=TILE)
        height_stamps.extend(raster_stamps(p))
    files=[p for p in a.biome.parent.glob(a.biome.stem+'.*') if p.suffix.lower() in ('.shp','.dbf','.shx','.prj','.cpg','.gpkg')]
    input_stamps=sorted(raster_stamps(a.agb)+height_stamps+[stamp(p) for p in files])
    sig_parts=[VERSION,input_stamps,band,rect,field,labels,a.zero_valid,a.height_zero_missing,
               a.max_height,a.samples,a.sample_size,a.min_train,a.seed,a.guard,POWERS.tolist(),parent,
               a.min_blocks,a.min_folds,a.min_scale,a.min_r2,a.se_mult,a.qa,a.compression,a.level]
    if a.pilot_tile:
        sig_parts.extend(['single_tile_pilot',a.pilot_tile])
    sig=signature(sig_parts)
    if a.pilot_tile:
        candidates=list(tiles.values())
        ix,iy=next(iter(tiles))
        require(max(ix*CTILE,rect[0])<min((ix+1)*CTILE,rect[2]) and
                max(iy*CTILE,rect[1])<min((iy+1)*CTILE,rect[3]),'Pilot tile is outside source AGB extent')
    else:
        # Every source coarse cell is assigned to one common-grid 10-degree tile.
        candidates=[]
        for iy in range(rect[1]//CTILE,(rect[3]-1)//CTILE+1):
            for ix in range(rect[0]//CTILE,(rect[2]-1)//CTILE+1):
                candidates.append(tiles.get((ix,iy),dict(name=f'2020_AGB_ONLY_R{iy:02d}_C{ix:02d}',path=None,x=ix*TILE,y=iy*TILE,w=TILE,h=TILE)))
    log(f'GLAD inventory: {len(tiles)} verified names, shared grid: 9 coarse = 32 fine; 846 ecoregions / 14 biomes; run={sig}')
    log(f'Candidate {"pilot" if a.pilot_tile else "global"} lattice tiles: {len(candidates)}')
    return dict(a=a,band=band,rect=rect,field=field,labels=labels,parent=parent,names=names,tiles=candidates,stamps=input_stamps,sig=sig)


# -------------------- Exact WGS84 overlap geometry --------------------
# A coarse pixel is 32 units and a fine pixel 9 units on either axis.
# All production windows are multiples of 32 fine pixels, hence no halo.
# Three-point Gaussian integration of the smooth ellipsoid area element
# on <0.001 degree intervals avoids subtracting two huge antiderivatives.

def lat_integral(top,bottom):
    hi=np.deg2rad(90-np.asarray(top,dtype=np.float64)/36000)
    lo=np.deg2rad(90-np.asarray(bottom,dtype=np.float64)/36000)
    # Compute small interval directly, avoiding cancellation near poles.
    half=np.deg2rad((np.asarray(bottom)-np.asarray(top))/36000)*.5
    mid=(hi+lo)*.5
    e2=1-(1-1/298.257223563)**2
    def density(phi): return 6378137.**2*(1-e2)*np.cos(phi)/(1-e2*np.sin(phi)**2)**2
    q=math.sqrt(3/5)*half
    return half*((5/9)*density(mid-q)+(8/9)*density(mid)+(5/9)*density(mid+q))


@lru_cache(maxsize=32)
def axis(n, global_start=0, latitude=False):
    require(n>0 and n%32==0 and global_start%32==0,'Window is not on common lattice')
    c=n*9//32; ci=np.arange(c,dtype=np.int64)
    start=ci*32//9; end=((ci+1)*32+8)//9
    j=start[:,None]+np.arange(5,dtype=np.int64)[None,:]
    left=np.maximum(ci[:,None]*32,j*9); right=np.minimum((ci[:,None]+1)*32,(j+1)*9)
    ok=(right>left)&(j<n)
    right=np.maximum(left,right)
    if latitude:
        offset=global_start*9
        overlap=np.where(ok,lat_integral(left+offset,right+offset),0.)
        coarse=lat_integral(ci*32+offset,(ci+1)*32+offset)
        fi=np.arange(n,dtype=np.int64)*9+offset
        fine=lat_integral(fi,fi+9)
    else:
        overlap=np.where(ok,np.deg2rad((right-left)/36000),0.)
        coarse=np.full(c,np.deg2rad(32/36000)); fine=np.full(n,np.deg2rad(9/36000))
    cw=overlap/coarse[:,None]
    fw=overlap/fine[np.minimum(j,n-1)]
    require(np.max(np.abs(cw.sum(axis=1)-1))<2e-10,'Coarse overlap weights do not sum to one')
    f=np.arange(n,dtype=np.int64)
    p0=f*9//32; p1=(f*9+8)//32
    private=p0==p1
    return start,end,np.ascontiguousarray(cw),np.ascontiguousarray(fw),private,p0,p1,coarse,fine


# ----------------------- Compiled allocation -----------------------
@njit(cache=True,inline='always')
def hp(h,k):
    if k==0: return 0.
    # k = 1..6 for exponents 0.5..3; avoids generic pow for six candidates.
    if k==1: return math.sqrt(h)
    if k==2: return h
    if k==3: return h*math.sqrt(h)
    if k==4: return h*h
    if k==5: return h*h*math.sqrt(h)
    return h*h*h


@njit(cache=True,nogil=True)
def training_stats(b,h,z,fine_z,ym,xm,nzones):
    """Sufficient statistics from pure, complete supports, grouped by ECO_ID.
    Auxiliary reconstruction: pool adjacent 3x3 CCI pixels with known heights,
    then redistribute the pooled mass without using the target CCI pattern.
    """
    ys,ye,yw=ym[0],ym[1],ym[2]; xs,xe,xw=xm[0],xm[1],xm[2]
    stats=np.zeros((nzones,6,10),dtype=np.float64)
    xx=np.zeros((b.shape[0],b.shape[1],6),dtype=np.float64)
    accepted=np.zeros(b.shape,dtype=np.int16)
    for i in range(b.shape[0]):
        for j in range(b.shape[1]):
            v=b[i,j]; g=z[i,j]
            if not np.isfinite(v) or g<1 or g>N_ECO: continue
            cov=0.
            for y in range(ys[i],ye[i]):
                for x in range(xs[j],xe[j]):
                    hh=np.float64(h[y,x])
                    if not np.isfinite(hh) or fine_z[y,x]!=g: continue
                    f=yw[i,y-ys[i]]*xw[j,x-xs[j]]
                    cov+=f; sq=math.sqrt(hh); h2=hh*hh
                    xx[i,j,0]+=f*sq; xx[i,j,1]+=f*hh; xx[i,j,2]+=f*hh*sq
                    xx[i,j,3]+=f*h2; xx[i,j,4]+=f*h2*sq; xx[i,j,5]+=f*h2*hh
            if cov<1-1e-9: continue
            accepted[i,j]=g
            if v<=0 or xx[i,j,1]<=0: continue
            for k in range(6):
                u=xx[i,j,k]
                stats[g,k,0]+=1.; stats[g,k,1]+=u*u; stats[g,k,2]+=u*v
                stats[g,k,3]+=v*v; stats[g,k,4]+=u; stats[g,k,5]+=v
    for i in range(0,b.shape[0]-2,3):
        for j in range(0,b.shape[1]-2,3):
            g=accepted[i,j]
            if g==0: continue
            area=0.; mass=0.; good=True
            den=np.zeros(6,dtype=np.float64)
            for y in range(i,i+3):
                for x in range(j,j+3):
                    if accepted[y,x]!=g: good=False
                    a=ym[7][y]*xm[7][x]
                    area+=a; mass+=a*b[y,x]
                    for k in range(6): den[k]+=a*xx[y,x,k]
            if not good or not (mass>0.): continue
            null=mass/area
            for y in range(i,i+3):
                for x in range(j,j+3):
                    v=b[y,x]
                    for k in range(6):
                        est=mass*xx[y,x,k]/den[k] if den[k]>0. else null
                        stats[g,k,6]+=1.; stats[g,k,7]+=(est-v)**2
                        stats[g,k,8]+=(null-v)**2; stats[g,k,9]+=abs(est-v)
    return stats


@njit(cache=True,nogil=True)
def zero_output(b,ym,xm):
    out=np.full((ym[4].size,xm[4].size),NODATA,dtype=np.float32)
    for i in range(b.shape[0]):
        for j in range(b.shape[1]):
            if np.isfinite(b[i,j]):
                for y in range(ym[0][i],ym[1][i]):
                    for x in range(xm[0][j],xm[1][j]): out[y,x]=0.
    return out


@njit(cache=True,nogil=True)
def allocate(b,h,z,powers,route_codes,ym,xm,guard):
    """Construct feasible shared densities, then allocate exact residual to private cells.

    Parent priors are height powers normalized to parent AGB. Missing heights
    receive the parent's observed mean weight; a zero-signal parent is uniform.
    Shared values are area-weighted priors, then reduced to respect *all* parent
    budgets. Every parent owns private fine cells; they absorb its residual.
    """
    ys,ye,yw,yf,yp,y0,y1,ca_y,_=ym
    xs,xe,xw,xf,xp,x0,x1,ca_x,_=xm
    nc,nr=b.shape[0],b.shape[1]
    out=np.zeros(h.shape,dtype=np.float64)
    flags=np.zeros(h.shape,dtype=np.uint8) # bit1: valid, bit2: blocked by zero/nodata
    budget=np.zeros(b.shape,dtype=np.float64)
    factor=np.ones(b.shape,dtype=np.float64)
    diag=np.zeros((len(powers),7),dtype=np.float64)
    qa=np.zeros(b.shape,dtype=np.uint8)
    # 0 missing-height source mass; 1 uniform parents; 2 uniform parent mass;
    # 3 global-model parents; 4 guard-relaxed parents; 5 private uniform fallback;
    # 6 outside-biome positive parents.
    for i in range(nc):
        for j in range(nr):
            v=b[i,j]
            sy,ey=ys[i],ye[i]; sx,ex=xs[j],xe[j]
            if not np.isfinite(v) or v==0:
                if v==0: qa[i,j]=1
                bit=2 if not np.isfinite(v) else 3
                for y in range(sy,ey):
                    for x in range(sx,ex): flags[y,x]|=bit
                continue
            g=z[i,j]; k=powers[g]; cov=0.; sw=0.; mx=0.
            mass=v*ca_y[i]*ca_x[j]/10000.
            qa[i,j]=route_codes[g]
            if route_codes[g]==4: diag[g,3]+=1
            if g==0: qa[i,j]|=16
            if g>N_ECO: qa[i,j]|=32
            if g==0: diag[g,6]+=1
            for y in range(sy,ey):
                for x in range(sx,ex):
                    hh=float(h[y,x]); f=yw[i,y-sy]*xw[j,x-sx]
                    if np.isfinite(hh):
                        weight=hp(hh,k); cov+=f; sw+=f*weight; mx=max(mx,weight)
            diag[g,0]+=mass*max(0.,1-min(cov,1.))
            if cov<1.-1e-9: qa[i,j]|=8
            mean=sw/cov if cov>0 and k>0 else 0.
            mul=0.; base=v
            if mean>0:
                mul=v/mean; base=0.
                peak=mul*max(mx,mean)
                if guard>0 and peak>max(v,guard):
                    alpha=(max(v,guard)-v)/(peak-v)
                    mul*=alpha; base=v*(1-alpha)
            else:
                diag[g,1]+=1; diag[g,2]+=mass
                qa[i,j]=(qa[i,j]&248)|5
            for y in range(sy,ey):
                for x in range(sx,ex):
                    hh=float(h[y,x]); q=base+mul*(hp(hh,k) if np.isfinite(hh) else mean)
                    flags[y,x]|=1
                    if yp[y] and xp[x]: out[y,x]=q
                    else:
                        out[y,x]+=q*yf[i,y-sy]*xf[j,x-sx]
                        budget[i,j]+=q*yw[i,y-sy]*xw[j,x-sx]
    # At zero/missing parent boundaries, force shared density to zero.
    for y in range(h.shape[0]):
        for x in range(h.shape[1]):
            if flags[y,x]&2: out[y,x]=0.
    # Each parent permits no more than its original shared prior mass.
    # Also limit shared density to its soft ceiling, when requested.
    for i in range(nc):
        for j in range(nr):
            v=b[i,j]
            if not np.isfinite(v) or v<=0: continue
            shared=0.; peak=0.
            for y in range(ys[i],ye[i]):
                for x in range(xs[j],xe[j]):
                    if not (yp[y] and xp[x]):
                        q=out[y,x]; peak=max(peak,q)
                        shared+=q*yw[i,y-ys[i]]*xw[j,x-xs[j]]
            s=min(1.,budget[i,j]/shared) if shared>0 else 1.
            if guard>0 and peak>0: s=min(s,max(v,guard)/peak)
            factor[i,j]=max(0.,s)
    for y in range(h.shape[0]):
        for x in range(h.shape[1]):
            if out[y,x]>0 and not (yp[y] and xp[x]):
                s=min(factor[y0[y],x0[x]],factor[y0[y],x1[x]],factor[y1[y],x0[x]],factor[y1[y],x1[x]])
                out[y,x]*=s
    # Private-cell redistribution: cannot affect another parent's equation.
    for i in range(nc):
        for j in range(nr):
            v=b[i,j]
            if not np.isfinite(v) or v<=0: continue
            g=z[i,j]
            shared=0.; private=0.; area=0.; peak=0.
            sy,ey=ys[i],ye[i]; sx,ex=xs[j],xe[j]
            for y in range(sy,ey):
                for x in range(sx,ex):
                    q=out[y,x]; f=yw[i,y-sy]*xw[j,x-sx]
                    if yp[y] and xp[x]:
                        private+=q*f; area+=f; peak=max(peak,q)
                    else: shared+=q*f
            if area<=0 or shared>v+max(1e-9,1e-10*v):
                raise ValueError('Infeasible parent budget or missing private pixels')
            residual=max(0.,v-shared); uniform=residual/area
            mul=residual/private if private>0 else 0.
            base=0. if private>0 else uniform
            if private==0 and residual>0:
                diag[g,5]+=1; qa[i,j]|=128
            if guard>0:
                cap=max(v,guard)
                if uniform>cap+1e-8:
                    diag[g,4]+=1; qa[i,j]|=64
                cap=max(cap,uniform) # strict mass has priority over the soft cap
                if mul*peak>cap:
                    alpha=(cap-uniform)/(mul*peak-uniform)
                    mul*=alpha; base=uniform*(1-alpha)
            for y in range(sy,ey):
                if not yp[y]: continue
                for x in range(sx,ex):
                    if xp[x]: out[y,x]=out[y,x]*mul+base
    result=np.empty(h.shape,dtype=np.float32)
    for y in range(h.shape[0]):
        for x in range(h.shape[1]):
            result[y,x]=out[y,x] if flags[y,x]&1 else NODATA
    return result,diag,qa


@njit(cache=True,nogil=True)
def audit_detail(b,out,ym,xm,z,nzones):
    """Overlap aggregation of actual Float32 values and optional positive-parent biome audit."""
    ys,ye,yw=ym[0],ym[1],ym[2]; xs,xe,xw=xm[0],xm[1],xm[2]
    m=np.zeros(11,dtype=np.float64)
    regional=np.zeros((nzones,9),dtype=np.float64)
    # source Mg, output Mg, n, positive n, squared error, max abs error,
    # max tolerance ratio, invalid/missing output on valid parent, valid fine n,
    # max output, above 1000 n
    for i in range(b.shape[0]):
        for j in range(b.shape[1]):
            v=b[i,j]
            if not np.isfinite(v): continue
            pred=0.
            for y in range(ys[i],ye[i]):
                for x in range(xs[j],xe[j]):
                    q=float(out[y,x])
                    if not np.isfinite(q) or q<0:
                        m[7]+=1; continue
                    pred+=q*yw[i,y-ys[i]]*xw[j,x-xs[j]]
            area=ym[7][i]*xm[7][j]/10000.
            err=abs(pred-v)
            m[0]+=v*area; m[2]+=1; m[3]+=v>0; m[4]+=err*err
            m[5]=max(m[5],err); m[6]=max(m[6],err/(ABS_TOL+REL_TOL*v))
            if nzones>0 and v>0:
                g=z[i,j]
                regional[g,0]+=1; regional[g,1]+=area
                regional[g,2]+=v*area; regional[g,3]+=pred*area
                regional[g,4]+=pred-v; regional[g,5]+=err; regional[g,6]+=err*err
                regional[g,7]=max(regional[g,7],err)
                regional[g,8]=max(regional[g,8],err/(ABS_TOL+REL_TOL*v))
    for y in range(out.shape[0]):
        area_y=ym[8][y]/10000.
        for x in range(out.shape[1]):
            q=float(out[y,x])
            if q==NODATA: continue
            if not np.isfinite(q) or q<0:
                m[7]+=1; continue
            m[1]+=q*area_y*xm[8][x]; m[8]+=1; m[9]=max(m[9],q); m[10]+=q>1000.
    return m,regional


@njit(cache=True,nogil=True)
def audit(b,out,ym,xm):
    m,_=audit_detail(b,out,ym,xm,np.empty((0,0),dtype=np.int16),0)
    return m


def merge_regions(a,b):
    b=np.asarray(b,dtype=np.float64)
    a[:,:7]+=b[:,:7]
    a[:,7:]=np.maximum(a[:,7:],b[:,7:])
    return a


def verify_regions(m,r,d,where):
    require(np.isfinite(r).all() and np.isfinite(d).all(),f'{where}: nonfinite biome audit')
    require(int(r[:,0].sum())==int(m[3]),f'{where}: biome positive parent count mismatch')
    require(abs(r[:,2].sum()-m[0])<=max(.001,REL_TOL*abs(m[0])),f'{where}: biome source mass mismatch')
    require(abs(r[:,3].sum()-m[1])<=max(.001,REL_TOL*abs(m[1])),f'{where}: biome output mass mismatch')
    require(np.max(r[:,8])<=1.00001,f'{where}: biome tolerance exceeded')


def verify_metrics(m,where):
    require(np.isfinite(m).all() and m[7]==0 and m[6]<=1.00001,f'{where}: coarse audit failure: invalid={m[7]}, tolerance ratio={m[6]}, max abs={m[5]}')
    require(abs(m[1]-m[0])<=max(.001,REL_TOL*abs(m[0])),f'{where}: mass mismatch {m[0]} -> {m[1]} Mg')


def merge_audit(a,b):
    a=np.asarray(a,dtype=float).copy(); b=np.asarray(b,dtype=float)
    for i in range(len(a)):
        a[i]=max(a[i],b[i]) if i in (5,6,9) else a[i]+b[i]
    return a


# ----------------------- Local raster and vector I/O -----------------------
def polygons(g):
    if g.is_empty: return
    if g.geom_type=='Polygon': yield g
    elif hasattr(g,'geoms'):
        for sub in g.geoms: yield from polygons(sub)


def load_zones(c):
    geoms=[]; ids=[]; seen=set()
    with fiona.open(c['a'].biome) as src:
        crs=src.crs_wkt or src.crs; reproj=CRS.from_user_input(crs)!=CRS84
        for f in src:
            code,b,_=zone_info(f.properties,c['field'])
            if not code: continue
            geom=f.geometry
            require(geom is not None,f'Missing geometry for ECO_ID {code}')
            g=shape(transform_geom(crs,'EPSG:4326',geom) if reproj else geom)
            parts=shapely.get_parts(g) if g.geom_type=='MultiPolygon' else list(polygons(g))
            for part,valid in zip(parts,shapely.is_valid(parts)):
                for surface in polygons(part if valid else shapely.make_valid(part)):
                    geoms.append(surface); ids.append(code); seen.add(code)
    require(len(seen)==N_ECO,'Missing RESOLVE geometries after repair')
    return shapely.STRtree(geoms),np.array(ids,dtype=np.int16)


def setup(c,models,need_zones):
    global WORK
    env=rio.Env(GDAL_CACHEMAX=256*1024**2,GDAL_NUM_THREADS='1'); env.__enter__()
    WORK=dict(c=c,env=env,agb=rio.open(c['a'].agb),zones=load_zones(c) if need_zones else None,
              models=models,height=None,height_path=None)
    if models is not None:
        WORK['powers']=np.array([round(2*m['power']) for m in models],dtype=np.int64)
        WORK['fallback']=np.array([m['qa_code'] for m in models],dtype=np.uint8)
    atexit.register(close_all)


def close_all():
    if not WORK: return
    if WORK.get('height') is not None: WORK['height'].close()
    WORK['agb'].close(); WORK['env'].__exit__(None,None,None)
    WORK.clear()


def read_agb(x,y,w,h):
    """x,y are global fine-pixel origins on common grid; return coarse block."""
    c=WORK['c']; a=c['a']; ds=WORK['agb']; band=c['band']; rx,ry,ru,rv=c['rect']
    X=x*9//32; Y=y*9//32; W=w*9//32; H=h*9//32
    left=max(X,rx); top=max(Y,ry); right=min(X+W,ru); bottom=min(Y+H,rv)
    out=np.full((H,W),np.nan,dtype=np.float64)
    if left>=right or top>=bottom: return out
    win=Window(left-rx,top-ry,right-left,bottom-top)
    flags=ds.mask_flag_enums[band-1]
    override=a.zero_valid and ds.nodatavals[band-1]==0 and MaskFlags.nodata in flags and MaskFlags.per_dataset not in flags and MaskFlags.alpha not in flags
    raw=ds.read(band,window=win,masked=not override,out_dtype='float64')
    if not override: raw=raw.filled(np.nan)
    raw=raw*ds.scales[band-1]+ds.offsets[band-1]
    require(not np.any(np.isfinite(raw)&((raw<0)|(raw>10000))) and not np.isinf(raw).any(),
            f'AGB outside expected physical range in source window {win}; check band, scale and nodata')
    out[top-Y:bottom-Y,left-X:right-X]=raw
    return out


def height_block(t,x,y,w,h):
    a=WORK['c']['a']; path=t['path']
    if not path: return np.full((h,w),np.nan,dtype=np.float32)
    if WORK['height_path']!=path:
        if WORK['height'] is not None: WORK['height'].close()
        WORK['height']=rio.open(path); WORK['height_path']=path
    ds=WORK['height']
    win=Window(x-t['x'],y-t['y'],w,h)
    hgt=ds.read(1,window=win,masked=True,out_dtype='float32').filled(np.nan)
    hgt=hgt*ds.scales[0]+ds.offsets[0]
    invalid=(hgt<0)|(hgt>a.max_height)|~np.isfinite(hgt)
    if a.height_zero_missing: invalid|=(hgt==0)
    hgt[invalid]=np.nan
    return np.ascontiguousarray(hgt,dtype=np.float32)


def biome_block(x,y,w,h,fine=False):
    """Codes: 0 unmatched, 1..846 ECO_ID, 847..860 unambiguous biome only."""
    tree,ids=WORK['zones']; H=h if fine else h*9//32; W=w if fine else w*9//32
    left=-180+x*FINE; top=90-y*FINE; right=left+w*FINE; bottom=top-h*FINE
    shapes=[]
    parent=WORK['c']['parent']
    for k in tree.query(shapely.box(left,bottom,right,top)):
        g=tree.geometries[k]
        g=shapely.clip_by_rect(g,left-COARSE,bottom-COARSE,right+COARSE,top+COARSE)
        if not g.is_empty:
            for surface in polygons(g if g.is_valid else shapely.make_valid(g)):
                shapes.append((surface,int(ids[k])))
    if not shapes: return np.zeros((H,W),dtype=np.int16)
    shapes.sort(key=lambda t:(parent[t[1]],t[1]))
    step=FINE if fine else COARSE
    opts=dict(out_shape=(H,W),transform=Affine(step,0,left,0,-step,top),fill=0,dtype='int16',all_touched=False)
    z=rasterize(shapes,**opts)
    if shapes[0][1]!=shapes[-1][1]:
        low=rasterize(shapes[::-1],**opts)
        overlap=z!=low
        if overlap.any():
            link=np.asarray(parent,dtype=np.int16)
            a,b=link[z[overlap]],link[low[overlap]]
            z[overlap]=np.where((a==b)&(a>0),N_ECO+a,0)
    return z


def geometry(x,y,w,h):
    require(x%32==y%32==w%32==h%32==0,'Non-common processing window')
    return axis(h,y,True),axis(w,0,False)


def solve_window(t,x,y,w,h):
    c=WORK['c']; b=read_agb(x,y,w,h); ym,xm=geometry(x,y,w,h)
    nz=len(c['labels'])+1
    if not np.any(b>0):
        out=zero_output(b,ym,xm)
        d=np.zeros((nz,7)); r=np.zeros((nz,9)); m=audit(b,out,ym,xm)
        qa=np.isfinite(b).astype('uint8')
    else:
        ht=height_block(t,x,y,w,h); z=biome_block(x,y,w,h)
        out,d,qa=allocate(b,ht,z,WORK['powers'],WORK['fallback'],ym,xm,c['a'].guard)
        m,r=audit_detail(b,out,ym,xm,z,nz)
    route=qa&7
    require(np.array_equal(route!=0,np.isfinite(b)) and np.array_equal(route==1,b==0)
            and np.array_equal((route>=2)&(route<=5),b>0),
            f'{t["name"]} {x},{y}: QA coverage differs from input pixel mask')
    verify_metrics(m,f'{t["name"]} {x},{y}')
    return out,m,d,r,qa


# ----------------------- Global inventory and calibration -----------------------
def state(c,t,kind): return c['a'].out/'.state'/f'{t["name"]}.{kind}.json'
def dest(c,t): return c['a'].out/f'CCI_AGB_30m_{t["name"]}.tif'


def scan_tile(t):
    c=WORK['c']; mass=0.; valid=positive=0
    # 8192 fine = 2304 coarse: low-cost source-only scan, no height or BIOME.
    for y in range(t['y'],t['y']+t['h'],8192):
        h=min(8192,t['y']+t['h']-y)
        ar=axis(h,y,True)[7]*np.deg2rad(COARSE)/10000.
        for x in range(t['x'],t['x']+t['w'],8192):
            w=min(8192,t['x']+t['w']-x); b=read_agb(x,y,w,h)
            valid+=int(np.isfinite(b).sum()); positive+=int(np.count_nonzero(b>0))
            mass+=float(np.dot(np.nansum(b,axis=1),ar))
    record=dict(run=c['sig'],tile=t['name'],source_Mg=mass,valid=valid,positive=positive,
                zero=valid-positive,has_height=bool(t['path']),
                west=-180+t['x']*FINE,north=90-t['y']*FINE,
                east=-180+(t['x']+t['w'])*FINE,south=90-(t['y']+t['h'])*FINE)
    dump(state(c,t,'scan'),record)
    return t['name'],positive


def sample_tile(t):
    c=WORK['c']; a=c['a']; k=a.sample_size
    rng=np.random.default_rng(int(signature([t['name'],a.seed])[:15],16))
    stats=np.zeros((NZ,FOLDS,6,10),dtype=np.float64)
    windows=[]
    # 4000 fine cells = 1 degree = 125 common-lattice blocks.
    # No sample straddles a spatial split or overlaps a second window.
    for i,cell in enumerate(rng.permutation(100)[:a.samples],1):
        iy,ix=divmod(int(cell),10)
        bx=t['x']//4000+ix; by=t['y']//4000+iy
        x=bx*4000+32*int(rng.integers((4000-k)//32+1))
        y=by*4000+32*int(rng.integers((4000-k)//32+1))
        fold=int(signature([bx,by,a.seed])[:8],16)%FOLDS
        b=read_agb(x,y,k,k); positive=int(np.count_nonzero(b>0))
        paired={}; scaled={}; outside=0
        if positive:
            h=height_block(t,x,y,k,k)
            z=biome_block(x,y,k,k); fine_z=biome_block(x,y,k,k,True)
            outside=int(np.count_nonzero((b>0)&((z==0)|(z>N_ECO))))
            ym,xm=geometry(x,y,k,k)
            q=training_stats(b,h,z,fine_z,ym,xm,NZ)
            stats[:,fold]+=q
            paired={str(g):int(q[g,0,0]) for g in np.flatnonzero(q[:,0,0])}
            scaled={str(g):int(q[g,0,6]) for g in np.flatnonzero(q[:,0,6])}
        windows.append(dict(window=i,x=x,y=y,fold=fold+1,block_x=bx,block_y=by,size=k,
                            positive_candidates=positive,accepted=sum(paired.values()),
                            unmatched_biome=outside,eco_counts=paired,scale_counts=scaled))
    record={str(i):row.tolist() for i,row in enumerate(stats) if row[:,0,0].sum()+row[:,0,6].sum()>0}
    dump(state(c,t,'sample'),dict(run=c['sig'],stats=record,windows=windows))
    return t['name'],int(stats[:,:,0,0].sum())


def predictions(q,coef):
    n,x2,xy,y2,x,y=map(float,q[:6])
    return np.array([n,y,y2,coef*x,max(0.,y2-2*coef*xy+coef*coef*x2)])


def metrics(v):
    n,y,y2,p,sse=map(float,v)
    if not n: return dict(n=0,rmse=None,bias=None,r2=None,mean_observed=None,mean_predicted=None)
    sst=y2-y*y/n
    return dict(n=int(n),rmse=math.sqrt(max(0.,sse/n)),bias=(p-y)/n,
                r2=1-sse/sst if sst>max(1e-12,1e-12*y2) else None,
                mean_observed=y/n,mean_predicted=p/n)


def prefixed(prefix,values):
    return {prefix+k:v for k,v in values.items()}


def scale_metrics(n,sse,null):
    return dict(scale_n=int(n),scale_rmse=math.sqrt(max(0.,sse/n)) if n else None,
                uniform_rmse=math.sqrt(max(0.,null/n)) if n else None,
                scale_skill=1.-sse/null if null>1e-12 else None)


def cv_candidate(s,j):
    total=s.sum(axis=0)[j]
    coef=float(total[2]/total[1]) if total[1]>0 else None
    acc=np.zeros(5); detail=[]
    for f,arr in enumerate(s):
        test=arr[j]; train=total-test
        if test[0]<=0 and test[6]<=0: continue
        cf=float(train[2]/train[1]) if train[1]>0 else None
        pred=predictions(test,cf) if cf is not None else np.zeros(5)
        acc+=pred
        detail.append(dict(fold=f+1,train_n=int(train[0]),test_n=int(test[0]),coefficient=cf,
                           **metrics(pred),**scale_metrics(*test[6:9])))
    return dict(power=float(POWERS[j]),coefficient=coef,**metrics(acc),**scale_metrics(*total[6:9])),detail


def compare_scale(s,j,ref,se_mult):
    """Same test groups for both methods. This is a conservative selection
    heuristic, not a significance test or an independent confidence interval."""
    take=s[:,0,6]>0
    n=s[take,0,6]
    if not len(n):
        return False,None,None
    cand=s[take,j,7]
    null=s[take,0,8] if ref<0 else s[take,ref,7]
    dif=(null-cand)/n
    gain=float(dif.mean())
    se=float(dif.std(ddof=1)/math.sqrt(len(dif))) if len(dif)>1 else 0.
    return bool(gain>se_mult*se and cand.sum()<null.sum()),gain,se


def blank_model():
    return dict(source='uniform',source_id=0,qa_code=5,power=0.,coefficient=None,
                n=0,spatial_folds=0,source_blocks=0,tuning_cv_rmse=None)


def select_node(s,blocks,g,ancestor,a,report=False):
    """Only receives the folds available in the current training partition."""
    level='global' if g==0 else 'biome' if g>N_ECO else 'ecoregion'
    n=int(s[:,0,0].sum()); nscale=int(s[:,0,6].sum())
    folds=int((s[:,0,0]>0).sum()); sfolds=int((s[:,0,6]>0).sum())
    nblocks=int(blocks[:,0].sum()); sblocks=int(blocks[:,1].sum())
    reason=''
    if not n: reason='no_proxy_samples'
    elif n<a.min_train: reason='too_few_pairs'
    elif nblocks<a.min_blocks: reason='too_few_spatial_blocks'
    elif folds<a.min_folds: reason='too_few_folds'
    elif nscale<a.min_scale or sblocks<a.min_blocks or sfolds<a.min_folds:
        reason='too_few_reconstruction_groups_or_blocks'
    candidates=[]; fold_rows=[]; best=None; best_unfiltered=None
    ref=int(round(ancestor['power']*2))-1
    if n and (not reason or report):
        for j in range(len(POWERS)):
            row,ff=cv_candidate(s,j)
            if report:
                fold_rows.extend(dict(power=row['power'],**x) for x in ff)
            skill=row['r2']
            valid=(row['n']==n and row['coefficient'] is not None and skill is not None and skill>a.min_r2)
            signal=row['scale_skill'] is not None and row['scale_skill']>0
            better,gain,se=compare_scale(s,j,ref,a.se_mult)
            beats_flat,_,_=compare_scale(s,j,-1,a.se_mult)
            eligible=bool(not reason and valid and signal and better and beats_flat)
            row.update(paired_mse_gain=gain,paired_se=se,passes_proxy=bool(valid),
                       beats_uniform=beats_flat,beats_ancestor=better,eligible=eligible)
            candidates.append(row)
            if row['rmse'] is not None and (best_unfiltered is None or row['rmse']<best_unfiltered['rmse']):
                best_unfiltered=row
            if eligible and (best is None or row['scale_rmse']<best['scale_rmse']):
                best=row
    if best is not None:
        fit=dict(source=level,source_id=g,qa_code={'ecoregion':2,'biome':3,'global':4}[level],
                 power=best['power'],coefficient=best['coefficient'],n=n,spatial_folds=folds,
                 source_blocks=nblocks,tuning_cv_rmse=best['rmse'])
        reason='accepted'
    else:
        fit={k:ancestor[k] for k in blank_model()}
        if not reason:
            if not any(r['passes_proxy'] for r in candidates):
                reason='low_or_undefined_proxy_r2'
            elif not any(r['passes_proxy'] and r['beats_uniform'] for r in candidates):
                reason='no_clear_gain_over_uniform'
            else:
                reason='no_clear_gain_over_parent'
    probe=best or best_unfiltered or {}
    fit.update(reason=reason,local_n=n,local_blocks=nblocks,local_folds=folds,scale_n=nscale,
               scale_blocks=sblocks,scale_folds=sfolds,local_candidate_power=probe.get('power'),
               local_tuning_r2=probe.get('r2'),local_tuning_rmse=probe.get('rmse'),
               local_scale_skill=probe.get('scale_skill'),parent_source=ancestor['source'],
               parent_power=ancestor['power'])
    return fit,candidates,fold_rows


def train_tree(c,stats,blocks,omit=None,report=False):
    # Withhold the outer fold from every pool, including both ancestors.
    if omit is not None:
        stats=stats.copy(); stats[:,omit]=0.
        blocks=blocks.copy(); blocks[:,omit]=0
    models=[None]*NZ; candidates=[]; folds=[]
    for g in [0,*range(N_ECO+1,NZ),*range(1,N_ECO+1)]:
        parent=blank_model() if g==0 else models[0] if g>N_ECO else models[N_ECO+c['parent'][g]]
        m,rows,ff=select_node(stats[g],blocks[g],g,parent,c['a'],report)
        m['label']='GLOBAL' if g==0 else c['labels'][g-1]
        models[g]=m
        if report:
            ident=node_id(c,g)
            for row in rows:
                row['selected_here']=m['reason']=='accepted' and m['power']==row['power']
                candidates.append(dict(**ident,**row))
            folds.extend(dict(**ident,**r) for r in ff)
    return models,candidates,folds


def node_id(c,g):
    return dict(run=c['sig'],model_id=g,level='global' if g==0 else 'biome' if g>N_ECO else 'ecoregion',
                eco_id=g if 0<g<=N_ECO else None,biome=c['parent'][g] or None,
                name=c['names'][g] if g else 'GLOBAL')


def heldout(test,m):
    j=int(round(m['power']*2))-1
    q=test[max(j,0)]
    # A flat within-parent prior does not estimate an absolute coarse density.
    # It is scored in reconstruction only; the proxy coverage is reported.
    v=predictions(q,m['coefficient']) if j>=0 else np.zeros(5)
    score=np.array([q[6],q[7] if j>=0 else q[8],q[8],q[0],test[1,7]])
    return v,score


def nested_detail(acc):
    v=acc[:5]; n,err,flat,all_n,linear=acc[5:]
    return dict(**metrics(v),test_total_n=int(all_n),evaluated_fraction=float(v[0]/all_n) if all_n else None,
                **scale_metrics(n,err,flat),linear_height_rmse=math.sqrt(linear/n) if n else None)


def nested(c,stats,blocks):
    totals=np.zeros((NZ,10)); all_routes=np.zeros(10); rows=[]
    for f in range(FOLDS):
        tree,_,_=train_tree(c,stats,blocks,omit=f)
        for g in range(NZ):
            test=stats[g,f]
            if not (test[0,0] or test[0,6]): continue
            model=tree[g]
            v,aux=heldout(test,model); both=np.r_[v,aux]
            totals[g]+=both
            if 1<=g<=N_ECO: all_routes+=both
            rows.append(dict(**node_id(c,g),fold=f+1,source=model['source'],source_id=model['source_id'],
                train_n=model['n'],power=model['power'],coefficient=model['coefficient'],
                reason=model['reason'],**nested_detail(both)))
    require(int(all_routes[8])==int(stats[0,:,0,0].sum()) and int(all_routes[5])==int(stats[0,:,0,6].sum()),
            'Outer-fold coverage accounting failed')
    biome_routes=totals[N_ECO+1:].sum(axis=0)
    require(np.array_equal(biome_routes[[5,8]],all_routes[[5,8]]),
            'Biome and ecoregion benchmarks do not cover the same cells')
    return [nested_detail(v) for v in totals],rows,nested_detail(all_routes),nested_detail(biome_routes)


def policy_comparison(c,stats,blocks,scores,overall,biomes,models):
    """Predeclared sensitivity analysis. These rows never select a production model."""
    rows=[]
    main=c['a'].min_r2
    for threshold in dict.fromkeys((main,0.,0.1,0.2)):
        if threshold==main:
            global_score,bio,full,tree=scores[0],biomes,overall,models
        else:
            cfg=dict(c); cfg['a']=copy(c['a']); cfg['a'].min_r2=threshold
            tree,_,_=train_tree(cfg,stats,blocks)
            alt,_,full,bio=nested(cfg,stats,blocks)
            global_score=alt[0]
        for label,score in [('global_or_flat',global_score),('biome_then_global',bio),
                            ('ecoregion_then_biome_then_global',full)]:
            sources=[]
            for e in range(1,N_ECO+1):
                g=e if label.startswith('ecoregion') else N_ECO+c['parent'][e] if label.startswith('biome') else 0
                sources.append(tree[g]['source'])
            rows.append(dict(run=c['sig'],min_r2_exclusive=threshold,policy=label,
                             production_rule=(threshold==main and label.startswith('ecoregion')),
                             **{'full_fit_regions_using_'+s:sources.count(s) for s in
                                ('ecoregion','biome','global','uniform')},**score))
    require(len({r['scale_n'] for r in rows})==1,'Mismatched sensitivity test denominators')
    write_csv(c['a'].out/'policy_comparison.csv',rows)


def group_windows(c,jobs):
    stats=np.zeros((NZ,FOLDS,6,10),dtype=np.float64)
    blocks=np.zeros((NZ,FOLDS,2),dtype=np.int64)
    windows=[]; memberships=[]; seen=set()
    for t in jobs:
        s=read_json(state(c,t,'sample'))
        require(s['run']==c['sig'],'Stale sample checkpoint')
        for k,v in s['stats'].items():
            require(1<=int(k)<=N_ECO,'Invalid sample ECO_ID')
            stats[int(k)]+=np.asarray(v)
        for r in s['windows']:
            block=(r['block_x'],r['block_y'])
            require(block not in seen,'Duplicate spatial block in sample inventory')
            seen.add(block)
            f=r['fold']-1; x,y,k=r['x'],r['y'],r['size']
            ident=dict(run=c['sig'],tile=t['name'],window=r['window'],fold=f+1,
                       block_x=block[0],block_y=block[1])
            windows.append(dict(**ident,west=-180+x*FINE,north=90-y*FINE,east=-180+(x+k)*FINE,
                south=90-(y+k)*FINE,positive_candidates=r['positive_candidates'],accepted=r['accepted'],
                unmatched_biome=r['unmatched_biome'],scale_n=sum(r['scale_counts'].values())))
            for col,key in enumerate(('eco_counts','scale_counts')):
                active=set()
                for g in r[key]:
                    e=int(g)
                    active.update((0,e,N_ECO+c['parent'][e]))
                for g in active: blocks[g,f,col]+=1
            for key in sorted(set(r['eco_counts'])|set(r['scale_counts']),key=int):
                e=int(key)
                memberships.append(dict(**ident,eco_id=e,biome=c['parent'][e],
                    accepted=r['eco_counts'].get(key,0),scale_n=r['scale_counts'].get(key,0)))
    for e in range(1,N_ECO+1):
        stats[N_ECO+c['parent'][e]]+=stats[e]
    stats[0]=stats[N_ECO+1:].sum(axis=0)
    require(int(stats[0,:,0,0].sum())==sum(r['accepted'] for r in windows) and
            int(stats[0,:,0,6].sum())==sum(r['scale_n'] for r in windows),'Calibration accounting mismatch')
    return stats,blocks,windows,memberships


def get_models(c,tiles):
    a=c['a']; path=a.out/'models.json'; jobs=[t for t in tiles if t['path']]
    execute(c,[t for t in jobs if not state(c,t,'sample').exists()],'fit')
    stats,blocks,windows,windows_eco=group_windows(c,jobs)
    if jobs and not stats[0,:,0,0].sum():
        log('WARNING: no valid height pairs. No height proxy can be calibrated. All routes use a flat prior.')
    log('Selecting hierarchical exponents and evaluating the full policy in held-out spatial folds')
    models,candidates,folds=train_tree(c,stats,blocks,report=True)
    scores,outer,overall,biomes=nested(c,stats,blocks)
    if path.exists():
        saved=read_json(path)
        require(saved['run']==c['sig'] and saved['models']==models,
                'Saved model registry differs from the recalculated policy. Use a fresh output directory.')
    else:
        dump(path,dict(run=c['sig'],models=models,field=c['field'],scope='pilot' if a.pilot_tile else 'global',
                       method='ECO_ID -> BIOME_NUM -> global -> flat prior; exponent controls normalized weights'))
    folder=a.out/'models'; folder.mkdir(exist_ok=True)
    table=[]; sufficient=[]
    for g,m in enumerate(models):
        row=dict(**node_id(c,g),**m,**prefixed('nested_',scores[g]))
        row['review']=bool(m['source']=='uniform' or scores[g]['r2'] is None or scores[g]['r2']<=0
                           or scores[g]['scale_skill'] is None or scores[g]['scale_skill']<=0
                           or scores[g]['evaluated_fraction']!=1.)
        row['model_file']='models/'+m['label']+'.json'
        row['equation']=('Flat prior' if m['power']==0 else
                         f'CCI_AGB = {m["coefficient"]:.12g} * area_mean(H^{m["power"]:g})')
        table.append(row)
        dump(a.out/row['model_file'],row)
        for f in range(FOLDS):
            if not (stats[g,f,0,0] or stats[g,f,0,6]): continue
            for j in range(len(POWERS)):
                sufficient.append(dict(**node_id(c,g),fold=f+1,power=float(POWERS[j]),
                        proxy_blocks=int(blocks[g,f,0]),scale_blocks=int(blocks[g,f,1]),
                        **dict(zip(STAT_NAMES,map(float,stats[g,f,j])))))
    write_csv(a.out/'ecoregion_models.csv',table[1:N_ECO+1])
    write_csv(a.out/'biome_models.csv',[table[0],*table[N_ECO+1:]])
    write_csv(a.out/'all_model_routes.csv',table)
    write_csv(a.out/'all_candidate_cv.csv',candidates)
    write_csv(a.out/'all_candidate_folds.csv',folds)
    write_csv(a.out/'nested_cv_folds.csv',outer)
    write_csv(a.out/'calibration_sufficient_stats.csv',sufficient)
    write_csv(a.out/'calibration_windows.csv',windows)
    write_csv(a.out/'calibration_window_ecoregions.csv',windows_eco)
    policy_comparison(c,stats,blocks,scores,overall,biomes,models)
    counts={level:sum(m['source']==level for m in models[1:N_ECO+1])
            for level in ('ecoregion','biome','global','uniform')}
    dump(a.out/'calibration_summary.json',dict(run=c['sig'],scope='pilot' if a.pilot_tile else 'global',
        total_windows=len(windows),windows_with_pairs=sum(w['accepted']>0 for w in windows),
        positive_candidates=sum(w['positive_candidates'] for w in windows),
        unmatched_centers=sum(w['unmatched_biome'] for w in windows),accepted_pairs=int(stats[0,:,0,0].sum()),
        ecoregion_routes=counts,overall_nested_policy=overall,global_only_nested=scores[0],biome_first_nested=biomes,
        sensitivity='policy_comparison.csv: thresholds 0, 0.1 and 0.2 plus configured threshold. No automatic reselection from outer scores.',
        support='One non-overlapping window per selected 1-degree block. Full height and pure ECO_ID at fine centers.',
        spatial_split='Deterministic five-fold block hash. Same split for all levels. No gap buffer.',
        proxy='Positive CCI and positive mean height. Zero-intercept height powers. Coefficient cancels in parent normalization.',
        scale_check='Nominal 300 to 100 m: redistribute mass in complete 3x3 CCI groups of one ecoregion, including valid zeros. No fine truth.',
        decision='Positive inner proxy skill by default. Choose lowest reconstruction RMSE among candidates beating parent and uniform by paired fold margin.',
        margin='Mean paired fold MSE gain > se_mult times its empirical standard error and lower pooled SSE. Heuristic, not a significance test.',
        evaluation='Every outer fold withheld across all levels. Overall counts each held-out ecoregion once. No direct independent 30 m validation.',
        proxy_coverage='A flat prior has no absolute proxy. Check evaluated_fraction; scale metrics include flat predictions.',
        weighting='Coarse observations equally weighted in scoring; WGS84 overlap areas for redistribution.'))
    log(f'Routes by ecoregion: {counts}. Overall nested diagnostics: {overall}')
    return models


# ----------------------- Resumable production -----------------------
def disk_test(a,extra=0):
    require(shutil.disk_usage(a.out).free>=a.reserve_gib*GIB+extra,
            'Disk reserve reached; completed rows remain intact. Free space and rerun.')


def row_hash(a):
    # Read contiguous stripe from memmap; no copy.
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def profile(a,t):
    kw={'zstd_level':a.level} if a.compression=='ZSTD' else {'zlevel':a.level}
    return dict(driver='GTiff',width=t['w'],height=t['h'],count=1,dtype='float32',nodata=NODATA,
                crs=CRS84,transform=Affine(FINE,0,-180+t['x']*FINE,0,-FINE,90-t['y']*FINE),
                tiled=True,blockxsize=512,blockysize=512,compress=a.compression,predictor=3,
                bigtiff='YES',num_threads='1',sparse_ok=False,**kw)


QA_CODES={0:'NoData',1:'valid zero AGB',2:'ecoregion exponent',3:'biome exponent',
          4:'global exponent',5:'uniform prior (no signal or model)'}
QA_FLAGS={8:'some or all height missing',16:'outside, excluded feature or cross-biome conflict',
          32:'ambiguous ecoregion within one biome',64:'soft cap relaxed',128:'private residual distributed uniformly'}


def qa_path(c,t):
    return c['a'].out/'qa'/f'QA_100m_{t["name"]}.tif'


def qa_profile(t):
    return dict(driver='GTiff',width=t['w']*9//32,height=t['h']*9//32,count=1,dtype='uint8',
                nodata=0,crs=CRS84,transform=Affine(COARSE,0,-180+t['x']*FINE,0,-COARSE,90-t['y']*FINE),
                tiled=True,blockxsize=256,blockysize=256,compress='DEFLATE',bigtiff='IF_SAFER')


def check_qa(c,t,rec,full=False):
    if not c['a'].qa: return
    path=qa_path(c,t)
    require(path.is_file() and path.stat().st_size==rec['qa_bytes'],f'Missing or truncated QA {path}')
    expected=qa_profile(t)
    with rio.open(path) as ds:
        require(ds.tags().get('RUN_ID')==c['sig'] and ds.count==1 and ds.crs==CRS84 and
                ds.dtypes[0]=='uint8' and ds.height==expected['height'] and ds.width==expected['width']
                and ds.nodata==0 and ds.transform.almost_equals(expected['transform'],precision=1e-12),
                f'Wrong QA metadata: {path}')
        if full:
            counts=np.zeros(8,dtype=np.int64)
            for key,hash_value in rec['qa_hashes'].items():
                row=int(key)*9//32
                q=ds.read(1,window=Window(0,row,ds.width,min(ds.height-row,4096*9//32)))
                require(row_hash(q)==hash_value,f'QA stripe checksum failed: {path} {row}')
                counts+=np.bincount((q&7).ravel(),minlength=8)
            require(counts.tolist()==rec['qa_counts'],f'QA counts mismatch: {path}')


def check_output(c,t,p,full=False):
    a=c['a']; expected=profile(a,t)['transform']; m=np.zeros(11)
    with rio.open(p) as ds:
        require(ds.tags().get('RUN_ID')==c['sig'] and ds.count==1 and ds.crs==CRS84 and ds.shape==(t['h'],t['w']) and
                ds.dtypes[0]=='float32' and ds.nodata==NODATA and np.allclose(list(ds.transform),list(expected),rtol=0,atol=1e-12),
                f'Incompatible output {p}; never overwrite silently')
        if not full:
            for x,y in [(0,0),(t['w']//2,t['h']//2),(t['w']-1,t['h']-1)]: ds.read(1,window=Window(x,y,1,1))
        else:
            for iy in range(0,t['h'],a.block):
                h=min(a.block,t['h']-iy)
                for ix in range(0,t['w'],a.block):
                    w=min(a.block,t['w']-ix); x=t['x']+ix; y=t['y']+iy
                    b=read_agb(x,y,w,h); ym,xm=geometry(x,y,w,h)
                    z=ds.read(1,window=Window(ix,iy,w,h)); q=audit(b,z,ym,xm); verify_metrics(q,f'{p.name} read-back {ix},{iy}'); m=merge_audit(m,q)
    return m


def completed(c,t,locked=False):
    p=dest(c,t); done=state(c,t,'done'); pending=state(c,t,'pending')
    if not p.exists(): return False
    if not locked:
        with exclusive(c['a'].out/'.state'/f'{t["name"]}.lock'):
            return completed(c,t,True)
    s=pending if pending.exists() else done
    require(s.exists(),f'Existing raster has no commit record: {p}; use different output directory')
    info=read_json(s)
    require(info['run']==c['sig'] and info['bytes']==p.stat().st_size,f'Output signature/size mismatch: {p}')
    check_output(c,t,p,False)
    check_qa(c,t,info,False)
    if s==pending: os.replace(pending,done); fsync_dir(done.parent)
    # Committed output was verified; recover scratch space after an interrupted cleanup.
    for tmp in (state(c,t,'rows'), c['a'].out/'.state'/f'{t["name"]}.raw.npy'):
        if tmp.exists(): tmp.unlink()
    if c['a'].qa:
        scratch=c['a'].out/'.state'/f'{t["name"]}.qa.npy'
        if scratch.exists(): scratch.unlink()
    return True


def produce(t):
    c=WORK['c']; a=c['a']; p=dest(c,t); start=time.monotonic()
    with exclusive(a.out/'.state'/f'{t["name"]}.lock'):
        if completed(c,t,True): return t['name'],read_json(state(c,t,'done'))['valid_pixels']
        # Fixed 4096-row stripes: restart independent of worker/block settings.
        # Compute blocks remain aligned even at stripe and tile edges.
        stripe=4096; stage=a.out/'.state'/f'{t["name"]}.raw.npy'; journal=state(c,t,'rows')
        raw_shape=(t['h'],t['w']); raw_bytes=math.prod(raw_shape)*4
        qstage=a.out/'.state'/f'{t["name"]}.qa.npy'
        qshape=(t['h']*9//32,t['w']*9//32)
        if journal.exists():
            info=read_json(journal)
            require(info['run']==c['sig'] and info['stripe']==stripe and stage.exists(),f'Stale or missing stripe state for {t["name"]}')
            mm=np.load(stage,mmap_mode='r+',allow_pickle=False)
            if a.qa:
                qm=np.load(qstage,mmap_mode='r+',allow_pickle=False)
                require(qm.shape==qshape and qm.dtype==np.uint8,'Invalid QA staging file')
            require(mm.shape==raw_shape and mm.dtype==np.dtype('float32'),f'Invalid staging file {stage}')
        else:
            disk_test(a,raw_bytes+(math.prod(qshape) if a.qa else 0))
            if a.qa:
                qm=np.lib.format.open_memmap(qstage,mode='w+',dtype='uint8',shape=qshape)
                qm.flush(); fsync_file(qstage)
            mm=np.lib.format.open_memmap(stage,mode='w+',dtype='float32',shape=raw_shape)
            mm.flush(); fsync_file(stage)
            info=dict(run=c['sig'],stripe=stripe,rows={}); dump(journal,info)
        # Recovery checks every committed stripe's bytes; invalid stripe is recomputed.
        for key,row in list(info['rows'].items()):
            iy=int(key); require(iy%stripe==0 and 0<=iy<t['h'],'Invalid stripe index')
            hh=min(stripe,t['h']-iy)
            if (row_hash(mm[iy:iy+hh])!=row['sha256'] or
                (a.qa and row_hash(qm[iy*9//32:(iy+hh)*9//32])!=row['qa_hash'])):
                log(f'{t["name"]}: rebuilding damaged stripe {iy}'); del info['rows'][key]
        dump(journal,info)
        for iy in range(0,t['h'],stripe):
            key=str(iy); hh=min(stripe,t['h']-iy)
            if key in info['rows']: continue
            disk_test(a)
            nz=len(c['labels'])+1
            m=np.zeros(11); d=np.zeros((nz,7)); r=np.zeros((nz,9))
            counts=np.zeros(8,dtype=np.int64)
            for dy in range(0,hh,a.block):
                h=min(a.block,hh-dy)
                for ix in range(0,t['w'],a.block):
                    w=min(a.block,t['w']-ix)
                    val,q,diag,regions,qa=solve_window(t,t['x']+ix,t['y']+iy+dy,w,h)
                    mm[iy+dy:iy+dy+h,ix:ix+w]=val
                    counts+=np.bincount((qa&7).ravel(),minlength=8)
                    if a.qa:
                        qm[(iy+dy)*9//32:(iy+dy+h)*9//32,ix*9//32:(ix+w)*9//32]=qa
                    m=merge_audit(m,q); d+=diag; merge_regions(r,regions)
            verify_regions(m,r,d,f'{t["name"]} stripe {iy}')
            mm.flush(); fsync_file(stage)
            require(int(counts[1:6].sum())==int(m[2]) and int(counts[2:6].sum())==int(m[3]),
                    'QA route count mismatch')
            qhash=None
            if a.qa:
                qm.flush(); fsync_file(qstage)
                qhash=row_hash(qm[iy*9//32:(iy+hh)*9//32])
            info['rows'][key]=dict(qa_counts=counts.tolist(),qa_hash=qhash,sha256=row_hash(mm[iy:iy+hh]),audit=m.tolist(),diagnostics=d.tolist(),regions=r.tolist())
            dump(journal,info)
            log(f'{t["name"]}: stripes {len(info["rows"])}/{math.ceil(t["h"]/stripe)}, elapsed {time.monotonic()-start:.1f}s')
        nz=len(c['labels'])+1
        m=np.zeros(11); d=np.zeros((nz,7)); regions=np.zeros((nz,9))
        for r in info['rows'].values():
            m=merge_audit(m,r['audit']); d+=r['diagnostics']; merge_regions(regions,r['regions'])
        verify_metrics(m,t['name']); verify_regions(m,regions,d,t['name'])
        diagnostics=d.sum(axis=0)
        sc=read_json(state(c,t,'scan'))
        require(sc['run']==c['sig'] and int(m[2])==sc['valid'] and int(m[3])==sc['positive'] and
                abs(m[0]-sc['source_Mg'])<=max(.001,1e-9*abs(sc['source_Mg'])),
                f'Independent source scan differs: {t["name"]}')
        # Write only once to the compressed GeoTIFF. If interrupted, the raw
        # stripes survive and no downscaling is repeated.
        tmp=a.out/'.state'/f'{t["name"]}.part.tif'; disk_test(a,int(1.05*raw_bytes))
        with rio.open(tmp,'w',**profile(a,t)) as ds:
            ds.set_band_description(1,'AGB_2020_Mg_per_ha'); ds.set_band_unit(1,'Mg/ha')
            ds.update_tags(RUN_ID=c['sig'],METHOD=VERSION,SOURCE_AGB=a.agb.name,
                           SOURCE_HEIGHT=Path(t['path']).name if t['path'] else 'MISSING_HEIGHT_FALLBACK',
                           BIOME_FIELD=c['field'],GUARD_MG_HA=str(a.guard),VALUE='AGB per ground hectare')
            if a.pilot_tile: ds.update_tags(CALIBRATION_SCOPE='SINGLE_TILE_PILOT',PILOT_TILE=a.pilot_tile)
            for iy in range(0,t['h'],512):
                hh=min(512,t['h']-iy); ds.write(mm[iy:iy+hh],1,window=Window(0,iy,t['w'],hh))
        fsync_file(tmp)
        # Verify exact Float32 equality after decompressing the final TIFF.
        # Equality to the already audited stripes is stronger than repeating
        # the same mass sum and avoids a second read of the entire source AGB.
        check_output(c,t,tmp,False)
        with rio.open(tmp) as ds:
            for iy in range(0,t['h'],stripe):
                hh=min(stripe,t['h']-iy)
                data=ds.read(1,window=Window(0,iy,t['w'],hh))
                require(row_hash(data)==info['rows'][str(iy)]['sha256'],
                        f'Compressed GeoTIFF differs from audited stripe {iy}')
        qa_counts=np.sum([r['qa_counts'] for r in info['rows'].values()],axis=0).tolist()
        qa_bytes=0; qa_hashes={}
        if a.qa:
            qtmp=a.out/'.state'/f'{t["name"]}.qa.part.tif'
            qa_hashes={k:r['qa_hash'] for k,r in info['rows'].items()}
            with rio.open(qtmp,'w',**qa_profile(t)) as ds:
                ds.update_tags(RUN_ID=c['sig'],METHOD=VERSION,ROUTE='value & 7',LEGEND='qa_legend.json')
                ds.set_band_description(1,'CCI parent allocation route and flags')
                for iy in range(0,qshape[0],512):
                    hh=min(512,qshape[0]-iy)
                    ds.write(qm[iy:iy+hh],1,window=Window(0,iy,qshape[1],hh))
            fsync_file(qtmp)
            qa_bytes=qtmp.stat().st_size
            del qm
        q=m
        n=int(q[2]); rec=dict(tile=t['name'],run=c['sig'],seconds_this_launch=round(time.monotonic()-start,2),bytes=tmp.stat().st_size,
                 source_Mg=float(q[0]),output_Mg=float(q[1]),coarse_valid=n,coarse_positive=int(q[3]),
                 coarse_squared_error=float(q[4]),max_abs_coarse_error=float(q[5]),max_tolerance_ratio=float(q[6]),
                 reaggregation_rmse=float(math.sqrt(q[4]/n)) if n else None,valid_pixels=int(q[8]),max_Mg_ha=float(q[9]),above_1000=int(q[10]),
                 missing_height_source_Mg=float(diagnostics[0]),uniform_parent_n=int(diagnostics[1]),uniform_parent_source_Mg=float(diagnostics[2]),global_model_parent_n=int(diagnostics[3]),
                 guard_relaxed_parent_n=int(diagnostics[4]),private_uniform_fallback_n=int(diagnostics[5]),outside_biome_parent_n=int(diagnostics[6]),has_height=bool(t['path']),
                 stripe_rows=stripe,stripe_sha256={k:r['sha256'] for k,r in info['rows'].items()},
                 qa_counts=qa_counts,qa_hashes=qa_hashes,qa_bytes=qa_bytes,
                 biome_regions=regions.tolist(),biome_diagnostics=d.tolist())
        pending=state(c,t,'pending'); dump(pending,rec)
        require(not p.exists(),f'Refusing to overwrite {p}')
        if a.qa:
            os.replace(qtmp,qa_path(c,t)); fsync_dir(qa_path(c,t).parent)
            check_qa(c,t,rec,True)
        os.replace(tmp,p); fsync_dir(p.parent)
        os.replace(pending,state(c,t,'done')); fsync_dir(pending.parent)
        del mm; stage.unlink(); journal.unlink()
        if a.qa: qstage.unlink()
        fsync_dir(stage.parent)
        return t['name'],rec['valid_pixels']


def verify_tile(t):
    c=WORK['c']; require(completed(c,t),f'Missing completed raster {t["name"]}')
    m=check_output(c,t,dest(c,t),True); old=read_json(state(c,t,'done'))
    check_qa(c,t,old,True)
    with rio.open(dest(c,t)) as ds:
        for iy in range(0,t['h'],old['stripe_rows']):
            hh=min(old['stripe_rows'],t['h']-iy)
            require(row_hash(ds.read(1,window=Window(0,iy,t['w'],hh)))==old['stripe_sha256'][str(iy)],
                    f'Output stripe hash mismatch: {t["name"]} {iy}')
    require(abs(m[1]-old['output_Mg'])<=max(.001,1e-10*abs(m[1])) and int(m[8])==old['valid_pixels'],'Verification differs from recorded output')
    return t['name'],int(m[2])


# ----------------------- Scheduling and summary -----------------------
def available_ram():
    n=psutil.virtual_memory().available
    for root,lim,used in [('/sys/fs/cgroup','memory.max','memory.current'),('/sys/fs/cgroup/memory','memory.limit_in_bytes','memory.usage_in_bytes')]:
        try: n=min(n,int((Path(root)/lim).read_text())-int((Path(root)/used).read_text()))
        except (OSError,ValueError): pass
    return max(0,n)


def worker_count(c,task,njobs):
    a=c['a']; cpu=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1); env=os.environ.get('SLURM_CPUS_PER_TASK')
    if env: cpu=min(cpu,int(env))
    # Conservative per-worker estimate: vector index, GDAL cache, 64-bit
    # working arrays, Float32 output, memory-mapped stripes and write-back.
    need=3.0 if task in ('scan','fit','verify') else {1024:3.,2048:4.,4096:6.,8192:12.}[a.block]
    budget=min(a.ram_gib,available_ram()*.8/GIB)
    require(budget>=need,f'Not enough available RAM for a worker ({budget:.2f} GiB)')
    n=min(a.workers,cpu,int(budget/need),njobs)
    if task=='run':
        # Reserve raw staging + final TIFF worst-case (plus spare), per active tile.
        per=max(t['w']*t['h']*4*2.25 for t in c['tiles'])
        slots=int((shutil.disk_usage(a.out).free-a.reserve_gib*GIB)//per)
        require(slots>0,'Need free disk for one raw staging tile + final TIFF + reserve')
        n=min(n,slots)
    return max(1,n)


def execute(c,jobs,task,models=None,on_progress=None):
    if not jobs: return
    a=c['a']; fn={'scan':scan_tile,'fit':sample_tile,'run':produce,'verify':verify_tile}[task]
    n=worker_count(c,task,len(jobs)); log(f'{task}: {len(jobs)} pending, {n} workers, block={a.block}, RAM budget={a.ram_gib:g} GiB')
    # Spawn: independent GDAL handles; do not fork a live GDAL context.
    pool=ProcessPoolExecutor(max_workers=n,mp_context=mp.get_context('spawn'),initializer=setup,initargs=(c,models,task in ('fit','run')))
    active={}; launched=finished=reported=0; start=time.monotonic(); last=start
    try:
        while finished<len(jobs):
            while launched<len(jobs) and len(active)<n:
                t=jobs[launched]
                if task=='run':
                    reserve=sum(q['w']*q['h']*4*2.25 for q in [*active.values(),t])
                    if active and shutil.disk_usage(a.out).free<a.reserve_gib*GIB+reserve: break
                    disk_test(a,reserve)
                active[pool.submit(fn,t)]=t; launched+=1
            done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
            for fut in done:
                active.pop(fut); name,count=fut.result(); finished+=1
                elapsed=time.monotonic()-start
                log(f'{task} {finished}/{len(jobs)} ({100*finished/len(jobs):.1f}%) {name}; count={count:,}; elapsed={elapsed/60:.1f} min; throughput ETA~{elapsed/finished*(len(jobs)-finished)/60:.1f} min')
            if on_progress and (finished-reported>=a.report_every or (finished==len(jobs) and finished>reported)):
                on_progress(); reported=finished
            if time.monotonic()-last>=30:
                rss=psutil.Process().memory_info().rss
                for ch in psutil.Process().children(recursive=True):
                    try: rss+=ch.memory_info().rss
                    except psutil.NoSuchProcess: pass
                log(f'{task}: active={len(active)}, RSS sum={rss/GIB:.1f} GiB, disk free={shutil.disk_usage(a.out).free/GIB:.1f} GiB')
                require(rss<=a.ram_gib*GIB,'Soft RAM limit exceeded; rerun with fewer workers or smaller blocks')
                last=time.monotonic()
    except BaseException:
        for f in active: f.cancel()
        # Do not let live workers keep modifying checkpoints after the run lock is released.
        for p in mp.active_children():
            p.terminate()
        raise
    finally: pool.shutdown(wait=True,cancel_futures=True)


def write_csv(path,rows):
    if not rows: return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
    fsync_dir(path.parent)


def region_record(g,label,r,d):
    n=int(r[0]); area=float(r[1]); mass=float(r[2]); output=float(r[3])
    return dict(model_id=g,domain=label,positive_coarse_n=n,positive_coarse_area_ha=area,
                source_Mg=mass,reaggregated_output_Mg=output,mass_difference_Mg=output-mass,
                relative_mass_difference=(output-mass)/mass if mass else None,
                mean_source_Mg_ha=mass/area if area else None,
                mean_output_Mg_ha=output/area if area else None,
                reaggregation_bias_Mg_ha=float(r[4]/n) if n else None,
                reaggregation_mae_Mg_ha=float(r[5]/n) if n else None,
                reaggregation_rmse_Mg_ha=math.sqrt(r[6]/n) if n else None,
                max_abs_error_Mg_ha=float(r[7]),max_tolerance_ratio=float(r[8]),
                **{name:float(v) if i in (0,2) else int(v) for i,(name,v) in enumerate(zip(DIAG_NAMES,d))})


def summarize(c,tiles,scan):
    a=c['a']; rows=[read_json(state(c,t,'done')) for t in tiles if state(c,t,'done').exists() and dest(c,t).exists()]
    write_csv(a.out/'tile_quality.csv',[{k:v for k,v in r.items() if k not in ('stripe_sha256','biome_regions','biome_diagnostics','qa_hashes','qa_counts')} for r in rows])
    labels=['UNASSIGNED']+c['labels']; nz=len(labels)
    reg=np.zeros((nz,9)); diag=np.zeros((nz,7)); by_tile=[]
    for row in rows:
        require(row['run']==c['sig'],'Stale completed tile report')
        r=np.asarray(row['biome_regions']); d=np.asarray(row['biome_diagnostics'])
        merge_regions(reg,r); diag+=d
        for g,label in enumerate(labels):
            if r[g,0]: by_tile.append(dict(run=c['sig'],tile=row['tile'],**region_record(g,label,r[g],d[g])))
    write_csv(a.out/'tile_ecoregion_quality.csv',by_tile)
    write_csv(a.out/'ecoregion_quality.csv',[dict(run=c['sig'],eco_id=g if 0<g<=N_ECO else None,
              biome=c['parent'][g] or None,**region_record(g,label,reg[g],diag[g])) for g,label in enumerate(labels)])
    breg=np.zeros((15,9)); bdiag=np.zeros((15,7))
    for g,b in enumerate(c['parent']):
        merge_regions(breg[b:b+1],reg[g:g+1]); bdiag[b]+=diag[g]
    write_csv(a.out/'biome_quality.csv',[dict(run=c['sig'],biome=b or None,
              **region_record(N_ECO+b if b else 0,f'BIOME_{b:02d}' if b else 'UNASSIGNED',breg[b],bdiag[b])) for b in range(15)])
    counts=[sum(r['qa_counts'][j] for r in rows) for j in range(8)]
    require(sum(counts[1:6])==sum(r['coarse_valid'] for r in rows) and sum(counts[2:6])==sum(r['coarse_positive'] for r in rows),
            'Unbalanced actual model route totals')
    source=math.fsum(r['source_Mg'] for r in scan); processed=math.fsum(r['source_Mg'] for r in rows)
    out=math.fsum(r['output_Mg'] for r in rows); n=sum(r['coarse_valid'] for r in rows)
    complete=len(rows)==len(tiles)
    require(int(reg[:,0].sum())==sum(r['coarse_positive'] for r in rows),'Regional positive parent count mismatch')
    require(abs(reg[:,2].sum()-processed)<=max(.001,REL_TOL*abs(processed)) and abs(reg[:,3].sum()-out)<=max(.001,REL_TOL*abs(out)),'Regional mass accounting mismatch')
    report=dict(run=c['sig'],complete=complete,tiles_done=len(rows),tiles_total=len(tiles),
                full_source_Mg=source,processed_source_Mg=processed,output_Mg=out,
                processed_relative_mass_difference=(out-processed)/processed if processed else None,
                global_relative_mass_difference=(out-source)/source if complete and source else None,
                reaggregation_rmse=math.sqrt(math.fsum(r['coarse_squared_error'] for r in rows)/n) if n else None,
                max_abs_coarse_error=max((r['max_abs_coarse_error'] for r in rows),default=0),
                max_tolerance_ratio=max((r['max_tolerance_ratio'] for r in rows),default=0),
                source_valid_cells=sum(r['valid'] for r in scan),processed_valid_cells=n,
                source_positive_cells=sum(r['positive'] for r in scan),processed_positive_cells=sum(r['coarse_positive'] for r in rows),
                processed_tiles_fraction=len(rows)/len(tiles),
                processed_mass_fraction=processed/source if source else None,
                biome_reporting_domain='positive original CCI parent cells by center; true overlap for area and mass',
                actual_route_parent_counts={QA_CODES[j]:counts[j] for j in range(1,6)},
                valid_unrouted_parents=n-sum(counts[1:6]),
                qa_GiB=sum(r['qa_bytes'] for r in rows)/GIB,
                unassigned_biome_source_Mg=float(reg[0,2]),
                global_model_assigned_before_height_check=int(diag[:,3].sum()),
                missing_height_fallback_tiles=sum(not r['has_height'] for r in rows),
                missing_height_source_Mg=math.fsum(r['missing_height_source_Mg'] for r in rows),
                uniform_parent_source_Mg=math.fsum(r['uniform_parent_source_Mg'] for r in rows),
                guard_relaxed_parent_n=sum(r['guard_relaxed_parent_n'] for r in rows),
                output_GiB=sum(r['bytes'] for r in rows)/GIB,
                sum_tile_worker_seconds_this_launch=math.fsum(r['seconds_this_launch'] for r in rows))
    if complete:
        require(n==report['source_valid_cells'] and report['processed_positive_cells']==report['source_positive_cells']
                and abs(out-source)<=max(.01,REL_TOL*abs(source)),
                'Global mass/count audit failed')
    if a.pilot_tile:
        report.update(scope='single_tile_pilot',pilot_tile=a.pilot_tile,
                      global_relative_mass_difference=None,
                      pilot_relative_mass_difference=(out-source)/source if complete and source else None)
    dump(a.out/'summary.json',report)
    scope='pilot' if a.pilot_tile else 'global'
    log(f'Output {len(rows)}/{len(tiles)} tiles; {report["output_GiB"]:.2f} GiB; {scope} complete={complete}; max coarse error={report["max_abs_coarse_error"]:.8g} Mg/ha')


def test_compression(a):
    from rasterio.io import MemoryFile
    t=dict(x=0,y=0,w=512,h=512)
    q=np.zeros((512,512),dtype=np.float32); q[0,0]=NODATA; q[0,1]=12.345
    with MemoryFile() as f:
        with f.open(**profile(a,t)) as ds: ds.write(q,1)
        with f.open() as ds: require(np.array_equal(ds.read(1),q),'Compression round-trip failed')


def self_test():
    rng=np.random.default_rng(42); maxerr=0.; maxratio=0.; massrel=0.
    for y in (0,40000,360000,680000,719936):
        n=64; ym,xm=geometry(0,y,n,n)
        for k in range(8):
            b=rng.uniform(0,1200,(18,18)); b[rng.random(b.shape)<.2]=0.; b[rng.random(b.shape)<.1]=np.nan
            h=rng.uniform(0,60,(n,n)).astype('float32'); h[rng.random(h.shape)<.2]=0.; h[rng.random(h.shape)<.2]=np.nan
            if k==1: h[:]=np.nan
            if k==2: h[:]=0
            if k==3: b[:]=0; b[5,5]=10000; h[:]=0; h[17,17]=80
            z=rng.integers(0,6,b.shape,dtype=np.int16); p=np.arange(1,7,dtype=np.int64); fallback=np.array([4,2,2,2,2,2],dtype=np.uint8)
            out,d,qa=allocate(b,h,z,p,fallback,ym,xm,1000.)
            m,r=audit_detail(b,out,ym,xm,z,len(p)); verify_metrics(m,'self-test'); verify_regions(m,r,d,'self-test regional')
            require(np.array_equal(m,audit(b,out,ym,xm)),'Detailed audit changed global audit values')
            maxerr=max(maxerr,m[5]); maxratio=max(maxratio,m[6]); massrel=max(massrel,abs(m[1]-m[0])/max(1,m[0]))
            # Four independent common-grid quadrants must produce identical results.
            if k==0:
                q=np.empty_like(out)
                for j in (0,32):
                    for i in (0,32):
                        ya,xa=geometry(i,y+j,32,32); sl=np.s_[j*9//32:(j+32)*9//32,i*9//32:(i+32)*9//32]
                        q[j:j+32,i:i+32],_,_=allocate(b[sl].copy(),h[j:j+32,i:i+32].copy(),z[sl].copy(),p,fallback,ya,xa,1000.)
                require(np.allclose(out,q,rtol=1e-7,atol=1e-5),'Block boundary inconsistency')
    # Special zero / missing / constant tests, including no guard.
    ym,xm=geometry(0,360000,64,64)
    for v in (0.,np.nan):
        b=np.full((18,18),v); out=zero_output(b,ym,xm)
        verify_metrics(audit(b,out,ym,xm),'zero/empty self-test')
    b=np.full((18,18),150.); h=np.full((64,64),20.,dtype=np.float32)
    out,_,_=allocate(b,h,np.zeros(b.shape,dtype=np.int16),np.array([4]),np.array([4],dtype=np.uint8),ym,xm,0.)
    require(np.max(np.abs(out-150.))<=1e-5,'Constant-field invariance failed')
    verify_metrics(audit(b,out,ym,xm),'constant self-test')
    require(len(official_names())==261,'Reference inventory transcription error')
    log(f'SELF TEST PASS: 40 randomized/stress cases + 3 special cases; max coarse abs={maxerr:.9g} Mg/ha; max tolerance ratio={maxratio:.5g}; max relative total mass error={massrel:.9g}')


def policy_test():
    from types import SimpleNamespace
    a=SimpleNamespace(min_train=200,min_blocks=5,min_folds=3,min_r2=0.,min_scale=90,se_mult=1.)
    parent=blank_model()
    blocks=np.full((FOLDS,2),3,dtype=np.int64)
    s=np.zeros((FOLDS,6,10))
    x=np.arange(1.,81.); y=2.*x
    for f in range(FOLDS):
        for j in range(6):
            s[f,j]=[80,x@x,x@y,y@y,x.sum(),y.sum(),90,1.+20*abs(j-2),100.,0.]
    fit,_,_=select_node(s,blocks,0,parent,a)
    require(fit['power']==1.5 and fit['source']=='global','Global selection failed')
    low=s.copy(); low[:,:,2]=0.
    m,_,_=select_node(low,blocks,1,fit,a)
    require(m['source']=='global' and m['reason']=='low_or_undefined_proxy_r2','Low-skill gate failed')
    m,_,_=select_node(s,blocks*0,1,fit,a)
    require(m['source']=='global' and m['reason']=='too_few_spatial_blocks','Block gate failed')
    m,_,_=select_node(s,blocks,0,parent,a)
    require(m['source']=='global','Global model failed unexpectedly')
    no_skill,_,_=select_node(low,blocks,0,parent,a)
    require(no_skill['source']=='uniform','A weak global model should fall back to a flat prior')
    m,_,_=select_node(s,blocks,1,fit,a)
    require(m['source']=='global','An identical exponent should not replace its ancestor')
    changed=s.copy(); changed[:,:,7]=50.; changed[:,0,7]=1.
    local,_,_=select_node(changed,blocks,1,fit,a)
    require(local['source']=='ecoregion' and local['power']==0.5,'Finer scale selection failed')
    bio,_,_=select_node(changed,blocks,N_ECO+1,fit,a)
    few=s.copy(); few[:,:,0]=30
    pooled,_,_=select_node(few,blocks,1,bio,a)
    require(pooled['source']=='biome' and pooled['reason']=='too_few_pairs' and pooled['power']==0.5,
            'Small ecoregion should inherit the accepted biome')
    for code in (98,99):
        require(zone_info({'ECO_ID':1,'BIOME_NUM':code},'BIOME_NUM')[0]==0,'Special code entered calibration')
    require(zone_info({'ECO_ID':1,'BIOME_NUM':14},'BIOME_NUM')[:2]==(1,14),'Mangrove mapping failed')
    ym,xm=geometry(0,360000,32,32)
    b=np.full((9,9),100.); h=np.full((32,32),np.nan,dtype='float32')
    z=np.zeros(b.shape,dtype=np.int16)
    out,_,qa=allocate(b,h,z,np.array([0]),np.array([5],dtype=np.uint8),ym,xm,1000.)
    require(np.all(qa==(5|8|16)),'Missing/unassigned route failed')
    verify_metrics(audit(b,out,ym,xm),'flat prior')
    # Build true paired observations. Test the same numerical kernel as production.
    h=np.broadcast_to(np.linspace(2.,40.,32,dtype=np.float32),(32,32)).copy()
    b=np.empty((9,9),dtype=np.float64)
    for j in range(9):
        x0,x1=xm[0][j],xm[1][j]
        b[:,j]=1.8*np.dot(xm[2][j,:x1-x0],h[0,x0:x1].astype(np.float64)**1.5)
    z=np.ones(b.shape,dtype=np.int16)
    fine_z=np.ones(h.shape,dtype=np.int16)
    q=training_stats(b,h,z,fine_z,ym,xm,2)[1]
    require(q[2,0]==81 and q[2,6]==81 and q[2,7]<1e-14 and q[2,8]>0,
            'Synthetic H^1.5 reconstruction test failed')
    fine_z[0,0]=0
    boundary=training_stats(b,h,z,fine_z,ym,xm,2)[1]
    require(boundary[2,0]==80 and boundary[2,6]==72,'Mixed support leaked into calibration')
    log('POLICY TEST PASS: hierarchy, support, parsimony, low skill, missing height, reconstruction and boundaries.')


def warm_kernels():
    ym,xm=geometry(0,360000,32,32)
    b=np.full((9,9),100.,dtype=np.float64)
    h=np.full((32,32),12.,dtype=np.float32)
    z=np.zeros((9,9),dtype=np.int16)
    p=np.array([2],dtype=np.int64); f=np.array([4],dtype=np.uint8)
    training_stats(b,h,z,np.zeros((32,32),dtype=np.int16),ym,xm,1)
    zero_output(b,ym,xm)
    out,_,_=allocate(b,h,z,p,f,ym,xm,1000.)
    verify_metrics(audit(b,out,ym,xm),'JIT warmup')
    m,r=audit_detail(b,out,ym,xm,z,1)
    _,d,_=allocate(b,h,z,p,f,ym,xm,1000.)
    verify_regions(m,r,d,'JIT regional warmup')


def main():
    a=parse_args()
    if a.stage=='zones': field_labels(a); return
    if not JIT: log('No Numba: using uncompiled Python for checks only.')
    if a.stage=='self-test': warm_kernels(); self_test(); policy_test(); test_compression(a); return
    require(JIT or a.stage=='check','Install a compatible Numba/llvmlite environment before processing rasters.')
    c=inspect(a); test_compression(a)
    if a.stage=='check':
        log('Metadata, exact common lattice, inventory and compression check passed; no production output started.'); return
    a.out.mkdir(parents=True,exist_ok=True)
    log('Preparing compiled CPU kernels (first run may compile)')
    warm_kernels()
    with exclusive(a.out/'.downscale.lock'):
        (a.out/'.state').mkdir(exist_ok=True)
        root=a.out/'.state'/'run.json'
        if root.exists(): require(read_json(root)['run']==c['sig'],'Inputs or scientific parameters changed. Use a new --out or restore inputs.')
        else:
            require(not any(a.out.glob('CCI_AGB_30m_*.tif')),'Existing rasters without matching run signature; use new --out')
            dump(root,dict(run=c['sig'],version=VERSION,inputs=c['stamps'],argv=sys.argv))
        if a.qa:
            (a.out/'qa').mkdir(exist_ok=True)
            dump(a.out/'qa_legend.json',dict(base_code='value & 7',codes=QA_CODES,flags=QA_FLAGS,grid='CCI native parent grid. NoData=0.'))
        write_csv(a.out/'resolve_crosswalk.csv',[dict(eco_id=e,eco_name=c['names'][e],biome=c['parent'][e],
                  age_biome=1 if c['parent'][e]==14 else c['parent'][e]) for e in range(1,N_ECO+1)])
        log(f'Output {a.out}; disk free={shutil.disk_usage(a.out).free/GIB:.1f} GiB; available RAM={available_ram()/GIB:.1f} GiB')
        dump(a.out/'run_metadata.json',dict(run=c['sig'],version=VERSION,scope='pilot' if a.pilot_tile else 'global',
            settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            libraries=dict(python=sys.version.split()[0],numpy=np.__version__,rasterio=rio.__version__,gdal=rio.__gdal_version__,
                           shapely=shapely.__version__,fiona=fiona.__version__),
            biome_field=c['field'],region_labels=c['labels'],agb_band=c['band'],fine_resolution_deg=FINE,
            coarse_resolution_deg=COARSE,abs_tolerance_Mg_ha=ABS_TOL,relative_tolerance=REL_TOL,
            model_formula='CCI AGB = coefficient * area-weighted mean(height**exponent)',
            allocation='strict nonnegative coarse-parent mass constraints; coefficient cancels within normalized prior; missing heights use parent mean/uniform',
            input_stamps=c['stamps'],candidate_tiles=len(c['tiles'])))
        # Independently scan the selected scope (one tile for pilot, otherwise
        # all source AGB). Keep valid zero cells too.
        execute(c,[t for t in c['tiles'] if not state(c,t,'scan').exists()],'scan')
        check_input_stamps(c)
        scan=[read_json(state(c,t,'scan')) for t in c['tiles']]
        require(all(r['run']==c['sig'] for r in scan),'Stale scan checkpoint')
        write_csv(a.out/'source_inventory.csv',scan)
        tiles=[t for t,r in zip(c['tiles'],scan) if r['valid']>0]
        require(tiles,'No valid AGB pixels')
        log(f'{len(tiles)} output tiles with valid AGB; {sum(not t["path"] for t in tiles)} use missing-height fallback; source mass={math.fsum(r["source_Mg"] for r in scan):,.3f} Mg')
        if a.stage=='verify':
            verified=[t for t in tiles if completed(c,t)]
            execute(c,verified,'verify'); summarize(c,tiles,scan)
            log(f'Verified {len(verified)}/{len(tiles)} completed output tiles; missing tiles have not been verified.')
            return
        if a.pilot_tile:
            require(len(tiles)==1 and scan[0]['positive']>0,'Pilot needs one tile with positive AGB for local calibration')
            log('Pilot calibration uses only this tile; its models cannot be reused for global production.')
        models=get_models(c,[t for t,r in zip(c['tiles'],scan) if r['positive']>0])
        check_input_stamps(c)
        if a.stage=='fit': return
        todo=[t for t in tiles if not completed(c,t)]
        if a.verify: execute(c,[t for t in tiles if completed(c,t)],'verify')
        # Highest input biomass / large forest tiles first for useful pilots.
        by_name={r['tile']:r for r in scan}
        todo.sort(key=lambda t:(-by_name[t['name']]['positive'],t['name']))
        if a.limit: todo=todo[:a.limit]
        try:
            execute(c,todo,'run',models,on_progress=lambda: summarize(c,tiles,scan))
            check_input_stamps(c)
        finally: summarize(c,tiles,scan)
        if a.pilot_tile:
            log('PILOT FINISHED. Do not mix local pilot outputs/models with global production; use a separate full-inventory run.')
        else:
            log('Global run finished' if read_json(a.out/'summary.json')['complete'] else 'Partial global run; remove --limit to finish.')
            log('Completed tiles are never overwritten. See ecoregion_models.csv, calibration_summary.json, biome_quality.csv and summary.json.')


if __name__=='__main__':
    mp.freeze_support()
    main()
