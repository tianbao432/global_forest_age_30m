#!/usr/bin/env python3
# -*- coding: ascii -*-
# NOTE: this revision excludes hidden .rsync-partial staged uploads.
"""STAGE 1: Hansen 2020 years-since-loss, inside the GLAD 2020 height footprint.

Input 1: Original GLAD 2020 forest-height GeoTIFFs (positive, valid height).
Input 2: Official Hansen GFC 2025 v1.13 lossyear GeoTIFFs (codes 0..25).
Output: 5-degree, 2-band UInt16 GeoTIFFs on the native GLAD geographic lattice.

Band 1: elapsed years since forest loss in target year 2020; 0..19 or NoData 65535.
Band 2: forest/observation STATUS (0-5), never confuse NoData with no loss:
  0: outside GLAD-positive-height boundary
  1: GLAD-positive and Hansen source covered; no loss in 2001..2025
  2: GLAD-positive, Hansen 2001..2019 loss (Band 1 = 19..1)
  3: GLAD-positive, Hansen 2020 loss (Band 1 = 0 with age0 policy,
     or NoData when --hansen-loss-2020 nodata; NEVER fall back to model/Besnard)
  4: GLAD-positive, Hansen 2021..2025 loss; no 2020 loss found
  5: GLAD-positive, Hansen source unavailable for this point

The output is *time since forest-cover loss*, not proven stand establishment age.
Default --hansen-loss-2020 nodata is the conservative policy used previously.

A TIFF is written for each 5-degree tile intersecting GLAD source coverage,
even if that whole tile contains no positive-height pixels. Sources are read-only.
Output includes complete stats/receipts and a two-band global VRT.

Run: python 01_build_hansen_age_2020.py --stage self-test
     python 01_build_hansen_age_2020.py --stage check
     python -u 01_build_hansen_age_2020.py --workers 12 --rows 400
     python 01_build_hansen_age_2020.py --stage verify
"""

import os
for _v in ('GDAL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import csv
import copy
import fcntl
import hashlib
import json
import math
import re
import resource
import shutil
import signal
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

ROOT = Path('/data/global_carbon_sink/tianbao_age_mapping2020')
HEIGHT_DEFAULT = ROOT / 'GLAD_Forest_Height/2020'
HANSEN_DEFAULT = Path('/data/global_carbon_sink/hansen_lostyear')
OUT_DEFAULT = ROOT / 'hansen_age'
HANSEN_PATTERN = 'Hansen_GFC-2025-v1.13_lossyear_*.tif'
PRODUCT = 'Hansen_YearsSinceLoss_2020_30m'
VERSION = 'hansen-height-stage1-2020-v1'  # same output semantics as original
NODATA = 65535
PPD, STEP = 4000, 0.00025
NX, NY = 360*PPD, 180*PPD
STOP = threading.Event()
STATUS_NAMES = {
    0: 'outside_glad', 1: 'no_detected_loss', 2: 'loss_2001_2019',
    3: 'loss_2020', 4: 'loss_2021_2025', 5: 'no_hansen_coverage'
}
COUNTS = ['inside_height', 'outside_height', 'no_detected_loss', 'loss_2001_2019',
          'loss_2020', 'loss_2021_2025', 'no_hansen_coverage', 'valid_hansen_ages']


def require(value, message):
    if not value:
        raise ValueError(message)


def log(*parts):
    print(datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '|', *parts, flush=True)


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=True).encode('ascii')).hexdigest()


def file_stamp(path):
    s = path.stat()
    require(path.is_file() and s.st_size > 0, 'Missing/empty file: ' + str(path))
    return [int(s.st_size), int(s.st_mtime_ns)]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for piece in iter(lambda: fp.read(8 * 1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def atomic_text(path, value):
    tmp = path.with_name('.' + path.name + '.new')
    with tmp.open('w', encoding='utf-8') as fp:
        fp.write(value)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def dump_json(path, data):
    atomic_text(path, json.dumps(data, sort_keys=True, indent=2) + '\n')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump_csv(path, rows, columns):
    tmp = path.with_name('.' + path.name + '.new')
    with tmp.open('w', newline='', encoding='utf-8') as fp:
        wr = csv.DictWriter(fp, fieldnames=columns, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


def discover(path, pattern):
    if path.is_file():
        require(path.suffix.lower() in ('.tif', '.tiff', '.vrt'), 'Unsupported raster: ' + str(path))
        return [path]
    require(path.is_dir(), 'Missing directory: ' + str(path))
    # Do NOT index temporary rsync/upload staging GeoTIFFs.  A partially
    # transferred TIFF may have valid metadata yet fail in a compressed strip.
    # The skip is applied only to source paths under the GLAD height directory;
    # official Hansen source discovery remains unchanged.
    is_height = path == HEIGHT_DEFAULT.resolve()
    result = sorted(
        x for x in path.rglob(pattern) if x.is_file() and
        not (is_height and any(
            part.lower().lstrip('.') in ('sync-partial', 'rsync-partial')
            for part in x.relative_to(path).parts[:-1]
        ))
    )
    require(bool(result), 'No raster found under {} matching {}'.format(path, pattern))
    return result


@dataclass(frozen=True)
class Height:
    path: str
    x: int
    y: int
    right: int
    bottom: int
    dtype: str
    nodata: str
    stamp: tuple


@dataclass(frozen=True)
class Hansen:
    path: str
    west: float
    south: float
    east: float
    north: float
    stamp: tuple


def inspect_height(path):
    with rio.open(path, sharing=False) as ds:
        t = ds.transform
        require(ds.count == 1 and ds.crs is not None and ds.crs.to_epsg() == 4326,
                'GLAD should be one-band EPSG:4326: ' + str(path))
        x = round((t.c + 180)*PPD)
        y = round((90 - t.f)*PPD)
        err = max(abs(t.a-STEP)*ds.width, abs(t.e+STEP)*ds.height,
                  abs(t.b)*ds.height, abs(t.d)*ds.width,
                  abs(t.c-(-180+x*STEP)), abs(t.f-(90-y*STEP)))
        require(err < STEP*1e-5 and 0 <= x < x+ds.width <= NX and
                0 <= y < y+ds.height <= NY,
                'GLAD not on required 30-m-equivalent grid: ' + str(path))
        require(ds.scales[0] == 1 and ds.offsets[0] == 0 and
                np.dtype(ds.dtypes[0]).kind in 'uif',
                'Unsupported GLAD data scale/type: '+str(path))
        return Height(str(path), x, y, x+ds.width, y+ds.height,
                      ds.dtypes[0], str(ds.nodata), tuple(file_stamp(path)))


def inspect_hansen(path):
    with rio.open(path, sharing=False) as ds:
        t = ds.transform
        require(ds.count == 1 and ds.crs and ds.crs.to_epsg() == 4326 and
                np.dtype(ds.dtypes[0]).kind in 'ui',
                'Hansen must be one-band integer EPSG:4326: ' + str(path))
        require(t.a > 0 and t.e < 0 and abs(t.b) < 1e-12 and abs(t.d) < 1e-12 and
                0.00019 < t.a < 0.00041 and 0.00019 < -t.e < 0.00041,
                'Unexpected Hansen grid: ' + str(path))
        require(ds.scales[0] == 1 and ds.offsets[0] == 0,
                'Hansen pixel scaling is not supported: ' + str(path))
        west, south, east, north = map(float, ds.bounds)
        match = re.search(r'_(\d\d)([NS])_(\d{3})([EW])\.tif$', path.name, re.I)
        if match:
            top = int(match.group(1))*(-1 if match.group(2).upper() == 'S' else 1)
            left = int(match.group(3))*(-1 if match.group(4).upper() == 'W' else 1)
            require(abs(north - top)<0.001 and abs(west - left)<0.001 and
                    abs(east-west-10)<0.001 and abs(north-south-10)<0.001,
                    'Hansen source bounds disagree with filename: '+str(path))
        return Hansen(str(path), west, south, east, north, tuple(file_stamp(path)))


def index_geographic(mapping, sources, side, tile_deg):
    for source in sources:
        for shift in (-360., 0., 360.):
            west = max(-180., source.west-shift)
            east = min(180., source.east-shift)
            south = max(-90., source.south)
            north = min(90., source.north)
            if east-west <= 1e-10 or north-south <= 1e-10:
                continue
            c0 = max(0, int(math.floor((west+180)/tile_deg)))
            c1 = min(360//tile_deg-1, int(math.ceil((east+180)/tile_deg-1e-12))-1)
            r0 = max(0, int(math.floor((90-north)/tile_deg)))
            r1 = min(180//tile_deg-1, int(math.ceil((90-south)/tile_deg-1e-12))-1)
            for row in range(r0, r1+1):
                for col in range(c0, c1+1):
                    key = (col*side, row*side)
                    if key in mapping:
                        mapping[key]['hansen'].append((source, shift))


def geometry(x, y):
    return from_origin(-180+x*STEP, 90-y*STEP, STEP, STEP)


def tile_id(x, y):
    west = -180 + x // PPD
    north = 90 - y // PPD
    return f"{abs(north):02d}{'S' if north<0 else 'N'}_{abs(west):03d}{'W' if west<0 else 'E'}"


def make_plan(a):
    glads = discover(a.height, '*.tif')
    if a.height.is_dir() and a.height == HEIGHT_DEFAULT.resolve():
        skipped = [p for p in a.height.rglob('*.tif') if p.is_file() and
                   any(part.lower().lstrip('.') in ('sync-partial', 'rsync-partial') for part in p.relative_to(a.height).parts[:-1])]
        if skipped:
            log('[GLAD] Ignoring', len(skipped), 'unfinished sync-partial TIFF(s)')
            for p in skipped[:8]:
                log('[GLAD SKIP]', p)
    hans = discover(a.hansen, a.hansen_pattern)
    # Full download is expected for a global run. Partial coverage is opt-in.
    if a.hansen.is_dir() and len(hans) != 280:
        require(a.allow_partial_hansen, f'Expected 280 Hansen source TIFFs, found {len(hans)}. '
                'Use --allow-partial-hansen for intentional partial coverage only.')
    remain = list(a.hansen.rglob('*.aria2')) if a.hansen.is_dir() else []
    require(not remain, f'Unfinished Hansen aria2 downloads present: {remain[:3]}')
    log('[INDEX] GLAD source rasters:', len(glads))
    with ThreadPoolExecutor(a.index_workers) as pool:
        heights = list(pool.map(inspect_height, glads))
        log('[INDEX] Hansen source rasters:', len(hans))
        loss = list(pool.map(inspect_hansen, hans))
    require(heights and loss, 'No usable GLAD/Hansen sources')
    plan = {}
    for s in heights:
        for y in range((s.y//a.side)*a.side, s.bottom, a.side):
            for x in range((s.x//a.side)*a.side, s.right, a.side):
                plan.setdefault((x,y), {'height':[], 'hansen':[]})['height'].append(s)
    index_geographic(plan,loss,a.side,a.tile_deg)
    require(plan, 'No height-footprint tiles')
    config = dict(version=VERSION,year=2020,grid=[-180,90,STEP],tile_degrees=a.tile_deg,
                  height_rule='positive finite GLAD heights, excluding 255',
                  policy=a.hansen_loss_2020,
                  height_path=str(a.height),hansen_path=str(a.hansen),hansen_pattern=a.hansen_pattern,
                  input_manifest={
                      'height':[(s.path,s.stamp,s.x,s.y,s.right,s.bottom) for s in heights],
                      'hansen':[(s.path,s.stamp,s.west,s.south,s.east,s.north) for s in loss]
                  })
    a.sig = signature(config)
    rows = []
    for (x,y),refs in sorted(plan.items(), key=lambda it: (it[0][1],it[0][0])):
        rows.append(dict(tile=tile_id(x,y),x=x,y=y,west=-180+x//PPD,north=90-y//PPD,
                         height_files=len(refs['height']),hansen_files=len(refs['hansen'])))
    dump_csv(a.out/'tile_plan.csv', rows,
             ['tile','x','y','west','north','height_files','hansen_files'])
    if a.stage == 'check':
        log('[CHECK] Plan:',len(rows),'5-degree tiles; output:',a.out)
        log('[CHECK] Loss source absent in',sum(not r['hansen_files'] for r in rows),
            'height-backed tiles (some may lie outside official coverage).')
    return plan,config,rows


class SourcePool:
    def __init__(self, limit):
        self.limit=limit
        self.open=OrderedDict()
    def get(self,path):
        if path not in self.open:
            if len(self.open)>=self.limit:
                self.open.popitem(last=False)[1].close()
            self.open[path]=rio.open(path,sharing=False)
        self.open.move_to_end(path)
        return self.open[path]
    def drop(self,path):
        # Discard GDAL decoder state after a failed compressed-strip read.
        ds=self.open.pop(path,None)
        if ds is not None:
            try:
                ds.close()
            except Exception:
                pass
    def close(self):
        for ds in self.open.values():
            ds.close()
        self.open.clear()


class HansenReader:
    def __init__(self,a,x,y,limit):
        self.a,self.x,self.y,self.limit = a,x,y,limit
        self.open=OrderedDict()
    def get(self,source,shift):
        key=(source.path,shift)
        if key in self.open:
            self.open.move_to_end(key)
            return self.open[key][1]
        if len(self.open)>=self.limit:
            _,(src,vrt)=self.open.popitem(last=False)
            vrt.close();src.close()
        src=rio.open(source.path,sharing=False)
        try:
            transform=from_origin(-180+self.x*STEP+shift,90-self.y*STEP,STEP,STEP)
            opts=dict(crs='EPSG:4326',transform=transform,width=self.a.side,height=self.a.side,
                      resampling=Resampling.nearest,dtype='uint8',nodata=255,
                      init_dest_nodata=True,warp_mem_limit=64)
            # 0 means no detected loss, even if the source mistakenly tags 0 as NoData.
            # Code 255 is outside the official 0..25 value domain.
            opts['src_nodata']=255
            vrt=WarpedVRT(src,**opts)
        except BaseException:
            src.close();raise
        self.open[key]=(src,vrt)
        return vrt
    def read(self,refs,offset,rows):
        result=np.zeros((rows,self.a.side),np.uint8)
        covered=np.zeros((rows,self.a.side),bool)
        if not refs:
            return result,covered
        west=-180+self.x*STEP
        east=west+self.a.side*STEP
        north=90-(self.y+offset)*STEP
        south=north-rows*STEP
        for source,shift in refs:
            if (source.west-shift>=east or source.east-shift<=west or
                source.south>=north or source.north<=south):
                continue
            vrt=self.get(source,shift)
            arr=vrt.read(1,window=Window(0,offset,self.a.side,rows),masked=True)
            good=~np.ma.getmaskarray(arr)
            values=np.where(good,arr.data,0).astype(np.uint8)
            require(not np.any(good & (values>25)),
                    'Hansen raw code outside 0..25: '+source.path)
            conflict=covered & good & (result>0) & (values>0) & (result!=values)
            require(not np.any(conflict),'Overlapping Hansen tiles have conflicting losses: '+source.path)
            np.maximum(result,values,out=result)
            covered |= good
        return result,covered
    def close(self):
        for src,vrt in self.open.values():
            vrt.close();src.close()
        self.open.clear()


class HeightReadFailure(RuntimeError):
    # Signals a source-read failure, NOT a valid zero-height raster.
    pass


def read_height(sources,pool,x,y,w,h,attempts=4,delay=3.0):
    """Strict reading: retry temporary GDAL I/O failures; never turn errors into 0.

    A persistent TIFFFillStrip / TIFFReadEncodedStrip error usually means that
    the source TIFF is incomplete or damaged and must be replaced or restored.
    """
    out=np.zeros((h,w),bool)
    for s in sources:
        l,t,r,b=max(x,s.x),max(y,s.y),min(x+w,s.right),min(y+h,s.bottom)
        if l>=r or t>=b:
            continue
        window=Window(l-s.x,t-s.y,r-l,b-t)
        exception=None
        for attempt in range(1,attempts+1):
            if STOP.is_set():
                raise InterruptedError('Stop requested during GLAD source read')
            try:
                require(tuple(file_stamp(Path(s.path))) == tuple(s.stamp),
                        'GLAD source size/mtime changed during job: '+s.path)
                arr=pool.get(s.path).read(1,window=window,masked=True)
                raw=arr.astype(np.float32).filled(0)
                target=out[t-y:b-y,l-x:r-x]
                target |= np.isfinite(raw)&(raw>0)&(raw!=255)
                exception=None
                break
            except (rio.errors.RasterioIOError, OSError) as exc:
                exception=exc
                pool.drop(s.path)
                log('[GLAD READ RETRY]',f'{attempt}/{attempts}',
                    Path(s.path).name,
                    f'window=({int(window.col_off)},{int(window.row_off)},'
                    f'{int(window.width)},{int(window.height)})',
                    str(exc).replace('\n',' ')[:360])
                if attempt<attempts:
                    time.sleep(min(delay*attempt,20.0))
        if exception is not None:
            raise HeightReadFailure(
                'Persistent GLAD height TIFF read failure after {} attempts: {} '
                '| source_window=(col={},row={},width={},height={}) '
                '| target_pixel_origin=({},{}). '
                'Verify the listed TIFF around the failing row, then restore '
                'it from a valid original; no pixels were silently set to zero. '
                'Underlying GDAL error: {}'.format(
                    attempts,s.path,int(window.col_off),int(window.row_off),
                    int(window.width),int(window.height),x,y,exception)) from exception
    return out


def stage1_convert(inside,raw,covered,policy):
    require(inside.shape==raw.shape==covered.shape and policy in ('age0','nodata'),
            'Unexpected input shapes/policy')
    require(raw.dtype.kind in 'ui' and not np.any(raw>25),'Invalid Hansen code')
    out=np.full(inside.shape,NODATA,np.uint16)
    status=np.zeros(inside.shape,np.uint16)
    status[inside&~covered]=5
    status[inside&covered&(raw==0)]=1
    loss_old=inside&covered&(raw>=1)&(raw<=19)
    loss_2020=inside&covered&(raw==20)
    future=inside&covered&(raw>=21)&(raw<=25)
    status[loss_old]=2
    status[loss_2020]=3
    status[future]=4
    out[loss_old]=(20-raw[loss_old].astype(np.int16)).astype(np.uint16)
    if policy=='age0':
        out[loss_2020]=0
    return out,status


def selftest():
    inside=np.array([[False,True,True,True,True,True,True,True,True,True]])
    raw=np.array([[0,0,1,19,20,21,25,0,5,0]],np.uint8)
    covered=np.array([[False,True,True,True,True,True,True,False,True,True]])
    age,status=stage1_convert(inside,raw,covered,'nodata')
    require(status.tolist()==[[0,1,2,2,3,4,4,5,2,1]],'Stage1 status test failed')
    require(age.tolist()==[[65535,65535,19,1,65535,65535,65535,65535,15,65535]],
            'Conservative loss age test failed')
    age2,_=stage1_convert(inside,raw,covered,'age0')
    require(age2[0,4]==0,'Age0 policy failed')
    log('[PASS] Stage 1 age mapping, coverage, 2020 holdout and 0-year policy')


def paths(a,tid):
    return (a.tiles/(f'{PRODUCT}_{tid}.tif'),a.state/(tid+'.partial.tif'),
            a.state/(tid+'.pending.json'),a.state/(tid+'.done.json'))


def write_tile(a,x,y,path):
    ds=rio.open(path,'w',driver='GTiff',width=a.side,height=a.side,count=2,
                dtype='uint16',nodata=NODATA,crs='EPSG:4326',transform=geometry(x,y),
                tiled=True,blockxsize=256,blockysize=256,compress='DEFLATE',
                predictor=2,zlevel=4,bigtiff='IF_SAFER',num_threads='1')
    ds.set_band_description(1,'Years_since_Hansen_loss_in_2020')
    ds.set_band_description(2,'GLAD_height_and_Hansen_status')
    ds.update_tags(RUN=a.sig,STAGE='hansen_height_2020',REFERENCE_YEAR='2020',
                   SOURCE='Hansen GFC 2025 v1.13 lossyear',
                   POLICY=a.hansen_loss_2020,
                   BAND1_NODATA='65535',BAND2_STATUS=json.dumps(STATUS_NAMES),
                   NOTE='Not an independently verified forest establishment age')
    return ds


def check_tiff(a,p,x,y,expected,deep=False):
    with rio.open(p,sharing=False) as ds:
        require(ds.count==2 and ds.dtypes==('uint16','uint16') and ds.nodata==NODATA and
                ds.crs and ds.crs.to_epsg()==4326 and
                ds.shape==(a.side,a.side) and
                ds.transform.almost_equals(geometry(x,y),precision=1e-12) and
                ds.tags().get('RUN')==a.sig and ds.tags().get('POLICY')==a.hansen_loss_2020,
                'Incorrect stage1 output grid/metadata: '+str(p))
        if deep:
            counts=Counter({k:0 for k in COUNTS})
            hist=np.zeros(20,np.int64)
            for o in range(0,a.side,a.rows):
                h=min(a.rows,a.side-o)
                data=ds.read(window=Window(0,o,a.side,h))
                age,st=data[0],data[1]
                require(not np.any(st>5), 'Bad stage1 status code')
                require(not np.any((age!=NODATA)&(age>19)),'Bad stage1 age')
                require(np.array_equal(age!=NODATA, (st==2)|((st==3)&(a.hansen_loss_2020=='age0'))),
                        'Stage1 age/status mismatch')
                co=np.bincount(st.ravel(),minlength=6)
                counts['outside_height']+=int(co[0])
                counts['no_detected_loss']+=int(co[1])
                counts['loss_2001_2019']+=int(co[2])
                counts['loss_2020']+=int(co[3])
                counts['loss_2021_2025']+=int(co[4])
                counts['no_hansen_coverage']+=int(co[5])
                counts['inside_height']+=int(co[1:].sum())
                valid=age!=NODATA
                counts['valid_hansen_ages']+=int(valid.sum())
                if valid.any():
                    hist+=np.bincount(age[valid],minlength=20)
            require(dict(counts)==expected['counts'] and hist.tolist()==expected['hist'],
                    'Stage1 read-back histogram/provenance mismatch: '+str(p))


def run_tile(a,tid,job):
    if STOP.is_set():
        raise InterruptedError('Stop requested')
    (x,y),refs=job
    final,tmp,pending,done=paths(a,tid)
    require(not (pending.exists() or done.exists()),'Stage1 receipt appeared: '+tid)
    require(not final.exists(),'Unexpected stage1 target TIFF: '+str(final))
    if tmp.exists():
        require(tmp.is_file() and not tmp.is_symlink(),'Invalid temporary file')
        tmp.unlink()
    space_need=(a.side*a.side*4/2**30 + .10)*a.workers + a.min_free_gib
    free=shutil.disk_usage(a.out).free/2**30
    require(free>space_need,f'Free disk {free:.2f} GiB below stage1 threshold {space_need:.2f} GiB')
    counts=Counter({k:0 for k in COUNTS})
    hist=np.zeros(20,np.int64)
    with ExitStack() as stack:
        pool=SourcePool(a.open_limit)
        stack.callback(pool.close)
        han=HansenReader(a,x,y,a.hansen_open_limit)
        stack.callback(han.close)
        dst=stack.enter_context(write_tile(a,x,y,tmp))
        for off in range(0,a.side,a.rows):
            if STOP.is_set():
                raise InterruptedError('Stop requested')
            h=min(a.rows,a.side-off)
            inside=read_height(refs['height'],pool,x,y+off,a.side,h,
                               attempts=a.height_read_attempts,
                               delay=a.height_retry_delay)
            # Skip Hansen decoding in stripes without valid forest height.
            if inside.any():
                loss,covered=han.read(refs['hansen'],off,h)
                age,status=stage1_convert(inside,loss,covered,a.hansen_loss_2020)
            else:
                age=np.full((h,a.side),NODATA,np.uint16)
                status=np.zeros((h,a.side),np.uint16)
            dst.write(age,1,window=Window(0,off,a.side,h))
            dst.write(status,2,window=Window(0,off,a.side,h))
            cc=np.bincount(status.ravel(),minlength=6)
            counts['outside_height']+=int(cc[0])
            counts['no_detected_loss']+=int(cc[1])
            counts['loss_2001_2019']+=int(cc[2])
            counts['loss_2020']+=int(cc[3])
            counts['loss_2021_2025']+=int(cc[4])
            counts['no_hansen_coverage']+=int(cc[5])
            counts['inside_height']+=int(cc[1:].sum())
            valid=age!=NODATA
            counts['valid_hansen_ages']+=int(valid.sum())
            if valid.any():
                hist+=np.bincount(age[valid],minlength=20)
    require(sum(counts[k] for k in ('outside_height','no_detected_loss','loss_2001_2019',
             'loss_2020','loss_2021_2025','no_hansen_coverage'))==a.side*a.side,
            'Stage1 whole-tile accounting failed: '+tid)
    require(counts['valid_hansen_ages']==hist.sum()==counts['loss_2001_2019']+
            (counts['loss_2020'] if a.hansen_loss_2020=='age0' else 0),
            'Stage1 loss-age accounting failed: '+tid)
    record=dict(tile=tid,x=x,y=y,run=a.sig,counts=dict(counts),hist=hist.tolist(),
                filename=final.name,bytes=tmp.stat().st_size,sha256='')
    check_tiff(a,tmp,x,y,record,deep=True)
    record['sha256']=sha256(tmp)
    record['digest']=signature(record)
    dump_json(pending,record)
    os.replace(tmp,final)
    os.replace(pending,done)
    return record


def get_previous(a,tid,x,y):
    final,tmp,pending,done=paths(a,tid)
    if not pending.exists() and not done.exists():
        require(not final.exists(),'Untracked stage1 output: '+str(final))
        return None
    require(not (done.exists() and pending.exists()),'Duplicate pending/done receipt for '+tid)
    p=pending if pending.exists() else done
    rec=load_json(p)
    dig=rec.pop('digest',None)
    require(dig==signature(rec) and rec['run']==a.sig and rec['tile']==tid and
            (rec['x'],rec['y'])==(x,y),'Bad stage1 receipt: '+tid)
    rec['digest']=dig
    if pending.exists():
        if final.exists() and sha256(final)==rec['sha256']:
            pass
        else:
            require(tmp.exists() and sha256(tmp)==rec['sha256'],
                    'Incomplete/invalid stage1 pending tile '+tid)
            os.replace(tmp,final)
        os.replace(pending,done)
    require(final.is_file() and final.stat().st_size==rec['bytes'],
            'Stage1 output missing or size changed: '+str(final))
    check_tiff(a,final,x,y,rec,deep=a.stage=='verify' or a.rehash)
    if a.stage=='verify' or a.rehash:
        require(sha256(final)==rec['sha256'],'Stage1 checksum mismatch: '+str(final))
    return rec


def build_reports(a,plan,records,complete=False):
    rows=[]
    totals=Counter({k:0 for k in COUNTS})
    hist=np.zeros(20,np.int64)
    for (x,y),_ in sorted(plan.items(),key=lambda z:(z[0][1],z[0][0])):
        tid=tile_id(x,y)
        if tid not in records:
            continue
        rec=records[tid]
        totals.update(rec['counts'])
        hist+=np.asarray(rec['hist'],dtype=np.int64)
        rows.append(dict(tile=tid,filename=rec['filename'],bytes=rec['bytes'],**rec['counts']))
    summary=dict(version=VERSION,signature=a.sig,complete=bool(complete),
                 tiles_finished=len(records),tiles_planned=len(plan),
                 reference_year=2020,policy=a.hansen_loss_2020,
                 source_height=str(a.height),source_hansen=str(a.hansen),
                 tile_deg=a.tile_deg,grid='EPSG:4326 0.00025-degree origin(-180,90)',
                 height_rule='positive valid height (not 0/255/NoData)',
                 nodata=NODATA,age_band=1,status_band=2,
                 status_codes=STATUS_NAMES,
                 tile_prefix=PRODUCT+'_',
                 vrt=f'{PRODUCT}.vrt' if complete else None,
                 age_only_vrt=f'{PRODUCT}_AgeOnly.vrt' if complete else None,**totals)
    dump_csv(a.out/'tile_report.csv',rows,['tile','filename','bytes',*COUNTS])
    dump_csv(a.out/'age_histogram.csv',
             [dict(age_years=i,cells=int(v)) for i,v in enumerate(hist)],['age_years','cells'])
    dump_json(a.out/'summary.json',summary)
    return summary


def write_vrt(a,records):
    root=ET.Element('VRTDataset',rasterXSize=str(NX),rasterYSize=str(NY))
    ET.SubElement(root,'SRS',dataAxisToSRSAxisMapping='2,1').text=rio.crs.CRS.from_epsg(4326).to_wkt()
    ET.SubElement(root,'GeoTransform').text=f'-180, {STEP}, 0, 90, 0, {-STEP}'
    for bandno,label in ((1,'Years_since_Hansen_loss_in_2020'),(2,'GLAD_height_and_Hansen_status')):
        band=ET.SubElement(root,'VRTRasterBand',dataType='UInt16',band=str(bandno))
        ET.SubElement(band,'NoDataValue').text=str(NODATA)
        ET.SubElement(band,'Description').text=label
        for rec in records.values():
            source=ET.SubElement(band,'SimpleSource')
            ET.SubElement(source,'SourceFilename',relativeToVRT='1').text='tiles/'+rec['filename']
            ET.SubElement(source,'SourceBand').text=str(bandno)
            ET.SubElement(source,'SrcRect',xOff='0',yOff='0',xSize=str(a.side),ySize=str(a.side))
            ET.SubElement(source,'DstRect',xOff=str(rec['x']),yOff=str(rec['y']),
                          xSize=str(a.side),ySize=str(a.side))
    dst=a.out/(PRODUCT+'.vrt')
    tmp=a.out/(PRODUCT+'.building.vrt')
    ET.indent(root)
    atomic_text(tmp,ET.tostring(root,encoding='unicode')+'\n')
    with rio.open(tmp) as view:
        require(view.count==2 and view.crs.to_epsg()==4326 and view.nodata==NODATA,
                'Stage1 VRT invalid')
        first=next(iter(records.values()))
        test=view.read(window=Window(first['x'],first['y'],min(64,a.side),min(64,a.side)))
        with rio.open(a.tiles/first['filename']) as src:
            orig=src.read(window=Window(0,0,min(64,a.side),min(64,a.side)))
        require(np.array_equal(test,orig),'Stage1 VRT alignment incorrect')
    os.replace(tmp,dst)
    log('[VRT]',dst)
    # Convenience single-band VRT for GIS users: Band 1 is age; status lives
    # in the primary two-band VRT/TIFFs and is required for Stage 2.
    age_root=copy.deepcopy(root)
    bands=age_root.findall('VRTRasterBand')
    for old in bands[1:]:
        age_root.remove(old)
    age_dst=a.out/(PRODUCT+'_AgeOnly.vrt')
    age_tmp=a.out/(PRODUCT+'_AgeOnly.building.vrt')
    ET.indent(age_root)
    atomic_text(age_tmp,ET.tostring(age_root,encoding='unicode')+'\n')
    with rio.open(age_tmp) as view:
        require(view.count==1 and view.nodata==NODATA and view.crs.to_epsg()==4326,
                'Stage1 age-only VRT invalid')
    os.replace(age_tmp,age_dst)
    log('[VRT AGE ONLY]',age_dst)


def parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--height',type=Path,default=HEIGHT_DEFAULT)
    p.add_argument('--hansen',type=Path,default=HANSEN_DEFAULT)
    p.add_argument('--hansen-pattern',default=HANSEN_PATTERN)
    p.add_argument('--out',type=Path,default=OUT_DEFAULT)
    p.add_argument('--hansen-loss-2020',choices=('age0','nodata'),default='nodata')
    p.add_argument('--allow-partial-hansen',action='store_true')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--index-workers',type=int,default=10)
    p.add_argument('--rows',type=int,default=400)
    p.add_argument('--tile-deg',type=int,choices=(1,2,5,10),default=5)
    p.add_argument('--cache-mib',type=int,default=8192)
    p.add_argument('--min-free-gib',type=float,default=25.)
    p.add_argument('--max-new-tiles',type=int,default=0)
    p.add_argument('--stage',choices=('self-test','check','run','verify'),default='run')
    p.add_argument('--rehash',action='store_true')
    p.add_argument('--height-read-attempts',type=int,default=4,
                   help='Max reads of a failed GLAD compressed strip; 1 disables retry')
    p.add_argument('--height-retry-delay',type=float,default=3.,
                   help='Seconds between GLAD retry attempts (increases with attempt)')
    p.add_argument('--continue-on-height-error',action='store_true',
                   help='Continue other tiles after persistent GLAD read failure; leave run incomplete')
    a=p.parse_args()
    require(1<=a.workers<=64 and 1<=a.index_workers<=64 and 32<=a.rows<=1600 and
            a.cache_mib>=64 and a.min_free_gib>=0 and a.max_new_tiles>=0 and
            1<=a.height_read_attempts<=12 and 0<=a.height_retry_delay<=120,
            'Invalid worker/stripe/memory/read-retry settings')
    a.height=a.height.expanduser().resolve()
    a.hansen=a.hansen.expanduser().resolve()
    a.out=a.out.expanduser().resolve()
    a.side=a.tile_deg*PPD
    a.tiles=a.out/'tiles'
    a.state=a.out/'state'
    return a


def execute(a):
    plan, config, rows=make_plan(a)
    if a.stage=='check':
        return
    registry=a.state/'run.json'
    if registry.exists():
        current=load_json(registry)
        require(current.get('signature')==a.sig,
                'Stage1 source or settings changed. Use a NEW output folder; do not mix old age tiles.')
    else:
        require(not any(a.tiles.glob('*.tif')) and not any(a.state.glob('*.done.json')),
                'Stage1 output exists but has no run registry; cannot mix runs')
        dump_json(registry,dict(signature=a.sig,config=config))
    require(not [t for t in a.tiles.glob('*.tif') if t.name not in
                 {f'{PRODUCT}_{tile_id(x,y)}.tif' for x,y in plan}],
            'Unexpected TIFFs present in stage1 output')
    records={}
    todo=[]
    ordered=sorted(plan.items(),key=lambda z:(z[0][1],z[0][0]))
    with ThreadPoolExecutor(min(a.workers,8)) as pool:
        for ((x,y),_), rec in zip(ordered,pool.map(lambda item:
            get_previous(a,tile_id(item[0][0],item[0][1]),*item[0]),ordered)):
            if rec is None:
                todo.append((x,y))
            else:
                records[rec['tile']]=rec
    log('[RESUME]',len(records),'/',len(plan),'completed,',len(todo),'remaining')
    if a.stage=='verify':
        require(not todo,'Stage1 is not complete. Run before verifying.')
    else:
        todo=todo[:a.max_new_tiles] if a.max_new_tiles else todo
        a.open_limit=min(48,max(2,((resource.getrlimit(resource.RLIMIT_NOFILE)[0]-64)//a.workers-2)//2))
        a.hansen_open_limit=min(a.open_limit,6)
        pending={}
        failed_height={}
        it=iter(todo)
        with ThreadPoolExecutor(a.workers) as pool:
            try:
                while True:
                    if STOP.is_set():
                        raise InterruptedError('Stop requested')
                    while len(pending)<a.workers:
                        xy=next(it,None)
                        if xy is None:
                            break
                        tid=tile_id(*xy)
                        pending[pool.submit(run_tile,a,tid,(xy,plan[xy]))]=tid
                    if not pending:
                        break
                    done,_=wait(pending,timeout=45,return_when=FIRST_COMPLETED)
                    if not done:
                        log('[BUSY]',len(pending),'tiles active;',len(records),'/',len(plan),'done')
                    for job in done:
                        tid=pending.pop(job)
                        try:
                            rec=job.result()
                        except HeightReadFailure as exc:
                            if not a.continue_on_height_error:
                                raise
                            failed_height[tid]=str(exc)
                            log('[HEIGHT FAILURE]',tid,str(exc)[:700])
                            dump_json(a.out/'failed_height_reads.json',failed_height)
                            continue
                        records[tid]=rec
                        log('[TILE]',len(records),'/',len(plan),tid,
                            'height=',rec['counts']['inside_height'],
                            'Hansen=',rec['counts']['valid_hansen_ages'])
                        if len(records)==1 or len(records)%10==0:
                            build_reports(a,plan,records,False)
            finally:
                build_reports(a,plan,records,False)
    if len(records)!=len(plan):
        log('[PAUSED]',len(records),'/',len(plan),'- rerun same command to continue')
        if a.continue_on_height_error and failed_height:
            raise HeightReadFailure(
                '{} tiles could not read the GLAD source; see {}. '
                'Run stays incomplete; replace/repair source and resume safely.'.format(
                    len(failed_height), a.out/'failed_height_reads.json'))
        return
    # Source has not changed mid-run (prevent stale mixed-source products).
    for paths in (config['input_manifest']['height'],config['input_manifest']['hansen']):
        for info in paths:
            require(tuple(file_stamp(Path(info[0])))==tuple(info[1]),
                    'An input changed during Stage1: '+info[0])
    write_vrt(a,records)
    result=build_reports(a,plan,records,True)
    log('[COMPLETE]',result['tiles_finished'],'/',result['tiles_planned'],
        'Hansen age pixels:',result['valid_hansen_ages'],
        'height pixels:',result['inside_height'])


def main():
    a=parse()
    selftest()
    if a.stage=='self-test':
        return
    a.tiles.mkdir(parents=True,exist_ok=True)
    a.state.mkdir(parents=True,exist_ok=True)
    def stop_handler(*_):
        STOP.set()
    signal.signal(signal.SIGTERM,stop_handler)
    signal.signal(signal.SIGINT,stop_handler)
    with (a.state/'hansen_stage1.lock').open('a+b') as fp:
        try:
            fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another Stage1 task is running in this output') from exc
        with rio.Env(GDAL_CACHEMAX=a.cache_mib*1024**2,GDAL_NUM_THREADS='1'):
            execute(a)


if __name__=='__main__':
    try:
        main()
    except (KeyboardInterrupt,InterruptedError):
        log('[STOP] Stage1 has resumable receipts. Re-run the same command.')
        sys.exit(130)
    except Exception as exc:
        log('[ERROR]',type(exc).__name__,exc)
        raise
