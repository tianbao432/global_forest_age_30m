#!/usr/bin/env python3
# -*- coding: ascii -*-
"""STAGE 2: final 2020 forest age from prepared Hansen stage-1 + XGBoost + Besnard 300.

STAGE-1 INPUT (no raw GLAD or raw Hansen is re-read):
  /data/global_carbon_sink/tianbao_age_mapping2020/hansen_age/tiles/
  Each stage-1 TIFF has band 1 = Hansen loss elapsed years (0..19, else 65535),
  band 2 = GLAD-positive-height/Hansen status:
     0 outside GLAD; 1 no loss; 2 loss 2001..2019;
     3 loss in 2020 (withheld or 0); 4 future loss 2021..2025;
     5 outside Hansen coverage but inside GLAD height.

FINAL PRIORITY WITHIN ORIGINAL GLAD POSITIVE-HEIGHT BOUNDARY:
  1. Stage-1 eligible Hansen loss age: 1..19 (and 0 if stage1 used age0).
  2. A 2020 loss marked withheld (stage1 status=3, policy=nodata)
     remains NoData; DO NOT fall back to Besnard or XGBoost there.
  3. No 2001..2020 loss and Besnard 2020 AGE=300 -> age 300.
  4. Remaining valid XGBoost 2020 age (1..300) -> unchanged.
  5. All other pixels: NoData 65535.

Output filenames AND output folder are identical to the earlier one-stage fusion:
 /data/global_carbon_sink/tianbao_age_mapping2020/fina_map_loss/map/
   tiles/Global_Forest_Age_2020_30m_Hansen_Besnard300_*.tif
   Global_Forest_Age_2020_30m_Hansen_Besnard300.vrt
   summary.json, progress.csv, tile_report.csv, age_histogram.csv

To replace old outputs, run with --replace-existing. Old TIFFs are replaced
atomically AFTER each new TIFF has passed validation. There is NO automatic
backup of old raster bytes. DO NOT use the output until complete=true.
Use the same path/flags to resume after interruption.

Examples:
  python 02_fuse_age_2020_from_hansen.py --stage self-test
  python 02_fuse_age_2020_from_hansen.py --stage check
  python -u 02_fuse_age_2020_from_hansen.py --workers 12 --replace-existing
  python 02_fuse_age_2020_from_hansen.py --stage verify
"""

import os
for _v in ('GDAL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_v,'1')

import argparse
import csv
import fcntl
import hashlib
import json
import math
import resource
import shutil
import signal
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.warp import transform_bounds

ROOT=Path('/data/global_carbon_sink/tianbao_age_mapping2020')
STAGE1_DEFAULT=ROOT/'hansen_age'
MODEL_DEFAULT=ROOT/'Ecoregions/mapping/Age_2020_30m_XGB/all_xgb/tiles/'
BESNARD_DEFAULT=Path('/data/global_carbon_sink/Besnard_map/GAMI100/tiles_5deg_V2.0')
BESNARD_PATTERN='*2020*mean*100m*.tif'
OUT_DEFAULT=ROOT/'fina_map_loss/map'
STAGE1_PREFIX='Hansen_YearsSinceLoss_2020_30m_'
PRODUCT='Global_Forest_Age_2020_30m_Hansen_Besnard300'
MODEL_PREFIX='Forest_Age_2020_30m_regions155_'
VERSION='forest-age-2020-stage2-prepared-hansen-v1'
NODATA=65535
PPD,STEP=4000,0.00025
NX,NY=360*PPD,180*PPD
STOP=threading.Event()
COUNTS=(
    'inside_height','outside_height','model_inside',
    'hansen_loss_inside','hansen_applied','hansen_age0',
    'hansen_loss2020_heldout','hansen_after_2020_ignored','hansen_uncovered',
    'hansen_in_model_gap','besnard_300_inside','besnard_300_in_model_gap',
    'besnard_300_hansen_conflict','from_model','from_hansen',
    'from_besnard_300','model_300_retained','final_300','valid','unresolved'
)


def require(value,message):
    if not value:
        raise ValueError(message)


def log(*parts):
    print(datetime.now().strftime('%Y-%m-%d %H:%M:%S'),'|',*parts,flush=True)


def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),
                                     ensure_ascii=True).encode('ascii')).hexdigest()


def file_stamp(path):
    s=path.stat()
    require(path.is_file() and s.st_size>0,'Missing/empty file: '+str(path))
    return [int(s.st_size),int(s.st_mtime_ns)]


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as fp:
        for piece in iter(lambda:fp.read(8*1024*1024),b''):
            h.update(piece)
    return h.hexdigest()


def atomic_text(path,value):
    tmp=path.with_name('.'+path.name+'.new')
    with tmp.open('w',encoding='utf-8') as fp:
        fp.write(value);fp.flush();os.fsync(fp.fileno())
    os.replace(tmp,path)


def dump_json(path,data):
    atomic_text(path,json.dumps(data,sort_keys=True,indent=2)+'\n')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open('r',encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))


def dump_csv(path,rows,columns):
    tmp=path.with_name('.'+path.name+'.new')
    with tmp.open('w',encoding='utf-8',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=columns,extrasaction='ignore')
        wr.writeheader();wr.writerows(rows)
    os.replace(tmp,path)


def geometry(x,y):
    return from_origin(-180+x*STEP,90-y*STEP,STEP,STEP)


def tile_id(x,y):
    west=-180+x//PPD
    north=90-y//PPD
    return f"{abs(north):02d}{'S' if north<0 else 'N'}_{abs(west):03d}{'W' if west<0 else 'E'}"


@dataclass(frozen=True)
class InputRaster:
    path:str
    x:int
    y:int
    right:int
    bottom:int
    stamp:tuple


@dataclass(frozen=True)
class Besnard:
    path:str
    west:float
    south:float
    east:float
    north:float
    scale:float
    offset:float
    stamp:tuple


def discover(path,pattern):
    if path.is_file():
        require(path.suffix.lower() in ('.tif','.tiff','.vrt'),
                'Raster must be TIFF or VRT: '+str(path))
        return [path]
    require(path.is_dir(),'Missing directory: '+str(path))
    result=sorted(x for x in path.rglob(pattern) if x.is_file())
    require(result,'No files matched {} in {}'.format(pattern,path))
    return result


def inspect_model(path):
    with rio.open(path,sharing=False) as ds:
        require(ds.count==1 and ds.crs is not None and ds.crs.to_epsg()==4326,
                'Model must be 1-band EPSG:4326: '+str(path))
        require(ds.scales[0]==1 and ds.offsets[0]==0 and
                np.dtype(ds.dtypes[0]).kind in 'uif',
                'Model should be unscaled numeric age: '+str(path))
        t=ds.transform
        x=round((t.c+180)*PPD)
        y=round((90-t.f)*PPD)
        err=max(abs(t.a-STEP)*ds.width,abs(t.e+STEP)*ds.height,
                abs(t.b)*ds.height,abs(t.d)*ds.width,
                abs(t.c-(-180+x*STEP)),abs(t.f-(90-y*STEP)))
        require(err<STEP*1e-5 and 0<=x<x+ds.width<=NX and 0<=y<y+ds.height<=NY,
                'Model grid does not match target GLAD 30-m-equivalent lattice: '+str(path))
        require(ds.nodata is None or not 1<=ds.nodata<=300,
                'Model NoData conflicts with age 1..300: '+str(path))
        return InputRaster(str(path),x,y,x+ds.width,y+ds.height,
                           tuple(file_stamp(path)))


def inspect_besnard(path):
    with rio.open(path,sharing=False) as ds:
        require(ds.count==1 and ds.crs is not None and
                np.dtype(ds.dtypes[0]).kind in 'uif',
                'Besnard must be a one-band georeferenced numeric raster: '+str(path))
        scale,offset=float(ds.scales[0]),float(ds.offsets[0])
        require(math.isfinite(scale) and scale>0 and math.isfinite(offset),
                'Bad Besnard scale/offset')
        if ds.nodata is not None and math.isfinite(float(ds.nodata)):
            require(abs(float(ds.nodata)*scale+offset-300)>0.1,
                    'Besnard NoData value collides with age 300')
        if ds.crs.to_epsg()==4326:
            west,south,east,north=map(float,ds.bounds)
        else:
            west,south,east,north=map(float,transform_bounds(ds.crs,'EPSG:4326',
                                                              *ds.bounds,densify_pts=21))
        require(-720<=west<east<=720 and -90.01<=south<north<=90.01,
                'Bad Besnard geographic bounds: '+str(path))
        return Besnard(str(path),west,south,east,north,scale,offset,
                       tuple(file_stamp(path)))


def read_stage1_sources(a):
    root=a.stage1
    summ=root/'summary.json'
    require(summ.is_file(),'Stage1 summary.json missing: '+str(summ))
    s=load_json(summ)
    require(s.get('complete') is True and
            s.get('tiles_finished')==s.get('tiles_planned'),
            'Stage1 is not complete. Finish Stage1 before Stage2.')
    require(s.get('age_band')==1 and s.get('status_band')==2 and
            int(s.get('nodata',-1))==NODATA and s.get('policy') in ('nodata','age0') and
            str(s.get('version','')).startswith('hansen-height-stage1-2020'),
            'Unsupported Stage1 product; use 01_build_hansen_age_2020.py')
    require(s.get('reference_year')==2020,'Stage1 reference year must be 2020')
    a.policy=s['policy']
    a.side=round(float(s['tile_deg'])*PPD)
    require((root/s['vrt']).is_file(),'Stage1 global VRT is missing')
    plan=read_csv(root/'tile_plan.csv')
    completed=read_csv(root/'tile_report.csv')
    require(len(plan)==len(completed)==int(s['tiles_planned']),
            'Stage1 plan/report count mismatch')
    by_id={r['tile']:r for r in completed}
    require(len(by_id)==len(completed),'Stage1 duplicate tile reports')
    data={}
    stamps=[]
    for i,r in enumerate(plan,1):
        tid=r['tile']
        require(tid in by_id,'Stage1 report missing tile '+tid)
        x,y=int(r['x']),int(r['y'])
        require(tid==tile_id(x,y),'Stage1 tile ID/coords mismatch: '+tid)
        path=root/'tiles'/(STAGE1_PREFIX+tid+'.tif')
        require(path.is_file(),'Stage1 TIFF missing: '+str(path))
        require(path.stat().st_size==int(by_id[tid]['bytes']),
                'Stage1 file size inconsistent with report: '+tid)
        with rio.open(path,sharing=False) as ds:
            require(ds.count==2 and ds.dtypes==('uint16','uint16') and ds.nodata==NODATA and
                    ds.shape==(a.side,a.side) and ds.crs and ds.crs.to_epsg()==4326 and
                    ds.transform.almost_equals(geometry(x,y),precision=1e-12) and
                    ds.tags().get('RUN')==s['signature'] and ds.tags().get('POLICY')==a.policy,
                    'Stage1 TIFF wrong grid/provenance: '+str(path))
            # Cheap sample sanity; full block validation occurs during Stage2 reads.
            small=ds.read(window=Window(0,0,min(32,a.side),min(32,a.side)))
            require(not np.any(small[1]>5) and
                    not np.any((small[0]!=NODATA)&(small[0]>19)),
                    'Unexpected Stage1 age/status samples: '+tid)
        stamp=tuple(file_stamp(path))
        data[(x,y)]=dict(tile=tid,path=str(path),x=x,y=y,stamp=stamp)
        stamps.append([str(path),stamp])
        if i%100==0 or i==len(plan):
            log('[STAGE1 INDEX]',i,'/',len(plan))
    a.stage1_signature=s['signature']
    log('[STAGE1]',len(data),'complete tiles | 2020-loss policy:',a.policy)
    return data,s,stamps


def check_model_manifest(a,files):
    parent=a.model if a.model.is_dir() else a.model.parent
    if parent.name=='tiles':
        parent=parent.parent
    summary=parent/'summary.json'
    if not summary.is_file():
        require(a.allow_incomplete_model,
                'XGBoost source has no completion manifest: '+str(summary))
        log('[WARN] Model summary missing; explicitly accepted as incomplete')
        return
    p=load_json(summary)
    ready=p.get('complete_for_snapshot') is True and p.get('chunks_done')==p.get('chunks_planned')
    require(ready or a.allow_incomplete_model,'XGBoost source is marked incomplete: '+str(summary))
    if 'nonempty_tiffs' in p and a.model.is_dir() and not a.allow_incomplete_model:
        require(int(p['nonempty_tiffs'])==len(files),'Model TIFF count differs from summary')
    log('[MODEL] completion:',ready,'| files:',len(files))


def index_geographic(mapping,sources,a):
    for src in sources:
        for shift in (-360.,0.,360.):
            west=max(-180.,src.west-shift)
            east=min(180.,src.east-shift)
            south=max(-90.,src.south)
            north=min(90.,src.north)
            if east-west<=1e-10 or north-south<=1e-10:
                continue
            c0=max(0,int(math.floor((west+180)/a.tile_deg)))
            c1=min(360//a.tile_deg-1,int(math.ceil((east+180)/a.tile_deg-1e-12))-1)
            r0=max(0,int(math.floor((90-north)/a.tile_deg)))
            r1=min(180//a.tile_deg-1,int(math.ceil((90-south)/a.tile_deg-1e-12))-1)
            for i in range(r0,r1+1):
                for j in range(c0,c1+1):
                    k=(j*a.side,i*a.side)
                    if k in mapping:
                        mapping[k]['besnard'].append((src,shift))


def make_plan(a):
    stage1,s,stage1_stamps=read_stage1_sources(a)
    deg=float(s['tile_deg'])
    a.tile_deg=int(deg) if deg.is_integer() else deg
    models=discover(a.model,'*.tif')
    check_model_manifest(a,models)
    besfiles=discover(a.besnard,a.besnard_pattern)
    log('[INDEX] Model:',len(models),'| Besnard:',len(besfiles))
    with ThreadPoolExecutor(a.index_workers) as pool:
        mod=list(pool.map(inspect_model,models))
        bes=list(pool.map(inspect_besnard,besfiles))
    plan={xy:dict(stage1=tile,model=[],besnard=[]) for xy,tile in stage1.items()}
    for m in mod:
        for y in range(m.y//a.side*a.side,m.bottom,a.side):
            for x in range(m.x//a.side*a.side,m.right,a.side):
                if (x,y) in plan:
                    plan[x,y]['model'].append(m)
    index_geographic(plan,bes,a)
    require(any(refs['besnard'] for refs in plan.values()),
            'No Besnard sources overlap the Stage1 GLAD-height domain')
    config=dict(version=VERSION,year=2020,grid=[-180,90,STEP],tile_degrees=a.tile_deg,
                stage1_path=str(a.stage1),stage1_signature=a.stage1_signature,
                stage1_policy=a.policy,stage1_stamps=stage1_stamps,
                model_path=str(a.model),besnard_path=str(a.besnard),
                besnard_pattern=a.besnard_pattern,
                besnard_300_tolerance=a.besnard_300_tolerance,
                model_manifest=[(m.path,m.stamp,m.x,m.y,m.right,m.bottom) for m in mod],
                besnard_manifest=[(b.path,b.stamp,b.west,b.south,b.east,b.north) for b in bes])
    a.sig=signature(config)
    rows=[dict(tile=tile_id(x,y),x=x,y=y,stage1=1,
               model_files=len(ref['model']),besnard_files=len(ref['besnard']))
          for (x,y),ref in sorted(plan.items(),key=lambda z:(z[0][1],z[0][0]))]
    dump_csv(a.out/'tile_plan.csv',rows,
             ['tile','x','y','stage1','model_files','besnard_files'])
    log('[PLAN]',len(plan),'5-degree tiles (same GLAD footprint as Stage1)',
        '| final output:',a.out)
    return plan,config


class SourcePool:
    def __init__(self,limit):
        self.limit=limit
        self.open=OrderedDict()
    def get(self,path):
        if path not in self.open:
            if len(self.open)>=self.limit:
                self.open.popitem(last=False)[1].close()
            self.open[path]=rio.open(path,sharing=False)
        self.open.move_to_end(path)
        return self.open[path]
    def close(self):
        for ds in self.open.values():
            ds.close()
        self.open.clear()


class BesnardReader:
    def __init__(self,a,x,y,limit):
        self.a,self.x,self.y,self.limit=a,x,y,limit
        self.open=OrderedDict()
    def get(self,s,shift):
        k=(s.path,shift)
        if k in self.open:
            self.open.move_to_end(k)
            return self.open[k][1]
        if len(self.open)>=self.limit:
            _,(src,vrt)=self.open.popitem(last=False)
            vrt.close();src.close()
        src=rio.open(s.path,sharing=False)
        try:
            t=from_origin(-180+self.x*STEP+shift,90-self.y*STEP,STEP,STEP)
            kw=dict(crs='EPSG:4326',transform=t,width=self.a.side,height=self.a.side,
                    resampling=Resampling.nearest,nodata=-9999.,dtype='float32',
                    init_dest_nodata=True,warp_mem_limit=64)
            if src.nodata is not None:
                kw['src_nodata']=src.nodata
            vrt=WarpedVRT(src,**kw)
        except BaseException:
            src.close();raise
        self.open[k]=(src,vrt)
        return vrt
    def read_mask(self,refs,offset,h):
        mask=np.zeros((h,self.a.side),bool)
        west=-180+self.x*STEP
        east=west+self.a.side*STEP
        north=90-(self.y+offset)*STEP
        south=north-h*STEP
        for s,shift in refs:
            if s.west-shift>=east or s.east-shift<=west or s.south>=north or s.north<=south:
                continue
            vrt=self.get(s,shift)
            arr=vrt.read(1,window=Window(0,offset,self.a.side,h),masked=True)
            valid=~np.ma.getmaskarray(arr)
            values=np.asarray(arr.data,np.float32)
            if s.scale!=1. or s.offset!=0.:
                values=values*s.scale+s.offset
            mask |= valid&np.isfinite(values)&(np.abs(values-300.)<=self.a.besnard_300_tolerance)
        return mask
    def close(self):
        for src,vrt in self.open.values():
            vrt.close();src.close()
        self.open.clear()


def read_model(sources,pool,x,y,w,h):
    out=np.zeros((h,w),np.uint16)
    for s in sources:
        l,t,r,b=max(x,s.x),max(y,s.y),min(x+w,s.right),min(y+h,s.bottom)
        if l>=r or t>=b:
            continue
        src=pool.get(s.path)
        arr=src.read(1,window=Window(l-s.x,t-s.y,r-l,b-t),masked=True)
        data=arr.astype(np.float32).filled(0)
        require(np.isfinite(data).all() and (data>=0).all() and (data<=300).all() and
                np.equal(data,np.rint(data)).all(),
                'XGBoost input contains non-integer or out-of-range ages: '+s.path)
        val=data.astype(np.uint16)
        z=out[t-y:b-y,l-x:r-x]
        require(not np.any((z!=0)&(val!=0)&(z!=val)),
                'Overlapping XGBoost ages disagree: '+s.path)
        np.maximum(z,val,out=z)
    return out


def fuse_stage2(age1,status,model,besnard300,policy):
    require(age1.shape==status.shape==model.shape==besnard300.shape,
            'Fusion array shapes do not match')
    require(policy in ('age0','nodata') and not np.any(status>5),
            'Unexpected stage1 status/policy')
    require(not np.any((age1!=NODATA)&(age1>19)) and not np.any(model>300),
            'Age values out of allowed range')
    require(np.array_equal(age1!=NODATA,(status==2)|((status==3)&(policy=='age0'))),
            'Stage1 age/status inconsistency')
    inside=(status>=1)&(status<=5)
    early=status==2
    event=status==3
    recent=early|(event&(policy=='age0'))
    heldout=event&(policy=='nodata')
    loss=early|event
    have_model=inside&(model>=1)&(model<=300)
    old_mask=inside&besnard300
    use_bes=old_mask&~loss
    use_model=have_model&~loss&~use_bes
    out=np.full(model.shape,NODATA,np.uint16)
    out[use_model]=model[use_model]
    out[use_bes]=300
    out[recent]=age1[recent]
    counts=dict(
        inside_height=int(inside.sum()),outside_height=int((~inside).sum()),
        model_inside=int(have_model.sum()),
        hansen_loss_inside=int(loss.sum()),hansen_applied=int(recent.sum()),
        hansen_age0=int(np.count_nonzero(recent&(age1==0))),
        hansen_loss2020_heldout=int(heldout.sum()),
        hansen_after_2020_ignored=int(np.count_nonzero(status==4)),
        hansen_uncovered=int(np.count_nonzero(status==5)),
        hansen_in_model_gap=int(np.count_nonzero(recent&~have_model)),
        besnard_300_inside=int(old_mask.sum()),
        besnard_300_in_model_gap=int(np.count_nonzero(use_bes&~have_model)),
        besnard_300_hansen_conflict=int(np.count_nonzero(old_mask&loss)),
        from_model=int(use_model.sum()),from_hansen=int(recent.sum()),
        from_besnard_300=int(use_bes.sum()),
        model_300_retained=int(np.count_nonzero(use_model&(model==300))),
        final_300=int(np.count_nonzero(out==300)),
        valid=int(np.count_nonzero(out!=NODATA)),
        unresolved=int(np.count_nonzero(inside&(out==NODATA))))
    require(counts['valid']==counts['from_hansen']+counts['from_besnard_300']+counts['from_model']
            and counts['inside_height']==counts['valid']+counts['unresolved']
            and counts['hansen_loss_inside']==counts['from_hansen']+counts['hansen_loss2020_heldout']
            and counts['final_300']==counts['from_besnard_300']+counts['model_300_retained']
            and not np.any((out!=NODATA)&~inside),
            'Stage2 priority and attribution accounting failed')
    return out,counts


def selftest():
    s=np.array([0,1,2,2,3,3,4,5,1,1],np.uint16)
    m=np.array([100,50,80,10,300,150,33,90,0,300],np.uint16)
    b=np.array([True,True,True,True,True,True,True,True,False,True])
    a=np.array([65535,65535,19,1,65535,65535,65535,65535,65535,65535],np.uint16)
    v,c=fuse_stage2(a,s,m,b,'nodata')
    require(v.tolist()==[65535,300,19,1,65535,65535,300,300,65535,300],
            f'Conservative Stage2 output wrong: {v.tolist()}')
    a[4:6]=0
    v,c=fuse_stage2(a,s,m,b,'age0')
    require(v.tolist()==[65535,300,19,1,0,0,300,300,65535,300],
            f'Age0 Stage2 output wrong: {v.tolist()}')
    log('[PASS] Stage2 priority: Hansen > Besnard300 > XGBoost, 2020 holdout and NoData')


def write_final(a,path,x,y):
    dst=rio.open(path,'w',driver='GTiff',width=a.side,height=a.side,count=1,
                 dtype='uint16',nodata=NODATA,crs='EPSG:4326',transform=geometry(x,y),
                 tiled=True,blockxsize=400,blockysize=400,compress='DEFLATE',
                 predictor=2,zlevel=4,bigtiff='IF_SAFER',num_threads='1')
    dst.set_band_description(1,'Forest_age_2020_years')
    dst.update_tags(RUN=a.sig,YEAR='2020',UNITS='years',
                    FOREST_MASK='Stage1 positive GLAD forest height',
                    HANSEN_SOURCE='Stage1 Hansen elapsed ages + statuses',
                    HANSEN_POLICY=a.policy,
                    BESNARD_RULE='AGE300 only when no 2001..2020 Hansen loss',
                    RULE='Hansen stage1 > Besnard 300 > XGBoost',
                    NODATA_SEMANTICS='65535=missing; 0=valid elapsed years when age0 policy')
    return dst


def tile_paths(a,tid):
    return (a.tiles/(f'{PRODUCT}_{tid}.tif'),a.state/(tid+'.partial.tif'),
            a.state/(tid+'.pending.json'),a.state/(tid+'.done.json'))


def check_tiff(a,path,x,y,record,deep=False):
    with rio.open(path,sharing=False) as ds:
        require(ds.count==1 and ds.dtypes==('uint16',) and ds.nodata==NODATA and
                ds.crs and ds.crs.to_epsg()==4326 and ds.shape==(a.side,a.side) and
                ds.transform.almost_equals(geometry(x,y),precision=1e-12) and
                ds.tags().get('RUN')==a.sig,
                'Stage2 output metadata/grid invalid: '+str(path))
        if deep:
            h=np.zeros(301,np.int64)
            for off in range(0,a.side,a.rows):
                n=min(a.rows,a.side-off)
                data=ds.read(1,window=Window(0,off,a.side,n))
                ok=data!=NODATA
                require(not np.any(ok&(data>300)),
                        'Invalid output age in '+str(path))
                if ok.any():
                    h+=np.bincount(data[ok],minlength=301)
            require(h.tolist()==record['hist'],
                    'Stage2 read-back age histogram mismatch: '+str(path))


def process_tile(a,tid,job):
    if STOP.is_set():
        raise InterruptedError('Stop requested')
    x,y=job['stage1']['x'],job['stage1']['y']
    final,tmp,pending,done=tile_paths(a,tid)
    require(not pending.exists() and not done.exists(),
            'Stage2 receipt suddenly appeared: '+tid)
    require(a.replace_existing or not final.exists(),
            'Old output exists; use --replace-existing: '+str(final))
    if tmp.exists():
        require(tmp.is_file() and not tmp.is_symlink(),'Invalid temporary file')
        tmp.unlink()
    free=shutil.disk_usage(a.out).free/2**30
    needed=a.min_free_gib+(a.side*a.side*2.35/2**30+.04)*a.workers
    require(free>needed,f'Insufficient disk: free {free:.2f} GiB; need {needed:.2f} GiB')
    counter=Counter({c:0 for c in COUNTS})
    hist=np.zeros(301,np.int64)
    with ExitStack() as stack:
        source=stack.enter_context(rio.open(job['stage1']['path'],sharing=False))
        pool=SourcePool(a.open_limit)
        stack.callback(pool.close)
        bes=BesnardReader(a,x,y,a.besnard_open_limit)
        stack.callback(bes.close)
        dst=None
        blank=np.full((min(a.rows,a.side),a.side),NODATA,np.uint16)
        for off in range(0,a.side,a.rows):
            if STOP.is_set():
                raise InterruptedError('Stop requested')
            n=min(a.rows,a.side-off)
            data=source.read([1,2],window=Window(0,off,a.side,n))
            han_age,status=data[0],data[1]
            if not np.any(status):
                counter['outside_height']+=a.side*n
                if dst is not None:
                    dst.write(blank[:n],1,window=Window(0,off,a.side,n))
                continue
            model=read_model(job['model'],pool,x,y+off,a.side,n)
            old=bes.read_mask(job['besnard'],off,n)
            out,c=fuse_stage2(han_age,status,model,old,a.policy)
            counter.update(c)
            good=out!=NODATA
            if good.any():
                hist+=np.bincount(out[good],minlength=301)
                if dst is None:
                    dst=stack.enter_context(write_final(a,tmp,x,y))
                    # NoData is 65535, NOT 0: explicitly initialize earlier blank stripes.
                    for prev in range(0,off,a.rows):
                        dst.write(blank[:min(a.rows,off-prev)],1,
                                  window=Window(0,prev,a.side,min(a.rows,off-prev)))
                dst.write(out,1,window=Window(0,off,a.side,n))
            elif dst is not None:
                dst.write(blank[:n],1,window=Window(0,off,a.side,n))
    require(counter['inside_height']+counter['outside_height']==a.side*a.side and
            counter['valid']==int(hist.sum()) and
            counter['valid']+counter['unresolved']==counter['inside_height'],
            'Final output pixel accounting mismatch: '+tid)
    rec=dict(tile=tid,x=x,y=y,run=a.sig,counts=dict(counter),hist=hist.tolist(),
             filename=final.name if counter['valid'] else '',bytes=0,sha256='')
    if counter['valid']:
        check_tiff(a,tmp,x,y,rec,deep=True)
        rec['bytes']=tmp.stat().st_size
        rec['sha256']=sha256(tmp)
    rec['digest']=signature(rec)
    if rec['bytes']:
        dump_json(pending,rec)
        # Atomic replacement: keep OLD file until NEW counterpart has been verified.
        os.replace(tmp,final)
        os.replace(pending,done)
    else:
        if final.exists():
            require(a.replace_existing,'Unexpected old output TIFF: '+str(final))
            final.unlink()
        dump_json(done,rec)
    return rec


def previous(a,tid,x,y):
    final,tmp,pending,done=tile_paths(a,tid)
    if not pending.exists() and not done.exists():
        require(a.replace_existing or not final.exists(),
                'Old/untracked output requires --replace-existing: '+str(final))
        return None
    require(not (pending.exists() and done.exists()),
            'Both done/pending receipts for '+tid)
    is_pending=pending.exists()
    if a.stage=='verify':
        require(not is_pending,'Unfinished output pending: '+tid)
    rec=load_json(pending if is_pending else done)
    sig=rec.pop('digest',None)
    require(sig==signature(rec) and rec['run']==a.sig and rec['tile']==tid and
            (rec['x'],rec['y'])==(x,y),
            'Stage2 receipt invalid/stale: '+tid)
    rec['digest']=sig
    if is_pending:
        if rec['bytes']:
            if final.exists() and final.stat().st_size==rec['bytes'] and sha256(final)==rec['sha256']:
                pass
            else:
                require(tmp.exists() and tmp.stat().st_size==rec['bytes'] and
                        sha256(tmp)==rec['sha256'],
                        'Stage2 pending TIFF missing or changed: '+tid)
                check_tiff(a,tmp,x,y,rec,deep=True)
                os.replace(tmp,final)
        os.replace(pending,done)
    if rec['bytes']:
        require(final.is_file() and final.stat().st_size==rec['bytes'],
                'Stage2 TIFF missing/size mismatch: '+tid)
        check_tiff(a,final,x,y,rec,deep=a.stage=='verify' or a.rehash)
        if a.stage=='verify' or a.rehash:
            require(sha256(final)==rec['sha256'],'Stage2 SHA mismatch: '+tid)
    else:
        require(not final.exists(),'Empty tile has unexpected TIFF: '+tid)
    return rec


def replacement_marker(a):
    return a.state/'global300_replacement_in_progress.json'


def prepare_registry(a,config):
    current=a.state/'run.json'
    marker=replacement_marker(a)
    if a.stage=='check':
        if current.exists():
            prior=load_json(current)
            if prior.get('signature')!=a.sig:
                log('[CHECK] Previous fusion has another signature. Run Stage2 with --replace-existing.')
        return
    if marker.is_file():
        require(a.replace_existing and a.stage=='run' and
                load_json(marker).get('target_run')==a.sig,
                'Another replacement run is incomplete or targets a different version')
    if current.exists():
        prior=load_json(current)
        old=prior.get('signature')
        require(old==signature(prior.get('config',{})),
                'Existing output registry signature invalid; do not overwrite')
    else:
        old=None
    old_outputs=(any(a.tiles.glob('*.tif')) or any(a.state.glob('*.done.json')) or
                 (a.out/(PRODUCT+'.vrt')).exists())
    if old!=a.sig and (old is not None or old_outputs):
        require(a.stage=='run' and a.replace_existing,
                'Existing final map: specify --stage run --replace-existing')
        if not marker.exists():
            archive=a.state/('.previous_receipts_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+
                             '_'+a.sig[:8])
            dump_json(marker,dict(target_run=a.sig,old_run=old,
                                  old_receipts_directory=str(archive),
                                  note='Old TIFF bytes are not backed up'))
        archive=Path(load_json(marker)['old_receipts_directory'])
        archive.mkdir(parents=True,exist_ok=True)
        for f in list(a.state.iterdir()):
            if f.is_file() and (f.name in ('run.json','single.json') or
                                f.name.endswith(('.done.json','.pending.json'))):
                os.replace(f,archive/f.name)
        log('[REPLACE] Previous receipts archived in',archive)
    if not current.exists():
        dump_json(current,dict(signature=a.sig,config=config))
    require(load_json(current).get('signature')==a.sig,
            'Final output registry differs from this run')


def reports(a,plan,records,complete=False):
    total=Counter({c:0 for c in COUNTS})
    histogram=np.zeros(301,np.int64)
    rows=[]
    for xy,_ in sorted(plan.items(),key=lambda q:(q[0][1],q[0][0])):
        tid=tile_id(*xy)
        if tid not in records:
            continue
        r=records[tid]
        total.update(r['counts'])
        histogram+=np.asarray(r['hist'],np.int64)
        rows.append(dict(tile=tid,filename=r['filename'],bytes=r['bytes'],**r['counts']))
    require(total['valid']==total['from_hansen']+total['from_besnard_300']+total['from_model']==
            int(histogram.sum()) and total['valid']+total['unresolved']==total['inside_height'],
            'Global attribution statistics mismatch')
    summary=dict(version=VERSION,run=a.sig,complete=bool(complete),
                 tiles_complete=len(records)==len(plan),
                 tiles_finished=len(records),tiles_planned=len(plan),
                 tiffs=sum(r['bytes']>0 for r in rows),
                 output_gib=round(sum(r['bytes'] for r in rows)/2**30,3),
                 year=2020,stage1_source=str(a.stage1),stage1_run=a.stage1_signature,
                 hansen_loss_2020_policy=a.policy,
                 stage2_rule='Stage1 Hansen age > Besnard AGE=300 > XGBoost; GLAD positive height boundary',
                 missing_years='Hansen loss 2021..2025 ignored for 2020 target',
                 besnard_source=str(a.besnard),model_source=str(a.model),
                 nodata=NODATA,age_zero_is_valid=True,
                 data_type='UInt16',units='years',
                 vrt=PRODUCT+'.vrt' if complete else None,**total)
    dump_csv(a.out/'tile_report.csv',rows,['tile','filename','bytes',*COUNTS])
    dump_csv(a.out/'age_histogram.csv',
             [dict(age_years=i,cells=int(v)) for i,v in enumerate(histogram)],
             ['age_years','cells'])
    dump_csv(a.out/'progress.csv',[summary],list(summary))
    dump_json(a.out/'summary.json',summary)
    return summary


def write_vrt(a,records):
    root=ET.Element('VRTDataset',rasterXSize=str(NX),rasterYSize=str(NY))
    ET.SubElement(root,'SRS',dataAxisToSRSAxisMapping='2,1').text=rio.crs.CRS.from_epsg(4326).to_wkt()
    ET.SubElement(root,'GeoTransform').text=f'-180, {STEP}, 0, 90, 0, {-STEP}'
    band=ET.SubElement(root,'VRTRasterBand',dataType='UInt16',band='1')
    ET.SubElement(band,'NoDataValue').text=str(NODATA)
    ET.SubElement(band,'Description').text='Forest_age_2020_years'
    ET.SubElement(band,'UnitType').text='years'
    used=[r for r in records.values() if r['bytes']]
    require(used,'No valid output ages; cannot produce VRT')
    for r in used:
        src=ET.SubElement(band,'SimpleSource')
        ET.SubElement(src,'SourceFilename',relativeToVRT='1').text='tiles/'+r['filename']
        ET.SubElement(src,'SourceBand').text='1'
        ET.SubElement(src,'SrcRect',xOff='0',yOff='0',xSize=str(a.side),ySize=str(a.side))
        ET.SubElement(src,'DstRect',xOff=str(r['x']),yOff=str(r['y']),
                      xSize=str(a.side),ySize=str(a.side))
    dest=a.out/(PRODUCT+'.vrt')
    tmp=a.out/(PRODUCT+'.building.vrt')
    ET.indent(root)
    atomic_text(tmp,ET.tostring(root,encoding='unicode')+'\n')
    with rio.open(tmp,sharing=False) as dst:
        require(dst.count==1 and dst.nodata==NODATA and dst.crs.to_epsg()==4326,
                'Invalid final VRT metadata')
        for i in sorted(set([0,len(used)//2,len(used)-1])):
            r=used[i]
            size=min(64,a.side)
            a1=dst.read(1,window=Window(r['x'],r['y'],size,size))
            with rio.open(a.tiles/r['filename']) as src:
                a2=src.read(1,window=Window(0,0,size,size))
            require(np.array_equal(a1,a2),'Final VRT tile alignment mismatch')
    os.replace(tmp,dest)
    log('[VRT]',dest)


def parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage1',type=Path,default=STAGE1_DEFAULT)
    p.add_argument('--model',type=Path,default=MODEL_DEFAULT)
    p.add_argument('--besnard',type=Path,default=BESNARD_DEFAULT)
    p.add_argument('--besnard-pattern',default=BESNARD_PATTERN)
    p.add_argument('--besnard-300-tolerance',type=float,default=0.001)
    p.add_argument('--out',type=Path,default=OUT_DEFAULT)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--index-workers',type=int,default=10)
    p.add_argument('--rows',type=int,default=400)
    p.add_argument('--cache-mib',type=int,default=8192)
    p.add_argument('--min-free-gib',type=float,default=25.)
    p.add_argument('--max-new-tiles',type=int,default=0)
    p.add_argument('--allow-incomplete-model',action='store_true')
    p.add_argument('--replace-existing',action='store_true')
    p.add_argument('--rehash',action='store_true')
    p.add_argument('--stage',choices=('self-test','check','run','verify'),default='run')
    a=p.parse_args()
    require(1<=a.workers<=64 and 1<=a.index_workers<=64 and 32<=a.rows<=1600 and
            a.cache_mib>=64 and a.min_free_gib>=0 and a.max_new_tiles>=0 and
            0<=a.besnard_300_tolerance<=.1,'Invalid stage2 args')
    a.stage1=a.stage1.expanduser().resolve()
    a.model=a.model.expanduser().resolve()
    a.besnard=a.besnard.expanduser().resolve()
    a.out=a.out.expanduser().resolve()
    a.tiles=a.out/'tiles'
    a.state=a.out/'state'
    return a


def execute(a):
    plan,config=make_plan(a)
    if a.stage=='check':
        log('[CHECK] Stage1, model and Besnard inputs validated; final files unchanged')
        return
    prepare_registry(a,config)
    expected={f'{PRODUCT}_{tile_id(x,y)}.tif' for x,y in plan}
    extra=[p.name for p in a.tiles.glob('*.tif') if p.name not in expected]
    require(not extra,f'Unexpected pre-existing final raster names: {extra[:3]}')
    records={}
    todo=[]
    ordered=sorted(plan.items(),key=lambda z:(z[0][1],z[0][0]))
    with ThreadPoolExecutor(min(a.workers,8)) as pool:
        for ((x,y),_),rec in zip(ordered,pool.map(lambda z:
            previous(a,tile_id(*z[0]),*z[0]),ordered)):
            if rec is None:
                todo.append((x,y))
            else:
                records[rec['tile']]=rec
    log('[RESUME]',len(records),'/',len(plan),'finished;',len(todo),'remaining')
    if a.stage=='verify':
        require(not todo,'Final map incomplete; resume --stage run')
    else:
        todo=todo[:a.max_new_tiles] if a.max_new_tiles else todo
        a.open_limit=min(48,max(2,((resource.getrlimit(resource.RLIMIT_NOFILE)[0]-64)//a.workers-2)//2))
        a.besnard_open_limit=min(a.open_limit,6)
        pending={}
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
                        pending[pool.submit(process_tile,a,tid,plan[xy])]=tid
                    if not pending:
                        break
                    done,_=wait(pending,timeout=45,return_when=FIRST_COMPLETED)
                    if not done:
                        log('[BUSY]',len(pending),'tiles active;',len(records),'/',len(plan),'complete')
                    for job in done:
                        tid=pending.pop(job)
                        rec=job.result()
                        records[tid]=rec
                        log('[TILE]',len(records),'/',len(plan),tid,
                            'valid=',rec['counts']['valid'],
                            'Hansen=',rec['counts']['from_hansen'],
                            'Besnard300=',rec['counts']['from_besnard_300'],
                            'model=',rec['counts']['from_model'])
                        if len(records)==1 or len(records)%10==0:
                            reports(a,plan,records,False)
            finally:
                reports(a,plan,records,False)
    if len(records)!=len(plan):
        log('[PAUSED]',len(records),'/',len(plan),'- rerun same command to continue')
        return
    # Keep Stage1 fixed during Stage2: a mismatch means the source was changed.
    for path,stamp in config['stage1_stamps']:
        require(tuple(file_stamp(Path(path)))==tuple(stamp),'Stage1 raster changed while Stage2 ran: '+path)
    for filename,stamp,*_ in config['model_manifest']:
        require(tuple(file_stamp(Path(filename)))==tuple(stamp),'XGBoost raster changed during Stage2: '+filename)
    for filename,stamp,*_ in config['besnard_manifest']:
        require(tuple(file_stamp(Path(filename)))==tuple(stamp),'Besnard raster changed during Stage2: '+filename)
    write_vrt(a,records)
    summary=reports(a,plan,records,True)
    marker=replacement_marker(a)
    if marker.exists():
        require(load_json(marker).get('target_run')==a.sig,
                'Stage2 replacement marker differs from this run')
        marker.unlink()
        log('[REPLACE] All previous final TIFFs replaced and VRT rebuilt')
    log('[COMPLETE]',summary['tiles_finished'],'/',summary['tiles_planned'],
        '| valid=',summary['valid'],'Hansen=',summary['from_hansen'],
        'Besnard300=',summary['from_besnard_300'],'model=',summary['from_model'])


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
    # SAME LOCK NAME as the previous one-stage fusion to avoid live overwrites.
    with (a.state/'fusion.lock').open('a+b') as fp:
        try:
            fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Old one-stage or other Stage2 fusion is still using this output') from exc
        with rio.Env(GDAL_CACHEMAX=a.cache_mib*1024**2,GDAL_NUM_THREADS='1'):
            execute(a)


if __name__=='__main__':
    try:
        main()
    except (KeyboardInterrupt,InterruptedError):
        log('[STOP] Completed final tiles are retained for resuming')
        sys.exit(130)
    except Exception as exc:
        log('[ERROR]',type(exc).__name__,exc)
        raise
