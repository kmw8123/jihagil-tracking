"""Replay real station scans through the one-observation interface without retaining the inputs."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .importer import ROOT, PREFIX, PATTERN, loads
from .snapshot import SnapshotLocator
from .model import Signals,predict
from .split import partition
from .transfer_train import hashfile


def clean(row):
    power={}
    for ap in row.get('WIFI_RSSI_AP') or ():
        name=str(ap.get('BSSID') or '').lower().strip()
        val=ap.get('RSSI')
        if name and val is not None and -120<=val<0:
            power[name]=max(power.get(name,-120),val)
    mag=row.get('GEOMAG') or {}
    xyz=[mag[k] for k in 'XYZ'] if all(mag.get(k) is not None for k in 'XYZ') else None
    distances={}
    for ap in row.get('WIFI_RTT_AP') or ():
        rt=ap.get('RTT') or {}
        mm=rt.get('DISTANCE_MM')
        sd=rt.get('DISTANCE_STDDEV_MM')
        if mm and 0<mm<=100000 and sd is not None and sd>=0:
            distances[ap.get('BSSID')]=(mm/1000.,sd/1000.)
    return power,xyz,distances


def raw_rows(site,d,ids):
    # Only complete points are used for this interface test, never to filter a scored test.
    # The first 200 rows per point in the cache come from TL. The next 25 come from VL.
    pid=d['pid']
    order=np.argsort(pid,kind='stable')
    ordinal=np.empty(len(pid),int)
    counts=np.bincount(pid)
    ordinal[order]=np.arange(len(pid))-np.repeat(np.cumsum(counts)-counts,counts)
    archives={}
    try:
        for tag in ['TL','VL']:
            z=ZipFile(ROOT/f'{site}-{tag}.zip')
            member={}
            for key in z.namelist():
                m=PATTERN.fullmatch(Path(key).name)
                if m and m[1].upper() in PREFIX[site]:
                    member[(PREFIX[site].index(m[1].upper()),int(m[2]),int(m[3]))]=key
            archives[tag]=(z,member)
        for i in ids:
            p=pid[i]
            if counts[p]!=225:
                raise ValueError('Ambiguous source index')
            train=ordinal[i]<200
            f,member=archives['TL' if train else 'VL']
            point=loads(f.read(member[tuple(d['points'][p])]))
            row=point['DATA'][ordinal[i]-(0 if train else 200)]
            if int(row['DATETIME'][:8])!=d['day'][i]:
                raise ValueError('Observation timing changed')
            yield clean(row)
    finally:
        for z,_ in archives.values():
            z.close()


def coverage(d,train,query):
    regions=d['points'][d['pid'],0]
    seen=np.isin(regions[query],regions[train])
    return dict(zones=len(np.unique(regions[query])),outside_train_zones=int((~seen).sum()),
                without_wifi=int((np.diff(d['rss_ptr'])[query]==0).sum()))


def check(site):
    d=dict(np.load(ROOT/f'{site}.npz',allow_pickle=False))
    s=Signals.read(d)
    tr,va,te,split=partition(d,'day')
    model_file=ROOT/f'{site}-day.joblib'
    outcome=json.loads((ROOT/f'{site}-day.json').read_text('utf8'))
    if split!=outcome['split'] or outcome['weights_sha256']!=hashfile(model_file):
        raise ValueError('Changed dataset or weights')
    obj=SnapshotLocator(joblib.load(model_file))
    if obj.locate({}) is not None:
        raise ValueError('Unobserved location was inferred')
    counts=np.bincount(d['pid'])
    available=te[counts[d['pid'][te]]==225]
    chosen=available[np.linspace(0,len(available)-1,96,dtype=int)]
    target=predict(obj.model,obj.atlas,s.take(chosen))[obj.chosen]
    matched=0
    missing=0
    worst=0.
    for raw,ref in zip(raw_rows(site,d,chosen),target,strict=True):
        loc=obj.locate(*raw)
        if loc is None:
            if np.isfinite(ref).any():
                raise ValueError('Lost the reference estimate')
            missing+=1
        else:
            if loc['floor'] is not None or loc['zone_index']!=ref[0]:
                raise ValueError('Different region or a fabricated floor')
            delta=np.linalg.norm(np.array(loc['grid_xy'])-ref[1:])
            if not np.isfinite(delta) or delta>1.e-4:
                raise ValueError('Interface drift')
            worst=max(worst,float(delta))
        matched+=1
    result=dict(replayed=matched,missing=missing,max_error_grid=worst,
                model=hashfile(model_file),script=hashfile(Path(__file__)))
    print(site,result)
    (ROOT/f'{site}-interface.json').write_text(json.dumps(result,indent=2),'utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('site',choices=['gangnam','ddp'])
    with threadpool_limits(limits=1):
        check(parser.parse_args().site)
