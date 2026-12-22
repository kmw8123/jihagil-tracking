"""Check portable IMU clocks and prespecified distance models on actual device recordings."""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import urllib.request
import zipfile
import zlib

import numpy as np

from carry_distance import history, model

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get('JIHAGIL_DATA', HERE.parents[1]/'station-guide/research/tracking-95-cache'))
DATA = BASE/'external-new'
SHA = '003288566dca3bd8f2f882c11efecdcf47c5ea8d'
ACCORD = 'https://huggingface.co/datasets/BE2R/accord-phone-rig/resolve/'+SHA+'/'
ZEN = 'https://zenodo.org/records/20594004/files/'
PHONES = ('android','iphone')
WALKS = ('vio01','vio02')
SEGMENTS = {
    'earend': ('Exported',126417659,126217659,126417658),
    'ear-0.bin': ('Exported',126417659,0,500000),
    'rawend': ('Raw',6007034714,6006034714,6007034713),
    'ear-5974706514.bin': ('Raw',6007034714,5974706514,5975922843),
    'ear-6002292245.bin': ('Raw',6007034714,6002292245,6007034713),
}


def collect():
    if DATA.resolve().is_relative_to(HERE.parent):
        raise ValueError('External cache required')
    limits = json.loads((HERE/'manifest.json').read_text('utf8'))
    for name, (length,checksum) in limits.items():
        dest = DATA/name
        if not dest.resolve().is_relative_to(DATA.resolve()):
            raise ValueError('Unsafe path')
        if not dest.exists():
            if name in SEGMENTS:
                key,size,lo,hi = SEGMENTS[name]
                req = urllib.request.Request(ZEN+key+'%20data.zip?download=1',
                                             headers={'Range':f'bytes={lo}-{hi}'})
            else:
                req = urllib.request.Request(ACCORD+name.removeprefix('accord/'))
            with urllib.request.urlopen(req,timeout=45) as resp:
                if name in SEGMENTS and (resp.status!=206 or
                        resp.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{size}'):
                    raise ValueError('Partial response required')
                data=resp.read(length+1)
        else:
            data=dest.read_bytes()
        if len(data)!=length or hashlib.sha256(data).hexdigest()!=checksum:
            raise ValueError('Source mismatch: '+name)
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)


def estimates(imu):
    t=np.arange(1.,np.floor(imu[-1,0])+1.)
    if (not np.all(np.diff(imu[:,0])>0) or np.max(np.diff(imu[:,0]))>.08
        or not np.isfinite(imu).all()):raise ValueError('Invalid IMU')
    d=np.stack([model.distance(imu,t,k) for k in model.NAMES]+[history.distance(imu,t)],axis=1)
    return np.vstack([np.zeros(3),d.cumsum(0)])


def stats(v):
    if not len(v):return dict(n=0)
    e=np.array(v)
    return dict(n=len(v),mae_m=np.abs(e).mean(0).round(3).tolist(),
                bias_m=e.mean(0).round(3).tolist())


def score(r,cum):
    if not np.all(np.diff(r[:,0])>0):raise ValueError('Nonmonotonic reference')
    indices=np.floor(r[:,0]).astype(int)
    if np.any(indices<1) or np.any(indices>=len(cum)):raise ValueError('Reference outside IMU range')
    p=cum[indices]
    path=np.r_[0.,np.linalg.norm(np.diff(r[:,1:3],axis=0),axis=1).cumsum()]
    path3=np.r_[0.,np.linalg.norm(np.diff(r[:,1:4],axis=0),axis=1).cumsum()]
    delayed=cum[indices-1]
    elev3=[]
    elev_late=[]
    i=0
    all_rows=[]
    elevation=[]
    while i<len(r):
        j=np.searchsorted(r[:,0],r[i,0]+30.)
        if j>=len(r):break
        err=p[j]-p[i]-(path[j]-path[i])
        all_rows.append(err)
        if np.ptp(r[i:j+1,3])>=1.5:
            elevation.append(err)
            elev3.append(p[j]-p[i]-(path3[j]-path3[i]))
            elev_late.append(delayed[j]-delayed[i]-(path[j]-path[i]))
        i=j
    return dict(matched=len(r),elapsed_s=round(float(np.ptp(r[:,0])),3),
                z_span_m=round(float(np.ptp(r[:,3])),3),
                reference_xy_m=round(float(path[-1]),3),models_m=(p[-1]-p[0]).round(3).tolist(),
                blocks=stats(all_rows),blocks_z_span_ge_1_5m=stats(elevation),
                diagnostic_vertical_3d=stats(elev3),diagnostic_vertical_lag_1s=stats(elev_late))


def check(walk,device):
    folder=DATA/'accord'/walk
    x=np.loadtxt(folder/device/'mav0/imu0/data.csv',delimiter=',')
    meta=json.loads((folder/'sequence.json').read_text())
    if len(x)!=meta[device]['imu_samples']:raise ValueError('Truncated IMU')
    imu=np.c_[(x[:,0]-x[0,0])*1.e-9,x[:,4:7],x[:,1:4]]
    cum=estimates(imu)
    early=imu[imu[:,0]<=60.0]
    np.testing.assert_allclose(estimates(early),cum[:int(early[-1,0])+1],rtol=1e-5,atol=1e-4)
    r=np.loadtxt(folder/'reference'/f'trajectory_{device}.tum')
    if len(r)!=meta['reference']['nodes']:raise ValueError('Truncated reference')
    r[:,0]-=x[0,0]*1.e-9
    matched=r[(r[:,0]>=1.) & (r[:,0]<=imu[-1,0])]
    return dict(imu=len(imu),refs=len(r),max_imu_gap_ms=round(float(np.diff(imu[:,0]).max()*1e3),4),
                max_ref_gap_s=round(float(np.diff(r[:,0]).max()),4),**score(matched,cum))


def read_part(part,info):
    d=(DATA/part).read_bytes()
    off=info.header_offset+SEGMENTS['earend' if part=='ear-0.bin' else 'rawend'][2]-SEGMENTS[part][2]
    if off<0 or d[off:off+4]!=b'PK\x03\x04' or info.file_size>5_000_000:raise ValueError('Bad header')
    pos=off+30+sum(struct.unpack_from('<HH',d,off+26))
    stream=d[pos:pos+info.compress_size]
    v=zlib.decompress(stream,-15) if info.compress_type==zipfile.ZIP_DEFLATED else stream
    if len(v)!=info.file_size or zlib.crc32(v)!=info.CRC:raise ValueError('CRC error')
    return v


def pocket():
    out={}
    with zipfile.ZipFile(DATA/'earend') as e, zipfile.ZipFile(DATA/'rawend') as raw:
        for kind in ('circle','rectangular','straight'):
            def pick(z,prefix,suffix):
                one,=[f for f in z.infolist() if f.filename.startswith(prefix+kind+'_')
                      and f.filename.endswith('_01.'+suffix)]
                return one
            gi=pick(e,'Exported data/Ground-truth/','csv')
            mi=pick(raw,'Raw data/iPhone IMU data/','zip')
            t=np.loadtxt(io.BytesIO(read_part('ear-0.bin',gi)),delimiter=',',usecols=0)
            k='ear-5974706514.bin' if kind=='circle' else 'ear-6002292245.bin'
            with zipfile.ZipFile(io.BytesIO(read_part(k,mi))) as z:
                def xyz(key):
                    name,=[n for n in z.namelist() if n.split('/')[-1]==key+'.csv']
                    return np.loadtxt(io.BytesIO(z.read(name)),delimiter=',',skiprows=1)
                a=xyz('AccelerometerUncalibrated')
                g=xyz('Gyroscope')
            out[kind]=dict(imu=len(a),gyros=len(g),refs=len(t),unique=int(len(np.unique(t))),
                all_integer_seconds=bool(np.all(t==np.floor(t))),
                imu_starts_after_first_reference_s=round(float(a[0,0]*1.e-9-t[0]),3),
                median_acceleration_norm=round(float(np.median(np.linalg.norm(a[:,2:5],axis=1))),3))
    return out


if __name__=='__main__':
    collect()
    result={'accord':{w:{m:check(w,m) for m in PHONES} for w in WALKS},'pocket':pocket()}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result!=json.loads((HERE/'summary.json').read_text('utf8')):
        raise ValueError('Report changed')
