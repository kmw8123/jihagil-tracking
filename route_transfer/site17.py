"""IPIN 2017 train surveys and blind development inputs. No evaluation reader."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import re

import numpy as np
from threadpoolctl import threadpool_limits

from heldout_sources import ipin2017 as release
from transfer17.run import geometry,field,segments,encode,channels,variants,xy
from transfer17.combined import predict
from heading_drift.stable import stable
from accel_only.model import speed
from magnetic_backup.sensors import observations,parse as fallback
from signal_match.extract import parse as extra
from signal_match.features import magnetic
from slot_signal.extract import packets,compress

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.getenv('LOCALAPPDATA',Path.home()/'.cache'))/'Jihagil'/'route-transfer17-01'
SITES=tuple(release.COUNTS['train'])
COMMON={'t','v','mag','valid','f','time','age','db','source','kind','origin','start','gyro'}
TRAIN=COMMON|{'mark','z'}
QUERY=COMMON|{'s','selected'}


def digest(path):
    data=path.read_bytes()
    if path.suffix in ('.py','.json'):
        data=data.replace(b'\r\n',b'\n')
    return hashlib.sha256(data).hexdigest()


def version():
    names=('route_transfer/site17.py heldout_sources/ipin2017.py heldout_sources/ipin2018.py '
           'tracking/source.py tracking/train.py tracking/filter.py tracking/motion.py tracking/attitude.py '
           'transfer17/run.py transfer17/combined.py transfer17/jumps.py heading_drift/stable.py '
           'heading_drift/model.py heading_drift/arbiter.py heading_drift/rank.npz '
           'corridor_axis/soft.py corridor_axis/map.py multifloor_heading/track.py step_vector/run.py '
           'paired/bridge.py compass/velocity.npz models/ipin2025/speed.npz recovery/guard.py '
           'floorflow/model.py floorflow/v3.py floorflow/teacher_v3.json floorflow/decision_v3.json '
           'floorflow/trees.json floors/model.py floors/linear_2022.json '
           'magnetic_backup/sensors.py magnetic_backup/run.py magnetic_backup/export.py '
           'magnetic_backup/field.npz magnetic_backup/field_rss.npz accel_only/model.py '
           'accel_only/weights.json slot_signal/extract.py signal_match/features.py signal_match/extract.py')
    return {key:digest(ROOT/key) for key in names.split()}


def codes(site,part):
    if site not in SITES or part not in ('train','validation'):
        raise ValueError('Only known development walks')
    all_names=(f'{part}-{i:03}' for i in range(sum(release.COUNTS[part].values())))
    return tuple(code for code in all_names if release.building_of(code)==site)


def file(site,code):
    if (code not in codes(site,code.partition('-')[0]) or
            OUT.resolve().is_relative_to(ROOT) or not (OUT/site).resolve().is_relative_to(OUT.resolve())):
        raise ValueError('Private development path required')
    return OUT/site/(code+'.npz')


def scrub(blob):
    # The release records start first. Remove subsequent POSI lines before
    # sending any validation stream to any parser, including fallback models.
    match=re.search(rb'^POSI;[^\r\n]*',blob,re.M)
    if not match:
        raise ValueError('No explicit starting point')
    return blob[:match.end()]+re.sub(rb'^POSI;[^\r\n]*',b'',blob[match.end():],flags=re.M)


def stream(archive,site,part):
    names=codes(site,part)
    members=release.split_members(archive.namelist())[part]
    for code in names:
        path=members[int(code.split('-')[1])]
        if not path.startswith(release.BASE+release.FOLDERS[part]+'logfile_'+site+'_'):
            raise ValueError('Release ordering changed')
        blob=archive.read(path)
        yield code,blob if part=='train' else scrub(blob)


def labels(y,t,origin):
    # Training landmarks use the very last tick available by their timestamps.
    # No floor assigned within a landing interval of unknown transition time.
    k=t.searchsorted(y[:,0],side='right')-1
    if (len(y)<2 or k[0]!=-1 or np.any(np.diff(k)<=0) or
            np.any(y[1:,0]-t[k[1:]]>.501) or not np.isfinite(y).all()):
        raise ValueError('Invalid, stale or duplicate training cursor')
    f=np.full(len(t),np.nan)
    for j in range(1,len(y)):
        first=k[j-1]+1 if y[j,3]==y[j-1,3] else k[j]
        f[first:k[j]+1]=y[j,3]
    p=xy(y,origin)
    return dict(mark=y,z=p[:,0]+1j*p[:,1],f=f)


def motion(x,init,geo,aux):
    if aux is None:
        raw={k:x[k] for k in ('ACCE','GYRO','PRES','GNSS')}
        o=encode(raw,init[0])
        d=channels(raw,o,init,geo,x['AHRS'])
        q=variants(o,d,x['AHRS'])[0]['direct']
        return d['t'],.5*q['old']*q['gyro']*np.exp(1j*np.angle(q['az']))
    acc=x['ACCE']
    t=init[0]+.5*np.arange(1,int((acc[-1,0]-init[0])*2)+1)
    hd,_,_,_,good=observations(acc,*aux,t)
    vel,ok=speed(acc,t)
    return t,.5*hd*np.where(good&ok,vel,0.)


def receiver(blob,index,training,init):
    aux=extra(blob,'2018')  # MAGN and Wi-Fi column layouts match the 2018 edition.
    raw,_=packets(blob,index,training)
    r=compress(raw[raw[:,4]==0],aux['MAGN'])
    if not training:
        # Same sparse-receiver schedule as walking_signal.radio.withhold,
        # including callbacks from slots not present in the training dictionary.
        keep=[]
        for stamp in np.unique(aux['WIFI'][:,0]):
            if stamp>init[0] and (not keep or stamp-keep[-1]>=30.):
                keep.append(stamp)
        r['selected']=np.isin(r['time'],keep)
    return r,aux['MAGN']


def build(blob,training,index,g,links,axis):
    x=release.parse(blob)
    y=x.pop('POSI')
    if not training and len(y)!=1:
        raise ValueError('Expected only the launch point')
    init=y[0].copy()
    gyro=bool(len(x['GYRO']))
    aux=None if gyro else fallback(blob)
    t,v=motion(x,init,g,aux)
    radio,m=receiver(blob,index,training,init)
    mag,valid=magnetic(t,x['ACCE'],m)
    out=dict(t=t,v=v,start=init,origin=g['origin'],gyro=np.asarray(gyro),
             mag=mag[:,:3].astype('f4'),valid=valid,**radio)
    if training:
        out.update(labels(y,t,g['origin']))
    else:
        actual,s=predict(gyro,x,init,g,links,axis,aux)
        np.testing.assert_array_equal(actual,t)
        if not gyro:
            # Bound source switches without filling any intervals lacking a fix.
            ref=complex(*xy(init[None],g['origin'])[0])
            s=stable(s,t,init[0],ref)
        out.update(s=s,f=s[:,2])
    validate(out,training)
    return out


def validate(row,training):
    if set(row)!=(TRAIN if training else QUERY):
        raise ValueError('Unexpected input keys')
    t=row['t']
    n=len(t)
    clock=row['start'][0]+.5*np.arange(1,n+1)
    if (not n or not np.allclose(t,clock,rtol=0,atol=1.e-7) or row['v'].shape!=(n,) or
            row['mag'].shape!=(n,3) or row['valid'].shape!=(n,) or row['f'].shape!=(n,)
            or not np.isfinite(row['v']).all() or not np.isfinite(row['mag']).all() or
            (np.diff(row['time'])<0).any() or (row['kind']!=0).any()):
        raise ValueError('Invalid receiver or inertial inputs')
    if not training:
        s=row['s']
        if (s.shape!=(n,3) or not np.array_equal(s[:,2],row['f'],equal_nan=True) or
                (np.linalg.norm(np.diff(s[:,:2],axis=0),axis=1)>1.50001).any()):
            raise ValueError('Invalid prior or floor alignment')


def prepare_site(archive,site,files):
    # Only training labels are used for geometry and reference dictionary.
    refs=[]
    for _,blob in stream(archive,site,'train'):
        y=release.parse(blob)
        refs.append((y['POSI'],y['PRES']))
    g,links,_=geometry(refs)
    axis=field(g,segments([y for y,_ in refs],g['origin']))
    result={}
    index={}
    for part in ('train','validation'):
        training=part=='train'
        before=len(index)
        counts=Counter()
        for code,blob in stream(archive,site,part):
            row=build(blob,training,index,g,links,axis)
            path=file(site,code)
            path.parent.mkdir(exist_ok=True,parents=True)
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as h:
                np.savez_compressed(h,**row)
            tmp.replace(path)
            files[path.name]=digest(path)
            counts.update(walks=1,ticks=len(row['t']),magnetic=int(row['valid'].sum()),
                          wifi=len(row['time']),gyro=int(row['gyro']))
            if training:
                counts.update(markers=len(row['mark'])-1)
            else:
                counts.update(missing=int((~np.isfinite(row['s']).all(1)).sum()))
        if not training and len(index)!=before:
            raise ValueError('Validation contaminated the training dictionary')
        result[part]=dict(counts)
        print(site,part,dict(counts),flush=True)
    return result


def ready():
    data=json.loads((OUT/'manifest.json').read_text('utf8'))
    names={file(site,c).name for site in SITES for part in ('train','validation') for c in codes(site,part)}
    if (data['code']!=version() or data['archive']!=release.SHA256 or set(data['files'])!=names or
            len(names)!=34):
        raise ValueError('Missing or incompatible development inputs')
    return data


def load(site,code,manifest):
    path=file(site,code)
    if digest(path)!=manifest['files'][path.name]:
        raise ValueError('Private measurement changed')
    with np.load(path,allow_pickle=False) as f:
        row=dict(f)
    validate(row,code.startswith('train-'))
    return row


def training(site,manifest):
    return [load(site,c,manifest) for c in codes(site,'train')]


def validation(site,manifest):
    for code in codes(site,'validation'):
        yield code,load(site,code,manifest)


def main():
    sig=version()
    files={}
    with release.archive() as archive:
        summary={site:prepare_site(archive,site,files) for site in SITES}
    if sig!=version() or len(files)!=34:
        raise ValueError('Source or partition changed during build')
    report=dict(archive=release.SHA256,code=sig,files=files,counts=summary)
    temp=OUT/'manifest.part'
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    temp.replace(OUT/'manifest.json')
    ready()


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
