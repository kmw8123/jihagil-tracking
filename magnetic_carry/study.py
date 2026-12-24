"""Sensor-only comparison. No location, optical trajectory, downloads or test loader."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from tracking.motion import at

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source():
    files = {
        'plan': HERE/'PLAN.md', 'study': HERE/'study.py',
        'observation': ROOT/'signal_match/features.py', 'sampling': ROOT/'tracking/motion.py',
        'oxford_selection': ROOT/'axis_carry/study.py', 'oxford_catalog': ROOT/'run_motion/source.py',
        'cached_reader': ROOT/'carry_field/study.py', 'wu_selection': ROOT/'carry/fetch.py',
        'previous_counts': ROOT/'carry_field/results.json',
        'tyrex_selection': ROOT/'carry_evidence/running.py',
        'tyrex_manifest': ROOT/'carry_evidence/manifest.json'
    }
    return {name:sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for name,path in files.items()}


def length(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x/np.maximum(1.e-6, length(x)[..., None])


def angle(a,b):
    return np.degrees(np.arctan2(length(np.cross(a,b)), (a*b).sum(-1)))


def projection(field, axis, keep):
    size = length(field)
    vert = (field*axis).sum(-1)
    hor = np.sqrt(np.maximum(0., size**2-vert**2))
    features = np.stack((size,vert,hor), axis=-1).clip(-150.,150.)
    return (features*keep[...,None]).sum(1)/np.maximum(1,keep.sum(1)[:,None])


def observe(t, acc, mag=None, gravity=None):
    """All streams are aligned by the supplier, one observation per source row."""
    require(t.ndim == 1 and len(t) and t[0]==0 and np.isfinite(t).all() and
            (np.diff(t)>=0).all() and acc is not None, 'Invalid time base')
    for channel in (acc,mag,gravity):
        if channel is not None:
            require(channel.shape == (len(t),3) and np.isfinite(channel).all(),'Bad sensor input')
    require(gravity is None or mag is not None,'Reference requires field')
    ticks = np.arange(1, int(t[-1]*2)+1)*.5
    times = ticks[:,None]-np.arange(9,-1,-1)/20.
    a,paired = at(np.c_[t,acc],times,.20)
    if mag is not None:
        field,present = at(np.c_[t,mag],times,.25)
        paired = paired & present
    use = a*paired[...,None]
    g = use.sum(1)
    out = {'axis_ok': (paired.sum(1)>=5)&(length(g)>25)}
    first,second = use[:,:5].sum(1),use[:,5:].sum(1)
    steady = ((paired[:,:5].sum(1)>=3)&(paired[:,5:].sum(1)>=3)
              &(length(first)>1.e-6)&(length(second)>1.e-6))
    out['swing'] = np.where(steady, angle(first,second), np.nan)
    if mag is None:
        return out
    size = length(field)
    ok = paired & (size>3) & (size<300)
    ready = (ok.sum(1)>=5)&(length(g)>25)
    values = projection(field,unit(g)[:,None,:],ok)
    out.update(ready=ready, values=np.where(ready[:,None],values,0.),
               coverage=paired.sum(1),valid=ok.sum(1),
               constant=(ok.all(1)&(np.diff(field,axis=1)==0).all((1,2))),
               clipped=((size>150)&ok).any(1))
    if gravity is None:
        return out

    # A reference estimate from the same handset. It shares sensors with acc.
    ref,got = at(np.c_[t,gravity],times,.20)
    ref_sum = (ref*paired[...,None]).sum(1)
    compare = (ready & (length(ref_sum)>1.e-6)
               & (~paired | (got & (length(ref)>1.e-6))).all(1))
    whole = projection(field,unit(ref_sum)[:,None,:],ok)
    moving = projection(field,unit(ref),ok)
    np.testing.assert_array_equal(values[:,0],moving[:,0])
    out.update(available=compare, tilt=angle(g,ref_sum),
               fixed=np.abs(values[:,1:]-whole[:,1:]),
               moving=np.abs(values[:,1:]-moving[:,1:]))
    return out


def checked(t,acc,mag=None,gravity=None):
    out = observe(t,acc,mag,gravity)
    n = len(out['axis_ok'])
    require(n>=2,'Short stream')
    if mag is not None:
        from signal_match.features import magnetic
        # Duplicate the timestamp only for the nominal acquisition-time column.
        y,mask = magnetic(np.arange(1,n+1)*.5,np.c_[t,acc],np.c_[t,t,mag])
        np.testing.assert_array_equal(out['ready'],mask)
        np.testing.assert_allclose(out['values'],y[:,:3],atol=1.e-7,rtol=0.)
    cut = t.searchsorted((n//2)*.5,side='right')
    early = observe(*(v[:cut] if v is not None else None for v in (t,acc,mag,gravity)))
    for k,x in early.items():
        np.testing.assert_array_equal(out[k][:len(x)],x)
    return out


def runs():
    # Only allow lists and local readers from already completed carry diagnostics.
    from axis_carry import study as prior
    from carry import fetch as wu
    import pandas as pd
    reader = prior.OxfordCache()
    names = {'handheld':'hand_walking','running':'hand_running','pocket':'pocket_walking'}
    try:
        for mode,key in names.items():
            for imu,_ in prior.permitted(reader,mode):
                x = np.loadtxt(BytesIO(reader.read(imu)),delimiter=',',usecols=range(7,16))
                g,user,b = np.split(x,3,axis=1)
                require((np.abs(length(g)-1)<.001).all(),'Unexpected gravity channel')
                yield 'OxIOD',key,(np.arange(len(x))/100.,-9.80665*(g+user),b,-g)
    finally:
        reader.zip.close()
    require(wu.ARCHIVE.stat().st_size==wu.SIZE,'Unexpected WU archive')
    fields = ['timestamp']+[f'phone_{axis}_{kind}' for kind in ('accel','mag') for axis in 'xyz']
    with ZipFile(wu.ARCHIVE) as z:
        for _,name in wu.select(z,'val'):
            _,subject,place,pace,*_ = name.split('/')
            if place!='hand_hold' and not place.endswith('_pocket'):
                continue
            require(int(subject[7:]) in (9,10) and pace in ('normal','slow','fast'),
                    'Unexpected WU group')
            key = ('hand' if place=='hand_hold' else 'pocket')+'_'+pace
            with z.open(name) as fd:
                x = pd.read_csv(fd,usecols=fields,engine='c')[fields].to_numpy(float)
            yield 'WU',key,((x[:,0]-x[0,0])/1000.,x[:,1:4],x[:,4:7])
    for i in range(4):
        x = np.loadtxt(prior.local_only(i,'accelerometer.txt'))
        yield 'Tyrex',prior.ref.MODES[i%2]+'_running',(x[:,0]-x[0,0],x[:,1:4])


def stats(x):
    if not len(x):
        return None
    require(np.isfinite(x).all(),'Invalid comparisons')
    return {k:round(float(v),4) for k,v in (
        ('mean',x.mean()),('median',np.median(x)),('p90',np.percentile(x,90)))}


def summarize(rows):
    r = {k:np.concatenate([x[k] for x in rows]) for k in rows[0]}
    n = len(r['axis_ok'])
    axis = r['axis_ok']
    valid = r.get('ready',axis)
    swing = r['swing']
    paired = valid & np.isfinite(swing)
    large = paired & (swing>15)
    result = dict(records=len(rows),windows=n,axis=int(axis.sum()),split=int(paired.sum()),
                  swing_deg=stats(swing[paired]),over15=int(large.sum()),field=None)
    if 'ready' not in r:
        return result
    result['field'] = dict(ready=int(valid.sum()),paired_samples=int(r['coverage'].sum()),
        accepted_samples=int(r['valid'].sum()),constant=int((valid&r['constant']).sum()),
        clipped=int((valid&r['clipped']).sum()),magnitude=stats(r['values'][valid,0]))
    if 'available' in r:
        ref = r['available']
        compare = dict(n=int(ref.sum()),axis_deg=stats(r['tilt'][ref]))
        for key in ('fixed','moving'):
            compare[key] = dict(vertical=stats(r[key][ref,0]),horizontal=stats(r[key][ref,1]))
        for tag,mask in [('small',ref&paired&~large),('large',ref&large)]:
            compare[tag] = dict(n=int(mask.sum()),vertical=stats(r['moving'][mask,0]),
                                horizontal=stats(r['moving'][mask,1]))
        result['reference'] = compare
    return result


def verify(report):
    require(report['source']==source(),'Changed source')
    previous = json.loads((ROOT/'carry_field/results.json').read_text('utf8'))
    groups = report['groups']
    require(set(groups)=={'WU','OxIOD','Tyrex'},'Unknown collection')
    for key in ('WU','OxIOD'):
        old = previous[key]['scores']
        names = {k for k in old if '_' in k}
        require(names==set(groups[key]),'Condition mismatch')
        for name,r in groups[key].items():
            require((r['records'],r['windows'])==(old[name]['logs'],old[name]['ticks']),
                    'Different development coverage')
            sensor = r['field']
            require(0<=sensor['ready']<=r['axis']<=r['windows'] and
                    0<=sensor['accepted_samples']<=sensor['paired_samples']<=10*r['windows'],
                    'Availability mismatch')
            if key=='OxIOD':
                c = r['reference']
                require(c['small']['n']+c['large']['n']<=c['n']<=sensor['ready']
                        and c['large']['n']<=r['over15'],'Comparison mismatch')
    require(set(groups['Tyrex'])=={'hand_running','pocket_running'} and all(
        r['records']==2 and r['field'] is None for r in groups['Tyrex'].values()),
        'Tyrex acceleration only')
    for part in groups.values():
        for r in part.values():
            require(0<=r['over15']<=r['split']<=r['axis']<=r['windows'],'Axis count')


def main():
    before = source()
    seen = set()
    grouped = defaultdict(lambda:defaultdict(list))
    for key,mode,channels in runs():
        fingerprint = sha256(np.column_stack(channels[1:]).astype('<f4').tobytes()).digest()
        require(fingerprint not in seen,'Repeated sensor input')
        seen.add(fingerprint)
        grouped[key][mode].append(checked(*channels))
        if len(seen)%5==0:
            print('Completed',len(seen),flush=True)
    result = {ds:{k:summarize(rows) for k,rows in bucket.items()} for ds,bucket in grouped.items()}
    report = dict(source=before,groups=result)
    verify(report)
    target = HERE/'aggregate.json'
    if target.is_file():
        require(report==json.loads(target.read_text('utf8')),'Changed aggregate')
    else:
        with target.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=1,allow_nan=False)
            f.write('\n')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
