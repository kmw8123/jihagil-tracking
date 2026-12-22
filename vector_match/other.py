"""Disjoint pairs from five older public training partitions. No 2016 walks."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from field16 import magnetic, survey
from match_guard import sources, train
from signal_match import extract
from signal_sequence import prepare
from uah_trial import odometry
from . import build, sensors, arc, stamps, HERE
from .sensors import LOCAL, sv

YEARS=sources.YEARS


def source():
    return build.version() | stamps('other.py ../match_guard/sources.py ../match_guard/train.py '
        '../signal_sequence/prepare.py ../signal_match/extract.py ../uah_trial/odometry.py '
        '../corridor_bank/crossfit.py')


def row(blob,w,origin):
    raw=b'\n'.join(sources.SENSOR.findall(blob))
    t,y=w['t'],w['mark']
    np.testing.assert_array_equal(y,sources.parse(b'\n'.join(sources.MARK.findall(blob)))['POSI'])
    try:
        imu=odometry.motion(raw,t,w['v'])
        field=magnetic.channels(raw,t)
    except ValueError:
        raw,skipped=sources._valid_rows(raw)
        if not skipped:
            raise
        imu=odometry.motion(raw,t,w['v'])
        field=magnetic.channels(raw,t)
    turn=imu['turn']
    h=sensors.read(raw,t,turn)
    phase=np.exp(1j*(np.cumsum(turn)-.5*turn))
    distance=abs(imu['v']).clip(max=1.5)
    rel=distance*phase
    z,f,q=survey.align(t,y,origin,rel)
    # No building heading or query truth to set an absolute bearing.
    v=imu['v']*phase.conjugate()
    c=np.cumsum(v)
    step=rel*arc.unit(c-np.r_[np.zeros(min(48,len(c))),c[:-48]])
    bank=defaultdict(list)
    for level in np.unique(f[q>0]):
        mask=q*(f==level)
        data=(dict(field=field),h,z,np.zeros(len(f)),mask,rel)
        for _,item in arc.survey_blocks(data,0):
            bank[level].append(item[1:])
    a=np.where(q>0.,f,-999.)
    return (a,field[:,0],h,step),dict(bank),z,q>.30


def path(year):
    if year not in YEARS:
        raise ValueError('Unknown partition')
    return LOCAL/f'pairs-{year}.npz'


def year_pairs(year):
    rows=prepare.train(year,prepare.ready())
    origin=rows[0]['mark'][0,1:3]
    data={i:row(blob,rows[i],origin) for i,blob in extract.records(year,'train')}
    if len(data)!=sources.N[year]:
        raise ValueError('Missing training data')
    xp,dp=[],[]
    used=[]
    for group,(queries,ref) in enumerate(train.blocks([r['mark'] for r in rows])):
        if set(queries)&set(ref):
            raise ValueError('Overlapping survey groups')
        # Limit index size, using a seed independent of query measurements.
        sub=np.random.default_rng(451+group).permutation(ref)[:12]
        parts=defaultdict(list)
        for i in sub:
            for f,entries in data[i][1].items():
                parts[f].extend((i,*entry) for entry in entries)
        bank={f:arc.pack(v) for f,v in parts.items()}
        for i in queries:
            sensor,_,truth,mask=data[i]
            z,x=build.run(bank,sensor,True)
            ok=(x[:,:,0]>0)&mask[:,None]
            if ok.any():
                xp.append(x[ok])
                dp.append(abs(z-truth[:,None])[ok])
                used.append(i)
    x,d=np.vstack(xp),np.concatenate(dp)
    if not np.isfinite(d).all() or not np.isfinite(x).all() or len(set(used))!=len(used):
        raise ValueError('Invalid year')
    p=path(year)
    np.savez(p,x=x,d=d)
    print(year,len(used),len(d),int((d<=5.).sum()),flush=True)
    return dict(logs=len(data),used=len(used),rows=len(d),close=int((d<=5.).sum()),
                sha=sv.train.digest(p))


def load(year):
    meta=sv.train.jsonfile(HERE/'other.json')
    if source()!=meta['source'] or sv.train.digest(path(year))!=meta['years'][year]['sha']:
        raise ValueError('Rebuild transfer data')
    with np.load(path(year),allow_pickle=False) as f:
        return f['x'],f['d']


if __name__=='__main__':
    src=source()
    with ProcessPoolExecutor(max_workers=3) as pool:
        years=dict(zip(YEARS,pool.map(year_pairs,YEARS),strict=True))
    if src!=source():
        raise ValueError('Changed during extraction')
    sv.train.dump(HERE/'other.json',dict(source=src,years=years))
