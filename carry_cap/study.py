"""Optical oracle for the step limit. Separately score a frozen IMU distance model."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .records import walks,require

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'aggregate.json'
WEIGHTS = HERE.parent/'models/ipin2025/speed.npz'
LIMIT = 1.5


def sources():
    keys = ('PLAN.md records.py study.py ../tests/test_carry_cap.py ../tracking/motion.py '
            '../radio_gate/model.py ../route_transfer/online.py ../axis_carry/study.py '
            '../carry_field/study.py ../carry/fetch.py ../run_motion/source.py '
            '../run_motion/lock.json ../carry_evidence/manifest.json ../carry_evidence/results.json '
            '../carry_evidence/running.py ../magnetic_carry/aggregate.json').split()
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in keys}


def follow(xy):
    """At each tick, aim at the true current location. No re-centering after a gap."""
    require(xy.ndim==2 and xy.shape[1]==2 and len(xy)>0 and
            (np.isfinite(xy).all(1)|np.isnan(xy).all(1)).all(),'Invalid reference grid')
    out = np.full(xy.shape,np.nan)
    last = None
    for i,target in enumerate(xy):
        if not np.isfinite(target[0]):
            continue
        if last is None:
            out[i] = target
        else:
            d = target-out[last]
            distance = np.hypot(*d)
            bound = LIMIT*(i-last)
            out[i] = target if distance<=bound+1.e-11 else out[last]+d*(bound/distance)
        last = i
    return out


def verify_display(xy,screen):
    # Delegate to the exact production-research screen update without a learned shift.
    from radio_gate.model import blend
    base = np.column_stack([xy,np.where(np.isfinite(xy[:,0]),0.,np.nan)])
    n = len(xy)
    data = dict(base=base,screen=base,begin=np.arange(n))
    expected = blend(data,np.zeros(n))
    np.testing.assert_allclose(screen,expected[:,:2],rtol=0,atol=1.e-10,equal_nan=True)
    mid = max(1,n//2)
    np.testing.assert_array_equal(screen[:mid],follow(xy[:mid]))


def estimate(acc,gyro,weights):
    # Position, carry tags, recording IDs, start and stop labels are unavailable here.
    from tracking.motion import encode,predict
    for stream in (acc,gyro):
        require(stream.ndim==2 and stream.shape[1]==4 and np.isfinite(stream).all()
                and (np.diff(stream[:,0])>=0).all(),'Bad IMU')
    raw = dict(ACCE=acc,GYRO=gyro,PRES=np.empty((0,2)))
    obs = encode(raw,0.)
    np.testing.assert_array_equal(obs['t'],np.arange(1,len(obs['t'])+1)*.5)
    values = predict(obs,weights)*.5
    require((values>=0.).all() and (values<=LIMIT).all(),'Unexpected IPIN output')
    return np.where(obs['valid'],values,np.nan)


def longest(x):
    runs = np.diff(np.r_[False,x,False].astype(int))
    return int(np.max(np.flatnonzero(runs==-1)-np.flatnonzero(runs==1),initial=0))


def distances(xy,eligible,flags,pred=None):
    n = len(xy)-1
    require(eligible.shape==flags.shape==(n,) and eligible.dtype==flags.dtype==bool,'Mask shape')
    screen = follow(xy)
    verify_display(xy,screen)
    valid = np.isfinite(xy).all(1)
    require(np.all(~eligible | (valid[1:] & valid[:-1])),'Missing chord endpoint')
    step = np.linalg.norm(np.diff(xy,axis=0),axis=1)
    lag = np.linalg.norm(screen-xy,axis=1)
    # First valid boundary is an initial condition, not a correct display update.
    keep = valid & (np.cumsum(valid)>1)
    over = eligible & (step>LIMIT)
    result = dict(ticks=n,step=step[eligible],flag=flags[eligible],longest=longest(over),
                  lag=lag[keep],paired_lag=lag[1:][eligible])
    if pred is not None:
        aligned = np.full(n,np.nan)
        k = min(len(pred),n)
        aligned[:k] = pred[:k]
        result['pred'] = aligned[eligible]
    return result


def summarize(rows):
    def cat(key):
        return np.concatenate([r[key] for r in rows])
    def scalar(x):
        return round(float(x),6)
    step,flag,lag,matched = map(cat,('step','flag','lag','paired_lag'))
    require(len(step)>0 and len(lag)>0 and len(matched)==len(step),'Empty mode')
    over = step>LIMIT
    total = sum(r['ticks'] for r in rows)
    result = dict(ticks=total,
        optical=dict(n=len(step),excluded=total-len(step),mean_m=scalar(step.mean()),
            p99_m=scalar(np.percentile(step,99)),max_m=scalar(step.max()),
            over=int(over.sum()),over_pct=scalar(100*over.mean()),
            longest_over=max(r['longest'] for r in rows),flagged=int(flag.sum()),
            over_flagged=int((over & flag).sum())),
        display=dict(n=len(lag),excluded=total-len(lag),mean_m=scalar(lag.mean()),
            max_m=scalar(lag.max()),lag_ticks=int((lag>1.e-10).sum()),
            outside_3m=int((lag>3.).sum()),outside_5m=int((lag>5.).sum()),
            paired_outside_3m=int((matched>3.).sum()),paired_outside_5m=int((matched>5.).sum())))
    if 'pred' in rows[0]:
        u = cat('pred')
        ok = np.isfinite(u)
        require(ok.any(),'IMU unavailable')
        def comparison(select):
            y,p = step[select],u[select]
            if not len(y):
                return dict(n=0)
            return dict(n=len(y),mean_optical_m=scalar(y.mean()),mean_pred_m=scalar(p.mean()),
                        bias_m=scalar((p-y).mean()),mae_m=scalar(np.abs(p-y).mean()),
                        over=int((p>LIMIT).sum()))
        result['imu'] = dict(missing=int((~ok).sum()),paired=comparison(ok),
                             optical_over=comparison(ok & over))
    return result


class Unique:
    def __init__(self):
        self.imu = set()
        self.optical = set()

    def add(self,w):
        # In-memory duplicate screens only. Do not persist identifiers or track hashes.
        def fingerprint(*arrays):
            h = sha256()
            for x in arrays:
                h.update(np.asarray(x.shape,dtype='<i8').tobytes())
                h.update(x.astype('<f4').tobytes())
            return h.digest()
        a,b = fingerprint(w.acc[:,1:],w.gyro[:,1:]),fingerprint(w.xy)
        require(a not in self.imu and b not in self.optical,'Repeated sensor or optical record')
        self.imu.add(a)
        self.optical.add(b)


def compute():
    before = sources()
    expected = json.loads((HERE.parent/'run_motion/lock.json').read_text('utf8'))
    digest = sha256(WEIGHTS.read_bytes()).hexdigest()
    require(digest==expected['../models/ipin2025/speed.npz'],'Speed model changed')
    with np.load(WEIGHTS,allow_pickle=False) as model:
        weights = dict(model)
    seen = Unique()
    parts = defaultdict(lambda:defaultdict(list))
    people = defaultdict(set)
    for w in walks():
        seen.add(w)
        people[w.dataset].add(w.person)
        pred = estimate(w.acc,w.gyro,weights)
        end = len(pred)*.25
        early = estimate(w.acc[w.acc[:,0]<=end],w.gyro[w.gyro[:,0]<=end],weights)
        np.testing.assert_allclose(pred[:len(early)],early,atol=1.e-8,rtol=0.,equal_nan=True)
        primary = distances(*w.grid(),pred)
        offset = distances(*w.grid(.25))
        parts[w.dataset][w.mode].append((w.person,primary,offset))
    groups = {}
    for ds,modes in parts.items():
        items = {}
        for mode,rows in modes.items():
            persons,main,shifted = zip(*rows)
            items[mode] = dict(records=len(rows),people=len(set(persons)),primary=summarize(main),
                               shifted=summarize(shifted))
        groups[ds] = dict(people=len(people[ds]),records=sum(map(len,modes.values())),modes=items)
    return dict(groups=groups,limit_m=LIMIT,tick_s=.5,weights_sha256=digest,source=before)


def verify(doc):
    require(doc['source']==sources() and doc['limit_m']==LIMIT and doc['tick_s']==.5,'Source drift')
    expected = json.loads((HERE.parent/'run_motion/lock.json').read_text('utf8'))
    require(doc['weights_sha256']==expected['../models/ipin2025/speed.npz'],'Weight drift')
    old = json.loads((HERE.parent/'magnetic_carry/aggregate.json').read_text('utf8'))['groups']
    counts = dict(WU=(2,26),OxIOD=(1,15),Tyrex=(1,2))
    require(doc['groups'].keys()==counts.keys(),'Changed datasets')
    for ds,(people,records) in counts.items():
        part = doc['groups'][ds]
        modes = part['modes']
        require((part['people'],part['records'])==(people,records) and modes.keys()==old[ds].keys()
                and sum(r['records'] for r in modes.values())==records,'Changed coverage')
        for k,row in modes.items():
            prior = old[ds][k]
            require(1<=row['people']<=people and row['people']<=row['records'],'People count')
            if ds!='Tyrex':
                require((row['records'],row['primary']['ticks'])==(prior['records'],prior['windows']),
                        'Different development coverage')
            else:
                require(row['records']==1 and row['primary']['ticks']==239,'Tyrex coverage')
            for phase in ('primary','shifted'):
                m = row[phase]
                y,d = m['optical'],m['display']
                require(y['n']+y['excluded']==d['n']+d['excluded']==m['ticks'] and
                        0<=y['longest_over']<=y['over']<=y['n']<=d['n']<=m['ticks'] and
                        0<=y['over_flagged']<=min(y['flagged'],y['over']) and
                        abs(y['over_pct']-100*y['over']/y['n'])<1.e-6 and
                        0<=d['outside_5m']<=d['outside_3m']<=d['lag_ticks']<=d['n'] and
                        0<=d['paired_outside_5m']<=d['paired_outside_3m']<=d['outside_3m'] and
                        d['paired_outside_5m']<=d['outside_5m'],'Invalid optical accounting')
            imu = row['primary']['imu']
            y = row['primary']['optical']
            require(imu['paired']['n']+imu['missing']==y['n'] and imu['paired']['over']==0
                    and imu['optical_over']['n']<=y['over'],'Invalid sensor accounting')


def main():
    doc = compute()
    verify(doc)
    if OUTPUT.exists():
        require(json.loads(OUTPUT.read_text('utf8'))==doc,'Stored aggregate changed')
    else:
        with OUTPUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write('\n')
    print('Verified optical and IMU aggregates')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
