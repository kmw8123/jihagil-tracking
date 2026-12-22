"""Freeze every development prediction before opening any development reference."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420 import timing
from route_transfer import infer
from . import train, replay, experts, evidence
from .train import HERE, OUT, digest, jsonfile, dump

ARMS = ('on','off','gate')


def signature():
    files = ('training.json','predict.py','replay.py','../route_transfer/combined.py',
             '../route_transfer/inputs.json','../route_transfer/combined.json',
             '../blind_track/upper18.py','../blind_track/research18.py')
    return train.signature() | {k:digest(HERE/k) for k in files}


def dest(site, i):
    if site not in train.YEARS or i not in range(infer.rec.N[site]):
        raise ValueError('Development only')
    return OUT/f'val-{site}-{i}.npz'


def gate(job,w,predictor,stations):
    t = w['t']
    ev = timing.observe(job,'full',t[0])
    keys,atlas = timing.load_map(job[0])
    fix,ex = experts.compute(ev,t,stations,keys,atlas)
    np.testing.assert_array_equal(fix,w['fix'])
    raw = [w[k] for k in ('level','active','prior','target')]
    keep,use,p = evidence.decision(predictor,*raw,fix,ex)
    cut = len(t)//2
    f,x = experts.compute(ev,t[:cut],stations,keys,atlas)
    short = evidence.decision(predictor,*[v[:cut] for v in raw],f,x)
    for a,b in zip((keep,use,p),short,strict=True):
        np.testing.assert_array_equal(a[:cut],b)
    if ((~use)&(~keep)).any():
        raise ValueError('Changed a non-considered observation')
    return keep,Counter(walks=1,ticks=len(t),scans=int(ex[:,0].sum()),
                        eligible=int(use.sum()),withheld=int((~keep).sum()),prefix=1)


def compare_floors(a,b,enabled):
    if not np.array_equal(np.isfinite(a),np.isfinite(b)):
        raise ValueError('Changed availability')
    mismatch = np.isfinite(a[:,2]) & (a[:,2]!=b[:,2])
    if mismatch.any() and (not enabled or np.any(abs(a[mismatch,2]-b[mismatch,2])!=1)):
        raise ValueError('Not an adjacent handoff')
    return int(mismatch.sum())


def run(task):
    site,part,nparts=task
    with threadpool_limits(limits=1):
        src = signature()
        bank = replay.prepare(site)
        meta, model = train.ready()
        stations,ids = timing.station_models()
        if meta['experts']!=ids:
            raise ValueError('Wrong station experts')
        saved = {}
        stats = Counter()
        for i in range(part,infer.rec.N[site],nparts):
            path = dest(site,i)
            job = site,'validation',i
            raw = replay.inputs(site,i)
            keep,stat = gate(job,raw,model,stations)
            payload = dict(t=raw['t'],origin=infer.get(site,i,'research',bank['archived'])['origin'])
            map_levels,landings = {},{}
            for key,mask in [('on',np.ones_like(keep)),('off',np.zeros_like(keep)),('gate',keep)]:
                if key=='gate' and keep.all():
                    payload[key] = payload['on']
                    map_levels[key] = map_levels['on']
                    landings[key] = landings['on']
                else:
                    payload[key] = replay.replay(bank,site,i,raw,mask)
                    map_levels[key] = bank['context']['map_level']
                    landings[key] = bank['context']['landing_level']
                if key=='on':
                    original = replay.reference(bank,site,i)
                    np.testing.assert_allclose(payload[key],original,rtol=0,atol=1.e-5,equal_nan=True)
                    stat['control'] = 1
            for key in ('gate','off'):
                map_difference = map_levels[key]!=map_levels['on']
                if map_difference.any() and site!='2022':
                    raise ValueError('Change outside the exterior map')
                landing = landings[key]!=landings['on']
                if landing.any() and not (site=='2022' and bank['context']['enabled']):
                    raise ValueError('Unexpected landing change')
                stat[key+'_landing'] = int(landing.sum())
                stat[key+'_after_exterior'] = int(map_difference.sum())
                stat[key+'_display'] = compare_floors(payload['on'],payload[key],
                                                     bank['context']['enabled'] or map_difference.any())
                stat[key+'_final_only'] = int(((payload['on'][:,2]!=payload[key][:,2]) &
                                               ~map_difference).sum())
            np.savez_compressed(path,**payload)
            saved[path.name]=digest(path)
            stats.update(stat)
            if i%5==0:
                print(site,i+1,dict(stats),flush=True)
        if src!=signature():
            raise ValueError('Source changed during replay')
        return saved, stats


def main():
    src = signature()
    all_files, counts = {}, {}
    tasks = [('2022',i,8) for i in (0,3,4,2,5,7,6,1)] + [(y,0,1) for y in train.YEARS if y!='2022']
    with ProcessPoolExecutor(max_workers=6) as pool:
        for (year,_,_),(rows,n) in zip(tasks,pool.map(run,tasks),strict=True):
            counts.setdefault(year,Counter()).update(n)
            if set(all_files)&set(rows):
                raise ValueError('Repeated development record')
            all_files.update(rows)
    if len(all_files)!=63 or signature()!=src:
        raise ValueError('Missing walk or changed sources')
    dump(HERE/'predictions.json',dict(inputs=src,counts=counts))
    dump(OUT/'sealed.json',dict(files=all_files,certificate=digest(HERE/'predictions.json')))


def frozen():
    data = jsonfile(OUT/'sealed.json')
    if (data['certificate']!=digest(HERE/'predictions.json') or
            jsonfile(HERE/'predictions.json')['inputs']!=signature() or len(data['files'])!=63):
        raise ValueError('Incomplete development replay')
    for file,expected in data['files'].items():
        if digest(OUT/file)!=expected:
            raise ValueError('Predictions changed before grading')
    return data['files']


if __name__ == '__main__':
    main()
