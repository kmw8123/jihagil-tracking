"""New-site evaluation, target 2020 UJI. 2022 and 2025 scoring data are never read."""
import sys,json,hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from discovery.ipin2020 import archive,split_members,scoring_refs
from tracking.source import SITE,TARGET,YEAR,ROOT,dump,sha,read_local,parse
from tracking.train import xy
from tracking.motion import encode
from tracking.filter import filter_path
from tracking.evaluate import validation,baselines,evaluate,metrics
from tracking.signals import scans,vectorize,localize
from tracking.fusion import combine
from tracking.score import checksum
from recovery.beam import locate,state

def fit_rf(z,geo):
    pts=[]; rows=[[],[]]
    for fname,(_,raw) in zip(split_members(z.namelist())["train"],read_local("train"),strict=True):
        y=raw['POSI']
        for store,part in zip(rows,scans(z.read(fname),y[:,0])):store.extend(part)
        pts.append(np.c_[xy(y,geo["origin"]),y[:,3]])
    dic=[{b:i for i,b in enumerate(sorted({k for u in x for k in u}))} for x in rows]
    return dic,[vectorize(x,d) for x,d in zip(rows,dic)],np.vstack(pts)

def prep():
    with archive() as z:
        tr=fit_rf(z,dict(np.load(SITE/'map.npz')))
        (SITE/'rf').mkdir(exist_ok=True)
        for i,n in enumerate(split_members(z.namelist())['validation']):
            path=f'validation-{i:03}.npz'
            t=np.load(SITE/'features'/path)['t']
            np.savez(SITE/'rf'/path,pred=localize(z.read(n),t,tr))

def get_geo(plan=False,calibrated=False):
    geo=dict(np.load(SITE/'map.npz'))
    if plan:
        q=np.load(SITE/'blueprint.npz')['xyz'].copy().astype(float)
        if not np.isin(q[:,2],geo['levels']).all():raise ValueError("floor order")
        q[:,2]*=geo['height']
        geo['xyz']=q
    if calibrated:
        h=np.load(SITE/'elev.npz')['heights']
        geo['heights']=h
        for k in ('xyz','landmarks'):
            geo[k][:,2]=np.interp(geo[k][:,2]/geo['height'],geo['levels'],h)
    return geo

def compare(raw,y,o,rf,plan=False,selected=None):
    model=dict(np.load(TARGET/'speed.npz'))
    start=y[0].copy()
    geo=get_geo()
    result=dict(baselines(raw,start,o,geo))
    r=rf[:,:3].copy();r[rf[:,3]==0]=np.nan
    result['rf']=r
    for useplan in ([False,True] if plan else [False]):
        geo=get_geo(useplan)
        suffix='_plan' if useplan else ''
        s=state(raw,start,o,geo,model,None)
        for method in ['pdr','recovery']:
            key=method+suffix
            if selected and key!=selected:continue
            if method=='pdr':
                path=filter_path(raw,o,start,geo,model,enhanced=True,attitude=True,sigma=3.)[0]
            else:path=locate(s,geo)
            result[key]=path
            # The library has Wi-Fi but no BLE in several recordings. Scale confidence consistently.
            result[key+'_plus']=combine(path,rf,o["valid"],s["pressure"],.04)
    # Extra pressure model selected on validation, keeping the default for ablation.
    for useplan in ([False,True] if plan else [False]):
        key='elev_plan' if useplan else 'elev'
        geo=get_geo(useplan,True)
        path=filter_path(raw,o,start,geo,model,enhanced=True,attitude=True,sigma=3.)[0]
        result[key]=path
        result[key+'_plus']=combine(path,rf,o["valid"],s["pressure"],.04)
    return {k:evaluate(o['t'],p,y,geo['origin']) for k,p in result.items()}

def one(args):
    i,plan=args
    name,r,y,o=next(validation({i}))
    rf=np.load(SITE/'rf'/(name+'.npz'))['pred']
    return compare(r,y,o,rf,plan)

def validate(plan):
    with ProcessPoolExecutor(max_workers=3) as pool:
        res=list(pool.map(one,[(i,plan) for i in range(13)]))
    totals={k:metrics(np.vstack([s[k] for s in res])) for k in res[0]}
    primary=max([k for k in totals if k.startswith(('pdr','recovery','elev')) and not k.endswith('_plus')],key=lambda k:totals[k]['joint'])
    dump(TARGET/'validation.json',dict(summary=totals,selected=primary,blueprint=plan,
      records=[{k:metrics(e) for k,e in s.items()} for s in res]))
    print(primary,{k:v['joint_pct'] for k,v in totals.items()})

def lock():
    report=json.loads((TARGET/'validation.json').read_text())
    files=[*(ROOT/'tracking').glob('*.py'),ROOT/'floors/model.py',ROOT/'recovery/beam.py',
           ROOT/'library/eval.py',ROOT/'library/elev.py',ROOT/'discovery/ipin2020.py',ROOT/'PROTOCOL.md',
           *[TARGET/p for p in ['speed.npz','fit.json','validation.json','splits.json']]]
    return dict(year=YEAR,primary=report['selected'],blueprint=report['blueprint'],
                hashes={f.relative_to(ROOT).as_posix():checksum(f) for f in files},
                map=sha(SITE/'map.npz'),elev=sha(SITE/'elev.npz'),plan=sha(SITE/'blueprint.npz') if report['blueprint'] else None)

def test():
    config=lock()
    if json.loads((TARGET/'lock.json').read_text())!=config:raise RuntimeError('Freeze mismatch')
    with archive() as z:
        tr=fit_rf(z,get_geo())
        n=split_members(z.namelist())['test'][0]
        buf=z.read(n)
        raw=parse(buf)
        raw.pop('POSI')
        y=scoring_refs(z,n)
        if np.max(abs(y[:,1:3]-get_geo()['origin']))>.05:raise ValueError("coordinate convention")
        obs=encode(raw,y[0,0])
        rf=localize(buf,obs['t'],tr)
        paths=compare(raw,y,obs,rf,config['blueprint'])
        result=dict(year=YEAR,summary={k:metrics(e) for k,e in paths.items()},samples={k:len(v) for k,v in raw.items()},
                    source=hashlib.sha256(buf).hexdigest(),lock=checksum(TARGET/'lock.json'))
        out=TARGET/'test.json'
        if out.exists():
            if result!=json.loads(out.read_text()):raise RuntimeError('Replay changed')
        else:dump(out,result)
        print({k:v['joint_pct'] for k,v in result['summary'].items()})

if __name__=='__main__':
    if YEAR!='2020':raise ValueError('Use JIHAGIL_SITE=2020')
    mode=sys.argv[1]
    if mode=='signals':prep()
    elif mode=='validate':validate('--blueprint' in sys.argv)
    elif mode=='freeze':
        if (TARGET/'lock.json').exists():raise RuntimeError('Already frozen')
        dump(TARGET/'lock.json',lock())
    elif mode=='test':test()
    else:raise ValueError(mode)
