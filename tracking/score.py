"""Lock measured-data models and protocols before opening scoring data."""
import json,hashlib,sys
import numpy as np
from .source import SITE,TARGET,ROOT,archive,split_members,scoring_refs,parse,dump,sha,YEAR
from .motion import encode
from .evaluate import evaluate,metrics,baselines
from .fusion import evaluate_record
from .signals import train,localize

def checksum(p):
    if p.suffix=='.npz':return sha(p)
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def fingerprints():
    files=[*sorted((ROOT/'tracking').glob("*.py")),ROOT/'PROTOCOL.md',
           ROOT/'floors'/'model.py',ROOT/'floors'/f'weights_{YEAR}.json',ROOT/'floors'/f'linear_{YEAR}.json']
    files+=[TARGET/n for n in ('fit.json','speed.npz','validation.json','fusion_validation.json','splits.json')]
    return {p.relative_to(ROOT).as_posix():checksum(p) for p in files}

def lock():
    spec=json.loads((TARGET/'fusion_validation.json').read_text())
    return dict(year=YEAR,selection={k:spec[k] for k in ['config','primary','auxiliary']},
        prior_exposure='replay' if YEAR=='2025' else 'held-out',
        code_weights_protocol=fingerprints(),map=sha(SITE/'map.npz'))

def single(buf,refs,config,geo,trained):
    start=refs[0].copy()
    raw=parse(buf)
    raw.pop('POSI')
    obs=encode(raw,start[0])
    rf=localize(buf,obs['t'],trained)
    proposed=evaluate_record('test',raw,refs,obs,rf,config['config'],config['primary']=='linear')
    base={k:evaluate(obs['t'],path,refs,geo['origin']) for k,path in baselines(raw,start,obs,geo)}
    base.update(primary=proposed[config['primary']],auxiliary=proposed[config['auxiliary']],radio_only=proposed['radio'])
    return base,{k:len(v) for k,v in raw.items()}

def score():
    expected=json.loads((TARGET/"lock.json").read_text())
    if expected!=lock():raise RuntimeError("Mismatch with frozen experiment")
    geo=dict(np.load(SITE/'map.npz'))
    errors={}; sessions=[]
    with archive() as z:
        trained=train(z,geo)
        for i,name in enumerate(split_members(z.namelist())['test']):
            buf=z.read(name)
            refs=scoring_refs(z,name)
            if np.any(np.diff(refs[:,0])<=0) or not np.isfinite(refs).all():raise ValueError("Schema: time")
            if np.max(np.abs(refs[:,1:3]-geo['origin']))>.05:raise ValueError("Schema: coordinates")
            if not np.isin(refs[:,3],geo['levels']).all():raise ValueError("Schema: unknown floor label")
            rows,counts=single(buf,refs,expected['selection'],geo,trained)
            for k,e in rows.items():errors.setdefault(k,[]).append(e)
            sessions.append(dict(session=i,samples=counts,sha256=hashlib.sha256(buf).hexdigest(),
                                 metrics={k:metrics(e) for k,e in rows.items()}))
    report=dict(year=YEAR,prior_exposure=expected['prior_exposure'],summary={k:metrics(np.vstack(v)) for k,v in errors.items()},
                sessions=sessions,lock=checksum(TARGET/'lock.json'))
    output=TARGET/'test.json'
    if output.exists():
        if json.loads(output.read_text())!=report:raise RuntimeError("Replay drift")
    else:dump(output,report)
    print(YEAR,report['summary'])

if __name__=="__main__":
    if sys.argv[1:] == ['freeze']:
        if (TARGET/'lock.json').exists():raise FileExistsError('Already locked')
        dump(TARGET/'lock.json',lock())
    elif sys.argv[1:]==['test']:score()
    else:raise SystemExit('specify freeze or test')
