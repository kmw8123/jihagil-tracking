"""Pisa transfer challenge. No scoring access until all weights, maps and choices are fixed."""
from .build import predict
from .train import HERE,compare,gate
from discovery.ipin2019 import archive,split_members,scoring_refs
from tracking.source import ROOT,SITE,TARGET,YEAR,sha,parse,dump
from tracking.evaluate import validation
from tracking.motion import encode
from tracking.score import checksum
import numpy as np
import json,sys

def config():
    return json.loads((HERE/'weights.json').read_text())
def model():
    m=config()
    return {'arbitration':(m['model'],m['threshold'])}

def geo():
    g=dict(np.load(SITE/'map.npz'))
    h=np.load(SITE/'elev.npz')['heights']
    for key in ['xyz','landmarks']:
        g[key][:,2]=np.interp(g[key][:,2]/g['height'],g['levels'],h)
    g['heights']=h
    return g
def process(r,y,o):
    g=geo()
    d=predict(r,o,y[0].copy(),g)
    return {**d,'y':y,'origin':g['origin']}
def validate():
    rows=[process(r,y,o) for n,r,y,o in validation()]
    stats=compare(rows,model())
    cand=stats['metrics']
    # No score-time switching among methods. Primary is validation winner by 5m then 3m.
    primary=max(cand,key=lambda k:(cand[k]['joint'],cand[k]['joint_3m_pct']))
    dump(TARGET/'validation.json',dict(**stats,primary=primary))
    print(primary,{k:v['joint'] for k,v in cand.items()})
def fingerprint():
    files=[*HERE.glob('*.py'),*sorted((ROOT/'tracking').glob('*.py')),HERE/'weights.json',
      ROOT/'discovery/ipin2019.py',ROOT/'floors/model.py',ROOT/'floors/linear_2022.json',
      ROOT/'models/ipin2025/speed.npz',TARGET/'validation.json',TARGET/'splits.json',
      *[ROOT/'recovery'/(k+'.py') for k in ('selector','service','beam','refresh','guard')]]
    return dict(hashes={p.relative_to(ROOT).as_posix():checksum(p) for p in files},
       geometry=sha(SITE/'map.npz'),levels=sha(SITE/'elev.npz'),
       primary=json.loads((TARGET/'validation.json').read_text())['primary'])
def test():
    f=fingerprint()
    if f!=json.loads((TARGET/'lock.json').read_text()):raise ValueError("Lock mismatch")
    with archive() as z:
        name=split_members(z.namelist())['test'][0]
        r=parse(z.read(name));r.pop("POSI")
        y=scoring_refs(z,name)
        if np.max(abs(y[:,1:3]-geo()['origin']))>.1:raise ValueError('Coordinate check')
        o=encode(r,y[0,0])
        q=process(r,y,o)
        stats=compare([q],model())
        score=dict(**stats,primary=f['primary'],lock=checksum(TARGET/'lock.json'))
        dest=TARGET/'test.json'
        if dest.exists():
            if json.loads(dest.read_text())!=score:raise ValueError('Replay changed')
        else:dump(dest,score)
        print(score['primary'],score['metrics'][f['primary']])
if __name__=='__main__':
    if YEAR!='2019':raise ValueError('Set JIHAGIL_SITE=2019')
    if sys.argv[1]=='validation':validate()
    if sys.argv[1]=='freeze':
        if (TARGET/'lock.json').exists():raise ValueError('Locked')
        dump(TARGET/'lock.json',fingerprint())
    if sys.argv[1]=='test':test()
