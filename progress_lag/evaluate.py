"""Compare the same development walks in all arms. No held-out test list is read."""
import json
from zipfile import ZipFile
import numpy as np
from pace_transfer import check
from graph_walker import beam,display,data
from graph_walker.fetch import ROOT, verify
from bearing_axis.walks import read_validation, paired
from . import model, replay
from .model import HERE, require, speeds, save, stamp

def optical(fits):
    by={}
    for b in model.wu.batches('val'):
        for key,v in speeds(*fits,b.x,b.imu_ok).items():
            for seconds in (5,10,30):
                row=check.metric(b.y,v,b.imu_ok,seconds*4,np.isfinite(b.y))
                for name in ('all',b.carry,b.pace,b.carry+'-'+b.pace):
                    by.setdefault((key,name,seconds),[]).append(row)
    result={}
    for (key,name,seconds),values in by.items():
        result.setdefault(key,{}).setdefault(name,{})[str(seconds)]=check.summary(values)
    baseline=json.loads((check.HERE/'distance.json').read_text('utf8'))['scores']
    for key in ('original','joint'):
        require(result[key]==baseline[key],'WU control has changed')
    return result

def compare(rows,before,after):
    left=[(v[1],None) for v in rows[before]]
    right=[(v[1],None) for v in rows[after]]
    score=paired(left,right)
    a=np.concatenate([v[0] for v in left])
    b=np.concatenate([v[0] for v in right])
    for k in [3,5]:
        score[str(k)]=dict(gain=int(np.sum((b<=k)&~(a<=k))),loss=int(np.sum((a<=k)&~(b<=k))))
    return score

def region(fits):
    verify(ROOT/'Floor Plans.zip')
    with ZipFile(ROOT/'Floor Plans.zip') as z:
        paths=display.Paths(beam.Network(json.loads(z.read('Floor Plans/FF_p2.json')),data.SCALE[2]))
    rows={}
    for i,(_,v,truth) in enumerate(read_validation(),1):
        for key,speed in speeds(*fits,v[1],v[3]).items():
            rows.setdefault(key,[]).append(replay.measure(paths,v,speed,truth))
        if i%8==0:print('replayed',i,flush=True)
    report={k:replay.summarize(scores) for k,scores in rows.items()}
    baseline=json.loads((check.HERE/'zone.json').read_text('utf8'))['scores']
    for key in ('original','joint'):
        require(baseline[key]==report[key]['display'],'Graph control has changed')
    return report,{k:compare(rows,'joint',k) for k in rows if k!='joint'}

def criteria(wu,graph):
    a=graph['joint']['display']
    b=graph['integral']['display']
    ok={}
    for k in ['hit3','hit5','ends']:
        ok[k]=b[k]>=a[k]
    ok['gain']=b['hit3']>a['hit3'] or b['hit5']>a['hit5']
    for k in ['fast','unlinked','missing','lostAtEnd']:
        ok[k]=b[k]<=a[k]
    for name,seconds in [('all','10'),('all','30'),('hand-fast','10'),('pocket','10')]:
        left=wu['joint'][name][seconds]
        right=wu['integral'][name][seconds]
        require(left['n']==right['n'] and left['missing']==right['missing'],'WU denominator')
        ok[name+seconds]=right['macroMAE']<=left['macroMAE']
    return ok

def main():
    version=model.lock()
    first,joint,cal,record=model.fit()
    save(HERE/'freeze.json',dict(inputs=version,train=record))
    print('trained and locked',record['windows'],flush=True)
    fits=(first,joint,cal)
    wu=optical(fits)
    print('distance references matched',flush=True)
    graph,change=region(fits)
    rules=criteria(wu,graph)
    require(version==model.lock(),'Source changed')
    report=dict(frozen=stamp(HERE/'freeze.json'),graph=graph,change=change,distance=wu,checks=rules,
          accept=all(rules.values()),reusedDevelopment=True,stationTracks=0,fieldVerified=False,testOpened=False)
    save(HERE/'metrics.json',report)
    for k,r in graph.items():
        d=r['display']
        print(k,d['hit3'],d['hit5'],d['ends'],r['errors'],r['clock'],wu[k]['all']['10']['macroMAE'])
    print('accepted',report['accept'],rules)

if __name__=='__main__':main()
