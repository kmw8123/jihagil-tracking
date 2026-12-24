"""Replay the two development conditions, then and only then read their markers."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
from radio_gate import evaluate as gate, SITES, read
from .kernel import bank, judge, summarize, check

MODES=('research','none')
YEARS=('2018','2019','2020','2022','2025')
HERE=Path(__file__).resolve().parent
REPORT=HERE/'aggregate.json'


def version():
    deps=('PLAN.md kernel.py audit.py ../radio_gate/evaluate.py ../radio_gate/model.py '
          '../radio_gate/prepare.py ../radio_gate/weights.json ../radio_gate/result-research.json '
          '../radio_gate/result-none.json ../radio_gate/inputs-research.json ../radio_gate/inputs-none.json '
          '../segment_motion/evaluation.py ../segment_motion/prepare.py ../segment_motion/streams.json '
          '../reception_path/replay.py ../reception_path/screens.json ../route_transfer/field.py '
          '../route_transfer/infer.py ../route_transfer/combined.py ../route_transfer/evaluate.py ../sequence_match/samples.py '
          '../tracking/train.py ../tracking/evaluate.py ../paired/score.py')
    return {k:sha256((HERE/k).read_bytes()).hexdigest() for k in deps.split()}


def forecast(a,view,w,weights,n):
    # The initial instant's origin and every evaluation reference are absent here.
    out,_=gate.run(w,n,weights['model'],weights['threshold'])
    k=(n+1)//2
    life=bank(a['t'][:n],a['v'][:n],a['s'][:n],view[:n],w['base'][:n],
              a['z'][:k],a['score'][:k],w['target'][:n],w['score'][:n])
    np.testing.assert_array_equal(out['joint'][:,2],w['base'][:n,2])
    return life,out['joint'],out['previous']


def freeze(mode):
    check(mode in MODES and set(SITES)==set(YEARS),'Restricted development sites')
    weights=read('weights')
    control=read('result-'+mode)
    check(control['source']==gate.version(mode,False) and control['primary']=='joint'
          and control['threshold']==weights['threshold'] and weights['source']==gate.fit.version(),
          'Different upstream model')
    rows={}
    streams=gate.prepare.inputs(mode)
    cached=gate.prepare.walks(mode)
    for (s,i,a,view,base,origin,pulse),(year,j,w) in zip(streams,cached,strict=True):
        check((s,i)==(year,j) and s in YEARS and (s,i) not in rows and
              set(w)=={'t','v','base','origin','pulse','target','score'}
              and set(a)=={'t','s','v','z','score'},'Stream identity or inputs')
        if mode=='none':
            check(not pulse.any(),'Unexpected reception')
        for key,old in [('t',a['t']),('v',a['v']),('pulse',pulse),('base',base),('origin',origin)]:
            np.testing.assert_array_equal(w[key],old)
        n=len(a['t'])
        sensors={k:v for k,v in w.items() if k!='origin'}
        full=forecast(a,view,sensors,weights,n)
        for cut in (n//2,n//2+1):
            early=forecast(a,view,sensors,weights,cut)
            for x,y in zip((*full[0],*full[1:]),(*early[0],*early[1:]),strict=True):
                np.testing.assert_array_equal(x[:cut],y)
        rows[s,i]=(a['t'],origin,*full)
    check(len(rows)==63 and sum(len(x[0]) for x in rows.values())==56533,'Lost walks')
    print('Frozen',mode,len(rows),flush=True)
    return rows


def score(mode,rows):
    from tracking.train import xy
    check(mode in MODES and set(rows)=={(s,i) for s in YEARS for i in
          range(gate.prepare.schedules.infer.rec.N[s])},'Only expected walks')
    old=read('result-'+mode)['groups']
    masks=[]
    errors={'joint':[],'previous':[]}
    cases={3:[],5:[]}
    for (s,i),(t,origin,life,joint,previous) in rows.items():
        y=gate.ev.truth(s,i)
        k=t.searchsorted(y[1:,0],side='right')-1
        check((k>=0).all() and (y[1:,0]-t[k]<=.501).all(),'Incomplete clocks')
        coords=xy(y[1:],origin)
        points=coords[:,0]+1j*coords[:,1]
        masks.extend([bool(np.diff(y[:,3]).any())]*len(k))
        for label,path in [('previous',previous),('joint',joint)]:
            result=gate.ev.evaluate(t,path,y,origin)
            np.testing.assert_allclose(result[:,0],abs(points-(path[k,0]+1j*path[k,1])),atol=1.e-7,rtol=0.)
            errors[label].append(result)
        for r in cases:
            cases[r].extend(judge(life,j,p,r) for j,p in zip(k,points,strict=True))
    multi=np.array(masks)
    check((len(multi),multi.sum())==(691,475),'Lost markers')
    groups={'multi':multi,'all':np.ones(len(multi),bool),'single':~multi}
    errors={name:np.vstack(parts) for name,parts in errors.items()}
    np.testing.assert_array_equal(errors['joint'][:,1:],errors['previous'][:,1:])
    result={'pre_handoff_floor_mismatch_ticks':sum(
        int(np.isnan(life.offset[:,8]).sum()) for _,_,life,_,_ in rows.values())}
    for key,mask in groups.items():
        for label,err in errors.items():
            ref=old[key]['scores'][label]
            check(gate.ev.tables(err[mask])==ref,'Unexpected score')
            if key!='multi' and label=='previous':
                continue
            for r in cases:
                if r==3 and (key!='multi' or label!='joint'):
                    continue
                records=[(bool(err[j,0]<=r),bool(err[j,1]),cases[r][j]) for j in np.flatnonzero(mask)]
                row=summarize(records)
                check(row['success']==ref['pass'+str(r)] and row['n']==ref['references']
                      and row['floor_miss']==ref['references']-ref['floor_count'],'Score mismatch')
                result[f'{key}_{label}_{r}']=row
    return result


def main():
    src=version()
    frozen={m:freeze(m) for m in MODES}
    check(list(frozen['research'])==list(frozen['none']),'Different walk order')
    results={m:score(m,frozen[m]) for m in MODES}
    check(src==version(),'Modified sources')
    doc=dict(source=src,walks_per_mode=63,ticks_per_mode=56533,prefix_checks=252,modes=results)
    if REPORT.exists():
        check(doc==json.loads(REPORT.read_text('utf8')),'Aggregate changed')
    else:
        with REPORT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')
    for mode,data in results.items():
        main=data['multi_joint_5']
        print(mode,main['success'],main['horizontal'],main['pools']['grid8'],main['pools']['combined'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
