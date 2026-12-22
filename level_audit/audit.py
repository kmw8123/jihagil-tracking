"""Replay the selected hold and separate endpoint errors from change errors."""
import json
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from motion_bank.validate import VAL,YEARS,geo,load,cache,path,mode,atlas,source
from motion_bank.model import shown,NAMES,candidates
from paired.score import evaluate
from signal_match.score import undirected,seq
from .fit import HERE,checksum,verify
from .hold import confirm
from .recover import count_transitions


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


@lru_cache(None)
def index(yr):return atlas(geo(yr)[0])


def infer(d,z,arm,policy):
    state=mode(d,arm)
    pts,p=z[arm+'_pts'],z[arm+'_prob']
    levels=state['prior'][:,2]
    out=confirm(d['start'][3],levels,pts,p,policy)
    xy=z[arm+'_z'][:,NAMES.index('local')]
    if arm=='field':
        cluster=z['field_cluster']
        alt=cluster[:,0]+1j*cluster[:,1]
        xy=np.where(abs(xy-alt)<=6.,xy,alt)
    base=shown(state,xy)
    a=base.copy()
    a[:,2]=out
    return state,dict(base=base,display=a)


def episode(pred,truth,previous):
    miss=pred!=truth
    before=np.r_[False,miss[:-1]]
    change=truth!=previous
    delta=np.diff(pred,prepend=previous[0])
    ahead=miss&~change&np.r_[pred[:-1]==truth[1:],False]
    return dict(wrong=miss,episode=miss&~before,ongoing=miss&before,
                next_matches_wrong=ahead,changed=change,delta_ok=delta==truth-previous,
                missed_change=change&(delta==0),wrong_sign=change&(delta*(truth-previous)<0),
                spurious_change=~change&(delta!=0))


def run(job,cfg):
    yr=job[0]
    d=load(path(job))
    z=load(cache(*job))
    pressure='pressure' if d['pressure'] else 'absent'
    predictions={}
    for arm in ('field','combined'):
        state,tracks=infer(d,z,arm,cfg[pressure][arm]['selected']['policy'])
        if arm=='combined':
            # Recompute the 30s local signal estimator on the new output levels,
            # leaving the underlying map particle filter untouched.
            r=dict(state,prior=state['prior'].copy())
            r['prior'][:,2]=tracks['display'][:,2]
            if np.array_equal(r['prior'],state['prior'],equal_nan=True):
                tracks['replay']=tracks['base']
            else:
                a,_=candidates(r,z['combined_pts'],z['combined_prob'],index(yr))
                tracks['replay']=shown(r,a[:,NAMES.index('local')])
        predictions[arm]=tracks
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    j=d['t'].searchsorted(y[1:,0],side='right')-1
    assert np.all((j>=0)&(y[1:,0]-d['t'][j]<=.501))
    labels=y[1:,3]
    change=labels!=y[:-1,3]
    sets=dict(all=np.ones(len(j),bool),same=~change,change=change)
    sets.update({pressure:sets['all'],pressure+'_change':change,pressure+'_same':~change,yr:sets['all']})
    result={}
    for arm,tracks in predictions.items():
        for name,x in tracks.items():
            score=evaluate(d['t'],x,y,d['origin'])
            assert np.isfinite(score).all()
            m=episode(x[j,2],labels,y[:-1,3])
            okay=~m['wrong']
            near=score[:,0]<=5.
            correct=near&okay
            if name=='base':
                ref=correct
                old=okay
            m.update(floor=okay,pass5=correct,pass3=okay&(score[:,0]<=3),
                     wrong_xy_only=okay&~near,wrong_floor_only=~okay&near,both=~okay&~near,
                     recovered=~old&okay,lost=old&~okay,gain5=~ref&correct,loss5=ref&~correct)
            totals={}
            for group,mask in sets.items():
                c=Counter({k:int(v[mask].sum()) for k,v in m.items()})
                c['points']=int(mask.sum())
                if group=='all':
                    c['switches']=int(count_transitions(x[:,2],y[0,3]))
                    c['affected_records']=int(m['wrong'].any())
                totals[group]=c
            result[arm+'_'+name]=totals
    return (yr,undirected(seq(y))),result


def main():
    cfg=read('fit')['training']
    for key in ('fit','recovery'):
        for f,h in read(key)['hashes'].items():assert checksum(HERE/f)==h
    for q in read('recovery')['training'].values():assert q['selected']['policy']==[1.1,1]
    stats=defaultdict(lambda:defaultdict(Counter))
    routes=defaultdict(set)
    for yr in YEARS:
        for i in range(VAL[yr]):
            route,data=run((yr,'validation',i),cfg)
            for name,row in data.items():
                for group,count in row.items():stats[name][group].update(count)
                if row['all']['wrong']:routes[name].add(route)
        print(yr,flush=True)
    for key,r in stats.items():
        r['all']['affected_routes']=len(routes[key])
        print(key,dict(r['all']),flush=True)
    assert stats['combined_base']['all']['pass5']==540
    assert stats['field_base']['all']['pass5']==481
    verify(HERE/'audit.json',dict(results=stats,hashes={k:checksum(HERE/k) for k in
                                      ('audit.py','fit.json','recovery.json')}))


if __name__=='__main__':main()
