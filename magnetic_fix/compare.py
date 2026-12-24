"""Identical comparison net and magnetic evidence, different training displays."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from future_risk import trees
from radio_gate.evaluate import ev,group
from radio_gate.receiver import signals
from path_align import cache
from magnetic_path.fit import motion
from . import evaluate as first,gate as g,stream,train_gate as train,stamp,read,save,check,MODES

ARMS=('previous','primary','archive','consensus')


def version(mode):
    return (train.version('archive')|train.version('session')|first.version(mode)|
            stamp('compare.py calibration-session.json calibration-archive.json gate-session.json '
                  'gate-archive.json result-'+mode+'.json'))


def run(w,base,rx,models):
    d=g.features(w,base,rx)
    result={'previous':base}
    activity={}
    for k,name in (('primary','session'),('archive','archive'),('consensus',None)):
        if name is None:
            v=np.ones(len(d['x']))
            cut=0.
        else:
            doc=models[name]
            v=trees.predict(doc['model'],d['x']) if len(d['x']) else np.empty(0)
            cut=doc['threshold']
        result[k],activity[k]=g.screen(d,v,cut)
    return result,activity,len(d['row'])


def replay(mode,models,fixes):
    paths=[]
    counts=Counter()
    stats={k:Counter() for k in ARMS}
    for s,i,record in cache.walks(mode):
        w=fixes[s,i]
        np.testing.assert_array_equal(record['t'],w['t'])
        check(not set(record)&{'marks','truth'},'Labels in replay')
        rx=record['pulse'].any(1)
        n=len(rx)//2
        b=record['base']
        out,used,avail=run(w,b,rx,models)
        short={k:v[:n] for k,v in w.items()}
        early,_,_=run(short,b[:n],rx[:n],models)
        for key,v in out.items():
            np.testing.assert_array_equal(v[:n],early[key])
            stats[key].update(motion(b,v))
            d=np.linalg.norm(b[:,:2]-v[:,:2],axis=1)
            stats[key].update(enabled=used.get(key,0),moved=int((d>.03).sum()),over_meter=int((d>1.).sum()))
        paths.append((s,i,w['t'],record['origin'],out,signals(w['t'],record['pulse'])['age']))
        counts.update(ticks=len(b),walks=1,cuts=1,opportunities=avail)
    check(counts['ticks']==56533 and counts['walks']==counts['cuts']==63,'Replays')
    return paths,counts,stats


def summarize(paths):
    rows={k:[] for k in ARMS}
    ids,age,hand,multi,under=[],[],[],[],[]
    routes={}
    for s,i,t,origin,out,rx in paths:
        y=ev.truth(s,i)
        for k,v in out.items():
            rows[k].append(ev.evaluate(t,v,y,origin))
        way=ev.points(y)
        n=len(y)-1
        ids.extend([routes.setdefault((s,min(way,way[::-1])),len(routes))]*n)
        j=t.searchsorted(y[1:,0],side='right')-1
        check((j>=0).all(),'Missing timeline')
        age.extend(rx[j])
        multi.extend([bool((np.diff(y[:,3])!=0).any())]*n)
        hand.extend([s in ('2018','2019')]*n)
        under.extend(y[1:,3]<0)
    scores={k:np.concatenate(v) for k,v in rows.items()}
    multi,age=np.array(multi),np.array(age)
    masks=dict(all=np.ones(len(ids),bool),single=~multi,multi=multi,changed=scores['previous'][:,2]==1,
               hand_protocol=np.array(hand),below_zero=np.array(under),fresh=age<5.,
               fading=(age>=5.)&(age<20.),silent=age>=20.)
    check((len(routes),len(ids),sum(multi),sum(hand),sum(masks['changed']))==(25,691,475,260,98),
          'Unexpected development set')
    return {k:group(scores,np.array(ids),mask) for k,mask in masks.items() if mask.any()}


def main():
    docs={mode:version(mode) for mode in MODES}
    models={k:read('gate-'+k) for k in train.KINDS}
    for k,doc in models.items():
        check(doc['source']==train.version(k) and doc['kind']==k and
              doc['threshold']==read('calibration-'+k)['threshold'],'Training data or fit changed')
    fixes={(s,i):w for s,i,w in stream.walks('dev')}
    frozen={mode:replay(mode,models,fixes) for mode in MODES}
    for mode,(paths,counts,stats) in frozen.items():
        groups=summarize(paths)
        ref=read('result-'+mode)['groups']
        check(set(groups)==set(ref) and all(
             g['scores']['previous']==ref[tag]['scores']['previous'] for tag,g in groups.items()),
             'Different reference')
        bins=first.switches(paths)
        check(docs[mode]==version(mode),'Source changed')
        save('compare-'+mode,dict(source=docs[mode],mode=mode,counts=counts,motion=stats,
             thresholds={k:a['threshold'] for k,a in models.items()},groups=groups,switches=bins))
        print(mode,[(k,s['pass3'],s['pass5'],groups['multi']['scores'][k]['pass5'],stats[k]['reverse'])
              for k,s in groups['all']['scores'].items()],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
