"""Paired scoring after freezing every causal display trajectory."""
import sys
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from magnetic_path.fit import motion
from radio_gate.evaluate import ev,group
from . import fit,prepare,network as net,MODES,FACTORS,check,read,stamp,save

ARMS=('previous','primary','unit','instant')


def version(mode):
    src=fit.version()|stamp('evaluate.py fit.json weights.json ../radio_gate/evaluate.py '
          '../tracking/train.py ../tracking/evaluate.py ../recorder_channels/evaluate.py ../paired/score.py')
    if mode=='filter':
        from . import filter_inputs as alt
        return src|alt.version()|stamp('filter_inputs.json result-none.json')
    return src|prepare.version(mode,False)|stamp('dev-'+mode+'.json ../path_align/result-'+mode+'.json')


def run(p,w,strength):
    z=net.unpack(w)
    shift,_=net.forward(p,w)
    return dict(previous=w['base'],primary=net.display(w,z,shift,strength),
                unit=net.display(w,z,shift,1.),instant=net.display(w,z,shift,1.,False)),shift


def prefix(w):
    n=len(w['t'])//2
    stop=int((w['row']<n).sum())
    return {k:v[:stop if k in ('row','vec','x') else n] for k,v in w.items() if k!='origin'}


def replay(mode,p,strength):
    activity={k:Counter() for k in ARMS}
    counts=Counter()
    records=[]
    if mode=='filter':
        from . import filter_inputs
        stream=filter_inputs.walks()
    else:
        stream=prepare.walks(mode)
    for site,i,w in stream:
        check(set(w)=={'row','vec','x','t','base','origin','reset','age'},'Unexpected input key')
        out,u=run(p,w,strength)
        early,v=run(p,prefix(w),strength)
        np.testing.assert_allclose(u[:len(v)],v,rtol=0,atol=1.e-11)
        for k,x in out.items():
            np.testing.assert_allclose(x[:len(v)],early[k],rtol=0,atol=1.e-10)
            activity[k].update(motion(w['base'],x))
            dist=np.linalg.norm(x[:,:2]-w['base'][:,:2],axis=1)
            activity[k].update(moved=int((dist>.03).sum()),over_meter=int((dist>1.).sum()))
        records.append((site,i,w['t'],w['origin'],out,w['age']))
        counts.update(ticks=len(u),walks=1,cuts=1)
    check(counts['walks']==63 and counts['ticks']==56533,'Lost development walks')
    return records,counts,activity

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


def switches(rows):
    # Cross-tabulate the same annotated locations. Keep floor failures separate.
    names=('within3','to5','to8','to15','over15','floor')
    def ranges(a):
        return np.where(a[:,1]==1,np.searchsorted([3.,5.,8.,15.],a[:,0]),5)
    out={group:np.zeros((6,6),dtype=int) for group in ('all','multi','single','changed')}
    for site,i,t,origin,paths,_ in rows:
        truth=ev.truth(site,i)
        a,b=[ranges(ev.evaluate(t,paths[k],truth,origin)) for k in ('previous','primary')]
        change=np.diff(truth[:,3])!=0
        for tag in ('all','multi' if change.any() else 'single'):
            np.add.at(out[tag],(a,b),1)
        np.add.at(out['changed'],(a[change],b[change]),1)
    return dict(labels=list(names),counts={k:m.tolist() for k,m in out.items()})


def main(mode):
    check(mode in MODES or mode=='filter','Unknown condition')
    src=version(mode)
    w=read('weights')
    strength=w['strength']
    check(strength in FACTORS and w['source']==fit.version() and strength==read('fit')['strength'],'Wrong fit')
    p={k:np.asarray(v) for k,v in w['model'].items()}
    rows,counts,activity=replay(mode,p,strength)
    groups=summarize(rows)
    table=switches(rows)
    if mode!='filter':
        control=read('../path_align/result-'+mode)['groups']
        check(set(groups)==set(control) and all(
            c['scores']['previous']==control[k]['scores']['previous'] for k,c in groups.items()),
              'Baseline mismatch')
    else:
        control=read('result-none')['groups']
        check(all(c['scores']['previous']['floor_count']==control[k]['scores']['previous']['floor_count']
                  for k,c in groups.items()),'Mismatched floors')
    check(version(mode)==src,'Changed model')
    save('result-'+mode,dict(source=src,mode=mode,strength=strength,groups=groups,switches=table,
          motion=activity,counts=counts))
    print(mode,[(k,d['pass3'],d['pass5'],groups['multi']['scores'][k]['pass5'],activity[k]['reverse'])
                for k,d in groups['all']['scores'].items()],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
