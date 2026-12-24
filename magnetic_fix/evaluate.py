"""One reranking pass independent of the displayed position; pair at surveyed markers last."""
from collections import Counter
from threadpoolctl import threadpool_limits
import numpy as np
from tracking.train import xy
from radio_gate.evaluate import ev,group
from radio_gate.receiver import signals
from future_risk import trees
from magnetic_path.fit import motion
from path_align import cache
from . import grids,fit,model as m,MODES,CUTS,read,save,stamp,check

ARMS=('previous','primary','fixed','immediate')


def version(mode):
    return fit.version()|grids.version('dev')|stamp('dev.json fit.json weights.json evaluate.py '
        '../radio_gate/receiver.py ../radio_gate/evaluate.py ../route_transfer/evaluate.py '
        '../tracking/train.py ../tracking/evaluate.py ../recorder_channels/evaluate.py ../paired/score.py '
        '../path_align/cache.py ../path_align/dev-'+mode+'.json ../path_align/result-'+mode+'.json')


def prefix(w,n):
    return {key:x[:(n+1)//2 if key in ('z','q') else n] for key,x in w.items()}


def fixes():
    w=read('weights')
    cutoff=w['threshold']
    check(w['source']==fit.version() and cutoff==read('fit')['threshold'] and cutoff in CUTS,'Fit')
    def predict(x):
        return trees.predict(w['model'],x)
    prepared={}
    for site,i,r in grids.walks('dev'):
        check(set(r)=={'t','v','z','q','floor'},'Input columns')
        d=m.project(r,predict)
        n=len(r['t'])//2
        early=m.project(prefix(r,n),predict)
        for x,y in zip(d,early,strict=True):
            np.testing.assert_allclose(x[:n],y,atol=1.e-10,rtol=0.)
        prepared[site,i]=r,d
        if i%12==0:
            print('ranked',site,len(prepared),flush=True)
    return cutoff,prepared


def replay(mode,cut,prepared):
    paths=[]
    evidence=[]
    activity={name:Counter() for name in ARMS}
    counts=Counter()
    for s,i,w in cache.walks(mode):
        r,(point,q)=prepared[s,i]
        np.testing.assert_array_equal(w['t'],r['t'])
        check(not set(w)&{'truth','marks'},'Label in query')
        if mode=='none':
            np.testing.assert_array_equal(r['v'],w['v'])
        t=w['t']
        base=w['base']
        n=len(t)//2
        short=prefix(r,n)
        out=dict(previous=base)
        masks={}
        for k,c,carry in [('primary',cut,True),('fixed',.8,True),('immediate',cut,False)]:
            out[k],masks[k]=m.follow(r,base,point,q,c,carry)
            early,used=m.follow(short,base[:n],point[:n],q[:n],c,carry)
            np.testing.assert_array_equal(early,out[k][:n])
            np.testing.assert_array_equal(used,masks[k][:n])
        for arm,a in out.items():
            activity[arm].update(motion(base,a))
            moved=np.linalg.norm(a[:,:2]-base[:,:2],axis=1)
            activity[arm].update(moved=int((moved>.03).sum()),over_meter=int((moved>1.).sum()),
                enabled=0 if arm=='previous' else int(masks[arm].sum()))
        counts.update(ticks=len(t),walks=1,cuts=1,disagree=int((base[:,2]!=r['floor']).sum()))
        paths.append((s,i,t,w['origin'],out,signals(t,w['pulse'])['age']))
        evidence.append((point,q,r['floor'],masks))
    check((counts['ticks'],counts['walks'],counts['cuts'])==(56533,63,63),'Partial development')
    return paths,evidence,counts,activity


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


def diagnose(paths,evidence,cut):
    labels=('correct','to8','to15','over15','floor')
    counts={tag:Counter() for tag in labels}
    for (site,i,t,origin,out,_),(point,q,level,masks) in zip(paths,evidence,strict=True):
        y=ev.truth(site,i)[1:]
        j=t.searchsorted(y[:,0],side='right')-1
        b=out['previous'][j]
        v=xy(y,origin)
        target=v[:,0]+1j*v[:,1]
        dist=abs(target-(b[:,0]+1j*b[:,1]))
        state=np.where(b[:,2]==y[:,3],np.searchsorted([5.,8.,15.],dist),4)
        for ix,tag in enumerate(labels):
            group=state==ix
            ready=group&(level[j]==b[:,2])&(q[j]>=cut)
            err=abs(point[j]-target)
            counts[tag].update(marks=int(group.sum()),accepted=int(ready.sum()),
                correct3=int((ready&(level[j]==y[:,3])&(err<=3.)).sum()),
                correct5=int((ready&(level[j]==y[:,3])&(err<=5.)).sum()),
                enabled=int((group&masks['primary'][j]).sum()))
    return counts


def main():
    versions={mode:version(mode) for mode in MODES}
    cut,prepared=fixes()
    frozen={mode:replay(mode,cut,prepared) for mode in MODES}
    for mode,(paths,proof,cnt,stats) in frozen.items():
        groups=summarize(paths)
        previous=read('../path_align/result-'+mode)['groups']
        check(set(groups)==set(previous) and all(
            g['scores']['previous']==previous[tag]['scores']['previous'] for tag,g in groups.items()),
            'Baseline changed')
        bins=switches(paths)
        diag=diagnose(paths,proof,cut)
        check(versions[mode]==version(mode),'Input changed')
        save('result-'+mode,dict(source=versions[mode],threshold=cut,mode=mode,counts=cnt,
             groups=groups,motion=stats,switches=bins,diagnosis=diag))
        print(mode,[(k,s['pass3'],s['pass5'],groups['multi']['scores'][k]['pass5'],stats[k]['reverse'])
              for k,s in groups['all']['scores'].items()],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
