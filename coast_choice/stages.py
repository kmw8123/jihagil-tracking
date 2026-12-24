"""Post-hoc attribution on the three existing development replays. No refitting."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.train import xy
from . import evaluate as ev,engine,model as m,MODES,save,stamp,check,read


def replay(a,view,old,predict,cut):
    proposals=m.rank(a,view,old,predict)
    position,gain,_=proposals
    screen,n=m.display(a,old,proposals,cut)
    d=m.candidates(a,old,np.arange(len(old)))
    accepted=gain>cut
    persisted=accepted & np.r_[False,accepted[:-1]] & (np.arange(len(old))>d['start']+1)
    consistent=np.r_[False,abs(position[:-1]+a['v'][1:]-position[1:])<=3.]
    stable=persisted & consistent
    check(n==int(stable.sum()),'Confirmation mismatch')
    dist=np.where(d['valid'],d['points'],np.nan+0j)
    return dict(points=dist,target=position,chosen=accepted,both=persisted,stable=stable,
                old=old,screen=screen)


def tally(previous,final,can,top,chosen,both,stable,mask):
    def c(x):
        return int((x&mask).sum())
    recovered=~previous&final
    lost=previous&~final
    possible=~previous&can
    # Disjoint reasons for initial misses, before lagged smoothing takes effect.
    hit=possible & top
    selected=hit & chosen
    ready=selected & stable
    return dict(n=c(mask),before=c(previous),after=c(final),wrong=c(~previous),
        no_candidate=c(~previous&~can),rank=c(possible&~top),cut=c(hit&~chosen),
        persistence=c(selected&~both),consistency=c(selected&both&~stable),
        ready=c(ready),ready_recovered=c(ready&final),ready_not_recovered=c(ready&~final),
        instant_gain=c(selected),instant_loss=c(previous&chosen&~top),
        kept_gain=c(recovered&selected),other_gain=c(recovered&~selected),
        loss_active=c(lost&stable&~top),loss_residual=c(lost&~stable),
        loss_despite_good_target=c(lost&stable&top),final_gain=c(recovered),final_loss=c(lost))


def grade(records,mode,reference):
    rows=[]
    for s,i,t,origin,q in records:
        y=ev.ev.truth(s,i)
        k=t.searchsorted(y[1:,0],side='right')-1
        coords=xy(y,origin)[1:]
        truth=coords[:,0]+1j*coords[:,1]
        pre=ev.ev.evaluate(t,q['old'],y,origin)
        post=ev.ev.evaluate(t,q['screen'],y,origin)
        same=(pre[:,1]==1)&np.isfinite(pre[:,0])&(k>=0)
        np.testing.assert_allclose(abs(m.coord(q['old'])[k][same]-truth[same]),pre[same,0],atol=1.e-5)
        rows.append(dict(previous=pre[:,0],final=post[:,0],same=same,
            can=np.min(np.where(np.isfinite(q['points'][k]),abs(q['points'][k]-truth[:,None]),np.inf),axis=1),
            top=abs(q['target'][k]-truth),chosen=q['chosen'][k],both=q['both'][k],stable=q['stable'][k],
            multi=np.full(len(k),np.any(np.diff(y[:,3])!=0))))
    z={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    results={}
    for name,mask in [('all',z['same']),('multi',z['same']&z['multi']),('single',z['same']&~z['multi'])]:
        table=reference['groups'][name]
        results[name]={}
        for level in (3,5):
            a=tally(*(z[key]<=level for key in ('previous','final','can','top')),
                    z['chosen'],z['both'],z['stable'],mask)
            for key in ('final','instant'):
                sub=table['delta']['primary' if key=='final' else 'instant'][str(level)]
                check((a[key+'_gain'],a[key+'_loss'])==(sub['gain'],sub['loss']),'Different paired outcomes')
            check(a['n']==table['scores']['previous']['floor_count'] and
                  a['before']==table['scores']['previous']['pass'+str(level)] and
                  a['after']==table['scores']['primary']['pass'+str(level)],'Different reference')
            results[name][str(level)]=a
    return results


def main(mode):
    check(mode in MODES,'Development only')
    kind='phone' if mode=='phone' else 'research'
    ref=read('result-'+mode)
    source=ev.version(mode,kind)
    check(source==ref['source'],'Stale results')
    source.update(stamp('stages.py result-'+mode+'.json ../tracking/train.py'))
    doc=read('weights-'+kind)
    model=engine.compile_bank(doc['model'])
    records=[]
    for s,i,a,view,old,origin in ev.prior.inputs(mode):
        records.append((s,i,a['t'],origin,replay(a,view,old,model,doc['threshold'])))
    check(len(records)==ref['counts']['walks'] and sum(len(q[2]) for q in records)==ref['counts']['ticks'],
          'Incomplete replay')
    data=grade(records,mode,ref)
    check(stamp(' '.join(source))==source,'Files changed')
    save('stages-'+mode,dict(source=source,mode=mode,groups=data))
    print(mode,data['multi']['5'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
