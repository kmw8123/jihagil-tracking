"""Generate screens and candidate sets before opening any evaluation markers."""
import sys
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.train import xy
from coast_choice import evaluate as control
from route_transfer import site17
from future_risk import trees
from . import model as m,fit,field,diagnose,MODES,check,stamp,save,read


def version(mode,kind):
    src=fit.version()|stamp('evaluate.py diagnose.py weights-'+kind+'.json fit-'+kind+'.json '
        '../segment_motion/evaluation.py ../segment_motion/prepare.py ../segment_motion/streams.json '
        '../tracking/evaluate.py ../tracking/train.py ../route_transfer/site17.py ../recorder_channels/evaluate.py '
        '../paired/score.py ../coast_choice/evaluate.py ../coast_choice/result-'+mode+'.json '
        '../coast_choice/stages-'+mode+'.json ../future_risk/result-'+mode+'.json')
    if mode!='research':
        src|=stamp('../segment_motion/cache.py ../segment_motion/input-'+mode+'.json')
    return src


def play(atlas,a,view,base,mag,ok,predict,threshold,n):
    a={k:a[k][:(n+1)//2] if k in ('score','z') else a[k][:n] for k in ('score','z','s','v','t')}
    base=base[:n]
    data=m.inputs(atlas,a,view[:n],base,mag[:n],ok[:n])
    choice=m.choose(data,predict)
    limits=dict(primary=threshold,fixed=.05,positive=0.)
    screens=dict(previous=base)
    used={}
    for k,b in limits.items():
        screens[k],used[k]=m.display(a,base,choice,b)
    old=m.old.candidates(a,base,np.arange(n))
    return screens,used,choice,dict(options=data['points'],valid=data['valid'],reverse=data['reverse'],
                                 coast=np.where(old['valid'],old['points'],np.nan+0j))


def replay(mode,predict,boundary):
    outside=mode=='external'
    p=fit.sv.rt.p
    ready=site17.ready if outside else p.ready
    src=ready()
    maps={}
    sizes={}
    counts=Counter()
    active=Counter()
    records=[]
    frozen=[]
    for s,i,a,view,base,origin in control.prior.inputs(mode):
        if s not in maps:
            rows=site17.training(s,src) if outside else p.train(s,src)
            atlas=field.Atlas([field.routes(w) for w in rows])
            maps[s]=atlas,origin
            rev=atlas.data['reverse']
            sizes[s]=dict(walks=len(rows),forward=int((~rev).sum()),backward=int(rev.sum()))
            print(mode,s,sizes[s],flush=True)
        atlas,first=maps[s]
        np.testing.assert_array_equal(first,origin)
        if outside:
            w=site17.load(s,site17.codes(s,'validation')[i],src)
        else:
            w=p.load((s,'validation',i),src)
        check('mark' not in w and 'z' not in w and 'POSI' not in w,'Unexpected label')
        np.testing.assert_allclose(a['t'],w['t'],atol=1.e-6,rtol=0.)
        def run(size):
            return play(atlas,a,view,base,w['mag'],w['valid'],predict,boundary,size)
        screens,uses,choice,info=run(len(base))
        for cut in (len(base)//2,len(base)//2+1):
            sh,_,early,other=run(cut)
            for x,y in zip(choice,early,strict=True):
                np.testing.assert_array_equal(x[:cut],y)
            for k,v in screens.items():
                np.testing.assert_array_equal(v[:cut],sh[k])
            for k,v in info.items():
                np.testing.assert_array_equal(v[:cut],other[k])
            counts.update(cuts=1)
        active.update(uses)
        available=info['valid']
        v=choice[1]>boundary
        counts.update(walks=1,ticks=len(base),eligible=int(available.any(1).sum()),
                      options=int(available.sum()),chosen=int(v.sum()),
                      backward=int(info['reverse'][np.flatnonzero(v),choice[2][v]].sum()))
        records.append((s,i,a['t'],origin,screens,choice))
        frozen.append(info)
    check(ready()==src and (counts['walks'],counts['ticks'])==((9,14739) if outside else (63,56533)),
          'Missing inputs')
    return records,frozen,sizes,counts,active


def attribution(mode,records,frozen,boundary):
    parts=[]
    for (site,i,t,origin,screens,choice),q in zip(records,frozen,strict=True):
        truth=control.ev.truth(site,i)
        ix=t.searchsorted(truth[1:,0],side='right')-1
        coords=xy(truth,origin)[1:]
        pos=coords[:,0]+1j*coords[:,1]
        old=screens['previous']
        valid=control.ev.evaluate(t,old,truth,origin)
        same=(ix>=0)&(valid[:,1]==1)&np.isfinite(valid[:,0])
        def error(z):
            return np.where(np.isfinite(z)&same,abs(z-pos),np.inf)
        def distance(z):
            return np.where(np.isfinite(z)&same[:,None],abs(z-pos[:,None]),np.inf)
        baseline=m.old.coord(old)[ix]
        proposal=np.where(choice[1][ix]>boundary,choice[0][ix],baseline)
        np.testing.assert_allclose(abs(baseline[same]-pos[same]),valid[same,0],atol=1.e-5)
        parts.append(dict(previous=error(baseline),final=error(m.old.coord(screens['primary'])[ix]),
             instant=error(proposal),options=distance(q['options'][ix]),valid=q['valid'][ix],
             reverse=q['reverse'][ix],coast=distance(q['coast'][ix]),
             multi=np.full(len(ix),np.any(np.diff(truth[:,3])!=0))))
    merged={k:np.concatenate([row[k] for row in parts]) for k in parts[0]}
    coast=merged.pop('coast')
    # Four matched slots, and separately the union including all 14 earlier options.
    result=diagnose.summarize(**merged,coast=coast[:,[8,9,10,11]])
    before=merged['previous']
    original=read('../coast_choice/stages-'+mode)
    for key,mask in [('all',np.ones(len(before),bool)),('multi',merged['multi']),('single',~merged['multi'])]:
        for radius in (3,5):
            fail=mask&np.isfinite(before)&(before>radius)
            prior=fail&(coast<=radius).any(1)
            fresh=fail&((merged['options']<=radius)&merged['valid']).any(1)
            row=result[key][str(radius)]
            base=original['groups'][key][str(radius)]
            check(int(prior.sum())==base['wrong']-base['no_candidate'],'Previous coverage')
            row.update(previous14=int(prior.sum()),new_beyond14=int((fresh&~prior).sum()),
                       neither=int((fail&~prior&~fresh).sum()))
    return result


def main(mode):
    check(mode in MODES,'Development only')
    kind='phone' if mode=='phone' else 'research'
    src=version(mode,kind)
    bank=read('weights-'+kind)
    check(bank['mode']==kind and bank['source']==fit.version() and bank['threshold'] in m.CUTS,
          'Changed training')
    boundary=bank['threshold']
    def predict(x):
        return trees.predict(bank['model'],x)
    records,frozen,sizes,counts,active=replay(mode,predict,boundary)
    summary=control.grade(mode,records,boundary)
    audit=attribution(mode,records,frozen,boundary)
    for tag,g in audit.items():
        for key,row in g.items():
            scores=summary['groups'][tag]['scores']
            for k,arm in [('before','previous'),('after','primary'),('instant','instant')]:
                check(row[k]==scores[arm]['pass'+key],'Mismatched diagnostic')
    check(src==version(mode,kind),'Inputs changed')
    print(mode,'multi',audit['multi']['5'],flush=True)
    save('result-'+mode,dict(mode=mode,source=src,threshold=boundary,primary='primary',
          survey=sizes,counts=counts,activity=active,diagnosis=audit,**summary))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
