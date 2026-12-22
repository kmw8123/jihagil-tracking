"""All development walks and all measured reference points. Read labels after replay."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from motion_consistency.evaluate import summarize
from signal_match.score import seq,known,undirected
from . import score,follow,train
from .score import ctl,HERE,OUT,hashfile,verified,read,MODES
from .pool import K


def signature():
    return dict(predictions=score.signature(),
                **{k:hashfile(HERE/(k+'.py')) for k in ('follow','evaluate')})


def hard_set(views,i,q,f):
    same=views['fast']['screen'][i,2]==f
    good=[]
    for a in views.values():
        s=a['screen'][i]
        good.append((s[:,2]==f)&(abs(ctl.pos(s)-q)<=5.))
    return same&~np.logical_or.reduce(good)


def opportunities(w,p,decision,view,i,q,f,hard,novel):
    s=w['screen']
    level=s[:,2]
    position=ctl.pos(s)
    same=level[i]==f
    base=abs(position[i]-q)<=5.
    recover=same&~base
    final=same&(abs(ctl.pos(view)[i]-q)<=5.)
    # How often was an alternative already close and then lost?
    raw=abs(p['z'][i]-q[:,None])<=5.
    keep=p['ok'][i]&raw
    first=keep[:,[0,K]].any(1)
    selected=decision['available'][i]&(abs(decision['z'][i]-q)<=5.)
    urgent=decision['select'][i]
    lag=np.arange(8,25)
    r=i[:,None]-lag
    j=r.clip(0)
    start=np.cumsum(np.r_[True,(level[1:]!=level[:-1])|~p['usable'][1:]|~p['usable'][:-1]])
    reachable=(r>=0)&(start[i,None]==start[j])&(abs(position[j]-q[:,None])<=5.+lag*1.5)
    v=np.cumsum(w['active'])
    move=v[i,None]-v[j]
    dist=abs(p['z'][j]+(1.+p['g'][j])*move[:,:,None]-q[:,None,None])
    any_early=reachable&(p['ok'][j]&(dist<=5.)).any(2)
    best_early=reachable&decision['available'][j]&(abs(decision['z'][j]+
                     (1.+decision['gain'][j])*move-q[:,None])<=5.)
    good_early=best_early&decision['select'][j]
    c=Counter()
    for name,group in [('miss',recover),('hard',hard&same),('hit',base&same)]:
        for item,cond in [('total',np.ones(len(i),bool)),('in_pool',keep.any(1)),
                          ('first_only',first),('raw_motion',keep[:,:K].any(1)),
                          ('leader',selected),('accepted_leader',selected&urgent),
                          ('wrong_leader_accepted',~selected&urgent),
                          ('at_4_to_12',any_early.any(1)),('earlier_leader',best_early.any(1)),
                          ('earlier_accepted',good_early.any(1)),('final',final)]:
            c[name+'_'+item]=int((group&cond).sum())
    c.update(new_edge=int(novel.sum()),edge_hits=int((novel&final).sum()),
       edge_prior=int((novel&same&base).sum()))
    return c


def playback(job,w,files):
    l=verified(score.file(job,w[0],False),files)
    short=verified(score.file(job,w[0],True),files)
    screen=w[1]
    views={'baseline':screen['screen']}
    counts={}
    for key in follow.POLICIES:
        v,d=follow.render(screen,short if key=='recent' else l,key)
        views[key]=v
        if key=='pool':
            main=d
        counts[key]=Counter(supported=int(d['available'].sum()),qualified=int(d['select'].sum()),
           active=int(d['active'].sum()),corrected_motion=int((d['active']&(d['key']>=K)).sum()))
    return views,counts,l,main


def main():
    files=score.predictions()
    controls=ctl.load_control()
    prior=ctl.result('audit')
    sig=ctl.manifest()
    info=dict(source=signature(),training=train.trained()[0],modes={})
    rows={k:[] for k in MODES}
    moves={k:{} for k in MODES}
    events={k:{a:Counter() for a in follow.POLICIES} for k in MODES}
    audit={k:Counter() for k in MODES}
    for j,job in enumerate(ctl.pm.jobs()):
        d=ctl.get(job,sig)
        w={m:verified(ctl.path(job,m),controls) for m in MODES}
        results={m:playback(job,(m,w[m]),files) for m in MODES}
        with np.load(ctl.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,q=ctl.pm.clock(d,y)
        hard=hard_set(w,i,q,y[1:,3])
        sequence=seq(y)
        edges=known(job[0])[1]
        novel=np.array([undirected(e) not in edges for e in zip(sequence,sequence[1:])])
        for m,(views,c,b,decision) in results.items():
            for key,v in views.items():
                moves[m].setdefault(key,Counter()).update(ctl.motion(w[m],v))
                if key!='baseline':
                    events[m][key].update(c[key])
            rows[m].append(ctl.score_walk(job,d,views))
            audit[m].update(opportunities(w[m],b,decision,views['pool'],i,q,y[1:,3],hard,novel))
        if j%15==14:
            print('walks',j+1,flush=True)
    for mode in MODES:
        print(mode)
        results=summarize(rows[mode],moves[mode])
        if results['scores']['baseline']!=prior['modes'][mode]['score']:
            raise ValueError('Different baseline')
        print('proposal audit',dict(audit[mode]),flush=True)
        info['modes'][mode]=dict(results,events=events[mode],diagnosis=audit[mode])
    if signature()!=info['source']:
        raise ValueError('Results changed during replay')
    (OUT/'evaluation.json').write_text(json.dumps(info,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
