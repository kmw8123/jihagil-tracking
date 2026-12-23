"""Post-hoc projections. All streams are frozen before markers are read."""
from collections import Counter
import json
import numpy as np
from segment_motion import evaluation as upstream
from tracking.train import xy
from . import MODES,SITES,HERE,source,read,check


def norm(v):
    return v/np.maximum(abs(v),1.e-12)


def recent(v,level,n):
    """Net movement vs. arc length over n increments ending at each tick."""
    check(n>0 and len(v)==len(level) and np.isfinite(v).all() and np.isfinite(level).all(),
          'Invalid motion')
    i=np.arange(len(v))
    reset=np.maximum.accumulate(np.where(np.r_[True,np.diff(level)!=0],i,0))
    left=np.maximum(reset,i-n)
    u=np.cumsum(v)
    path=np.cumsum(abs(v))
    move=u-u[left]
    ratio=abs(move)/np.maximum(1.e-10,path-path[left])
    enough=i-left==n
    usable=enough&(abs(move)>=2.)
    return dict(move=move,enough=enough,usable=usable,reliable=usable&(ratio>=.7))


def projection(error,axis):
    check(error.shape==axis.shape and np.isfinite(error).all() and (abs(axis)>1.e-10).all(),
          'Unusable axis')
    z=error*norm(axis).conj()
    np.testing.assert_allclose(abs(z),abs(error),atol=1.e-8,rtol=0.)
    a,b=z.real,z.imag
    parallel=abs(a)>abs(b)+1.e-9
    side=abs(b)>abs(a)+1.e-9
    return z,np.where(parallel,np.sign(a),np.where(side,2,0))


def components(positions,true,steps):
    check(len(true)==len(positions)+1==len(steps)+1,'Endpoint alignment')
    error=positions-true[1:]
    prev=np.r_[0j,error[:-1]]
    chord=np.diff(true)
    motion=steps-chord
    correction=np.diff(np.r_[true[0],positions])-steps
    np.testing.assert_allclose(prev+motion+correction,error,rtol=0.,atol=1.e-7)
    return dict(error=error,inherited=prev,motion=motion,correction=correction,chord=chord,
                carry=prev+motion,cumulative=np.cumsum(motion))


def rows(t,origin,v,s,grid,display,y):
    check(t.shape==v.shape and len(display)==len(v) and np.allclose(np.diff(t),.5,atol=1.e-6,rtol=0.),
          'Clock')
    k=t.searchsorted(y[1:,0],side='right')-1
    check((k>=0).all() and (np.diff(k)>0).all() and (y[1:,0]-t[k]<=.501).all(),'Stale display')
    p=xy(y,origin)
    true=p[:,0]+1j*p[:,1]
    coord=lambda a:a[k,0]+1j*a[k,1]
    steps=np.diff(np.r_[0j,np.cumsum(v)[k]])
    r=components(coord(display),true,steps)
    score=upstream.ev.evaluate(t,display,y,origin)
    np.testing.assert_allclose(score[:,0],abs(r['error']),atol=1.e-8,rtol=0.)
    change=np.diff(y[:,3])!=0
    short=abs(r['chord'])<5.
    r.update(change=change,short=short,multi=np.full(len(k),change.any()),
             floor=score[:,1]==1,miss=abs(r['error'])>5.,prior=coord(s)-true[1:],
             grid=coord(grid)-true[1:],prev_right=np.r_[True,score[:-1,1]==1])
    np.testing.assert_array_equal(grid[:,2],display[:,2])
    for sec in (4,6,8):
        ax=recent(v,display[:,2],2*sec)
        r.update({key+str(sec):value[k] for key,value in ax.items()})
    return r


def number(x):
    return round(float(x),4)


def median(x):
    return number(np.median(x)) if len(x) else None


def count(mask):
    return int(mask.sum())


def axis_summary(d,keep,axis):
    z,category=projection(d['error'][keep],axis[keep])
    a,b=abs(z.real),abs(z.imag)
    return dict(n=len(z),behind=count(category==-1),ahead=count(category==1),
        side=count(category==2),tie=count(category==0),parallel_median_m=median(a),
        side_median_m=median(b),parallel_only5=count((a>5)&(b<=5)),
        side_only5=count((b>5)&(a<=5)),both5=count((a>5)&(b>5)),
        neither5=count((a<=5)&(b<=5)))


def interaction(d,keep):
    a=d['chord'][keep]
    b=d['move6'][keep]
    degrees=np.degrees(abs(np.angle(a*b.conj())))
    sa=projection(d['error'][keep],a)[1]
    sb=projection(d['error'][keep],b)[1]
    return dict(n=len(a),angle_median=median(degrees),over45=count(degrees>45.),
                over90=count(degrees>90.),same_category=count(sa==sb),
                changed_dominance=count((abs(sa)==1)!=(abs(sb)==1)))


def decompose(d,keep):
    p={k:x[keep] for k,x in d.items()}
    error=abs(p['error'])
    axis=norm(p['error'])
    detail={}
    for k in ('inherited','motion','carry','correction','cumulative','prior','grid','error'):
        r=abs(p[k])
        detail[k]=dict(median_m=median(r),outside=count(r>5.),closer=count(r+1.e-6<error),
                       farther=count(r>error+1.e-6))
    # Projection along residual is an exact signed sum, not causal attribution.
    q=np.stack([(p[k]*axis.conj()).real for k in ('inherited','motion','correction')],axis=1)
    np.testing.assert_allclose(q.sum(1),error,rtol=0.,atol=1.e-7)
    winner=(q>=q.max(1,keepdims=True)-1.e-7)
    unique=winner.sum(1)==1
    largest={name:count(unique&winner[:,j]) for j,name in enumerate(('inherited','motion','correction'))}
    largest['tied']=count(~unique)
    return dict(n=len(error),positions=detail,largest_along_residual=largest,
                prior_floor_wrong=count(~p['prev_right']),previous_hit=count(p['prev_right']&(abs(p['inherited'])<=5.)))


def groups(d,selection):
    chord=d['chord']
    stable=selection&~d['change']&~d['short']
    usable=d['usable6']
    reliable=d['reliable6']
    axes={
        'chord':(stable,chord),
        'transition':(selection&d['change']&~d['short'],chord),
        'recent':(selection&usable,d['move6']),
        'straight':(selection&reliable,d['move6']),
        'recent_transition':(selection&d['change']&usable,d['move6']),
        'recent_short':(selection&~d['change']&d['short']&usable,d['move6']),
        'straight4':(selection&d['reliable4'],d['move4']),
        'straight8':(selection&d['reliable8'],d['move8']),
        'common_chord':(stable&reliable,chord),
        'common_recent':(stable&reliable,d['move6'])}
    return dict(n=count(selection),change=count(selection&d['change']),
        short=count(selection&~d['change']&d['short']),
        short_change=count(selection&d['change']&d['short']),
        history_short=count(selection&~d['enough6']),
        low_motion=count(selection&d['enough6']&~usable),
        curve=count(selection&usable&~reliable),
        axes={k:axis_summary(d,m,a) for k,(m,a) in axes.items()},
        agreement=interaction(d,stable&reliable),
        decomposition=decompose(d,selection),same_level_long=decompose(d,stable))


def summary(data):
    d={k:np.concatenate([r[k] for r in data]) for k in data[0]}
    wrong=d['floor']&d['miss']
    masks={'all':np.ones(len(wrong),bool),'multi':d['multi'],'single':~d['multi']}
    result={}
    for label,sel in masks.items():
        right=sel&d['floor']
        failures=right&d['miss']
        carry=abs(d['carry'])<=5.
        passed=right&~d['miss']
        result[label]=dict(n=count(sel),floor=count(right),pass5=count(passed),
            outside=groups(d,failures),inside=decompose(d,passed),
            carry_gain=count(passed&~carry),carry_loss=count(failures&carry))
    return result,d


def freeze(mode):
    check(mode in MODES,'Unsupported mode')
    out={}
    for s,i,a,grid,old,origin in upstream.inputs(mode):
        check(s in SITES and (s,i) not in out and set(a)=={'t','s','v','z','score'},'Unexpected input')
        out[s,i]=a['t'],origin,a['v'],a['s'],grid,old
    check(len(out)==63 and sum(len(x[0]) for x in out.values())==56533,'Incomplete development')
    return out


def main():
    stamp=source()
    fixed={mode:freeze(mode) for mode in MODES}
    research,phone=(fixed[m] for m in MODES)
    check(research.keys()==phone.keys(),'Pair alignment')
    data={m:[] for m in MODES}
    routes=set()
    for site,i in research:
        x=research[site,i]
        b=phone[site,i]
        np.testing.assert_array_equal(x[0],b[0])
        np.testing.assert_allclose(x[1],b[1],rtol=0.,atol=1.e-8)
        y=upstream.ev.truth(site,i)
        route=upstream.ev.points(y)
        routes.add((site,min(route,route[::-1])))
        for m in MODES:
            data[m].append(rows(*fixed[m][site,i],y))
    scores={}
    masks=[]
    for m in MODES:
        scores[m],d=summary(data[m])
        masks.append(d['multi']&d['miss']&d['floor'])
        print(m, scores[m]['multi']['outside']['axes'],flush=True)
    check(stamp==source() and len(routes)==25,'Source or split changed')
    doc=dict(source=stamp,walks=len(research),routes=len(routes),ticks=56533,
             shared_multilevel_misses=count(masks[0]&masks[1]),modes=scores)
    out=json.dumps(doc,indent=1,allow_nan=False)+'\n'
    check(len(out.encode())<180000,'Unexpected report size')
    dest=HERE/'aggregate.json'
    if dest.exists():
        check(doc==read('aggregate'),'Different aggregate')
    else:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            f.write(out)


if __name__=='__main__':
    main()
