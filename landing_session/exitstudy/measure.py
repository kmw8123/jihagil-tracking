"""Post-hoc alignment. Marks are read only after replaying sensors."""
import numpy as np

SHIFTS=(0,500,1000,1500,2000)
MODELS=('baseline','slope')


def geometry(xyz,parts,k):
    i,j,kind=parts[k]
    result={'next':'terminal','turn':None,'returns':False}
    if k==len(parts)-1:
        return result
    a,b,other=parts[k+1]
    if a!=j or kind=='landing':
        raise ValueError('Unexpected interval order')
    prev=xyz[j,:2]-xyz[i,:2]
    new=xyz[a+1,:2]-xyz[a,:2]
    norm=np.linalg.norm(prev)*np.linalg.norm(new)
    if norm<=0:
        raise ValueError('Undefined horizontal turn')
    dot=float(prev@new/norm)
    angle=np.degrees(np.arccos(np.clip(dot,-1.,1.)))
    category='landing' if other=='landing' else 'reverse' if kind!=other else 'other'
    return dict(next=category,turn=angle,returns=bool(np.array_equal(xyz[i],xyz[b])))


def projection(stream):
    rows=np.array([r[:2] for r in stream],float).reshape(-1,2)
    health=np.array([r[2]!='missing' for r in stream],bool)
    if not np.isfinite(rows).all() or np.any(rows[~health]):
        raise ValueError('Invalid missing delta')
    return rows[:,0]+1j*rows[:,1],health


def movement(obs,start,end,until,partial):
    steps,ok=obs
    missing=max(0,until-len(ok))+int(np.sum(~ok[end:until]))
    item=dict(missing=missing)
    if missing:
        return item
    delta=steps[end:until]
    item.update(path=abs(delta).sum(),net=abs(delta.sum()),
                moving=int(np.count_nonzero(delta)),full=abs(delta[int(partial):]).sum())
    if ok[start:end].all():
        prev=steps[start:end].sum()
        if abs(prev)>1.e-6:
            item['along']=(delta.sum()*prev.conjugate()).real/abs(prev)
    return item


def signed_change(first,last,sign):
    if not np.isfinite(first) or not np.isfinite(last) or min(first,last)<=0:
        return None
    return sign*8434.5*np.log(first/last)


def evidence(p,start,end,until,sign,rise):
    # Positions are counts of completed ticks, so a nonzero count uses p[count-1].
    def reading(k):
        return p[k-1] if 0<k<=len(p) else np.nan
    extra=signed_change(reading(end),reading(until),sign)
    delta=signed_change(reading(start),reading(until),sign)
    out=dict(extra=extra,residual=None,plateau=None,compatible=None)
    if delta is None:
        return out
    out.update(residual=rise-delta,compatible=bool(delta>=1.5 and
               abs(delta-rise)<=max(.65,min(1.5,.15*rise))))
    last=[signed_change(reading(start),reading(k),sign) for k in range(until-2,until+1)]
    if until-2<=start or None in last:
        return out
    out['plateau']=bool(max(last)-min(last)<=.35 and abs(last[0]-last[-1])<=.12 and
        all(h>=1.5 and abs(h-rise)<=max(.65,min(1.5,.15*rise)) for h in last))
    return out


def diagnose(xyz,ms,parts,frames,p):
    if ms[0]!=0 or np.any(np.diff(ms)<=0) or len(ms)!=len(xyz):
        raise ValueError('Invalid marker clock')
    obs={k:projection(stream) for k,stream in zip(MODELS,frames,strict=True)}
    result=[]
    for k,(i,j,kind) in enumerate(parts):
        if kind=='landing':
            continue
        start,end=int(ms[i]//500),int(ms[j]//500)
        sign=1 if kind=='up' else -1
        rise=sign*(xyz[j,2]-xyz[i,2])
        length=np.linalg.norm(xyz[j,:2]-xyz[i,:2])
        if rise<=0 or length<=0 or start>=end:
            raise ValueError('Invalid flight')
        overlap=bool(ms[j]%500)
        current=geometry(xyz,parts,k)
        current.update(shifts={},partial=overlap,pre={})
        if j+1<len(ms):
            current['next_chord']=np.linalg.norm(xyz[j+1,:2]-xyz[j,:2])
        for mode,(steps,ok) in obs.items():
            seq=steps[start:end]
            if len(seq)==end-start and ok[start:end].all():
                current['pre'][mode]=dict(path=abs(seq).sum()-length,net=abs(seq.sum())-length)
        for shift in SHIFTS:
            query=ms[j]+shift
            if query>ms[-1]:
                continue
            until=int(query//500)
            row=dict(pressure=evidence(p,start,end,until,sign,rise))
            last=int(np.searchsorted(ms,query,side='right')-1)
            if last>j:
                row['later_marker']=np.linalg.norm(xyz[last,:2]-xyz[j,:2])
            for key,item in obs.items():
                row[key]=movement(item,start,end,until,overlap)
            current['shifts'][shift]=row
        result.append(current)
    return result


def stats(values):
    a=[v for v in values if v is not None]
    if not a:
        return dict(n=0)
    if not np.isfinite(a).all():
        raise ValueError('Invalid observation')
    low,mid,high=np.percentile(a,[25,50,75])
    return dict(n=len(a),mean=round(float(np.mean(a)),5),q25=round(float(low),5),
                median=round(float(mid),5),q75=round(float(high),5))


def exposure(items):
    complete=[v for v in items if not v['missing']]
    return dict(valid=len(complete),missing_ticks=int(sum(v['missing'] for v in items)),
        any_motion=sum(v['moving']>0 for v in complete),
        path=stats(v['path'] for v in complete),net=stats(v['net'] for v in complete),
        full_only_path=stats(v['full'] for v in complete),
        negative_along_prior=int(sum(v.get('along',0)<-1.e-8 for v in complete)),
        prior_axis_known=sum('along' in v for v in complete),
        path_over_1p2=int(sum(v['path']>1.2 for v in complete)))


def timing(cases,shift):
    live=[v['shifts'][shift] for v in cases if shift in v['shifts']]
    pressure=[r['pressure'] for r in live]
    residual=[p['residual'] for p in pressure if p['residual'] is not None]
    extra=[p['extra'] for p in pressure if p['extra'] is not None]
    p=dict(height_missing=len(live)-len(residual),extra_missing=len(live)-len(extra),
           additional_height=stats(extra),additional_over_0p4=int(sum(x>.4 for x in extra)),
           height_shortfall=stats(residual),height_abs_error=stats(np.abs(residual)),
           height_underrun=int(sum(x>0 for x in residual)),
           compatible=sum(q['compatible'] is True for q in pressure),
           plateau_available=sum(q['plateau'] is not None for q in pressure),
           plateau=sum(q['plateau'] is True for q in pressure))
    section=dict(in_survey=len(live),out_of_survey=len(cases)-len(live),
                 later_marker_chord=stats(r.get('later_marker') for r in live),pressure=p)
    for mode in MODELS:
        section[mode]=exposure([r[mode] for r in live])
    return section


def signal(cases):
    bins={k:[] for k in SHIFTS}
    no_data=incomplete=held=0
    for r in cases:
        screen=[(k,v['pressure']['plateau']) for k,v in r['shifts'].items()]
        if not any(state is not None for k,state in screen):
            no_data+=1
        elif len(screen)<len(SHIFTS) or any(state is None for k,state in screen):
            incomplete+=1
        else:
            first=next((k for k,state in screen if state),None)
            if first is None:
                held+=1
            else:
                bins[first].append(r['shifts'][first])
    delayed=[v for k,b in bins.items() if k for v in b]
    if no_data+incomplete+held+len(delayed)+len(bins[0])!=len(cases):
        raise ValueError('Incomplete timing accounting')
    return dict(no_reference=no_data,incomplete=incomplete,no_plateau_in_window=held,
           first_in_window={str(k):len(q) for k,q in bins.items()},
           delayed=len(delayed),**{mode:exposure([r[mode] for r in delayed]) for mode in MODELS})


def summarize(cases):
    pre={}
    for mode in MODELS:
        valid=[v['pre'][mode] for v in cases if mode in v['pre']]
        pre[mode]=dict(path_excess=stats(v['path'] for v in valid),
            net_excess=stats(v['net'] for v in valid),
            path_above=int(sum(v['path']>0 for v in valid)),
            net_above=int(sum(v['net']>0 for v in valid)),
            above_2p5=int(sum(v['path']>2.5 for v in valid)))
    return dict(n=len(cases),turn_deg=stats(r['turn'] for r in cases),
        return_same_endpoints=sum(r['returns'] for r in cases),
        next_marker_chord=stats(r.get('next_chord') for r in cases),
        partial_first_tick=sum(r['partial'] for r in cases),before=pre,
        post={str(s):timing(cases,s) for s in SHIFTS},plateau=signal(cases))
