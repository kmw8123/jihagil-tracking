"""One online state, no past output revisions and no route matching."""
import numpy as np
from .train import course,encode

def packet(tree,g,t,start,raw):
    i,stamps,z,r,x=encode(g,t,start,raw)
    estimated=np.expm1(tree.predict(x)) if len(x) else np.empty(0)
    return (i,stamps,z,r,x),estimated

def combine(t,raw,start,levels,slope,messages,profile,radio=None,stairs=None,valid_barometer=None):
    # Accuracy values represent a scale used for weighting, not a 95% bound.
    (ids,_,z,r,_),est=messages
    threshold=0 if profile=='off' else int(profile.split('_')[-1])
    learned=profile.startswith('learned')
    active={}
    if threshold:
        for j,i in enumerate(ids):
            width=max(3.,r[j],est[j] if learned else 0.)
            if width<=threshold:active[i]=(z[j],width)
    result=np.full_like(raw,np.nan)
    pt=shown=0j
    level=start[3]
    sigma=.5
    since=0.
    last={}
    used=dict(gnss=0,radio=0,stairs=0,rejected=0,limited=0)
    events=np.zeros((len(t),3),dtype=bool)
    for i,step in enumerate(course(raw)):
        if not np.isfinite(raw[i]).all():continue
        prev=level
        if raw[i,2] in levels:level=raw[i,2]
        pt+=step
        since+=abs(step)
        choices=[]
        if i in active:choices.append(('gnss',*active[i]))
        if radio is not None and radio[i] is not None:
            c,fl,s=radio[i]
            if fl==level:choices.append(('radio',c,s))
        # A level change alone is not a measured stair crossing. Require fresh
        # pressure and a plausible, unique connection in both plans.
        if (stairs and abs(level-prev)==1 and valid_barometer is not None and
            np.all(valid_barometer[i:i+2])):
            a,b=stairs.get(prev,{}),stairs.get(level,{})
            candidates=[]
            for key in sorted(a.keys() & b.keys()):
                near=min(abs(pt-a[key]),abs(pt-b[key]))
                if near<=min(18.,max(6.,2.*np.hypot(sigma,since*slope))):
                    candidates.append((near,b[key]))
            candidates.sort(key=lambda x:x[0])
            if candidates and (len(candidates)==1 or candidates[1][0]>candidates[0][0]+5.):
                choices.append(('stairs',candidates[0][1],4.))
        for kind,fix,width in sorted(choices,key=lambda item:item[2]):
            if t[i]-last.get(kind,-np.inf)<3.:continue
            radius=np.hypot(sigma,slope*since)
            diff=fix-pt
            robust=max(1.,abs(diff)/(2.*np.hypot(radius,width)))
            if robust>2.5:
                used['rejected']+=1
                continue
            gain=radius**2/(radius**2+(width*robust)**2)
            pt+=diff*gain
            sigma=max(.5,np.sqrt(1.-gain)*radius)
            since=0.
            last[kind]=t[i]
            used[kind]+=1
            events[i,('gnss','radio','stairs').index(kind)]=True
            break
        # Cap displayed displacement, not the measurement innovation.
        u=pt-shown
        if abs(u)>1.5:used['limited']+=1
        shown+=u*min(1.,1.5/max(1e-10,abs(u)))
        result[i]=(shown.real,shown.imag,level)
    return result,used,events
