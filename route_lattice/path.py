"""Score multiple trajectory translations against held-route magnetic and Wi-Fi maps."""
import numpy as np
from route_vote.audit import state,history

LAG=np.array([0,1,2,4,6,8,12,16,20,24,32,40,48,60])
TOP=4
BEAMS=12
MAXLEN=int(LAG[-1]+1)


def context(prior,v,pts,p,obs,atlas):
    n=len(v)
    if (prior.shape!=(n,3) or pts.shape!=(len(pts),3) or len(pts)<TOP or p.shape!=(n,len(pts))
        or not np.isfinite(v).all() or not np.isfinite(p).all() or (p<0).any()
        or obs['wifi'].shape!=(n,len(atlas.data['keys'])) or obs['field'].shape!=(n,3)
        or not np.isfinite(obs['wifi']).all() or not np.isfinite(obs['field']).all()):
        raise ValueError('Invalid observation dimensions')
    s=state(dict(prior=prior,v=v),pts,p,TOP)
    a=atlas.data
    sim=obs['wifi']@a['wifi'].T
    match=np.where(prior[:,2,None]==a['pts'][None,:,2],sim,0.)
    peak=match.argmax(1)
    pos=a['pts'][:,0]+1j*a['pts'][:,1]
    s.update(obs=obs,cos=sim,high=match.max(1),best=pos[peak])
    return s


def branches(s,i):
    """Propose distinct translations. All lags refer to the current floor only."""
    n=len(i)
    loc,w,move,length,active=history(s,i,LAG)
    j=np.maximum(i[:,None]-LAG,s['start'][i,None])
    same=i[:,None]-LAG>=s['start'][i,None]
    move=np.where(same,move,0j)
    length=np.where(same,length,0.)
    age=LAG*.5
    past=s['high'][j]
    radio=s['obs']['radio'][j] & active & (past>.05)
    guess=s['best'][j]+move
    seeds=np.concatenate([loc.reshape(n,-1),guess,s['z'][i,None]],axis=1)
    weight=np.concatenate([w.reshape(n,-1),.2*past**3*radio,np.full((n,1),.04)],axis=1)
    weight[:,:-1]*=np.r_[np.repeat(np.exp(-age/12.),TOP),np.exp(-age/12.)]
    # Avoid averaging different aisles. Carry the strongest modes and then insert
    # independent recent survey anchors, even when they are not the current mode.
    dist=abs(seeds[:,:,None]-seeds[:,None,:])
    support=(weight[:,None,:]*np.exp(-.5*(dist/3.5)**2)).sum(2)
    merit=np.where(weight>0.,support+.6*weight,-1.)
    row=np.arange(n)
    modes=[]
    for b in range(BEAMS):
        if b==BEAMS-2:
            # Keep the raw motion-map prior as a separate possibility.
            k=np.full(n,seeds.shape[1]-1)
        elif b==BEAMS-1:
            k=np.full(n,TOP*len(LAG))
        else:k=merit.argmax(1)
        valid=merit[row,k]>=0.
        close=dist[row,k]
        group=np.exp(-.5*(close/2.3)**2)*weight
        z=(seeds*group).sum(1)/group.sum(1).clip(1.e-10)
        center=.35*seeds[row,k]+.65*z
        modes.append((np.where(valid,center,s['z'][i]),valid))
        merit=np.where(valid[:,None]&(close<2.7),-1.,merit)
    return np.stack([m[0] for m in modes],1),np.stack([m[1] for m in modes],1),j,loc,w,move,length


def extract(s,atlas,i):
    if not len(i) or (i<0).any() or (i>=len(s['ok'])).any() or not s['ok'][i].all():
        raise ValueError('Missing level')
    z,valid,j,loc,w,motion,length=branches(s,i)
    allowed=i[:,None]-LAG>=s['start'][i,None]
    source=z[:,:,None]-motion[:,None]
    level=s['level'][i,None,None]
    ix,d=atlas.project(source,level)
    a=atlas.data
    obs=s['obs']
    kernel=np.exp(-.5*(d/2.2)**2)*(d<8.)
    wi=kernel*np.minimum(1.,a['nr'][ix]/5.)
    mi=kernel*np.minimum(1.,a['nm'][ix]/5.)
    magtotal=mi.sum(3)
    witotal=wi.sum(3)
    cosine=s['cos'][j[:,None,:,None],ix]
    match=(cosine*wi).sum(3)/witotal.clip(1.e-7)
    best=np.where(wi>1.e-5,cosine,0.).max(3)
    mag=(a['mag'][ix]*mi[...,None]).sum(3)/magtotal[...,None].clip(1.e-7)
    spread=(a['dev'][ix]*mi[...,None]).sum(3)/magtotal[...,None].clip(1.e-7)
    residual=mag-obs['field'][j][:,None]
    error=(abs(residual)/(spread+4.)).clip(0.,8.)
    relative=abs(residual-residual[:,:,:1]).clip(0.,60.)
    diff=abs(z[:,:,None,None]-loc[:,None])
    tight=(np.exp(-.5*(diff/2.2)**2)*w[:,None]).sum(3)
    soft=(np.exp(-.5*(diff/(3.5+.15*length[:,None,:,None]))**2)*w[:,None]).sum(3)
    prior=abs(source-s['z'][j][:,None])
    wr=obs['radio'][j][:,None]&(witotal>1.e-5)
    mr=obs['mag'][j][:,None]&(magtotal>1.e-5)
    one=np.ones(z.shape)
    vec=[one*(allowed.sum(1)[:,None]),one*(length*allowed).max(1)[:,None],
         np.log1p(prior[:,:,0]),tight[:,:,0],soft[:,:,0],np.where(allowed[:,None],d[:,:,:,0],8.).min(2).clip(0.,8.)]
    for window in (1.8,8.,20.):
        h=allowed[:,None]*np.exp(-LAG[None,None]/(2.*window))
        def avg(x,mask=True):
            b=h*mask
            return one*(b*x).sum(2)/b.sum(2).clip(1.e-8)
        raw=[avg(tight),avg(soft),avg(soft/(.01+w.sum(2)[:,None])),
             avg(soft>.04),avg(np.log1p(prior)),avg(d[:,:,:,0].clip(0.,8.)),avg(wr),
             avg(match,wr),avg(best,wr),avg(match-s['high'][j][:,None],wr),
             avg(mr),avg(error.mean(3),mr),avg(error[:,:,:,0],mr),avg(error[:,:,:,1],mr),
             avg(relative.mean(3),mr&mr[:,:,:1]),avg(spread.mean(3),mr)]
        vec.extend(raw)
        for h0 in (raw[0],raw[1],raw[4],raw[5],raw[7],raw[9],raw[11],raw[14]):
            vec.append(h0-(h0*valid).sum(1,keepdims=True)/valid.sum(1,keepdims=True))
    x=np.stack(vec,axis=-1)
    return z,valid,np.where(valid[:,:,None],x,0.).astype('f4')
