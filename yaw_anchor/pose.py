"""Causal five-scale heading filter. A separate translation is retained for each hypothesis."""
from collections import defaultdict
import numpy as np
from scipy.ndimage import distance_transform_edt
from sequence_match.samples import anchors
from . import check

SCALES=np.array([.82,.92,1.02,1.12,1.22])
ANGLES=48
U=np.exp(1j*2*np.pi*np.arange(ANGLES)/ANGLES)
DIRECTIONS=(SCALES[:,None]*U).ravel()
PRIOR=np.repeat(.5*((SCALES-1.)/.135)**2,ANGLES)
CASES=('map','gps','sparse','radio','combined')
ARMS=('turn','rebase','joint','capped')
PITCH=.65


class Floor:
    def __init__(self,z):
        check(np.isfinite(z).all() and len(z),'Empty footprint')
        self.origin=np.min(z.real)+1j*np.min(z.imag)-(10.+10j)
        a,b=self.index(z)
        shape=int(a.max()+18),int(b.max()+18)
        check(shape[0]*shape[1]<4000000,'Survey exceeds footprint')
        grid=np.ones(shape,dtype=bool)
        grid[a,b]=False
        i,j=distance_transform_edt(grid,return_distances=False,return_indices=True)
        self.near=self.origin+PITCH*(i+1j*j)

    def index(self,z):
        q=(z-self.origin)/PITCH
        return np.rint(q.real).astype(int),np.rint(q.imag).astype(int)

    def find(self,z):
        i,j=self.index(z)
        return self.near[i.clip(0,self.near.shape[0]-1),j.clip(0,self.near.shape[1]-1)]


def geometry(rows):
    clouds=defaultdict(list)
    for w in rows:
        a=anchors(w)
        for floor in np.unique(w['mark'][:,3]):
            clouds[floor].append(w['z'][w['mark'][:,3]==floor])
            good=a['ok']&(a['floor']==floor)&(a['error']<2.5)
            clouds[floor].append(a['z'][good])
        for i,delta in enumerate(np.diff(w['z'])):
            f,g=w['mark'][i:i+2,3]
            if f==g and .1<abs(delta)<=36.:
                clouds[f].append(w['z'][i]+np.linspace(0.,1.,1+int(np.ceil(abs(delta)*3)))*delta)
    return {floor:Floor(np.concatenate(blocks)) for floor,blocks in clouds.items()}


def cap(loc,start):
    p=start
    y=np.empty_like(loc)
    for i,z in enumerate(loc):
        step=z-p
        p+=step*min(1.,1.5/max(abs(step),1.e-9))
        y[i]=p
    return y


def normcost(a):
    return np.log1p(a*a)


def replay(w,atlas,full,sparse,modes=CASES):
    check(set(w)=={'v','begin','level','f','gps','error','valid'} and
          len(modes)==len(set(modes)) and set(modes)<=set(CASES),'Unexpected query input')
    v=w['v']
    n=len(v)
    begin=w['begin'].item()
    check(len(v) and np.isfinite(v).all() and np.isfinite(begin),'Invalid clock')
    shape=(len(modes),len(DIRECTIONS))
    q=np.full(shape,begin,dtype=complex)
    energy=np.zeros(shape)
    uncertainty=np.full(shape,1.2)
    satellite=np.array([m in ('gps','sparse','combined') for m in modes])
    target=np.zeros((n,len(modes),2),dtype=complex)
    power=np.zeros_like(target.real)
    for j,m in enumerate(modes):
        if m in ('combined','radio','sparse'):
            src=sparse if m=='sparse' else full
            target[:,j]=src['point']
            power[:,j]=src['trust']
    lastgps=-30
    post=np.zeros((n,len(modes)),complex)
    heading=np.zeros_like(post)
    concentration=np.zeros_like(post.real)
    map_score=np.zeros_like(post.real)
    mu=np.arange(len(modes))
    # Per-step likelihoods are intentionally capped for correlated observations.
    for i,u in enumerate(v):
        q+=DIRECTIONS*u
        uncertainty=np.minimum(100.,uncertainty+.045+.23*abs(u))
        energy*=.986
        if i%2==0 and w['valid'][i] and abs(u)>.03:
            nearest=atlas[w['f'][i]].find(q)
            err=nearest-q
            dist=abs(err)
            energy+=.26*np.minimum(5.,normcost(dist/2.8))
            q+=err*(.095/(1.+(dist/3.8)**2))
        if i-lastgps>=6 and w['error'][i]<=50. and np.isfinite(w['gps'][i]):
            lastgps=i
            radius=max(12.,w['error'][i])
            error=w['gps'][i]-q
            e=abs(error)/radius
            energy[satellite]+=.82*np.minimum(5.,normcost(e[satellite]))
            gain=np.minimum(.105,uncertainty/(uncertainty+radius*radius))
            gain*=satellite[:,None]/(1.+(e/2.5)**2)
            q+=gain*error
            uncertainty*=1.-gain
        for h in range(2):
            prob=power[i,:,h,None]
            if not (prob>.075).any():
                continue
            weight=np.where(prob>.075,prob,0.)
            # Repeated BLE callbacks have less independent information than fresh Wi-Fi.
            strength=(1. if h==0 else .46)*weight
            radius=2.+6.*(1.-weight)
            err=target[i,:,h,None]-q
            d=abs(err)
            sigma=np.sqrt(radius**2+uncertainty)
            energy+=2.6*strength*np.minimum(5.,normcost(d/sigma))
            gain=uncertainty/(uncertainty+radius**2)
            k=(.21+.70*gain)*strength/(1.+(d/(sigma*4.))**2)
            # Permit a larger translation for a distant fix when position variance is large.
            k+=.48*strength*np.minimum(1.,uncertainty/30.)*(d>2.*sigma)
            k=np.minimum(k,.88)
            q+=err*k
            uncertainty=np.maximum(1.,(1.-k)*uncertainty)
        energy-=energy.min(1,keepdims=True)
        energy=np.minimum(energy,32.)
        e=energy+PRIOR
        idx=e.argmin(1)
        prob=np.exp(e[mu,idx,None]-e)
        norm=prob.sum(1)
        # Avoid averaging mutually inconsistent corridors.
        a=q[mu,idx,None]
        local=prob/(1.+(abs(q-a)/5.)**4)
        mass=local.sum(1)
        heading[i]=(local@DIRECTIONS)/mass
        post[i]=(local*q).sum(1)/mass
        concentration[i]=mass/norm
        map_score[i]=prob.max(1)/norm
    output={}
    for j,m in enumerate(modes):
        delta=heading[:,j]
        unit=np.exp(1j*np.angle(delta))
        rot=unit*np.clip(abs(delta),.82,1.22)
        output[m]=dict(turn=begin+np.cumsum(v*rot),rebase=begin+np.cumsum(v)*rot,
           joint=post[:,j],capped=cap(post[:,j],begin),confidence=concentration[:,j],
           peak=map_score[:,j],rotation=rot)
    return output
