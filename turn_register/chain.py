"""Causal, directed trajectory registration on measured same-level path fragments."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from . import model,estimate,cache,compare,read,save,check,stamp,LOCAL,digest
from route_evidence.motion import follow

ARMS=('previous','shape','chain','agreed','gate','consensus')


def version():
    return stamp('SEQUENCE.md chain.py compared.json compare.py model.py estimate.py '
                 'inputs.json views.json ../route_evidence/motion.py')


class Lattice:
    def __init__(self,paths):
        pts=[]
        ids=[]
        headings=[]
        for i,z in enumerate(paths):
            length=np.r_[0.,abs(np.diff(z)).cumsum()]
            s=np.linspace(0.,length[-1],max(2,1+int(np.ceil(length[-1]/.82))))
            xy=np.interp(s,length,z)
            pts.append(xy)
            tangent=xy[np.minimum(len(s)-1,np.arange(len(s))+1)]-xy[np.maximum(0,np.arange(len(s))-2)]
            headings.append(tangent/abs(tangent).clip(.01))
            ids.append(np.full(len(s),i))
        self.z=np.concatenate(pts)
        self.part=np.concatenate(ids)
        self.axis=np.concatenate(headings)
        self.tree=cKDTree(model.vector(self.z))
        i=np.arange(len(self.z))[:,None]
        j=i-np.arange(4)
        self.prev=j.clip(0)
        self.valid=(j>=0)&(self.part[:,None]==self.part[self.prev])
        self.move=self.z[:,None]-self.z[self.prev]


def maps(rows):
    data=defaultdict(dict)
    for w in rows:
        for level,a in model.pieces(w['z'],w['mark'][:,3]):
            for z in (a,a[::-1]):
                data[level][tuple(np.round(z,3))]=z
    return {level:Lattice(list(p.values())) for level,p in data.items()}


def align(m,h,v,gyro):
    n=len(m.z)
    t=len(v)
    r=np.zeros(t,complex)
    confidence=np.zeros(t)
    # Penalize restarting, but never force an old alignment to survive.
    cost=np.full(n,99.)
    progress=np.zeros(n)
    residual=np.zeros(n)
    elapsed=np.zeros(n)
    local=np.zeros(n,complex)
    vel=np.r_[0j,v.cumsum()]
    turn=vel[1:]-vel[np.maximum(0,np.arange(t)-3)]
    available=m.tree.query_ball_point(model.vector(h),r=17.,return_sorted=True)
    prior=[]
    for i,which in enumerate(available):
        if not which:
            cost[:]=99.
            prior=[]
            continue
        j=np.asarray(which,int)
        prev=m.prev[j]
        move=m.move[j]
        length=abs(move)
        speed=abs(v[i])
        dirnow=turn[i]/max(.5,abs(turn[i]))
        direct=(dirnow*m.axis[j].conj()).real
        # The last four IMU steps and local map tangent describe the turn.
        # Bearing bias is slowly inferred per hypothesis.
        yaw=local[prev]
        bias=np.angle(yaw).clip(-1.1,1.1)
        heading=np.exp(1j*bias)
        weak=np.minimum(1.,abs(yaw)/2.)
        error=(1.-weak)*direct[:,None]+weak*(heading*dirnow*m.axis[j,None].conj()).real
        pose=abs(m.z[j]-h[i])
        dist=np.minimum((pose/3.8)**2,9.)
        motion=abs(move-heading*v[i])
        emission=.14*dist[:,None]+.32*(length-speed)**2+.15*motion**2
        emission+=(.42 if gyro else .27)*min(1.,abs(turn[i]))*(1.-error)
        values=np.where(m.valid[j],.975*cost[prev]+emission,1.e5)
        best=values.argmin(1)
        ii=np.arange(len(j))
        back=prev[ii,best]
        val=values[ii,best]
        start=val>=18.+.48*dist
        val=np.minimum(val,18.+.48*dist)
        # Store predecessor values before scattering into the new column.
        p=np.where(start,0.,progress[back]+length[ii,best])
        secs=np.where(start,1.,.96*elapsed[back]+1.)
        e=np.where(start,0.,.96*residual[back])+np.minimum(pose,12.)
        y=np.where(start,0j,.93*local[back])+m.axis[j]*dirnow.conjugate()
        cost[prior]=99.
        cost[j]=val
        progress[j]=p
        elapsed[j]=secs
        residual[j]=e
        local[j]=y
        prior=j
        k=val.argmin()
        if p[k]<12. or secs[k]<10.:
            continue
        point=m.z[j[k]]
        gap=val-val[k]
        radius=abs(m.z[j]-point)
        w=np.exp(-1.2*gap)*(radius<=2.5)
        target=(m.z[j]*w).sum()/w.sum()
        diff=target-h[i]
        margin=np.where(radius>=5.,gap,99.).min()
        quality=np.clip((4.8-e[k]/secs[k])/2.,0.,1.)
        certainty=np.clip((margin-.2)/1.8,0.,1.)
        support=np.minimum(1.,(p[k]-10.)/9.)
        confidence[i]=quality*certainty*support
        r[i]=diff*min(1.,7./max(.001,abs(diff)))
    return r,confidence


def run(b,v,gyro,shape,graph):
    check(len(v)==len(b) and np.isfinite(v).all() and b.shape==shape.shape
          and np.array_equal(b[:,2],shape[:,2],equal_nan=True),'Screen pair')
    h=b[:,0]+1j*b[:,1]
    f=b[:,2]
    start=estimate.boundaries(f)
    blocks=np.r_[np.flatnonzero(start==np.arange(len(b))),len(b)]
    delta=np.zeros(len(b),complex)
    confidence=np.zeros(len(b))
    for l,r in zip(blocks[:-1],blocks[1:],strict=True):
        if f[l] in graph and r-l>1:
            delta[l:r],confidence[l:r]=align(graph[f[l]],h[l:r],v[l:r],gyro)
    out=dict(previous=b,shape=shape)
    matched=shape[:,0]+1j*shape[:,1]-h
    agreement=np.exp(-.5*(abs(matched-delta)/3.)**2)
    for tag,shift in [('chain',.70*delta),('agreed',.8*confidence*delta),
                     ('gate',confidence*matched),
                     ('consensus',confidence*agreement*(.50*matched+.50*delta))]:
        target=b.copy()
        target[:,0]+=shift.real
        target[:,1]+=shift.imag
        out[tag]=follow(b,target,'heading')
    return out


def main():
    src=version()
    idx=cache.site.ready()
    current=None
    files={}
    for (s,i,d),(a,j,view) in zip(cache.rows(),cache.rows('views'),strict=True):
        check((s,i)==(a,j),'Development order')
        if current!=s:
            current=s
            g=maps(cache.site.training(s,idx))
        def compute(n):
            return run(d['base'][:n],d['v'][:n],d['gyro'],view['shape'][:n],g)
        out=compute(None)
        n=len(d['base'])//2
        for k,r in compute(n).items():
            cache.study.validate_display(d['base'],out[k])
            np.testing.assert_allclose(r,out[k][:n],rtol=0.,atol=1e-8,equal_nan=True)
        file=LOCAL/f'chain-{s}-{i}.npz'
        files[file.name]=cache.bank.store(file,dict(t=d['t'],origin=d['origin'],**out))
        print(s,i,[int((np.linalg.norm(d['base'][:,:2]-r[:,:2],axis=1)>.1).sum()) for r in out.values()])
    check(len(files)==9 and src==version(),'Changed paths')
    save('chain',dict(source=src,walks=len(files),cuts=len(files),index=cache.lock('chain',files)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
