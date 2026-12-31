"""Evaluation only. Reference labels belong exclusively to the scorer."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from .stations import load_graph, ROOT as DATA
from collections import Counter

EPS=1.e-9
RADIUS=4.
SNAP=.90
STEP=.60
WALK_BUDGET=7.50


def xy(z):
    return np.column_stack((z.real,z.imag))

def _level(s):
    return 0 if s=='G' else 2 if s=='2F' else -int(s[1:])

def owners(site,g):
    """Same-floor link membership with shared ownership near junctions."""
    if site not in ('wangsimni','ddp'):
        return None
    station=json.loads((DATA/site/'corridors.json').read_text(encoding='utf-8'))
    nodes={x['id']:x for x in station['nodes']}
    n=len(g['xy']); bits=np.zeros((n,(len(station['edges'])+63)//64),np.uint64)
    best=np.full(n,np.inf); available=[]
    point=lambda node:complex(node['x'],node['z'])
    for j,e in enumerate(station['edges']):
        if e.get('outdoorGrade') or e['kind'] not in ('walk','gate'):continue
        a,b=nodes[e['a']],nodes[e['b']]
        assert a['floor']==b['floor']
        i=np.flatnonzero(g['floor']==_level(a['floor']))
        if e['kind']=='walk':i=i[g['paid'][i]==a['paid']]
        pts=[point(a),*[complex(*p) for p in e.get('via',[])],point(b)]
        z=g['xy'][i]
        dist=np.full(len(i),np.inf)
        for start,end in zip(pts,pts[1:]):
            v=end-start
            w=z-start
            if abs(v)>EPS:w=w-v*np.clip((w/v).real,0.,1.)
            dist=np.minimum(dist,abs(w))
        radius=2.12 if e['kind']=='gate' else max(1.35,e.get('width',8.)/2.)
        take=dist<=radius+EPS
        i=i[take];dist=dist[take]
        best[i]=np.minimum(best[i],dist)
        available.append((i,dist,j))
    for i,dist,j in available:
        x=i[dist<=best[i]+.5*STEP+EPS]
        bits[x,j//64]|=np.uint64(1<<(j%64))
    return bits

class Run:
    """One contiguous known floor only. No projection across unlabeled transfers."""
    def __init__(self,z,offset):
        self.start=offset; self.end=offset+len(z)
        self.s=np.r_[0.,np.cumsum(abs(np.diff(z)))]
        self.j=np.flatnonzero(np.diff(self.s)>EPS)
        self.z=z
        a=self.j
        self.distance=np.diff(self.s)[a]
        if len(a):
            self.unit=(z[a+1]-z[a])/self.distance
            self.length=float(self.distance.max())
            self.tree=cKDTree(xy((z[a]+z[a+1])*.5))
            self.at_sample=self.unit[np.searchsorted(a,np.arange(len(z))).clip(max=len(a)-1)]

    def project(self,q,z):
        """q is the local time index, z the estimated map point at that time.
        Search segment midpoints with certified lower bound for remaining segments.
        """
        current=self.s[q];n=len(q)
        if not len(self.j):
            return (np.full(n,np.nan),abs(z-self.z[q]),q,abs(z-self.z[q]))
        todo=np.arange(n)
        along=np.empty(n);radial=np.empty(n)
        anchor=np.empty(n,int);extra=np.zeros(n)
        k=min(6,len(self.j))
        while len(todo):
            dist,idx=self.tree.query(xy(z[todo]),k=k)
            dist=dist.reshape(-1,k);idx=idx.reshape(-1,k)
            row=self.j[idx];length=self.distance[idx]
            diff=(z[todo,None]-self.z[row])*self.unit[idx].conj()
            u=np.clip(diff.real,0.,length)
            residual=np.hypot(diff.real-u,diff.imag)
            best=residual.min(axis=1)
            s=self.s[row]+u
            # Exactly coincident projections at U-turns or self intersections.
            chosen=np.where(residual<=best[:,None]+EPS,abs(s-current[todo,None]),np.inf).argmin(axis=1)
            ix=(np.arange(len(todo)),chosen)
            j=idx[ix]
            back=(j==0)&(diff.real[ix]<0.)
            front=(j==len(self.j)-1)&(diff.real[ix]>length[ix])
            extension=np.where(back|front,diff.real[ix]-u[ix],0.)
            along[todo]=s[ix]-current[todo]+extension
            radial[todo]=residual[ix]
            extra[todo]=extension
            anchor[todo]=row[ix]+(u[ix]>.5*length[ix])
            if k==len(self.j):break
            todo=todo[dist[:,-1]-.5*self.length<=best+EPS]
            k=min(len(self.j),k*2)
        lateral=np.sqrt(np.maximum(0.,radial*radial-extra*extra))
        return along,lateral,anchor,radial

class Grader:
    def __init__(self,site,graph=None):
        self.site=site
        self.g=load_graph(site) if graph is None else graph
        g=self.g;self.xy=g['xy'];self.f=g['floor'];self.paid=g['paid']
        self.zone=g.get('zone',self.paid)
        self.owner=owners(site,g)
        n=len(self.xy)
        self.paths=[None]*n
        self.trees={}
        for floor in np.unique(self.f):
            for paid in (None,0,1):
                i=np.flatnonzero((self.f==floor)&(True if paid is None else self.paid==paid))
                if len(i):self.trees[(floor,paid)]=(i,cKDTree(xy(self.xy[i])))
        a,b=g['edges'].T
        if not np.array_equal(self.f[a],self.f[b]) or not np.array_equal(self.zone[a],self.zone[b]):
            raise ValueError('surface must exclude transfers and fare edges')
        edge=csr_matrix((abs(self.xy[a]-self.xy[b]),(a,b)),shape=(n,n))
        self.graph=edge+edge.T

    def _index_paths(self,idx):
        """Cache direct local reachability. No gate edge, level change or long detour."""
        need=np.array([i for i in np.unique(idx) if self.paths[i] is None],np.intp)
        for first in range(0,len(need),32):
            group=need[first:first+32]
            dist=dijkstra(self.graph,indices=group,limit=WALK_BUDGET)
            for i,d in zip(group,dist):
                j=np.flatnonzero(np.isfinite(d))
                ok=d[j]<=1.10*abs(self.xy[i]-self.xy[j])+STEP*.5+EPS
                self.paths[i]=set(j[ok].tolist())

    def prepare(self,r):
        """Cache only true geometry and scoring scaffolding. Does not read output IDs."""
        t=np.asarray(r['t']);f=np.asarray(r['floor']);z=np.asarray(r['xy'])
        if not np.iscomplexobj(z):
            z=z[:,0]+1j*z[:,1]
        if f.shape!=t.shape or z.shape!=t.shape or not len(t) or not np.isfinite(z).all():
            raise ValueError('expected a finite reference path with one coordinate per time')
        p=np.asarray(r.get('paid',np.full(len(t),np.nan)))
        known=np.isfinite(f);idx=np.zeros(len(t),np.intp)
        snap=np.full(len(t),np.inf)
        for (floor,paid),(ids,tree) in self.trees.items():
            q=np.flatnonzero((floor==f)&(~np.isfinite(p) if paid is None else p==paid))
            if not len(q):continue
            d,j=tree.query(xy(z[q]))
            snap[q]=d;idx[q]=ids[j]
        supported=snap<=SNAP+EPS
        self._index_paths(idx[supported])
        runs=[]
        memberships=self.owner[idx].copy() if self.owner is not None else None
        separated=np.r_[0,np.flatnonzero(f[1:]!=f[:-1])+1,len(f)]
        for a,b in zip(separated,separated[1:]):
            if not known[a]:continue
            run=Run(z[a:b],a);runs.append(run)
            if memberships is not None:
                s=run.s
                # Clear an intersecting side branch if no adjacent reference point follows it.
                before=np.searchsorted(s,s-2*STEP,side='right')-1
                after=np.searchsorted(s,s+2*STEP,side='left')
                left=np.maximum(before,0);right=np.minimum(after,len(s)-1)
                prev=memberships[left+a];nxt=memberships[right+a]
                both=memberships[a:b]&(prev|nxt)
                active=np.any(both,axis=1)
                memberships[a+np.flatnonzero(active)]=both[active]
        return dict(z=z,f=f,known=known,use=t>0,runs=runs,supported=supported,idx=idx,
                    zone=self.zone[idx],memberships=memberships,site=self.site)

    def score(self,ref,ids):
        """All masks are per time. Apply the 'use' mask separately before aggregation."""
        ids=np.asarray(ids)
        if ids.shape!=ref['f'].shape or ids.dtype.kind not in 'iu' or self.site!=ref['site']:
            raise ValueError('wrong track or site')
        if np.any(ids>=len(self.xy)):raise ValueError('map ID out of range')
        valid=ids>=0;ids=np.maximum(ids,0)
        z=self.xy[ids];f=self.f[ids]
        d=abs(z-ref['z'])
        same=valid&(f==ref['f'])
        supported=ref['supported']
        zone=same&supported&(ref['zone']==self.zone[ids])
        along=np.full(len(ids),np.nan);lateral=along.copy();radial=along.copy()
        anchor=np.arange(len(ids))
        for run in ref['runs']:
            q=np.flatnonzero(same[run.start:run.end])
            if not len(q):continue
            j=run.start+q
            dx,dy,k,dr=run.project(q,z[j])
            # At a path self-intersection, a graph vertex used by the truth
            # itself can be nearest a different, later leg after rounding.
            # Measure only this exact-cell case on the sample's local axis.
            if len(run.j):
                own=(ref['idx'][j]==ids[j])&supported[j]
                v=(z[j[own]]-run.z[q[own]])*run.at_sample[q[own]].conj()
                dx[own]=v.real;dy[own]=abs(v.imag);dr[own]=abs(v)
                k[own]=q[own]
            along[j]=dx;lateral[j]=dy;anchor[j]=k+run.start;radial[j]=dr
        support=ref['idx'][anchor]
        near=zone&(radial<=RADIUS+EPS)&supported[anchor]&(ref['zone'][anchor]==self.zone[ids])
        label=near.copy()
        if self.owner is not None:
            j=np.flatnonzero(near)
            overlap=(self.owner[ids[j]]&ref['memberships'][anchor[j]]).any(axis=1)
            label[j]=overlap|(support[j]==ids[j])
        j=np.flatnonzero(label)
        corridor=label.copy()
        corridor[j]=np.fromiter((b in self.paths[a] for a,b in zip(support[j].tolist(),ids[j].tolist())),
                                count=len(j),dtype=bool)
        stop=same&~np.isfinite(along)
        hit=corridor&np.where(stop,d<=3.+EPS,abs(along)<=3.+EPS)
        return dict(use=ref['use'],known=ref['known'],same=same,corridor=corridor,
                    hit5=same&(d<=5.+EPS),hit3=same&(d<=3.+EPS),along=along,
                    lateral=lateral,hit=hit,valid=valid,zone=zone,near=near,label=label,
                    radial_stop=stop)

def stats(x):
    use=x['use']
    masks=['known','valid','same','zone','near','label','corridor','hit','hit3','hit5','radial_stop']
    out=Counter(ticks=int(use.sum()),walks=1)
    out.update({k:int(np.sum(x[k]&use)) for k in masks})
    out.update(improved_over_radius3=int((use&x['hit']&~x['hit3']).sum()),
               lost_over_radius3=int((use&~x['hit']&x['hit3']).sum()),
               corridor_ahead=int((use&x['corridor']&(x['along']>3.+1.e-9)).sum()),
               corridor_behind=int((use&x['corridor']&(x['along']< -3.-1.e-9)).sum()))
    assert out['hit']==out['hit3']+out['improved_over_radius3']-out['lost_over_radius3']
    order=[out[k] for k in ['ticks','known','same','zone','near','label','corridor','hit']]
    assert all(a>=b for a,b in zip(order,order[1:]))
    return out
def summary(x):
    return dict(x,hit_pct=round(x['hit']*100/x['ticks'],6),
                hit_known_pct=round(x['hit']*100/x['known'],6),
                available_pct=round(x['known']*100/x['ticks'],6))
