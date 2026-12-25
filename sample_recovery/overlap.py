"""Screen narrow level islands against vertically overlapping original geometry.

A match does not imply that a slab is accessible or that a level can be changed.
Never export vertices, device identifiers or raw trajectories from the local workspace.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import sys,json
import numpy as np

HERE=Path(__file__).parent
def load(p):return json.loads(p.read_text('utf-8-sig'))
def check(ok):
    if not ok:raise ValueError('Source mismatch')

def samples(points,tri):
    # Point-in-triangle on Y-up, near-horizontal, upward facing surfaces.
    low,high=points.min(0),points.max(0)
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    flat=(n[:,1]>.97*np.linalg.norm(n,axis=1))&(n[:,1]>.000001)
    match=flat&((tri.min(1)<=high+[.00001,.066,.00001])&(tri.max(1)>=low-[.00001,.066,.00001])).all(1)
    for idx in np.flatnonzero(match):
        t=tri[idx]
        inside=np.flatnonzero(((points[:,::2]>=t[:,::2].min(0)-1e-6)&
                               (points[:,::2]<=t[:,::2].max(0)+1e-6)).all(1))
        if len(inside)==0:continue
        coeff=(points[inside,::2]-t[0,::2])@np.linalg.inv(t[1:,::2]-t[0,::2])
        y=t[0,1]+coeff@(t[1:,1]-t[0,1])
        delta=y-points[inside,1]
        mask=(coeff.min(1)>=-1e-6)&(coeff.sum(1)<=1.000001)&(abs(delta)<=.06551)
        for k,value in zip(inside[mask],delta[mask],strict=True):
            yield int(k),int(idx),round(float(value*1000),3)

def inspect(app,item):
    key=item['id']
    surface=app/'public/line1-physical'/key
    w=load(surface/'walk.json')
    c=np.fromfile(surface/'surface.bin','<i2').reshape(-1,4)
    fingerprint=sha256('/'.join(sha256((surface/k).read_bytes()).hexdigest() for k in
        ['walk.json','scene.bin','surface.bin']).encode()).hexdigest()
    check(fingerprint==item['digest'] and w['pitch']==.15)
    root=app/'research/line1/smap'/key
    check(sha256((root/'source.glb').read_bytes()).hexdigest()==w['sha'])
    info=load(root/'decoded-geometry.json')
    if key=='st-0152':
        # The shopping concourse belongs to a separate S-MAP model. Check
        # both source files before using the app's registered composite.
        root=app/'research/line1/physical/cache'/key
        info=load(root/'decoded-geometry.json')
        check(info['source']['sha256']==w['sha'])
        extra=info['annex']
        check(extra['sha256']=='bba655744f67c46583a90d9747c2047754a54bec8abe64a9fdc3545031343126')
        check(sha256((app/'research/line1/physical/jonggak.glb').read_bytes()).hexdigest()==extra['sha256'])
    source=(root/'decoded-geometry.bin').read_bytes()
    check(sha256(source).hexdigest()==info['geometrySha256'])
    ids=sorted({r[k] for r in item['detail'] for k in ['j','prev']})
    pts=c[ids][:,[0,2,1]]*[.15,.001,.15]
    saved=[dict(i=i,hits=[]) for i in ids]
    for pr in info['primitives']:
        node=pr['nodeName']
        if '_' in node:continue
        if node.endswith('B') and node[:-1].isdigit():node='B'+node[:-1]
        def buf(key,dtype):
            return np.frombuffer(source,dtype,count=3*pr[key]['count'],offset=pr[key]['byteOffset']).reshape(-1,3)
        tri=buf('positions','<f4')[buf('indices','<u4')].astype(float)
        for k,i,mm in samples(pts,tri):
            saved[k]['hits'].append((node,pr['id'],i,mm))
    counts=Counter()
    for i,row in zip(ids,saved,strict=True):
        raw=w['levels'][c[i,3]]
        hits=row['hits']
        own=any(f==raw and abs(d)<=1.05 for f,_,_,d in hits)
        other=any(f!=raw for f,_,_,d in hits)
        counts['contacts']+=1
        counts['own']+=int(own)
        counts['overlap']+=int(own and other)
        counts['within5mm']+=int(own and any(f!=raw and abs(d)<=5.51 for f,_,_,d in hits))
        counts['unmatched']+=int(not hits)
    return dict(id=key,edges=len(item['detail']),digest=fingerprint,**counts),saved

def main(app):
    scratch=app/'artifacts/line1/dec25/floor-clock-02'
    rows=load(scratch/'boundaries.json')
    prior=load(HERE/'edges.json')
    counts={r['id']:r['shortLow'] for r in prior['rows']}
    check(len(rows)==len(counts)==102 and all(counts[r['id']]==len(r['detail']) for r in rows))
    results=[];local={}
    for r in rows:
        if not r['detail']:continue
        row,evidence=inspect(app,r)
        results.append(row);local[row['id']]=evidence
        print(row['id'],*[row[k] for k in ('edges','contacts','own','overlap','within5mm','unmatched')])
    for f,doc in [(scratch/'overlap.json',local),(HERE/'overlap.json',results)]:
        if '--write' in sys.argv and not f.exists():
            with f.open('x',encoding='utf8',newline='\n') as out:
                json.dump(doc,out,allow_nan=False,indent=2)
                out.write('\n')
        check(json.dumps(load(f))==json.dumps(doc))

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
