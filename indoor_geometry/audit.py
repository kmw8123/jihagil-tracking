"""Read site only for splitting. Never inspect waypoint coordinates outside training."""
from collections import defaultdict,Counter
import sys,hashlib,zipfile,json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from indoor_geometry import MAPS,MAP_SHA256,load_grid
HERE=Path(__file__).resolve().parent
def rows():
    with zipfile.ZipFile(MAPS.with_name('waypoints.zip')) as z,z.open('train_waypoints.csv') as f:
        if f.readline().strip()!=b'type_name,x,y,timestamp,site,floorNo,floor,path':raise ValueError('Unexpected columns')
        for r in f:
            site=r.split(b',',5)[4].decode()
            yield site,r

def training():
    sites=sorted({s for s,r in rows()},key=lambda s:hashlib.sha256(('jihagil-24-v1|'+s).encode()).hexdigest())
    assert len(sites)==24
    train=set(sites[:16])
    points=defaultdict(list)
    for s,r in rows():
        if s not in train:continue
        v=r.split(b',')
        points[(s,v[5].decode())].append((float(v[1]),float(v[2])))
    return train,points

def sample(xy,g,o,step):
    idx=np.rint((xy-o)/step).astype(int)
    ok=np.all((idx>=0)&(idx<g.shape),axis=1)
    hit=np.zeros(len(idx),bool)
    hit[ok]=g[tuple(idx[ok].T)]
    return hit,ok,idx

def main():
    assert hashlib.sha256(MAPS.read_bytes()).hexdigest()==MAP_SHA256
    train,points=training()
    results={}
    for step in [.5,1.]:
        total=Counter();floors=[];buildings=defaultdict(Counter)
        for (site,floor),p in points.items():
            xy=np.array(p)
            g,o=load_grid(site,floor,step)
            hit,ok,idx=sample(xy,g,o,step)
            d=distance_transform_edt(~g)*step
            near=np.full(len(idx),np.inf);near[ok]=d[tuple(idx[ok].T)]
            flip=xy.copy()
            flip[:,1]=2*o[1]+(g.shape[1]-1)*step-xy[:,1]
            mirrored=sample(flip,g,o,step)[0]
            swap=sample(xy[:,::-1],g,o,step)[0]
            row=Counter(n=len(p),inside=int(hit.sum()),in_box=int(ok.sum()),within1=int((near<=1).sum()),
              within2=int((near<=2).sum()),within5=int((near<=5).sum()),mirrored=int(mirrored.sum()),
              swapped=int(swap.sum()),available=int(g.sum()),cells=int(g.size))
            total.update(row);buildings[site].update(row)
            floors.append(hit.mean())
        results[str(step)]=dict(total=total,buildings=len(train),floors=len(points),
            floor_coverage_quantiles=np.quantile(floors,[0,.1,.5,.9,1]).tolist(),
            building_coverage_quantiles=np.quantile([q['inside']/q['n'] for q in buildings.values()],[0,.1,.5,.9,1]).tolist())
        print(step,results[str(step)],flush=True)
    (HERE/'coverage.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
