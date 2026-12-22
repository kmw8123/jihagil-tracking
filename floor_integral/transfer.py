"""Out-of-building development transfer. Only read IPIN 2018 train and validation."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json,numpy as np
from heldout_sources.ipin2018 import read_local
from tracking.train import xy
from tracking.motion import encode,median_pressure
from multifloor_heading.track import channels
from .confirm import report,compare,save,locate_all
from .model import HERE
from .run import checksum,strip,proposals,xy_options,locate,freeze,dump,ROOT

def site():
    # Construct the same sparse path prior as tracking.train without writing
    # the global path of a different building. Observed connections are directed.
    support=[];levels=[];rises=[];links=defaultdict(list)
    for ix,(_,r) in enumerate(read_local('train')):
        y=r['POSI']
        if ix==0:origin=y[0,1:3]
        p=xy(y,origin)
        pressure=median_pressure(r['PRES'],y[:,0])
        levels.extend(y[:,3])
        for i,d in enumerate(np.diff(y[:,3])):
            a,b=y[i:i+2,3]
            u,v=p[i:i+2]
            dx=np.linalg.norm(v-u)
            if not d or dx<35:
                support.append(np.linspace(np.r_[u,a],np.r_[v,b],max(2,int(dx*1.5)+1)))
            if not d:continue
            dh=-8434.5*np.log(pressure[i+1]/pressure[i])/d
            if 1.8<dh<9:rises.append(dh)
            dt=y[i+1,0]-y[i,0]
            if 3<=dt<=65 and dx<=18:
                links[(a,b)].append((complex(*u),complex(*v),dt))
    if ix!=21 or not rises:raise ValueError('Incomplete training map')
    height=float(np.median(rises))
    xyz=np.unique(np.round(np.vstack(support),2),axis=0)
    xyz[:,2]*=height
    g=dict(origin=origin,xyz=xyz,levels=np.unique(levels),height=height)
    grouped={}
    for key,items in links.items():
        groups=[]
        for x,y,dt in sorted(items,key=lambda a:(a[0].real,a[0].imag,a[1].real,a[1].imag)):
            c=next((c for c in groups if abs(c[0][0]-x)<2 and abs(c[0][1]-y)<2),None)
            if c is None:groups.append([(x,y,dt)])
            else:c.append((x,y,dt))
        grouped[key]=[(sum(u for u,v,d in c)/len(c),sum(v for u,v,d in c)/len(c),
                       float(np.median([d for u,v,d in c]))) for c in groups]
    return g,grouped

def predict(g,links,x,s):
    a=x['AHRS']
    raw={k:x[k] for k in ('ACCE','GYRO','GNSS','PRES')}
    o=encode(raw,s[0])
    d=channels(raw,o,s,g,a)
    paths=locate_all(o,d,s,g,links)
    m,state=strip(o,d)
    seq=proposals(m,s,g)['integral']
    paths['integral']=locate({**state,'floor':seq},g,links,s[3],**xy_options())[0]
    paths['measured']=locate(d,g,links,s[3],**xy_options())[0]
    return o['t'],paths

def one(item):
    g,links,x=item
    y=x.pop('POSI')
    s=y[0].copy()
    t,paths=predict(g,links,x,s)
    changed=np.diff(y[:,3])!=0
    late=(y[1:,0]-s[0])>60
    masks={'all':np.ones_like(changed),'change':changed,'stable':~changed,
           'later':late,'first60':~late,'multi_visit' if changed.any() else 'single_visit':np.ones_like(changed)}
    for k in g['levels']:masks['level_'+str(int(k))]=y[1:,3]==k
    return masks,report(t,y,g,paths)

def manifest():
    assert freeze()==json.loads((HERE/'lock.json').read_text())
    return {k:checksum(ROOT/k) for k in ('floor_integral/transfer.py','floor_integral/confirm.py',
        'floor_integral/CONFIRM.md','heldout_sources/ipin2018.py','floor_integral/lock.json')}

if __name__=='__main__':
    path=HERE/'lock_2018.json'
    if path.exists():assert json.loads(path.read_text())==manifest()
    else:dump(path,manifest())
    g,links=site()
    print('Support',len(g['xyz']),'height estimate',round(g['height'],2),'observed links',sum(map(len,links.values())),flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one,[(g,links,x) for name,x in read_local('validation')]))
    assert len(rows)==15
    data=compare(rows)
    assert data['all']['measured']['references']==177
    save(data,'transfer_2018.json')
