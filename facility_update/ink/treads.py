"""Geometry-only CNR stair-flight patterns. No walk, labels, track or destination."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from io import BytesIO
import json
from hashlib import sha256
import numpy as np
import cv2
from scipy.spatial import cKDTree
from wall_field import legacy as leg

cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent


def strips(img,axis):
    high=np.zeros_like(img)
    if axis==0:
        high[2:-2,:]=cv2.subtract(img[2:-2,:],cv2.max(img[:-4,:],img[4:,:]))
        kernel=np.ones((1,5),np.uint8)
    else:
        high[:,2:-2]=cv2.subtract(img[:,2:-2],cv2.max(img[:,:-4],img[:,4:]))
        kernel=np.ones((5,1),np.uint8)
    cv2.threshold(high,17,255,cv2.THRESH_BINARY,dst=high)
    cv2.morphologyEx(high,cv2.MORPH_OPEN,kernel,dst=high)
    blobs=cv2.findContours(high,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    result=[]
    for contour in blobs:
        x,y,w,h=cv2.boundingRect(contour)
        if axis==1:x,y,w,h=y,x,h,w
        if 5<=w<=32 and h<=2:result.append((x+(w-1)/2,y+(h-1)/2,w))
    return sorted(result,key=lambda a:a[1])


def flights(points,axis):
    if not points:return []
    pts=np.array(points)
    tree=cKDTree(pts[:,:2])
    used=set()
    runs=[]
    for i,point in enumerate(pts):
        if i in used:continue
        sequence=[i]
        while True:
            x,y=pts[sequence[-1],:2]
            valid=[k for k in tree.query_ball_point((x,y+6.75),2.)
                   if k not in used and abs(pts[k,0]-point[0])<=1.5 and 5.5<=pts[k,1]-y<=8]
            if not valid:break
            sequence.append(min(valid,key=lambda k:abs(pts[k,0]-x)+abs(pts[k,1]-y-6.75)))
        if len(sequence)>=5:
            used.update(sequence)
            group=pts[sequence]
            runs.append((group[:,0].mean(),group[:,1].mean(),len(group),np.diff(group[:,1]).mean(),np.median(group[:,2])))
    arms=[]
    paired=set()
    for i,(x,y,n,pitch,w) in enumerate(runs):
        if i in paired:continue
        match=[j for j,(b,c,m,_,_) in enumerate(runs)
               if j>i and j not in paired and 10<=abs(b-x)<=21 and abs(c-y)<=7 and abs(m-n)<=2]
        if not match:continue
        j=min(match,key=lambda j:abs(runs[j][1]-y)+abs(abs(runs[j][0]-x)-14))
        paired.update([i,j])
        b,c,m,q,w2=runs[j]
        u,v=(x+b)*.5,(y+c)*.5
        arms.append((complex(u,v) if axis==0 else complex(v,u),axis,min(n,m),.5*(pitch+q),float(abs(b-x)+.5*(w+w2))))
    return arms


def clusters(arms,scale):
    pools=[]
    left=set(range(len(arms)))
    while left:
        group=[min(left)]
        left.remove(group[0])
        for i in group:
            adjacent=sorted(j for j in left if abs(arms[i][0]-arms[j][0])*scale<=3)
            group.extend(adjacent)
            left.difference_update(adjacent)
        pools.append([arms[k] for k in group])
    return pools


def comparable(a,b,scale):
    return any(q[1]==p[1] and abs(p[0]-q[0])*scale<=1. for p in a for q in b)


def matches(left,right,scale):
    links=[(i,j) for i,a in enumerate(left) for j,b in enumerate(right) if comparable(a,b,scale)]
    return [(i,j) for i,j in links if sum(s==i for s,_ in links)==1 and sum(t==j for _,t in links)==1]


def detect():
    blobs=leg._assets('2019')
    assert len({blobs[f'Floorplan_F0{i}_clean.pgw'] for i in range(3)})==1
    pgw=np.loadtxt(BytesIO(blobs['Floorplan_F00_clean.pgw']))[:4].reshape(2,2)
    scale=float(np.sqrt(abs(np.linalg.det(pgw))))
    levels=[]
    for k in range(3):
        img=leg._decode(blobs[f'Floorplan_F0{k}_clean.png'],(4681,6981),True)
        arms=flights(strips(img,0),0)+flights(strips(img,1),1)
        levels.append(clusters(arms,scale))
        del img
    return levels,scale


def bent(a):
    return len({r[1] for r in a})>1


def strong_links(levels=None,scale=None):
    """Return (centres_px,widths_px). Keys are level then ID. No coordinates saved.

    Each ID corresponds to one matched arm, *not* the centre of an entire stairwell.
    Drop the last underscore-delimited field to group different flights of a core.
    Width is the outside span of the visible paired slits, not accessible free width.
    """
    if levels is None:levels,scale=detect()
    centres={k:{} for k in range(3)}
    widths={k:{} for k in range(3)}
    middle=levels[1]
    for k in (0,2):
        for i,j in matches(middle,levels[k],scale):
            a,b=middle[i],levels[k][j]
            if not bent(a) or len(a)<3:continue
            possible=[(m,n) for m,u in enumerate(a) for n,z in enumerate(b)
                      if u[1]==z[1] and abs(u[0]-z[0])*scale<=1]
            for m,n in possible:
                if sum(mm==m for mm,_ in possible)!=1 or sum(nn==n for _,nn in possible)!=1:continue
                key=f'cnr_{i:02d}_{m}'
                for level,flight in ((1,a[m]),(k,b[n])):
                    pos=flight[0]
                    centres[level][key]=(float(pos.real),float(pos.imag))
                    widths[level][key]=float(flight[4])
    return centres,widths


def results(levels,scale):
    levels_meta=[]
    for pools in levels:
        pitches=[r[3]*scale for pool in pools for r in pool]
        levels_meta.append(dict(clusters=len(pools),orthogonal=sum(map(bent,pools)),
                              paired_runs=len(pitches),median_pitch_m=round(float(np.median(pitches)),3) if pitches else None))
    pairs=[]
    for a,b in zip(levels,levels[1:]):
        links=matches(a,b,scale)
        pairs.append(dict(unambiguous=len(links),bent=sum(bent(a[i]) or bent(b[j]) for i,j in links),
                         both_bent=sum(bent(a[i]) and bent(b[j]) for i,j in links)))
    common={j for i,j in matches(*levels[:2],scale)} & {i for i,j in matches(*levels[1:],scale)}
    centers,widths=strong_links(levels,scale)
    for k,pair in enumerate(pairs):
        shared=set(centers[k]) & set(centers[k+1])
        pair['strong_flights']=len(shared)
        pair['strong_cores']=len({key.rsplit('_',1)[0] for key in shared})
    span=[q*scale for floor in widths.values() for q in floor.values()]
    return dict(floors=levels_meta,adjacent=pairs,all_three=len(common),median_visible_width_m=round(float(np.median(span)),3),
                asset=leg.PLANS['2019'][2],walk_inputs=False,confirmed_landings=False,
                source={k:sha256((ROOT/k).read_bytes()).hexdigest() for k in
                        ('treads.py','TREAD_PLAN.md','../../wall_field/legacy.py')})


if __name__=='__main__':
    data=results(*detect())
    dest=ROOT/'treads.json'
    if dest.exists():assert json.loads(dest.read_text('utf8'))==data
    else:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(data)
