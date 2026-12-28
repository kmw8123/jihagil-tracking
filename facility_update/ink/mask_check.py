"""Drawing-only contrast. No walk measurements, no random replay, no disk coordinates."""
from .treads import detect,strong_links,ROOT,sha256,np,json
from ..branches import validate as v
from scipy.ndimage import distance_transform_edt


def inside(x,y,flight):
    center,axis,n,pitch,width=flight
    span=(n-1)*pitch
    w,h=(width,span) if axis==0 else (span,width)
    return (abs(x-center.real)<=w*.5-1)&(abs(y-center.imag)<=h*.5-1)


def carve(layer,warp,flights):
    zone=np.zeros(layer.shape,bool)
    inv=np.linalg.inv(warp[:,:2])
    for item in flights:
        point=item[0]
        c=(np.array([point.real,point.imag])-warp[:,2])@inv.T
        radius=int(np.ceil(max(item[3]*item[2],item[4])*np.linalg.norm(inv,2)))+1
        x,y=np.rint(c).astype(int)
        ys=slice(max(0,y-radius),min(y+radius+1,len(layer)))
        xs=slice(max(0,x-radius),min(x+radius+1,layer.shape[1]))
        vv,uu=np.mgrid[ys,xs]
        orig=np.stack([uu,vv,np.ones_like(uu)],axis=2)@warp.T
        zone[ys,xs]|=inside(orig[:,:,0],orig[:,:,1],item)
    new=np.minimum(1.5,distance_transform_edt((layer>0)|zone)*v.sm.CELL)
    return new,zone


def check():
    sources={k:sha256((ROOT/k).read_bytes()).hexdigest() for k in
            ('MASK_PLAN.md','mask_check.py','treads.py','treads.json','overlap.json',
             '../branches/validate.py','../../unseen_site/static_map.py')}
    v.p.src.save_json(ROOT/'mask_lock.json',sources)
    levels,s=detect()
    centres,_=strong_links(levels,s)
    ref,uv,images=v.controls()
    frame,_=v.leg._affine(v.xy(ref,ref[0,1:3]),uv)
    d,_,_=v.drawing(ref,uv,images,ref[0])
    _,warp=v.grid(frame,images[0].shape)
    prior=json.loads((ROOT/'overlap.json').read_text('utf8'))['floors']
    stats=[]
    for k,pts in centres.items():
        table={(r[0].real,r[0].imag):r for core in levels[k] for r in core}
        original=d[0][k]
        layer,zone=carve(original,warp,[table[q] for q in pts.values()])
        q=(np.array(list(pts.values()))-frame[2])@np.linalg.inv(frame[:2])
        z=q[:,0]+1j*q[:,1]
        old=v.sm.wall(d,z,k)
        new=v.sm.wall(({k:layer},d[1],{}),z,k)
        assert len(new)==prior[k]['count'] and (old==0).all()
        changed=(layer>0)!=(original>0)
        assert not (changed&~zone).any()
        stats.append(dict(centres=len(q),before_zero=int(sum(old==0)),after_zero=int(sum(new==0)),
              after_penalty=int(sum(new<.36)),min_after_m=round(float(new.min()),4),
              original_ink=int((original==0).sum()),changed_ink=int(changed.sum()),
              off_zone_ink_change=int((changed&~zone).sum()),penalty_changed=int(((original<.36)!=(layer<.36)).sum())))
    result=dict(floors=stats,walks=False,physical_validation=False,source=sha256((ROOT/'mask_lock.json').read_bytes()).hexdigest())
    v.p.src.save_json(ROOT/'mask_summary.json',result)
    print(stats)


if __name__=='__main__':check()
