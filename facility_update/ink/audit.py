"""Fiducial registration and point-query checks. No inference or path interpolation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from io import BytesIO
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
from ..branches import validate as v

HERE=Path(__file__).resolve().parent
CELL=v.sm.CELL
LIMIT=.36
CUT=203
check=v.p.check


def registered_files():
    seal=v.p.read(v.HERE/'val_seal.json')
    check(all(v.p.sha(v.HERE/k)==h for k,h in seal['source'].items()),'Calibration source drift')
    check(seal['assets']==v.leg.PLANS['2019'][2] and
          seal['dev_split']==v.p.src.VAL=={'2019':9},'Unexpected scope')
    return {k:v.p.sha(HERE/k) for k in ('PLAN.md','audit.py','../branches/val_seal.json',
                                         '../../tracking/train.py','../../unseen_site/source.py')}


def parse():
    """Registration assets only, never the walk labels."""
    v.leg.cv2.setNumThreads(1)
    ref,uv,images=v.controls()
    blobs=v.leg._assets('2019')
    pgw=np.loadtxt(BytesIO(blobs['Floorplan_F00_clean.pgw']))[:4].reshape(2,2)
    controls=v.xy(ref,ref[0,1:3])
    frame,loo=v.leg._affine(controls,uv)
    geom,warp=v.grid(frame,images[0].shape)
    mpp=1/np.linalg.svd(frame[:2],compute_uv=False)
    scale=float(np.sqrt(abs(np.linalg.det(pgw))))
    check(np.linalg.det(pgw)<0 and np.all(abs(mpp/scale-1)<.01),'Scale or reflection')
    desc=[]
    for i,img in enumerate(images):
        with Image.open(BytesIO(blobs[f'Floorplan_F0{i}_clean.png'])) as im:
            check(im.mode=='RGBA','Unexpected channels')
            alpha=im.getchannel('A').getextrema()
        hist=np.bincount(img.ravel(),minlength=256)
        desc.append(dict(alpha_range=list(alpha),dark=int(hist[:CUT+1].sum()),pixels=int(img.size),
                         mode_dark=int(np.argmax(hist[:CUT+1]))))
    return (ref,uv,images),dict(control_count=len(ref),clean=desc,loo_m=round(float(loo),6),
                mpp_bounds=mpp.round(7).tolist(),pgw_mpp=round(scale,7),resolution_m=CELL,
                shape=list(geom[2:]),grid_to_source_singular=np.linalg.svd(warp[:,:2],compute_uv=False).round(6).tolist())


def pixel_index(ref,z):
    origin,rot,width,height=ref
    u=(z-origin)*rot/CELL
    return np.array([width/2+u.real,height/2-u.imag])


def nearest_source(img,uv,linear):
    """Original dark pixel centre in metres, within 1.5 m. Do not alter the map."""
    x,y=np.rint(uv).astype(int)
    lim=int(np.ceil(1.5*np.linalg.norm(linear,2)))+2
    if not (0<=x<img.shape[1] and 0<=y<img.shape[0]):return -.6,None,False
    a,b=max(0,x-lim),max(0,y-lim)
    rows,cols=np.nonzero(img[b:y+lim+1,a:x+lim+1]<=CUT)
    if not len(rows):return 1.5,None,False
    pts=np.c_[cols+a,rows+b]
    distances=np.linalg.norm((pts-uv)@np.linalg.inv(linear),axis=1)
    k=distances.argmin()
    x,y=pts[k]
    patch=img[max(0,y-24):y+25,max(0,x-24):x+25]
    # A wide dark patch can be printed fill, an obstacle, or a broad structure.
    kernel=np.ones((15,15),np.uint8)
    thick=v.leg.cv2.erode(np.uint8(patch<=CUT),kernel,borderType=v.leg.cv2.BORDER_CONSTANT,borderValue=0)
    return min(1.5,float(distances[k])),int(img[y,x]),bool(thick.any())


def local_raster(d,level,z):
    ref=d[1][level]
    u,vv=np.floor(pixel_index(ref,z)).astype(int)
    clear=float(v.sm.wall(d,z,level))
    layer=d[0][level]
    if clear<0:return clear,False,False
    check(layer[vv,u]==clear,'Mismatched raster axes')
    near=layer[max(0,vv-1):vv+2,max(0,u-1):u+2]
    return clear,bool((near<LIMIT).any()),bool((near>=LIMIT).any())


def point(d,frame,warp,images,z,fl):
    check(fl in d[0],'Unmapped floor')
    src=np.array([z.real,z.imag,1])@frame
    centre=pixel_index(d[1][fl],z)-.5
    rev=np.r_[centre,1]@warp.T
    exact=float(np.linalg.norm((rev-src)@np.linalg.inv(frame[:2])))
    check(exact<1.e-7,'Pixel centre error')
    q=np.r_[np.floor(centre+.5),1]@warp.T
    err=float(np.linalg.norm((q-src)@np.linalg.inv(frame[:2])))
    check(err<=CELL/np.sqrt(2)+1.e-8,'Raster quantization')
    raw,mode,thick=nearest_source(images[fl],src,frame[:2])
    c,any_low,any_free=local_raster(d,fl,z)
    hit=c<LIMIT
    in_orig=raw<LIMIT
    flags=Counter(points=1,ink=int(c==0),outside=int(c<0),penalty=int(hit),
          original_penalty=int(in_orig),both=int(hit and in_orig),
          grid_only=int(hit and not in_orig),original_only=int(in_orig and not hit),
          any_neighbor_penalty=int(any_low),all_neighbors_penalty=int(not any_free and any_low),
          sensitive=int(any_low and any_free),thick_patch_near_penalty=int(hit and thick))
    if hit:
        flags['clearance_mm_'+str(round(c*1000))]=1
        flags['nearest_original_gray_'+str(mode)]=1
    return flags,(c,raw,err,exact)


def aggregate(items):
    count=Counter()
    for flags,_ in items:count.update(flags)
    values=np.array([x for _,x in items])
    c,d,q,e=values.T
    count.update(dict(max_lookup_displacement_m=round(float(q.max()),5),
               max_roundtrip_nm=round(float(e.max()*1e9),3),
               median_clearance_m=round(float(np.median(c)),4),
               median_abs_difference_m=round(float(np.median(abs(c-d))),4),
               max_abs_difference_m=round(float(np.max(abs(c-d))),4)))
    active=c<LIMIT
    if active.any():
        penalty=np.exp(-6*np.maximum(0,LIMIT-c[active]))
        count['median_endpoint_multiplier_if_moving']=round(float(np.median(penalty)),4)
    return dict(count)


def main():
    pins=registered_files()
    controls,meta=parse()
    ref,uv,images=controls
    rows=defaultdict(list)
    unique={}
    signature=sha256()
    checks=[]
    for site,f in v.p.src.files(v.p.src.VAL):
        check(site=='2019','Different validation building')
        start=v.p.src.view(site,f)['start']
        maps,loo,err=v.drawing(*controls,start)
        frame,_=v.leg._affine(v.xy(ref,start[1:3]),uv)
        geometry,warp=v.grid(frame,images[0].shape)
        check(all(g==geometry for g in maps[1].values()),'Map construction drift')
        checks.append([loo,err])
        # Bind this drawing before loading any validation points beyond the given start.
        signature.update(warp.tobytes())
        for level in range(3):signature.update(memoryview(maps[0][level]))
        y=v.p.src.label(f)
        np.testing.assert_array_equal(y[0],start)
        pos=v.xy(y,start[1:3])
        for i,(xy,level) in enumerate(zip(pos,y[:,3],strict=True)):
            fl=int(level)
            z=complex(*xy)
            data=point(maps,frame,warp,images,z,fl)
            if i==0:
                rows['starts'].append(data)
                continue
            rows['scored'].append(data)
            rows['floor_'+str(fl)].append(data)
            rows['first_change' if level!=y[i-1,3] else 'same_floor'].append(data)
            key=tuple(y[i,1:4])
            unique.setdefault(key,[]).append(data[0]['penalty'])
        del maps
        print('Validated',len(checks),flush=True)
    check(len(rows['scored'])==83 and len(rows['starts'])==9 and len(rows['first_change'])==8,
          'Changed validation marks')
    check(pins==registered_files(),'Input changed')
    meta['max_leave_one_out_m'],meta['max_fiducial_residual_m']=np.max(checks,axis=0).round(6).tolist()
    report={k:aggregate(vv) for k,vv in rows.items()}
    seal=dict(source=pins,assets=v.leg.PLANS['2019'][2],raster_digest=signature.hexdigest())
    v.p.src.save_json(HERE/'lock.json',seal)
    doc=dict(lock=v.p.sha(HERE/'lock.json'),validation=True,trained=False,field_verified=False,
             registration=meta,groups=report,unique_markers=len(unique),
             unique_penalized_any=sum(any(vv) for vv in unique.values()),
             unique_penalized_all=sum(all(vv) for vv in unique.values()))
    v.p.src.save_json(HERE/'summary.json',doc)
    print(doc)


if __name__=='__main__':
    with threadpool_limits(1):main()
