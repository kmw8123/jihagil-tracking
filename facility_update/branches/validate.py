"""Validation on held-apart 2019 floor plans with fixed calibration marks."""
from io import BytesIO
from hashlib import sha256
import numpy as np
from scipy.ndimage import distance_transform_edt
from wall_field import legacy as leg
from unseen_site import model
from ..velocity.learn import setup
from .run import HERE,sm,p,score,stats,xy,locate
from .seeds import SEEDS

def controls():
    leg.cv2.setNumThreads(1)
    blobs=leg._assets('2019')
    p.check(len({blobs[f'Floorplan_F0{i}_clean.pgw'] for i in range(3)})==1,'Different grids')
    ref=np.loadtxt(BytesIO(blobs['correspondences_map.csv']),delimiter=',',skiprows=1)
    p.check(np.array_equal(ref[:,0],np.arange(1,6)) and not ref[:,3].any(),'Wrong controls')
    shape=(4681,6981)
    uv=leg._dots(*(leg._decode(blobs[f'Floorplan_F00_{kind}.png'],shape,True)
                   for kind in ('clean','markers')))
    # Only clean images contribute ink to the map.
    images=[leg._decode(blobs[f'Floorplan_F0{i}_clean.png'],shape,True) for i in range(3)]
    return ref[:,[0,2,1]],uv,images

def grid(frame,shape):
    # XY -> UV, where the row axis points downwards.
    a,b=frame[:2,:].T
    z=complex(a[0]-b[1],-a[1]-b[0])
    rot=z/abs(z)
    R=np.array([[rot.real,-rot.imag],[-rot.imag,-rot.real]])
    centre=(np.array(shape[::-1])-1)*.5
    origin=(centre-frame[2])@np.linalg.inv(frame[:2])
    mpp=1/np.sqrt(abs(np.linalg.det(frame[:2])))
    size=np.rint(np.array(shape[::-1])*mpp/sm.CELL).astype(int)
    # Reverse map of destination pixel centres to original pixels.
    linear=sm.CELL*R@frame[:2]
    bias=centre+(.5-.5*size)@linear
    return (complex(*origin),rot,*map(int,size)),np.vstack([linear,bias]).T

def drawing(ref,uv,images,start):
    points=xy(ref,start[1:3])
    frame,loo=leg._affine(points,uv)
    meta,affine=grid(frame,images[0].shape)
    origin,rot,w,h=meta
    at=(points[:,0]+1j*points[:,1]-origin)*rot/sm.CELL
    dest=np.c_[at.real+w*.5-.5,-at.imag+h*.5-.5,np.ones(len(at))]
    err=np.linalg.norm(dest@affine.T-uv,axis=1).max()/np.sqrt(abs(np.linalg.det(frame[:2])))
    p.check(err<.1 and loo<.1,'Registration')
    maps={}
    for level,img in enumerate(images):
        # Smooth before resampling to a coarser drawing grid.
        smooth=leg.cv2.GaussianBlur(img,(5,5),.8)
        pic=leg.cv2.warpAffine(smooth,affine,(w,h),
            flags=leg.cv2.WARP_INVERSE_MAP|leg.cv2.INTER_LINEAR,borderValue=255)
        maps[level]=np.minimum(1.5,distance_transform_edt(pic>203)*sm.CELL)
        del smooth,pic
    return (maps,dict.fromkeys(maps,meta),{}),float(loo),float(err)

def run():
    net,alpha=setup()
    sources=['VALIDATION.md','validate.py','model.py','seeds.py','../velocity/learn.py',
             '../../wall_field/legacy.py','../../unseen_site/fit.json','../../unseen_site/static_map.py']
    pins={k:p.sha(HERE/k) for k in sources}
    controls_only=controls()
    output=[];sign=sha256();errs=[]
    for s,f in p.src.files(p.src.VAL):
        p.check(s=='2019','Unexpected site')
        w=p.src.view(s,f)
        m,loo,err=drawing(*controls_only,w['start'])
        errs.append([loo,err])
        raw=model.predict(w,net,alpha)
        obs=[None]*len(raw)
        paths={}
        sign.update(raw.tobytes())
        for seed in SEEDS:
            for changed in (False,True):
                x,e=locate(w,raw,m,obs,{},seed=seed,alternative=changed)
                p.check(not e.any(),'No inventory')
                if seed==SEEDS[0]:
                    n=len(raw)//2
                    cut={k:(v if k=='start' or v.ndim==0 else v[:n+int(k=='p')]) for k,v in w.items()}
                    short,_=locate(cut,raw[:n],m,obs[:n],{},seed=seed,alternative=changed)
                    np.testing.assert_array_equal(x[:n],short)
                sign.update(x.tobytes())
                paths[seed,changed]=x
        output.append((w['t'],f,raw,paths))
        print('completed',len(output),flush=True)
    manifest=dict(source=pins,dev_split=p.src.VAL,forecast=sign.hexdigest(),prefixes=len(output)*2,
                  calibration_max_m=np.max(errs,axis=0).round(5).tolist(),assets=leg.PLANS['2019'][2])
    p.src.save_json(HERE/'val_seal.json',manifest)
    data=[(t,p.src.label(f),x,q) for t,f,x,q in output]
    base=stats([score(t,x,y) for t,y,x,_ in data])
    fitting=p.read(p.src.HERE/'fit.json')
    p.check(base==fitting['validation'][fitting['selected']],'Original validation')
    results={}
    for seed in SEEDS:
        a,b=[[score(t,q[seed,k],y) for t,y,_,q in data] for k in (False,True)]
        ok=lambda z:(z[:,1]>0)&(z[:,0]<=5)
        left,right=ok(np.vstack(a)),ok(np.vstack(b))
        results[str(seed)]=dict(control=stats(a),current=stats(b),
           gained=int(sum(right&~left)),lost=int(sum(left&~right)))
    report=dict(validation=True,field_verified=False,source={'val_seal.json':p.sha(HERE/'val_seal.json')},
                no_plan=base,scores=results)
    p.src.save_json(HERE/'validation.json',report)
    print(manifest['calibration_max_m'],[(z['control']['hit5'],z['current']['hit5']) for z in results.values()])
if __name__=='__main__':run()
