"""Learn soft plan likelihood from held-path training surveys and local negatives."""
import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from field16 import prepare as field
from uah_trial import plan
from vector_match import arc
from map_motion import inputs, surface
from . import HERE, stamps, read
from .prepare import LOCAL, sv

HALF=208
SIDE=2*HALF+1
SCALE=2.


def features(gray,raster,ppm):
    if gray.shape!=raster.shape or gray.ndim!=2 or not np.isfinite(ppm) or ppm<=0.:
        raise ValueError('Incompatible plan')
    offset=np.arange(-HALF,HALF+1,dtype='f')*np.float32(ppm/SCALE)
    u,v=np.meshgrid(offset+(gray.shape[1]-1)*.5,offset+(gray.shape[0]-1)*.5)
    def project(image):
        return cv2.remap(np.float32(image),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    def mean(im,radius):
        side=round(ppm*radius)*2+1
        return project(cv2.blur(np.float32(im),(side,side)))
    ink=np.float32(gray<150)
    width=cv2.distanceTransform(np.uint8(1.-ink),cv2.DIST_L2,5)/ppm
    # No map coordinates, route number, floor ID or phone as features.
    x=[project(width.clip(0.,6.)),project(np.ones_like(gray))]
    for r in (.35,1.,2.,4.,8.):
        x.extend((mean(ink,r),mean(raster/255.,r),mean(width.clip(0.,6.),r)))
    # Long straight corridors can be parallel to either floor-plan axis.
    small=mean(ink,.3)
    for n in (9,23):
        u0=cv2.blur(small,(n,1))
        v0=cv2.blur(small,(1,n))
        x.extend((np.minimum(u0,v0),np.maximum(u0,v0)))
    return np.stack(x,axis=-1).astype('f')


def images():
    cv2.setNumThreads(1)
    with sv.data() as archive:
        diagram=plan.build(archive,np.zeros(2))
        planes=[]
        for k in range(4):
            layer=diagram.layers[k]
            img=cv2.imdecode(np.frombuffer(archive.read(plan._DIR+'UAH_N%d.jpg'%k),np.uint8),0)
            planes.append(features(img,layer.raster,abs(layer.factor)))
    return np.stack(planes,axis=0)


def at(image,f,z):
    # Metres in the building's east/north frame. Row axis is down.
    x=np.rint(HALF+SCALE*z.real).astype(np.int32).clip(0,SIDE-1)
    y=np.rint(HALF-SCALE*z.imag).astype(np.int32).clip(0,SIDE-1)
    return image[f,y,x]


def positions(i):
    a=field.load(i)
    geo=surface.surface(inputs.load(i))
    _,_,z,f,q,_=arc.training(i,a['origin'])
    take=np.flatnonzero(q>.30)[::2]
    return (z[take]-geo.centre)*geo.angle,f[take].astype(int)


def pairs(info,x):
    z,f=info
    rng=np.random.default_rng(9742)
    neg=z+rng.uniform(3.,18.,len(z))*np.exp(1j*rng.uniform(-np.pi,np.pi,len(z)))
    return np.vstack([at(x,f,z),at(x,f,neg)]),np.r_[np.ones(len(f)),np.zeros(len(f))]


def fit(x,labels):
    if not np.isfinite(x).all() or x.ndim!=2 or len(x)!=len(labels) or len(x)<200:
        raise ValueError('Invalid map examples')
    net=HistGradientBoostingClassifier(max_iter=42,learning_rate=.075,max_leaf_nodes=8,
          min_samples_leaf=48,l2_regularization=5.,random_state=712,early_stopping=False)
    return net.fit(x,labels)


def source():
    return stamps('terrain.py ../map_motion/surface.py ../uah_trial/plan.py '
                  '../field16/survey.py ../vector_match/arc.py ../uah_trial/calibration.py')


def path(omit):
    return LOCAL/f'likelihood-{omit}.npz'


def load(i):
    meta=read('terrain')
    omit=i[0] if i in sv.ALL else None
    p=path(omit)
    if source()!=meta['source'] or sv.train.digest(p)!=meta['folds'][str(omit)]['sha']:
        raise ValueError('Retrain map')
    with np.load(p,allow_pickle=False) as f:
        return f['score']


def main():
    sv.private(LOCAL)
    src=source()
    x=images()
    samples={i:pairs(positions(i),x) for i in sv.ALL}
    folds={}
    for omit in (*sv.ROUTES,None):
        keep,query=sv.split(omit)
        a,y=[np.concatenate(part) for part in zip(*(samples[i] for i in keep),strict=True)]
        net=fit(a,y)
        result=dict(routes=sorted(set(i[0] for i in keep)),positive=int(y.sum()),rows=len(y))
        if query:
            d,m=[np.concatenate(part) for part in zip(*(samples[i] for i in query),strict=True)]
            p=net.predict_proba(d)[:,1]
            result.update(validation=len(m),correct=int(((p>=.5)==m).sum()))
        prob=net.decision_function(x.reshape(-1,x.shape[-1])).reshape(x.shape[:-1])
        # Soft evidence only. The drawing also includes symbols and narrow doors.
        score=np.stack([cv2.GaussianBlur(r.astype('f'),(7,7),1.2) for r in prob]).clip(-2.,1.5)
        p=path(omit)
        np.savez(p,score=score)
        result['sha']=sv.train.digest(p)
        folds[str(omit)]=result
        print('Map',omit,len(y),result.get('correct'),result.get('validation'),flush=True)
    if src!=source():
        raise ValueError('Changed model')
    sv.train.dump(HERE/'terrain.json',dict(source=src,folds=folds))


if __name__=='__main__':
    main()
