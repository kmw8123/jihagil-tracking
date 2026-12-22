"""Create disjoint candidate streams from UAH development recordings."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from field16 import prepare, survey
from map_motion import motion, surface, inputs
from uah_trial import calibration
from . import sensors, arc, align, stamps
from .sensors import LOCAL, sv, cache


def version():
    return stamps('arc.py align.py build.py sensors.py ../field16/survey.py '
                  '../map_motion/motion.py ../map_motion/inputs.py ../map_motion/surface.py')


def steps(i,a):
    # Use uncalibrated heading and gyro only. In particular, the training
    # queries do not use motion coefficients fitted using a held fold.
    if i in sv.ALL:
        v=calibration.load(i)['v']
    else:
        v=a['heading']
    geo=surface.surface(inputs.load(i))
    state=motion.Motion(geo.angle,np.array([1.,0.,0.,0.,0.]))
    return np.array([state.tick(x,x,r,0.)[0] for x,r in zip(v,a['turn'],strict=True)])


def query(i, training):
    a=prepare.load(i)
    step=steps(i,a)
    h=sensors.load(i)
    vertical=a['field'][:,0]
    if training:
        a,h,z,f,q,_=arc.training(i,a['origin'])
        valid=q>.30
        f=np.where(q>0.,f,-1.)
    else:
        f=a['none'][:,2]
        z=q=valid=None
    return a['origin'],(f,vertical,h,step), (z,valid)


def run(bank, sensor, vector):
    model=align.Stream(bank,vector)
    n=len(sensor[0])
    z=np.zeros((n,arc.N),complex)
    x=np.zeros((n,arc.N,18),dtype='f')
    for k,tick in enumerate(zip(*sensor,strict=True)):
        for j,(value,features) in enumerate(model.tick(*tick)):
            z[k,j],x[k,j]=value,features
    return z,x


def fit_examples(pair):
    i,ref=pair
    if i not in sv.ALL or i[0]==ref:
        raise ValueError('Training routes overlap')
    origin,info,(truth,valid)=query(i,True)
    bank=arc.index(sv.split(ref)[1],origin)
    z,x=run(bank,info,True)
    ok=(x[:,:,0]>0)&valid[:,None]
    d=abs(z-truth[:,None])
    return x[ok],d[ok]


def fit_file(i,ref):
    return LOCAL/('learn-%d-%d-%d.npz'%(*i,ref))


def extract(pair):
    x,d=fit_examples(pair)
    p=fit_file(*pair)
    np.savez(p,x=x,d=d)
    print('Training comparisons',pair,len(x),int((d<=5.).sum()),flush=True)
    return p.name,sv.train.digest(p)


def path(i):
    return LOCAL/('matches-'+cache.name(i))


def infer(i):
    origin,sensor,_=query(i,False)
    bank=arc.index(sv.split(i[0] if i in sv.ALL else None)[0],origin)
    z,x=run(bank,sensor,True)
    s,h=run(bank,sensor,False)
    k=len(z)//2
    first=run(bank,tuple(r[:k] for r in sensor),True)
    for a,b in zip(first,(z,x),strict=True):
        np.testing.assert_array_equal(a,b[:k])
    p=path(i)
    np.savez(p,z=z,x=x,s=s,h=h)
    print('Generated',i,len(z),int((x[:,0,0]>0).sum()),flush=True)
    return p.name,sv.train.digest(p)


def load(p,group):
    meta=sv.train.jsonfile(LOCAL/(group+'.json'))
    if meta['source']!=version() or meta['files'][p.name]!=sv.train.digest(p):
        raise ValueError('Rebuild input')
    with np.load(p,allow_pickle=False) as f:
        return dict(f)


def main(group):
    src=version()
    jobs={'learn':[(p,r) for p in sv.ALL for r in sv.ROUTES if p[0]!=r],
          'development':sv.ALL, 'regression':cache.REG}[group]
    with ProcessPoolExecutor(max_workers=3) as pool:
        files=dict(pool.map(extract if group=='learn' else infer,jobs))
    if version()!=src:
        raise ValueError('Changed during matching')
    sv.train.dump(LOCAL/(group+'.json'),dict(source=src,files=files))


if __name__=='__main__':
    main(sys.argv[1])
