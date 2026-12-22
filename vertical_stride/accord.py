"""Check IPIN horizontal-speed transfer without pressure, camera, or reference inputs."""
import json
import numpy as np
from dense_sources.audit import DATA,PHONES,WALKS,score
from .fit import ROOT,HERE,predict,encode,speed,verify,checksum,signature
from .model import apply


def distance(imu,beta):
    if not np.isfinite(imu).all() or np.min(np.diff(imu[:,0]))<=0 or np.max(np.diff(imu[:,0]))>.08:
        raise ValueError('Unexpected IMU timing')
    raw={'ACCE':imu[:,[0,1,2,3]],'GYRO':imu[:,[0,4,5,6]],'PRES':np.empty((0,2))}
    o=encode(raw,0.)
    v=.5*predict(o,speed())
    alt=apply(o,v,beta)
    steps=np.column_stack([v,alt])
    return np.vstack([np.zeros(2),np.cumsum(steps,axis=0)[1::2]])


def check(name,beta,inventory):
    def read(relative,delimiter=None):
        key=name+'/'+relative
        f=DATA/key
        if f.stat().st_size!=inventory[key][0] or checksum(f)!=inventory[key][1]:
            raise ValueError('Unexpected dataset')
        return np.loadtxt(f,delimiter=delimiter)
    result={}
    for phone in PHONES:
        x=read(phone+'/mav0/imu0/data.csv',',')
        imu=np.c_[(x[:,0]-x[0,0])*1.e-9,x[:,4:7],x[:,1:4]]
        disp=distance(imu,beta)
        early=distance(imu[imu[:,0]<=60],beta)
        np.testing.assert_allclose(disp[:len(early)],early,rtol=0.,atol=1.e-7)
        r=read('reference/trajectory_'+phone+'.tum')
        r[:,0]-=x[0,0]*1.e-9
        matched=r[(r[:,0]>=1.)&(r[:,0]<=imu[-1,0])]
        result[phone]=score(matched,disp)
    return result


def lock():
    return {p:checksum(ROOT/p) for p in ('vertical_stride/accord.py','vertical_stride/training.json',
        'dense_sources/manifest.json','dense_sources/audit.py')}


def main():
    verify(HERE/'training_lock.json',signature())
    beta=json.loads((HERE/'training.json').read_text('utf8'))['coefficients']
    files=json.loads((ROOT/'dense_sources/manifest.json').read_text('utf8'))
    records={k:check('accord/'+k,beta,files) for k in WALKS}
    verify(HERE/'accord.json',dict(records=records,hashes=lock()))
    for path,group in records.items():
        for phone,r in group.items():
            print(path,phone,r['models_m'],r['blocks'],r['blocks_z_span_ge_1_5m'])


if __name__=='__main__':main()
