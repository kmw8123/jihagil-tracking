"""Reference intervals only. These spans do not imply continuous error between two markers."""
from zipfile import ZipFile
import numpy as np
import os
from .cache import record,load_geo,files,HERE,dump
from .recover import jobs
from .channel import confirm
from floorflow.v3 import infer
from channel_floor.model import extract,fit,predict

def longest(times,wrong):
    changes=np.diff(np.r_[False,wrong,False].astype(int))
    spans=[(int(b-a),round(float(times[a]),1),round(float(times[b-1]),1))
           for a,b in zip(np.where(changes==1)[0],np.where(changes==-1)[0])]
    count,first,last=max(spans,default=(0,0,0))
    return dict(count=count,first_seconds=first,last_seconds=last,span=round(last-first,1))

if __name__=='__main__':
    survey=fit()
    data=[]
    with ZipFile(os.environ['JIHAGIL_ARCHIVE']) as z:
        names=sorted(n for n in z.namelist() if '(final test)/' in n and n.endswith('.txt'))
        for job in jobs('test'):
            r,o,d,s,a,b=record(job)
            g=load_geo(job[0])
            prob=predict(survey,extract(z.read(names[job[2]])),d['t'])
            f=infer(r,o,s,g,a)
            updated=confirm(f,g['levels'],prob,.70,32)
            y=np.load(files(job)[1])[1:]
            ix=d['t'].searchsorted(y[:,0],side='right')-1
            assert np.all(y[:,0]-d['t'][ix]<=.501)
            data.append({k:longest(y[:,0]-s[0],p[ix]!=y[:,3]) for k,p in
                [('before',b[:,2]),('after',updated)]})
    print(data)
    dump(HERE/'streaks.json',data)
