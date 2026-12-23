"""Compare all confidence outputs on real development streams. Spot-check rolling inputs."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import portable,quality,train,calibrate as c,stamp,read,check,save


def version(mode):
    return c.version(mode)|stamp('parity.py portable.py release.json calibrated-'+mode+'.json')


def main(mode):
    src=version(mode)
    key=c.training(mode)
    files=c.e.p.ready(mode)
    frozen=portable.load(key)
    source=train.models(key)['drawing']
    ref=read('calibrated-'+mode)
    check(ref['source']==c.version(mode),'Calibration changed')
    grade=c.e.Grade(mode)
    peak=delta=roll=0.
    windows=steps=0
    for s in c.e.p.sites(mode):
        layers=train.load(s) if mode!='external' else {}
        for i in range(c.e.p.count(s)):
            a=c.e.p.load(mode,s,i,files)
            signals=quality.inputs(a)
            x=quality.features(signals,layers)['drawing']
            p=frozen.predict(x)
            original=source.predict(x)
            peak=max(peak,float(abs(p-original).max()))
            view=quality.display(signals,p)
            old=quality.display(signals,original)
            delta=max(delta,float(np.nanmax(abs(view-old))))
            for j in np.unique(np.linspace(0,len(x)-1,5,dtype=int)):
                frame={k:v[max(0,j-60):j+1] for k,v in signals.items()}
                last=quality.features(frame,layers)['drawing'][-1:]
                roll=max(roll,float(abs(frozen.predict(last)[0]-p[j]).max()))
                windows+=1
            steps+=len(p)
            grade.add(s,i,a,dict(prior=a['base'],drawing=view))
        print(mode,s,steps,peak,delta,roll,flush=True)
    totals=grade.result([])
    check(peak<1.e-10 and delta<1.e-7 and totals['values']['drawing']==ref['values']['drawing']
          and totals['stats']['drawing']==ref['stats']['drawing'] and src==version(mode)
          and files==c.e.p.ready(mode),'Inconsistent portable model or inputs')
    save('parity-'+mode,dict(mode=mode,source=src,ticks=steps,walks=grade.walks,windows=windows,
         max_probability_difference=peak,max_axis_difference_m=delta,rolling_probability_difference=roll,
         scores=totals['values']['drawing']['scores']))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
