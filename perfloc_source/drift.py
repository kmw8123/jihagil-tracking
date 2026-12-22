"""Post-hoc error by elapsed time, only on pressure-equipped development traces."""
import csv
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path
import json
import numpy as np
from . import height, sensors, reference

HERE=Path(__file__).resolve().parent


def bins(times,error):
    out=[]
    for left,right in [(0,30),(30,120),(120,300),(300,600),(600,float('inf'))]:
        choose=(times>left)&(times<=right)
        x=error[choose]
        if not len(x):
            continue
        good=x[np.isfinite(x)]
        med=lambda z: round(float(np.median(z)),3) if len(z) else None
        out.append(dict(after_s=left,n=len(x),missing=len(x)-len(good),
                        signed_m=med(good),abs_m=med(abs(good))))
    return out


def one(phone):
    with reference.archive() as z:
        name,=[k for k in z.namelist() if k.startswith('Four_Phones/AS4/'+phone+'/') and 'Sensors' in k]
        table,=[k for k in z.namelist() if k.startswith('Four_Phones/AS4/') and k.endswith('.csv')]
        with z.open(name.replace('Sensors','Dots')) as f:
            launch=next(height.dot_reader(f))[1]
        with z.open(name) as f:
            p=height.pressure(sensors.iter_events(f.read()))
        t,zpred=height.predict(p,launch)
        with z.open(name.replace('Sensors','Dots')) as g:
            dots=np.array(list(height.dot_reader(g)))
        rows=list(csv.reader(StringIO(z.read(table).decode('utf-8-sig'))))[1:]
        np.testing.assert_array_equal(dots[:,0],[int(q[0]) for q in rows])
    h=np.array([float(q[-1]) for q in rows])
    y=json.loads((HERE/'height.json').read_text('utf8'))['AS4'][phone]
    if dict(pressure=len(p),**height.score(t,zpred,dots[:,1],h))!=y:
        raise ValueError('Changed benchmark')
    stamps=(dots[1:,1]-launch)*.001
    ix=np.searchsorted(t,stamps,side='right')-1
    if np.any(ix<0) or np.any(stamps-t[ix]>.501):
        raise ValueError('Unavailable screen')
    return bins(stamps,zpred[ix]-(h[1:]-h[0]))


if __name__=='__main__':
    rows=json.loads((HERE/'height.json').read_text('utf8'))['AS4']
    devices=[k for k,v in rows.items() if v['pressure']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        out=dict(zip(devices,pool.map(one,devices),strict=True))
    for k,v in out.items():
        print(k,[r['signed_m'] for r in v])
    (HERE/'drift.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
