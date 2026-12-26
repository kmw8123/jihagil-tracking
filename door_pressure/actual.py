"""Send causal half-second barometer observations and fixed development alarms to JS."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json,sys,subprocess
import numpy as np
from lift_map.activities import packets
from lift_inertial import signals,review,run
from lift_inertial.signals import prep,require
from lift_causal import clock

HERE=Path(__file__).resolve().parent

def trace(z,key,t):
    base=key.rsplit('/',1)[0]
    def first(name):
        path=base+'/'+name+'.txt'
        if path not in z.NameToInfo:return np.inf
        with z.open(path) as f:line=f.readline(256).strip()
        return float(line.split(b',',1)[0])*1e-9 if line else np.inf
    origin=min(first(k) for k in ('Accelerometer','Gyroscope','Barometer'))
    require(abs(np.ceil(origin*2)/2-origin-t[0,0])<1e-7,'Origin mismatch')
    p=prep.read_sensor(z,base+'/Barometer.txt',2)
    if not len(p):return [None]*len(t)
    # For each deadline use only the most recent eligible sample.
    elapsed=p[:,0]-origin
    ix=np.searchsorted(elapsed,t[:,0],side='right')-1
    out=[]
    for ts,i in zip(t[:,0],ix,strict=True):
        if i<0 or ts-elapsed[i]>.5:out.append(None)
        else:out.append((int(np.ceil((elapsed[i]-t[0,0])*1000-1e-6))+500,float(p[i,1])))
    return out

def main(folder):
    motion=packets()
    require(motion['digest']==review.read(HERE.parent/'lift_map/report.json')['alarm_digest'],'Alert digest')
    actual=motion['activities']
    q,_,key=clock.clocks()
    keys=signals.order('validation')
    data=[]
    with ZipFile(prep.ARCHIVE) as z:
        for record,series,k in zip(actual,q,signals.selected(z,keys),strict=True):
            f=trace(z,k,series)
            require(len(f)==record['ticks'],'Size changed')
            data.append(dict(signals=f,alarms=[[i,d] for i,d,h in record['events']]))
    # No activity or participant labels go to the processor.
    raw=json.dumps(data,separators=(',',':'),allow_nan=False).encode('ascii')
    proc=subprocess.run(['node',str(HERE/'actual.mjs'),str(Path(folder).resolve())],input=raw,stdout=subprocess.PIPE,check=True)
    rows=json.loads(proc.stdout.decode('utf8').splitlines()[-1])
    require(len(rows)==len(actual)==943,'Missing controls')
    doc=dict(source={k:review.stamp(HERE/k) for k in ('PLAN.md','actual.mjs','actual.py','live.mjs','report.json')},
        clocks=key,input=sha256(raw).hexdigest(),decisions=sha256(proc.stdout).hexdigest(),
        reusedDevelopment=True,fieldVerified=False,measuredStationHeight=False,counts={})
    for signs,record,d in zip(rows,actual,data,strict=True):
        t=record['direction']
        k='up' if t>0 else 'down' if t<0 else 'other'
        r=doc['counts'].setdefault(k,dict(total=0,withPressure=0,alarmed=0,matchedSign=0,contradicted=0,held=0))
        r['total']+=1
        r['withPressure']+=int(any(d['signals']))
        r['alarmed']+=int(bool(d['alarms']))
        if not signs:r['held']+=1
        elif sorted(set(signs))==[t]:r['matchedSign']+=1
        else:r['contradicted']+=1
    print(doc['counts'])
    run.save(HERE/'actual.json',doc)
if __name__=='__main__':main(sys.argv[1])
