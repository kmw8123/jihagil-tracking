"""Compare causal medians and shorter enrolment. Keep the previous signals as a control."""
import sys,json,subprocess
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
from .actual import HERE,signals,review,clock,packets,require,trace,prep,run


def binned(z,key,series,latest):
    base=key.rsplit('/',1)[0]
    def first(name):
        f=base+'/'+name+'.txt'
        if f not in z.NameToInfo:return np.inf
        with z.open(f) as source:line=source.readline(256).strip()
        return float(line.split(b',')[0])*1e-9 if line else np.inf
    origin=min(first(k) for k in ('Accelerometer','Gyroscope','Barometer'))
    p=prep.read_sensor(z,base+'/Barometer.txt',2)
    ts=p[:,0]-origin
    out=[]
    for t,packet in zip(series[:,0],latest,strict=True):
        if packet is None:
            out.append(None)
            continue
        i,j=np.searchsorted(ts,[t-.5,t],side='right')
        if i==j:
            out.append(None)
            continue
        require(p[j-1,1]==packet[1],'Future reading')
        out.append([packet[0],float(np.median(p[i:j,1]))])
    return out


def main(folder):
    ref=review.read(HERE/'actual.json')
    motion=packets()['activities']
    q,_,_=clock.clocks()
    latest=[]
    medians=[]
    keys=signals.order('validation')
    with ZipFile(prep.ARCHIVE) as z:
        for event,stream,k in zip(motion,q,signals.selected(z,keys),strict=True):
            raw=trace(z,k,stream)
            alerts=[[i,d] for i,d,h in event['events']]
            latest.append(dict(signals=raw,alarms=alerts))
            medians.append(dict(signals=binned(z,k,stream,raw),alarms=alerts))
    encode=lambda obj:json.dumps(obj,separators=(',',':'),allow_nan=False).encode('ascii')
    require(sha256(encode(latest)).hexdigest()==ref['input'],'Unchanged source')
    doc=dict(source={k:review.stamp(HERE/k) for k in ('FILTER.md','filtered.mjs','filtered.py','live.mjs','actual.json')},
             development=True,fieldVerified=False,results={})
    for name,data in [('previous',latest),('median',medians),('short',medians)]:
        output=subprocess.run(['node',str(HERE/'filtered.mjs'),str(Path(folder).resolve()),name],
                    input=encode(data),check=True,stdout=subprocess.PIPE).stdout
        per=json.loads(output)
        if name=='previous':
            digest=sha256((json.dumps([x['signs'] for x in per],separators=(',',':'))+'\n').encode('ascii')).hexdigest()
            require(ref['decisions']==digest,'Prior JS mismatch')
        counts={}
        for r,row in zip(per,motion,strict=True):
            t=row['direction']
            category='lift' if t else 'other'
            bucket=counts.setdefault(category,dict(total=0,baseline=0,consistent=0,contradiction=0,held=0))
            bucket['total']+=1
            bucket['baseline']+=int(r['baseline'])
            key='held' if not r['signs'] else 'consistent' if r['signs']==[t] else 'contradiction'
            bucket[key]+=1
        doc['results'][name]=dict(input=sha256(encode(data)).hexdigest(),output=sha256(output).hexdigest(),counts=counts)
        print(name,counts)
    run.save(HERE/'filtered.json',doc)

if __name__=='__main__':main(sys.argv[1])
