"""Attribute holds from the exact frozen signals in actual.json without changing the estimator."""
from .actual import HERE,signals,prep,review,run,packets,clock,trace,require
from zipfile import ZipFile
from pathlib import Path
from hashlib import sha256
import subprocess,json,sys

def run_audit(folder):
    doc=review.read(HERE/'actual.json')
    for k,h in doc['source'].items():require(review.stamp(HERE/k)==h,'Changed source')
    actual=packets()['activities']
    q,_,_=clock.clocks()
    data=[]
    with ZipFile(prep.ARCHIVE) as z:
        for item,series,key in zip(actual,q,signals.selected(z,signals.order('validation')),strict=True):
            data.append(dict(signals=trace(z,key,series),alarms=[[i,d] for i,d,h in item['events']]))
    raw=json.dumps(data,separators=(',',':'),allow_nan=False).encode('ascii')
    require(sha256(raw).hexdigest()==doc['input'],'Input mismatch')
    proc=subprocess.run(['node',str(HERE/'explain.mjs'),str(Path(folder).resolve())],input=raw,stdout=subprocess.PIPE,check=True)
    rows=json.loads(proc.stdout)
    count={}
    for event,r in zip(actual,rows,strict=True):
        k='ride' if event['direction'] else 'other'
        reason=next((s for flag,s in [('has','no_pressure'),('alarm','no_alarm'),('baseline','no_stable_start'),
                ('vote','no_alarm_while_armed'),('rise','no_sustained_rise_or_drop'),('settled','no_plateau')]
                if not r[flag]),None)
        if reason is None:reason='candidate' if r['match'] else 'different_height' if r['heightMiss'] else 'unresolved'
        bucket=count.setdefault(k,{})
        bucket[reason]=bucket.get(reason,0)+1
    require(count['ride']['candidate']==13 and sum(count['ride'].values())==125 and sum(count['other'].values())==818,'Scope')
    print(count)
    run.save(HERE/'reasons.json',dict(input=doc['input'],counts=count,program=review.stamp(HERE/'explain.mjs'),fieldVerified=False))
if __name__=='__main__':run_audit(sys.argv[1])
