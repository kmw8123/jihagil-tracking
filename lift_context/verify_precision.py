"""Confirm identical 943-record results away from the synthetic contact threshold."""
from .events import HERE,signals,clock,packets,prep,trace,binned,review,require,run
from .precision import assemble
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json,sys,subprocess

def main(folder):
    require(assemble()==(HERE/'precision.mjs').read_text('utf8'),'Edited assembly')
    expected=review.read(HERE/'events.json')
    motion=packets()['activities']
    q,_,_=clock.clocks()
    data=[]
    with ZipFile(prep.ARCHIVE) as z:
        for item,t,key in zip(motion,q,signals.selected(z,signals.order('validation')),strict=True):
            samples=binned(z,key,t,trace(z,key,t))
            data.append(dict(signals=samples,alarms=[[i,d] for i,d,_ in item['events']]))
    require(len(data)==943,'Scope')
    buf=json.dumps(data,separators=(',',':'),allow_nan=False).encode('ascii')
    require(sha256(buf).hexdigest()==expected['inputs'],'Input change')
    source=(HERE/'events.mjs').read_text('utf8')
    require(source.count('./candidate.mjs')==1,'Runner has changed')
    script=source.replace('./candidate.mjs','./precision.mjs')
    out=subprocess.run(['node','--input-type=module','--eval',script,'events',str(Path(folder).resolve())],
            cwd=HERE,input=buf,stdout=-1,check=True).stdout
    require(sha256(out).hexdigest()==expected['outputs'],'Changed away from boundary')
    doc=dict(reusedDevelopment=True,fieldVerified=False,actualStationTracks=0,count=len(data),
             inputs=expected['inputs'],outputs=expected['outputs'],
             source={k:review.stamp(HERE/k) for k in ('precision.py','precision.mjs','range.mjs',
                    'events.json','events.mjs','offsets.mjs','geometry.mjs','round.json','verify_precision.py')})
    run.save(HERE/'precision.json',doc)
    print('Preserved aggregate and per-record decisions',len(data))

if __name__=='__main__':
    main(sys.argv[1])
