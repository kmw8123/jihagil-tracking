"""Existing JS receiver + map branch, with activity labels used only after replay."""
from pathlib import Path
import subprocess,sys,json
from zipfile import ZipFile
from hashlib import sha256
from door_pressure.actual import signals,review,clock,packets,prep,require,run,trace
from door_pressure.filtered import binned
HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'door_pressure'

def main(folder):
    source=packets()
    require(source['digest']==review.read(HERE.parent/'lift_map/report.json')['alarm_digest'],'Alarms')
    rows=source['activities']
    q,_,_=clock.clocks()
    observed=[]
    with ZipFile(prep.ARCHIVE) as z:
        keys=signals.order('validation')
        for row,series,key in zip(rows,q,signals.selected(z,keys),strict=True):
            samples=binned(z,key,series,trace(z,key,series))
            observed.append(dict(signals=samples,alarms=[[i,d] for i,d,_ in row['events']]))
    buf=json.dumps(observed,separators=(',',':'),allow_nan=False).encode('ascii')
    check=review.read(PRIOR/'filtered.json')['results']['short']
    require(sha256(buf).hexdigest()==check['input'],'Different inputs')
    out=subprocess.run(['node',str(HERE/'events.mjs'),str(Path(folder).resolve())],input=buf,
                       check=True,stdout=-1).stdout
    pred=json.loads(out)
    require(len(pred)==len(rows)==943,'Partial')
    groups={}
    for result,row,sample in zip(pred,rows,observed,strict=True):
        d=row['direction']
        cls='lift' if d else 'other'
        availability='some' if any(sample['signals']) else 'none'
        for key in [cls,cls+'_'+availability]:
            g=groups.setdefault(key,dict(total=0,withdrew=0))
            g['total']+=1
            g['withdrew']+=int(result['withdrew'])
            for field in ('pressure','inertial','combined'):
                bucket=g.setdefault(field,dict(consistent=0,contradiction=0,held=0))
                signs=result[field]
                bucket['held' if not signs else 'consistent' if signs==[d] else 'contradiction']+=1
    for key in ['lift','other']:
        for k,v in groups[key]['pressure'].items():
            require(v==check['counts'][key][k],'Pressure comparison changed')
    doc=dict(reusedDevelopment=True,fieldVerified=False,actualStationTracks=0,doors=10,
             source={s:review.stamp(HERE/s) for s in ['PLAN.md','candidate.mjs','events.mjs','events.py']},
             inputs=check['input'],outputs=sha256(out).hexdigest(),groups=groups)
    print(json.dumps(groups))
    run.save(HERE/'events.json',doc)

if __name__=='__main__':
    main(sys.argv[1])
