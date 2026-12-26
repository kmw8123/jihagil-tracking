"""Replay raw phone samples through both trained models, then enumerate the fixed ten doors."""
from hashlib import sha256
from subprocess import Popen,PIPE
from pathlib import Path
import sys,json
from zipfile import ZipFile
from lift_causal import package
from carry_pressure.export import encode
from lift_inertial import signals,review,run
from lift_inertial.signals import prep,require,prior

here=Path(__file__).resolve().parent
def main(folder):
    inputs=review.read(package.META)
    require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Archive')
    keys=signals.order('validation')
    files=[str(package.private(inputs[k]['name'])) for k in ('inertial','pressure')]
    rows=[]
    scored=0
    with ZipFile(prep.ARCHIVE) as z,Popen(['node',str(here/'raw.mjs'),*files,str(Path(folder).resolve())],
                                         stdin=PIPE,stdout=PIPE,text=True,encoding='ascii') as proc:
        try:
            for i,key in enumerate(signals.selected(z,keys)):
                root=key.rsplit('/',1)[0]
                batch={k:encode(prep.read_sensor(z,root+'/'+name+'.txt',n))
                       for k,name,n in [('a','Accelerometer',4),('g','Gyroscope',4),('p','Barometer',2)]}
                proc.stdin.write(json.dumps(batch)+'\n')
                proc.stdin.flush()
                row=json.loads(proc.stdout.readline())
                scored+=row.pop('scored')
                rows.append(row)
                if i%100==99:print('Processed',i+1,flush=True)
        finally:
            proc.stdin.close()
            require(proc.wait(timeout=60)==0,'Sensor process')
    require(len(rows)==943,'Incomplete stream')
    digest=sha256(json.dumps(rows,sort_keys=True).encode('ascii')).hexdigest()
    _,y,group,_=prior.rows('validation',prior.assignment())
    t=run.directions(y)
    def counts(field):
        out={}
        for r,label in zip(rows,t,strict=True):
            q=out.setdefault('lift' if label else 'other',dict(total=0,baseline=0,consistent=0,contradiction=0,held=0))
            q['total']+=1
            q['baseline']+=int(r['baseline'])
            q['held' if not r[field] else 'consistent' if r[field]==[label] else 'contradiction']+=1
        return out
    inputs=review.read(here/'events.json')
    reference=review.read(here.parent/'door_pressure/faster.json')
    roll=[dict(signs=r['barometric'],alarms=r['alarms'],baseline=r['baseline'],frames=r['frames']) for r in rows]
    require(sha256(json.dumps(roll,sort_keys=True).encode('ascii')).hexdigest()==reference['digest'],'Mismatch')
    doc=dict(source={k:review.stamp(here/k) for k in ('events.json','candidate.mjs','raw.mjs','raw.py','../door_pressure/faster.json')},
             testedOn='development',fieldVerified=False,actualStationTracks=0,doors=10,scored=scored,subjects=len(set(group)),
             rawActivityCount=len(rows),frames=sum(r['frames'] for r in rows),digest=digest,
             alerts=counts('alarms'),candidate=counts('signs'))
    doc['matchesCachedCounts']=all(
        all(counts(src)[group][k]==v for k,v in inputs['groups'][group][field].items())
        for src,field in [('signs','combined'),('barometric','pressure'),('inertial','inertial')]
        for group in ('lift','other'))
    print(doc['alerts'],doc['candidate'],doc['matchesCachedCounts'])
    run.save(here/'raw.json',doc)
if __name__=='__main__':main(sys.argv[1])
