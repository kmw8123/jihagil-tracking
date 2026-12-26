"""Local wall-time comparison. Output contains only aggregate timing measurements."""
from pathlib import Path
from subprocess import run
from zipfile import ZipFile
import json
from lift_causal import package
from lift_inertial import signals,review,run as training
from lift_inertial.signals import prep,require,prior

def main():
    inputs=review.read(package.META)
    files=[str(package.private(inputs[k]['name'])) for k in ('inertial','pressure')]
    require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Archive')
    keys=signals.order('validation')
    _,y,_,_=prior.rows('validation',prior.assignment())
    sign=training.directions(y)
    cases={}
    with ZipFile(prep.ARCHIVE) as z:
        for i,key in enumerate(signals.selected(z,keys)):
            root=key.rsplit('/',1)[0]
            pressure=prep.read_sensor(z,root+'/Barometer.txt',2)
            group=(int(sign[i]),len(pressure)>0)
            if group in cases:
                continue
            d={'pressure':pressure,'acc':prep.read_sensor(z,root+'/Accelerometer.txt',4),
               'gyro':prep.read_sensor(z,root+'/Gyroscope.txt',4)}
            start=min(v[0][0] for v in d.values() if len(v))
            cases[group]={k:v[v[:,0]<=start+31].tolist() for k,v in d.items()}
            if len(cases)==6:
                break
    require(len(cases)==6,'Incomplete sample')
    proc=run(['node',str(Path(__file__).with_suffix('.mjs')),*files],check=True,
             input=json.dumps(list(cases.values())).encode('ascii'),stdout=-1)
    print(proc.stdout.decode('ascii').strip())

if __name__=='__main__':
    main()
