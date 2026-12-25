"""Secondary timing diagnosis on the same development sample. No new policy."""
from collections import Counter
import json
import subprocess
from zipfile import ZipFile
from threadpoolctl import threadpool_limits
from lift_inertial import signals, review, run as original
from lift_inertial.signals import require, prep
from . import run
from .activities import packets

HERE=run.HERE
REPORT=HERE/'timing.json'


def pin():
    return {k:review.stamp(HERE/k) for k in ('report.json','TIMING_PLAN.md','timing.mjs','timing.py')}


def metadata():
    keys=signals.order('validation')
    with ZipFile(prep.ARCHIVE) as z:
        fields=z.read('AICOS-HAR/README.txt').decode('utf8',errors='ignore')
        with z.open('AICOS-HAR/metadata.csv') as f:
            header=f.readline().decode('utf-8-sig').strip().split(',')
        names=signals.selected(z,keys)
        folders={k.rsplit('/',1)[0] for k in names if '/Elevator' in k}
        counts=Counter(name.rsplit('/',1)[1] for name in z.namelist()
                    if not name.endswith('/') and name.rsplit('/',1)[0] in folders)
    require('Timestamp' in fields and len(folders)==125,'Data scope')
    return dict(header=header,files=dict(counts),annotated_arrivals=0)


def verify(doc):
    baseline=review.read(run.REPORT)
    run.verify(baseline)
    require(doc['source']==pin() and not doc['station_accuracy'] and doc['field_walks']==0
            and doc['alarm_digest']==baseline['alarm_digest'] and doc['metadata']['annotated_arrivals']==0,
            'Comparison scope')
    require(doc['metadata']['files']==dict.fromkeys(['Accelerometer.txt','Gyroscope.txt','Magnetometer.txt'],125)
            | {'Barometer.txt':59},'Record metadata')
    for key,n in [('ideal',125),('repeated',baseline['total']['links'])]:
        r=doc[key]
        require(sum(r.values())==2*n and r['n']==n,'Diagnostic outcomes')
    for r in doc['fraction'].values():
        require(r['n']==125 and r['arrived']==r['up']+r['down'],'Activity fractions')
    for r in doc['offset'].values():
        require(r['n']==125 and r['noSignal']==12 and r['sourceObserved']<=r['extendPositions']
                ==r['pressureExtended']+r['inertialExtended']<=r['n']-r['noSignal']-r['preStart'],
                'Offset diagnostics')
    for r in doc['carry'].values():
        require(r['n']==114 and r['opens']==r['pressure']+r['inertial'],'Controls')


def main():
    with threadpool_limits(limits=1):
        baseline=review.read(run.REPORT)
        run.verify(baseline)
        data=packets()
        require(data['digest']==baseline['alarm_digest'],'Same events')
        data.update(up=baseline['total']['up'],down=baseline['total']['down'])
        proc=subprocess.run(['node',str(HERE/'timing.mjs')],input=json.dumps(data).encode('ascii'),
                             stdout=subprocess.PIPE,check=True)
        result=json.loads(proc.stdout)
        result.update(source=pin(),metadata=metadata(),field_walks=0,station_accuracy=False,
                      alarm_digest=data['digest'])
        verify(result)
        original.save(REPORT,result)
        print(result['ideal'],result['repeated'],result['fraction'],result['carry'])
        print({k:[v['sourceObserved'],v['extendPositions']] for k,v in result['offset'].items()})


if __name__=='__main__':
    main()
