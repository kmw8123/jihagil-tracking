"""Unlabelled differential replay. Private signals only cross a local child-process pipe."""
from contextlib import contextmanager
from subprocess import Popen,PIPE
from zipfile import ZipFile
from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
from carry_pressure.export import encode
from lift_inertial import model,signals,review,run as original
from lift_inertial.signals import require,prep
from . import clock,package,run
from .clock import HERE

REPORT=HERE/'portable.json'
RAW=tuple(range(0,943,40))


def source():
    return {p:review.stamp(HERE/p) for p in (
        'PORT_PLAN.md','package.py','resources.json','inertial.mjs','portable.mjs',
        'compare.py','compare.mjs','../lift_link/detector.mjs','../carry_pressure/portable.mjs',
        'freeze.json','report.json')}


@contextmanager
def child(meta):
    files=[]
    for k in ('inertial','pressure'):
        path=package.private(meta[k]['name'])
        require(sha256(path.read_bytes()).hexdigest()==meta[k]['sha256'],'Damaged model')
        files.append(str(path))
    with Popen(['node',str(HERE/'compare.mjs'),*files],stdin=PIPE,stdout=PIPE,text=True,encoding='ascii') as proc:
        def call(**packet):
            proc.stdin.write(json.dumps(packet)+'\n')
            proc.stdin.flush()
            text=proc.stdout.readline()
            require(bool(text),'No node response')
            return json.loads(text)
        try:
            yield call
        finally:
            proc.stdin.close()
            proc.wait(timeout=45)
        require(proc.returncode==0,'Node replay')


def summaries(call):
    learner,metadata=original.fit()
    p,t,d=clock.clocks()
    x,digest=signals.cache('validation')
    require(d==review.read(run.FROZEN)['clock'] and digest==clock.HISTORY['seal']['validation'],
            'Input digests')
    result={mode:[] for mode in run.SCENARIOS}
    count=alarms=0
    maximum=0.
    for b in range(0,len(x),40):
        proposals=[model.pairs(v) for v in x[b:b+40]]
        for i,(q,s) in enumerate(zip(proposals,model.predict(learner,proposals),strict=True),start=b):
            received=call(bin=encode(np.c_[t[i],x[i]]),clock=encode(p[i]))
            pairs=np.asarray(received['pairs'],float).reshape(-1,4)
            np.testing.assert_array_equal(q.index,pairs[:,0])
            np.testing.assert_array_equal(q.sign,pairs[:,1])
            maximum=max(maximum,float(np.max(np.abs(s-pairs[:,2]),initial=0)))
            events=model.decide(q,s)
            np.testing.assert_array_equal(events,pairs[pairs[:,3]==1,:2])
            count+=len(s)
            alarms+=len(events)
            for mode in run.SCENARIOS:
                result[mode].append(received['results'][mode])
    require(maximum<1.e-10 and run.signature(result)==review.read(run.FROZEN)['signature'],
            'JavaScript decision mismatch')
    stats=dict(activities=len(x),bins=sum(map(len,x)),candidates=count,alarms=alarms,
               digest=run.signature(result),max_score_delta=maximum,
               policy_checks=len(x)*len(run.SCENARIOS)*len(run.POLICIES))
    print('All summary comparisons',stats,flush=True)
    return stats,result


def raw(call,out):
    keys=signals.order('validation')
    require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Different source')
    emitted=with_pressure=positive=0
    with ZipFile(prep.ARCHIVE) as z:
        paths=signals.selected(z,keys)
        for i in RAW:
            root=paths[i].rsplit('/',1)[0]
            packet={k:prep.read_sensor(z,root+'/'+name+'.txt',n)
                    for k,name,n in [('a','Accelerometer',4),('g','Gyroscope',4),('p','Barometer',2)]}
            expected=out['observed'][i]['wait']
            js=call(**{k:encode(v) for k,v in packet.items()})
            require(js['bins']==len(signals.bins(packet['a'])),'Raw bin clock mismatch')
            a=np.asarray(js['out']).reshape(-1,2)
            b=np.asarray(expected).reshape(-1,2)
            np.testing.assert_array_equal(a[:,1],b[:,1])
            np.testing.assert_allclose(a[:,0],b[:,0],rtol=0,atol=1.e-6)
            emitted+=len(a)
            with_pressure+=int(len(packet['p'])>0)
            positive+=int(len(a)>0)
    return dict(activities=len(RAW),stride=40,with_pressure_samples=with_pressure,
                activities_with_alarms=positive,alarms=emitted)


def verify(doc):
    run.verify(review.read(run.REPORT))
    seal=review.read(run.FROZEN)
    info=review.read(package.META)
    s,r=doc['summaries'],doc['raw']
    require(doc['source']==source() and info['original']==seal['accelerometer'] and
            info['pressure']['sha256']==seal['pressure'] and s['activities']==seal['records']==943
            and s['candidates']==clock.HISTORY['seal']['candidates'] and s['bins']==clock.HISTORY['seal']['bins']
            and s['digest']==seal['signature'] and s['policy_checks']==8487
            and s['max_score_delta']<1.e-10 and r['activities']==len(RAW)
            and 0<r['with_pressure_samples']<len(RAW) and not doc['device_test'] and
            not doc['station_accuracy'],'Invalid comparison')


def main():
    pin=source()
    with threadpool_limits(limits=1),child(review.read(package.META)) as call:
        summary,out=summaries(call)
        sample=raw(call,out)
        doc=dict(source=pin,summaries=summary,raw=sample,station_accuracy=False,device_test=False)
        verify(doc)
        original.save(REPORT,doc)
        print('Raw data comparisons',sample,flush=True)


if __name__=='__main__':
    main()
