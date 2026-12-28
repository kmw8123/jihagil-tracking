"""Transfer of start and brake triggers only. No map, odometry or survey labels."""
from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from ..lift_imu_evidence import transfer as src
from .model import FREE, Select, signs
from .run import read, store, HERE, play


def infer(bins):
    model = Select()
    rows = []
    for i in range(len(bins)//2):
        pair = bins[2*i:2*i+2]
        # AICOS has no previous pace vectors. Do not create a translation label.
        frame = ((i+1)*.5, 'stopped', 0., 0., False, 0)
        active = model.step(frame,pair,FREE)
        rows.append((signs(frame,pair)[1], active.up, active.brake))
    return np.asarray(rows,dtype='i1').reshape(-1,3)


def code():
    return {k:play.digest(HERE/k) for k in
            ('PLAN.md','model.py','run.py','transfer.py','../brake_return/model.py',
             '../lift_imu_evidence/transfer_lock.json')}


def predict():
    lock = read(src.HERE/'transfer_lock.json')
    detector = read(src.HERE/'lock.json')['files']
    prep = src.prep
    src.require(src.source()==lock['code'] and src.script()==detector, 'Source changed')
    src.require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL==lock['archive'], 'Input changed')
    pinned = code()
    control,seal = sha256(),sha256()
    outputs = []
    discarded = 0
    with ZipFile(prep.ARCHIVE) as z:
        names = src.signals.selected(z,src.signals.order('validation'))
        src.require(len(names)==943, 'Cohort changed')
        for i,name in enumerate(names):
            root = name.rsplit('/',1)[0]
            data = {k:src.sensor(z,root,s,w)[0] for k,s,w in
                    [('ACCE','Accelerometer',4),('GYRO','Gyroscope',4),('PRES','Barometer',2)]}
            first = min(a[0,0] for a in data.values() if len(a))
            last = max(a[-1,0] for a in data.values() if len(a))
            src.require(0 <= last-first < 86400, 'Clock drift')
            bins = src.summarize(data,first,last)
            channels = tuple(bool(len(a)) for a in data.values())
            ref = np.array(src.replay(bins),dtype='i1').reshape(-1,4)
            control.update(bytes(channels)+len(ref).to_bytes(4,'little')+ref.tobytes())
            out = infer(bins)
            discarded += len(bins)%2
            n = len(out)//2
            np.testing.assert_equal(infer(bins[:2*n]),out[:n])
            seal.update(bytes(channels)+len(out).to_bytes(4,'little')+out.tobytes())
            outputs.append((out,channels))
            if (i+1)%200==0:
                print('Activities',i+1,flush=True)
    src.require(control.hexdigest()==lock['predictions'],'Previous detector changed')
    src.require(code()==pinned and src.source()==lock['code'] and src.script()==detector,
                'Source changed during replay')
    store('transfer_lock.json',dict(code=pinned,control=control.hexdigest(),
          predictions=seal.hexdigest(),prefixChecks=len(outputs),partialTicks=discarded))
    return outputs


def summarize(rows):
    result = dict(activities=len(rows), ticks=sum(len(v) for d,v in rows))
    for j,name in enumerate(('magnitude','start','brake')):
        sampled = [(d,v[v[:,j]!=0,j]) for d,v in rows]
        fired = [(d,v) for d,v in sampled if len(v)]
        result[name] = dict(activated=len(fired), silent=len(rows)-len(fired),
                            events=sum(len(v) for d,v in fired),
                            firstCorrect=sum(int(d and v[0]==d) for d,v in fired),
                            anyOpposite=sum(int(d and np.any(v==-d)) for d,v in fired),
                            falseOutside=sum(int(not d) for d,v in fired))
    return result


def evaluate(outputs):
    _,y,who,_ = src.prior.rows('validation',src.prior.assignment())
    truth = src.existing.directions(y)
    src.require(len(truth)==943 and len(set(who))==21 and
                len(set(who[truth!=0]))==3,'Cohort changed')
    rows = [(int(d),v,all(sensor)) for d,(v,sensor) in zip(truth,outputs,strict=True)]
    return dict(developmentOnly=True, independentTrial=False, deployed=False,
                lift=summarize([(d,v) for d,v,_ in rows if d]),
                up=summarize([(d,v) for d,v,_ in rows if d>0]),
                down=summarize([(d,v) for d,v,_ in rows if d<0]),
                other=summarize([(d,v) for d,v,_ in rows if not d]),
                allSensors=summarize([(d,v) for d,v,s in rows if d and s]),
                missingSensors=summarize([(d,v) for d,v,s in rows if d and not s]))


if __name__=='__main__':
    records = predict()
    store('transfer.json',evaluate(records))
    print('Complete')
