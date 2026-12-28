"""Run actual graph and signal logic in a single isolated JS process without labels."""
from hashlib import sha256
import json
from math import isfinite
from subprocess import run

import numpy as np

from ..lift_imu_evidence.detector import Detector
from .raw_stream import HERE,store,play

METHODS = ['walk','vertical','departure','quiet','pulse']


def version():
    names = ('PLAN.md','CONTROL.md','raw_stream.py','run.py','seal.py','input.mjs','probe.mjs',
             'replay.mjs','bridge.mjs','../brake_branch/gate.mjs','../lift_reserve/model.mjs',
             'source.json','../calibration.json','../corridor_turn/model.mjs',
             '../core_surface/dataset.mjs','../corridor_graph/map.mjs','../corridor_graph/model.mjs',
             '../lift_imu_evidence/detector.py')
    return {k:play.digest(HERE/k) for k in names}


def packet(frames,bins):
    valid=lambda x: float(x) if isfinite(x) else None
    return [[*f[:6],[[valid(x) for x in b] for b in bins[2*i:2*i+2]]] for i,f in enumerate(frames)]


def audit(frames,bins,rows):
    if len(rows)!=len(frames):
        raise ValueError('Lost half-second tick')
    detector=Detector()
    for i,(frame,row) in enumerate(zip(frames,rows,strict=True)):
        raw=bins[2*i:2*i+2]
        events=[detector.step(b) for b in raw]
        if len(raw)<2:
            detector=Detector()
        a=next((q.departure for q in events if q.departure),0)
        b=next((q.braking for q in events if q.braking),0)
        if [a,b]!=row[1:3] or frame[2:4]!=row[3][0][:2]:
            raise ValueError('Unchanged controls expected')
        p=next((b.pressure for b in reversed(raw) if isfinite(b.pressure)),None)
        p=p if frame[1]!='missing' and p and 250<=p<=1150 else None
        if p!=row[0]:
            raise ValueError('Incorrect pressure or timing')
        for x in row[3]:
            if x[:2]!=frame[2:4] and (p is None or x[:2]!=[0,0]):
                raise ValueError('Unlicensed change')


def predict(data):
    fixed=version()
    payload=json.dumps([packet(*d) for d in data.values()],allow_nan=False,
                       separators=(',',':')).encode('ascii')
    # Only anonymous streams reach Node. No activity names, station of the
    # volunteer, survey epochs, destinations, course IDs or device tokens.
    blob=run(['node','--v8-pool-size=1',str(HERE/'replay.mjs')],input=payload,
             stdout=-1,check=True).stdout
    result=json.loads(blob)
    if result['methods']!=METHODS or len(result['meta'])!=2:
        raise ValueError('Unexpected branches')
    outputs={}
    missing=0
    for ((task,unit),(frames,bins)),bundle in zip(data.items(),result['outputs'],strict=True):
        native,up,down=bundle
        audit(frames,bins,native)
        pressure=np.array([v[0] for v in native],dtype=float)
        status=np.array([f[1]!='missing' for f in frames],dtype=bool)
        missing+=int((~status).sum())
        actual=np.array([v[3] for v in native],dtype=float)
        if actual.shape!=(len(frames),len(METHODS),6):
            raise ValueError('Invalid branch count')
        outputs[task,unit]=(pressure,status,actual,np.asarray(up),np.asarray(down))
    if fixed!=version():
        raise ValueError('Changed while replaying')
    store('lock.json',dict(files=fixed,methods=METHODS,geometry=result['meta'],
          prefixChecks=len(outputs),missingMotion=missing,input=sha256(payload).hexdigest(),
          predictions=sha256(blob).hexdigest()))
    return outputs
