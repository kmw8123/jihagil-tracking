"""Exploratory start-pressure check on the four development handsets only."""
import csv
from io import StringIO
from pathlib import Path
import json
import numpy as np
from . import height, reference, sensors


def stabilize(t, z):
    # Baseline height relative to its first available half-second tick.
    # For the first 3 s return that baseline verbatim. At 3 s estimate
    # the height intercept in a robust line through the first six estimates,
    # allowing for actual motion. A single implausible first step can then
    # be removed without recentering on the person's later position.
    out=z.copy()
    if len(t)<6 or not np.isfinite(z[:6]).all():
        return out,False
    a,b=np.triu_indices(5,k=1)
    recent=z[1:6]
    age=t[1:6]-t[0]
    slope=np.median((recent[b]-recent[a])/(age[b]-age[a]))
    intercept=np.median(recent-slope*age)
    residual=np.median(abs(recent-slope*age-intercept))
    change=bool(abs(intercept)>1. and residual<=.5)
    if change:
        out[5:]-=intercept
    return out,change


def one(archive,task,source):
    name=source.split('/')[2]
    with archive.open(source.replace('Sensors','Dots')) as f:
        launch=next(height.dot_reader(f))[1]
    with archive.open(source) as f:
        raw=height.pressure(sensors.iter_events(f.read()))
    t,z=height.predict(raw,launch)
    fixed,change=stabilize(t,z)
    for ix in (1,3,5,6,len(t)//2):
        short,_=stabilize(t[:ix],z[:ix])
        np.testing.assert_array_equal(fixed[:ix],short)
    with archive.open(source.replace('Sensors','Dots')) as f:
        labels=np.array(list(height.dot_reader(f)))
    table,=[p for p in archive.namelist() if p.startswith('Four_Phones/'+task+'/') and p.endswith('.csv')]
    rows=list(csv.reader(StringIO(archive.read(table).decode('utf-8-sig'))))[1:]
    np.testing.assert_array_equal(labels[:,0],np.array([int(q[0]) for q in rows]))
    truth=np.array([float(q[-1]) for q in rows])
    before=height.score(t,z,labels[:,1],truth)
    after=height.score(t,fixed,labels[:,1],truth)
    print(task,name,change,before['median_m'],after['median_m'],flush=True)
    return dict(corrected=change,before=before,after=after)


def main():
    out={task:{} for task in ('AS4','AS5')}
    with reference.archive() as archive:
        for k in archive.namelist():
            parts=k.split('/')
            if len(parts)==4 and parts[1] in out and 'Sensors' in parts[3] and k.endswith('.pbs'):
                out[parts[1]][parts[2]]=one(archive,parts[1],k)
    if any(len(v)!=4 for v in out.values()):
        raise ValueError('Incomplete phones')
    Path(__file__).with_name('initial.json').write_text(
        json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    main()
