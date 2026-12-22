import sys
import json
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recording import iter_inputs, reference_only, validate

tmp=Path(sys.argv[1])
src=tmp/'test.zip'
summary=validate(src)
assert summary['stop']=='background'
assert summary['seconds']==120
assert summary['events']==dict(acc=6000,gyro=6000,baro=1200,gps=60,labels=3,modes=2)
rows=list(iter_inputs(src))
assert Counter(m.channel for m in rows)==dict(acc=6000,gyro=6000,baro=1200,gps=60)
assert rows==sorted(rows)
assert rows[0].channel=='baro' and rows[0].values==(101325.,)
assert min(x.recv_ns for x in rows if x.channel=='gps')==500000000
assert not any(20000000000<x.recv_ns<80000000000 and x.channel=='gps' for x in rows)
assert any(20000000000<x.recv_ns<80000000000 and x.channel=='gyro' for x in rows)
assert not list(iter_inputs(tmp/'nogps.zip'))
assert reference_only(src)==dict(labels=[(2000000000,'17','entrance'),(70000000000,'18','gate'),
    (110000000000,'17','landing')],modes=[(0,'hand','walk'),(4000000000,'pocket','run')])
with ZipFile(src) as z, ZipFile(tmp/'mutated.zip','w') as altered:
    for name in z.namelist():
        if name in ('labels.csv','modes.csv'):altered.writestr(name,b'NOT MODEL INPUT')
        else:altered.writestr(name,z.read(name))
assert list(iter_inputs(tmp/'mutated.zip'))==rows
for bad in ('mutated.zip','bad.zip'):
    try:
        validate(tmp/bad)
        raise AssertionError(bad+' should have failed')
    except ValueError:
        pass
print('Archive tests passed',summary)

# Replay the same ZIP through the NumPy adapter used by the model.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from recorder.bridge import load_points, load_signals
import numpy as np

streams=load_signals(src)
assert set(streams)=={'ACCE','GYRO','PRES','GNSS'}
for channel,n in {'ACCE':6000,'GYRO':6000,'PRES':1200,'GNSS':60}.items():
    a=streams[channel]
    assert a.dtype==np.float64 and a.shape==(n,2 if channel=='PRES' else 4)
    assert np.all(np.diff(a[:,0])>=0)
np.testing.assert_allclose(streams['ACCE'][0],(.005,1,2,9.81))
np.testing.assert_allclose(streams['GYRO'][0],(.007,-1.1,2,3))
np.testing.assert_allclose(streams['PRES'][0],(.002,1013.25))
np.testing.assert_allclose(streams['GNSS'][0],(.5,1.1,2.2,19.5))
assert load_points(src)==[(2.,17),(70.,18),(110.,17)]
assert load_signals(src,max_age_s={'GNSS':.499})['GNSS'].shape==(0,4)
assert len(load_signals(src,max_age_s={'GNSS':.5})['GNSS'])==60
for key,a in load_signals(tmp/'nogps.zip').items():
    assert a.shape==(0,2 if key=='PRES' else 4)
for key,a in load_signals(tmp/'mutated.zip').items():
    np.testing.assert_array_equal(a,streams[key])
for limits in ({'UNKNOWN':1},{'GNSS':-1},{'ACCE':float('nan')}):
    try:
        load_signals(src,max_age_s=limits)
        raise AssertionError('Expected invalid limit to be rejected')
    except ValueError:
        pass
print('Recorder bridge tests passed')

# Reading a v1 archive must not create a synthetic rotation signal.
with ZipFile(src) as z:
    m=json.loads(z.read("meta.json"))
    assert m["schema"]=="jihagil.recorder.v1" and len(z.namelist())==7
    assert "rotation.csv" not in z.namelist() and "rotation" not in m["channels"]
assert load_signals(src,include_rotation=True)["AHRS"].shape==(0,4)
pose=tmp/"pose.zip"
with ZipFile(pose) as z:
    m=json.loads(z.read("meta.json"))
    assert m["schema"]=="jihagil.recorder.v2" and len(z.namelist())==8
    assert m["channels"]["rotation"]["state"]=="ON"
    assert m["channels"]["gps"]["state"]=="DISABLED"
    assert z.read("rotation.csv").splitlines()[0]==b"t_ns,recv_ns,x,y,z,accuracy"
report=validate(pose)
assert report["events"]["rotation"]==4 and report["dropped"]["rotation"]==4
assert report["longest_gap_s"]["rotation"]==3
assert load_points(pose)==[(3.05,1)]
pose_rows=list(iter_inputs(pose,include_rotation=True))
assert len(pose_rows)==5 and pose_rows==sorted(pose_rows)
assert set(load_signals(pose))==set(streams)
assert len(list(iter_inputs(pose)))==1
signals=load_signals(pose,include_rotation=True)
assert signals["GNSS"].shape==(0,4)
np.testing.assert_allclose(signals["AHRS"],[[.002,0,0,0],[.520,.1,-.2,.3],[3.045,0,0,-1]])
assert len(load_signals(pose,include_rotation=True,max_age_s={"AHRS":.501})["AHRS"])==4
for state in ("ABSENT","WAIT","FAILED"):
    path=tmp/(state+".zip")
    assert validate(path)["events"]["rotation"]==0
    assert load_signals(path,include_rotation=True)["AHRS"].shape==(0,4)
    assert len(load_signals(path)["GNSS"])==1
    with ZipFile(path) as z:
        assert json.loads(z.read("meta.json"))["channels"]["rotation"]["state"]==state
for change in ("missing","bad_vector","wrong_version","extra"):
    out=tmp/(change+".zip")
    with ZipFile(pose) as z, ZipFile(out,"w") as altered:
        for name in z.namelist():
            if change=="missing" and name=="rotation.csv":
                continue
            data=z.read(name)
            if change=="bad_vector" and name=="rotation.csv":
                data=data.replace(b"0.0,0.0,0.0",b"1.0,1.0,1.0",1)
            if change=="wrong_version" and name=="meta.json":
                data=data.replace(b"recorder.v2",b"recorder.v1")
            altered.writestr(name,data)
        if change=="extra":
            altered.writestr("unknown.csv",b"")
    try:
        validate(out)
        raise AssertionError(change+" should have failed")
    except ValueError:
        pass
print("Recorder v1/v2 interoperability, optional rotation and delay tests passed")
