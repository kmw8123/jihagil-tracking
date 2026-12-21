import sys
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
