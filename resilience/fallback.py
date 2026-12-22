"""Causal source selection. Keep IMU/map state running through radio loss."""
import numpy as np

def choose(inertial,radio=None,*,times=None,radio_times=None):
    inertial=np.asarray(inertial,float)
    if inertial.ndim!=2 or inertial.shape[1]!=3:raise ValueError("Expected N by 3")
    if radio is None:return inertial.copy(),np.zeros(len(inertial),bool)
    radio=np.asarray(radio,float)
    if radio.shape!=inertial.shape:raise ValueError("Mismatched prediction grid")
    if times is None or radio_times is None:raise ValueError('Specify radio and output clocks')
    times,radio_times=np.asarray(times),np.asarray(radio_times)
    if times.shape!=(len(radio),) or radio_times.shape!=times.shape:raise ValueError("Clock shape")
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError("Output clock order")
    age=times-radio_times
    # A fingerprint scorer with no evidence must emit NaN. A late answer
    # can never be applied backwards to an earlier output timestamp.
    use=(age>=0)&(age<=.501)&np.isfinite(radio).all(1)
    return np.where(use[:,None],radio,inertial),use

def audit():
    """Only counts leave the private directory. No attempt to link unmatched devices."""
    import os,zipfile
    from tracking.source import LOCAL,ROOT,dump
    from pathlib import Path
    def tokens(buf):
        result=set()
        for line in buf.splitlines():
            if line[:5] not in (b'WIFI;',b'BLE4;'):continue
            v=line.split(b';')
            w=int(v[0]==b'WIFI')
            try:
                if np.isfinite(float(v[1])) and -110<float(v[4+2*w])<-10 and v[3+w]:
                    result.add((w,v[3+w]))
            except (IndexError,ValueError):continue
        return result
    data={}
    for year,segment,number in [('2020','/01-Logfiles/03-Evaluation/',1),
                              ('2022','(final test)/',3),('2025','/03 - Scoring/',2)]:
        keys=set()
        for p in (LOCAL/year/'signalstudy').glob('train-*.npz'):
            with np.load(p) as f:keys.update(tokens(f['rf'].tobytes()))
        if not keys:raise ValueError('Prepare radio survey first')
        src=Path(os.environ["JIHAGIL_ARCHIVE"]) if year=='2025' else LOCAL/(year+'_IPIN_Competition_Track03.zip')
        counts=[]
        with zipfile.ZipFile(src) as z:
            names=sorted(n for n in z.namelist() if segment in n and n.lower().endswith('.txt'))
            assert len(names)==number
            for file in names:
                actual=tokens(z.read(file))
                counts.append(dict(observed=len(actual),shared=len(keys&actual)))
        data[year]=dict(training=len(keys),records=counts)
    dump(ROOT/'resilience/overlap.json',data)
    print(data)

if __name__=='__main__':audit()
