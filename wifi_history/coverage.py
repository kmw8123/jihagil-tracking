"""Anonymous session-clock and registry diagnostics. No positions or source columns exported."""
import json
import numpy as np
from slot_signal.extract import VAL
from slot_signal.features import events,context
from slot_signal.validate import record as validation_record
from .fit import HERE,ROOT,N,YEARS,load,file,external,catalogue,motion_file,verify,checksum


def overlap(train,validation):
    # Half the L1 distance between empirical shares on the fixed training columns.
    if np.shape(train)!=np.shape(validation) or min(train.sum(),validation.sum())<=0:
        raise ValueError('Empty support')
    return round(float(.5*np.abs(train/train.sum()-validation/validation.sum()).sum()),6)


def study(yr,part):
    if yr not in YEARS or part not in ('train','validation'):
        raise ValueError('Development only')
    size = (N if part=='train' else VAL)[yr]
    keys = load(catalogue(yr))['keys']
    wifi = len(load(external(yr,'keys'))['keys'])
    support = np.zeros(len(keys),int)
    tracks = []
    for i in range(size):
        job = yr,part,i
        t = (load(motion_file(yr,i)) if part=='train' else validation_record(job)[0])['t']
        entry = events(load(file(job)),t,keys)
        peak = context(entry)[0][:,:len(keys)]
        active = peak >= 7.
        support += active.sum(0)
        w = active[:,:wifi].sum(1)
        b = active[:,wifi:].sum(1)
        tracks.append(np.column_stack((w,b)))
    seen = np.vstack(tracks)
    w,b = seen.T
    result = dict(records=size,ticks=len(w),wifi_ready=int((w>=2).sum()),
                  ble_ready=int((b>=2).sum()),full_ready=int((w+b>=2).sum()),
                  needs_ble=int(((w+b>=2)&(w<2)).sum()))
    values = {}
    for kind,k,counts in (('WIFI',0,support[:wifi]),('BLE4',1,support[wifi:])):
        result[kind] = dict(active_columns=int((counts>0).sum()),
             half_second_distinct_percentiles=np.percentile(seen[:,k],[10,50,90]).tolist(),
             records_with_two=int(sum(bool((a[:,k]>=2).any()) for a in tracks)))
        values[kind] = counts
    return result,values


def run(yr):
    a,train = study(yr,'train')
    b,validation = study(yr,'validation')
    distances = {k:overlap(train[k],validation[k]) for k in train}
    return dict(train=a,validation=b,variation=distances)


def signature():
    return {k:checksum(ROOT/k) for k in ('wifi_history/coverage.py','slot_signal/features.py',
            'slot_signal/packets.json','slot_signal/train.py')}


if __name__=='__main__':
    verify(HERE/'coverage_lock.json',signature())
    out = {yr:run(yr) for yr in YEARS}
    print(out)
    verify(HERE/'coverage.json',out)
