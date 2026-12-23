"""Authenticate train-only, cross-site candidate supervision by rederiving each pair."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from history_rank import survey as sv
from . import LOCAL,HERE,SITES,stamp,save,read,digest,check


def version():
    return stamp('PLAN.md __init__.py banks.py ../history_rank/survey.py ../history_rank/survey.json '
                 '../route_transfer/train.py ../route_transfer/field.py ../signal_sequence/train.py '
                 '../signal_sequence/prepare.py ../aihub71420/advantage_data.py ../corridor_bank/crossfit.py')


def verify_one(site):
    f=sv.OUT/f'{site}-fit.npz'
    before=digest(f)
    data,stats=sv.rt.worker(site)
    with np.load(f,allow_pickle=False) as w:
        for mode in sv.rt.MODES:
            for i,arr in enumerate(data[mode]):
                np.testing.assert_array_equal(w[f'{mode}{i}'],arr)
    check(before==digest(f),'Stale labels')
    print('confirmed',site,flush=True)
    return before,stats['route_joint']['marks']


def ready():
    m=read('banks')
    check(m['source']==version() and set(m['hashes'])==set(SITES)
          and sum(m['marks'].values())==4032,'Changed supervision')
    return m['hashes']


def main():
    src=version()
    check(not (HERE/'banks.json').exists(),'Existing report')
    meta=sv.ready()
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=dict(zip(SITES,pool.map(verify_one,SITES),strict=True))
    check(src==version() and meta==sv.ready() and sum(v[1] for v in data.values())==4032,'Inputs changed')
    save('banks',dict(source=src,hashes={k:v[0] for k,v in data.items()},marks={k:v[1] for k,v in data.items()}))


if __name__=='__main__':
    main()
