"""Compare guarded and continuous handovers under the same six schedules."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import replay, interruption, evaluate, handover
from .cache import sv, HERE


def one(job):
    moves = interruption.generate(job)
    alt = {}
    for mode,(age,base,combined,guard) in moves.items():
        view = handover.render(base,combined,age)
        cut = len(view)//2
        np.testing.assert_array_equal(view[:cut],handover.render(base[:cut],combined[:cut],age[:cut]))
        if mode=='none':
            np.testing.assert_array_equal(view,base)
        alt[mode] = (age,base,guard,view)
    return alt


def version():
    return {k:sv.train.digest(HERE/k) for k in ['handover.py','transition.py','interruption.json']}


def report(group):
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(one,replay.load(group).items()))
    records = list(evaluate.records(group))
    base = sv.train.jsonfile(HERE/'interruption.json')[group]
    result = {}
    for mode in runs[0]:
        data = []
        for (r,h,row,y),p in zip(records,runs,strict=True):
            age,original,guarded,continuous = p[mode]
            fields = dict(t=row['t'],origin=row['origin'],test_age=age,test_baseline=original,
                          test_learned=guarded,test_recover=continuous)
            data.append((r,h,fields,y))
        table = evaluate.summarize(data,'test')
        for k,v in (('baseline','baseline'),('learned','guard')):
            for key in ('scores','screens'):
                if table[key][k]!=base[mode][key][v]:
                    raise ValueError('Changed control')
        record = {k:v['recover'] for k,v in table.items()}
        result[mode] = record
        print(group,mode,*(record['scores'][s] for s in ('pass3','pass5','median_m','p90_m')),
              record['screens']['reverse_1'],record['screens']['reverse_4'],flush=True)
    return result


if __name__=='__main__':
    src = version()
    scores = {g:report(g) for g in ('development','regression')}
    if version()!=src:
        raise ValueError('Rebuild transition')
    sv.train.dump(HERE/'transition.json',dict(source=src,**scores))
