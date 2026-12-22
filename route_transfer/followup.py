"""Replay the revised display rule without retraining or changing the radio map."""
from threadpoolctl import threadpool_limits
from . import consensus,evaluate,infer
from .train import HERE,code,dump,jsonfile


def version():
    return evaluate.version()|code('FOLLOWUP.md','consensus.py','followup.py','metrics.json')


def main():
    sig=version()
    files=infer.frozen()
    results={}
    old=jsonfile(HERE/'metrics.json')['modes']
    for mode in infer.MODES:
        def choose(s,v,r):
            return consensus.compare(s,v,r,mode=='research')
        results[mode]=evaluate.compare(mode,files,choose)
        if results[mode]['scores']['baseline']!=old[mode]['scores']['baseline']:
            raise ValueError('Baseline mismatch')
    if sig!=version() or files!=infer.frozen():
        raise ValueError('Replays changed')
    dump(HERE/'followup.json',dict(source=sig,modes=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
