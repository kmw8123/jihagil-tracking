"""Read markers only after both score models and all trajectories have been locked."""
from corridor_posterior import evaluate as ev
from . import ALL,read,stamp,check,save,replay


def main():
    src=replay.version()|stamp('freeze.json evaluate.py ../corridor_posterior/evaluate.py '
        '../route_transfer/evaluate.py ../tracking/evaluate.py ../yaw_anchor/evaluate.py '
        '../floor_atlas/conditional.py ../signal_match/score.py ../corridor_posterior/scores.json')
    out={}
    controls=read('../corridor_posterior/scores')['scores']
    for mode in ALL:
        result=ev.compare(replay.frozen(mode))
        ev.report(mode,result)
        if mode=='external':
            trace=read('../level_trace/aggregate')['groups']['all']['trace']
            for a,b in [('pass5','joint5'),('pass3','joint3'),('floor','floor')]:
                check(result['groups']['all']['previous'][a]==trace[b]['new'],'Extra baseline')
        else:
            for k,g in result['groups'].items():
                check(g['previous']==controls[mode]['groups'][k]['previous'],'Baseline')
        out[mode]=result
    save('scores',dict(source=src,scores=out))


if __name__=='__main__':
    main()
