"""Read only frozen trajectories and count every measured point after the origin."""
from corridor_posterior import evaluate as ev
from . import replay,stamp,check,read,save


def main():
    src=replay.version()|stamp('freeze.json evaluate.py ../survey_reverse/cross-external.json '
        '../survey_reverse/cross-research.json ../corridor_posterior/evaluate.py '
        '../route_transfer/evaluate.py ../tracking/evaluate.py ../yaw_anchor/evaluate.py '
        '../floor_atlas/conditional.py ../signal_match/score.py')
    out={}
    for mode in replay.MODES:
        result=ev.compare(replay.frozen(mode))
        ev.report(mode,result)
        ref=read('../survey_reverse/cross-'+mode)['groups']['altitude' if mode=='external' else 'original']
        for group,r in result['groups'].items():
            for k,q in [('previous','previous'),('always','damp')]:
                check(r[k]==ref['groups'][group][q],'Control changed')
        out[mode]=result
    save('scores',dict(source=src,scores=out))


if __name__=='__main__':
    main()
