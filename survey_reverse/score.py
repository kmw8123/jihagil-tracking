"""Score only the already saved tracks."""
import sys
from corridor_posterior import evaluate
from . import replay,check,read,stamp,save


def version(mode):
    return replay.version(mode)|stamp('score.py freeze-'+mode+'.json ../corridor_posterior/evaluate.py '
       '../floor_atlas/conditional.py ../route_transfer/evaluate.py ../tracking/evaluate.py '
       '../signal_match/score.py ../yaw_anchor/evaluate.py ../yaw_anchor/motion.py '
       '../walk_graph/results-'+mode+'.json')


def main(mode):
    src=version(mode)
    def views():
        for s,i,w in replay.rows(mode):
            yield s,i,dict(t=w['t'],origin=w['origin'],base=w['previous']),{k:w[k] for k in replay.KEYS}
    r=evaluate.compare(views())
    prior=read('../walk_graph/results-'+mode)['values']['graph']['scores']
    check(all(r['groups']['all']['previous'][k]==prior[k] for k in ('pass3','pass5','missing')),'Prior')
    check(src==version(mode),'Inputs changed')
    save('scores-'+mode,dict(source=src,**r))
    evaluate.report(mode,r)


if __name__=='__main__':
    main(sys.argv[1])
