"""Compare only sealed development outputs, counting missing observations as failures."""
from collections import Counter
import numpy as np
from corridor_posterior import evaluate as ev
from . import replay,stamp,save,check,read


def version():
    return stamp('freeze.json evaluate.py ../temporal_vote/landing.json '
                 '../corridor_posterior/evaluate.py ../route_transfer/evaluate.py '
                 '../yaw_anchor/evaluate.py ../tracking/evaluate.py ../signal_match/score.py')


def main():
    src=version()
    items=list(replay.frozen())
    result=ev.compare(items)
    ev.report('external',result)
    ref=read('../temporal_vote/landing')['result']['groups']['all']['protected']
    current=result['groups']['all']['previous']
    check(all(ref[k]==v for k,v in current.items() if k not in ('gained','lost')),'Unmatched control')
    outcomes={k:Counter() for k in replay.ARMS}
    for s,i,d,views in items:
        y=ev.ev.truth(s,i)
        change=np.diff(y[:,3])!=0
        for name,path in views.items():
            e=ev.ev.evaluate(d['t'],path,y,d['origin'])
            good=(e[:,1]==1)&(e[:,0]<=5.)
            close=(e[:,1]==1)&(e[:,0]<=3.)
            if name=='previous':
                b=good
                c=close
            outcomes[name].update(gained3=int((close&~c).sum()),lost3=int((c&~close).sum()),
                gained_change=int((change&good&~b).sum()),lost_change=int((change&b&~good).sum()),
                changed=int((b!=good).sum()),short=int((good&~close).sum()))
    check(src==version(),'Scoring drift')
    save('scores',dict(source=src,result=result,paired=outcomes))


if __name__=='__main__':
    main()
