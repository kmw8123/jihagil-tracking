"""Compare improved floor evidence with the same horizontal radio corrections."""
from collections import Counter,defaultdict
import numpy as np
from . import joint as j,evaluate as e,check,read,stamp,save,SITES

METHODS=('fusion','adaptive','recovery')


def version():
    return e.version()|j.version('full')|stamp('joint_score.py comparison.json '+' '.join(
        'joint-'+kind+'.json' for kind in j.KINDS))


def main():
    src=version()
    sig={k:j.ready(k) for k in j.KINDS}
    original=e.d.prior.ready('phone')
    masked=e.d.replay.ready()
    rows=defaultdict(list)
    motion=defaultdict(lambda:defaultdict(Counter))
    for s in SITES:
        for i in range(j.g.rec.N[s]):
            base=e.d.prior.load('phone',s,i,original)
            a=e.d.replay.load(s,i,masked)
            views={k:j.load(k,s,i,sig[k]) for k in j.KINDS}
            for kind,variants in views.items():
                for method in METHODS:
                    motion[method][kind].update(e.ev.motion(variants['prior'],variants[method]))
            for method in (*METHODS,'prior'):
                paths={k:x[method] for k,x in views.items()}
                if not bool(a['present']):
                    np.testing.assert_allclose(paths['masked'],paths['original'],atol=1.e-6,rtol=0.)
                rows[method].append(e.row(s,i,base['t'],base['origin'],a['present'],paths))
    ref=read('../walk_graph/live-full')
    previous=read('comparison')
    summary={k:e.subset(v) for k,v in rows.items()}
    for key,row in summary['prior'].items():
        check(all(row['scores'][u]==previous['groups'][key]['scores'][u] for u in j.KINDS),
              'Base position mismatch')
    for method in METHODS:
        for tag,row in summary[method].items():
            check(all(row['scores'][k]['floor_count']==summary['prior'][tag]['scores'][k]['floor_count']
                      and row['scores'][k]['change_floor']==summary['prior'][tag]['scores'][k]['change_floor']
                      for k in j.KINDS),'Unexpected floor')
        old=summary[method]['all']['scores']['original']
        check(all(old[k]==v for k,v in ref['values'][method]['scores'].items())
              and motion[method]['original']==ref['stats'][method],'Old radio scores changed')
        for k in ('removed','absent','all'):
            print(method,k,[(u,q['floor_count'],q['pass3'],q['pass5'],q['changes_joint'])
                            for u,q in summary[method][k]['scores'].items()],flush=True)
    del summary['prior']
    check(src==version() and sig=={k:j.ready(k) for k in j.KINDS} and
          original==e.d.prior.ready('phone') and masked==e.d.replay.ready(),'Stale inputs')
    save('joint',dict(source=src,results=summary,motion=motion))


if __name__=='__main__':
    main()
