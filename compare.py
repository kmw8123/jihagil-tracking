"""Compare two stored station evaluations tick for tick, with per-route differences."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from lab import paired, save
from benchmark.stations import stations, load_graph, walks
from benchmark.grade import Grader, stats, summary
from benchmark.replay import predictions


def score(site, left, right):
    graph=load_graph(site)
    grader=Grader(site,graph)
    expected=predictions(site)[0]
    a,b=predictions(site,left),predictions(site,right)
    for keys,_,ids in ((a[0],a[1],a[3]),(b[0],b[1],b[3])):
        if not np.array_equal(keys,expected):
            raise ValueError(f"Wrong inputs, order or missing trials at {site}")
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids < -1) or np.any(ids>=len(graph['xy'])):
            raise ValueError("Invalid predictions")
    old,new=Counter(),Counter()
    details=[]
    for k,r in enumerate(walks(site)):
        ref=grader.prepare(r)
        for i in range(4*k,4*k+4):
            sl=slice(*a[1][i:i+2])
            x=grader.score(ref,a[3][sl])
            y=grader.score(ref,b[3][sl])
            s,t=stats(x),stats(y)
            t.update(gains=int(np.sum(x['use'] & ~x['hit'] & y['hit'])),
                     losses=int(np.sum(x['use'] & x['hit'] & ~y['hit'])))
            old.update(s)
            new.update(t)
            details.append(dict(site=site,route=k+1,repeat=i%4+1,**paired(
                dict(before=summary(s),after=summary(t)))))
    return old,new,details


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('left',type=Path)
    cli.add_argument('right',type=Path)
    cli.add_argument('--site',choices=stations)
    cli.add_argument('--out',type=Path,required=True)
    a=cli.parse_args()
    def folder(p):
        return p/'stations' if (p/'stations').is_dir() else p
    a.out.mkdir(parents=True,exist_ok=False)
    old,new=Counter(),Counter()
    results,changes={},[]
    for site in ([a.site] if a.site else stations):
        x,y,rows=score(site,folder(a.left),folder(a.right))
        old.update(x)
        new.update(y)
        results[site]=paired(dict(before=summary(x),after=summary(y)))
        changes.extend(rows)
    results['total']=paired(dict(before=summary(old),after=summary(new)))
    ordered=sorted(changes,key=lambda r:r['delta_pp'])
    save(a.out,dict(sites=results,worst_first=ordered))
    print(results)
    print('Largest losses (viewer, 1-based):',ordered[:3])


if __name__=='__main__':
    main()
