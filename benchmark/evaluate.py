"""Score the fixed 289-route test set. The tracker never receives the references."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .grade import Grader, stats, summary
from .replay import packet, predictions, check_key
from .stations import load_graph, stations, walks

EXPECTED = {"base":279726, "estimate":294797, "ticks":711300, "walks":1156}


def one(job):
    site, mode, cfg, target = job
    start=perf_counter()
    graph=load_graph(site)
    grade=Grader(site,graph)
    if mode=='rescore':
        context=nullcontext()
    else:
        from tracking.pipeline import Tracker
        context=Tracker(site, graph, cfg)
    totals=[Counter(), Counter()]
    details=[]
    keys, offsets, original, frozen=predictions(site)
    output=[]
    with context as model:
        for k,r in enumerate(walks(site)):
            batch=[]
            for repeat in range(4):
                j=k*4+repeat
                obs=packet(r,repeat)
                check_key(keys,j,r,repeat,obs)
                sl=slice(offsets[j],offsets[j+1])
                stored=frozen[sl]
                if mode=='rescore':
                    current=stored
                else:
                    current=np.asarray(model.track(*obs))
                    if current.dtype.kind not in 'iu' or current.shape!=stored.shape or np.any(current < -1) or np.any(current >= len(graph['xy'])):
                        raise ValueError("Expected one graph node index or -1 per tick")
                baseline=stored if mode=='candidate' else original[sl]
                if mode=='replay':
                    previous=model.model.track(*obs,use_intake=False,use_gait=False)
                    if not np.array_equal(previous,baseline):
                        raise AssertionError(f"Previous baseline node mismatch: {site} row {j}")
                    baseline=previous
                batch.append((baseline,current,int((current!=stored).sum())))
                output.append(current.astype(np.int32,copy=True))
            # References are scored only after the four predictions have finished.
            ref=grade.prepare(r)
            for rep,(before,after,changed) in enumerate(batch):
                a=grade.score(ref,before)
                b=grade.score(ref,after)
                aa,bb=stats(a),stats(b)
                bb.update(changed_nodes=changed,
                          gains=int((b['use']&b['hit']&~a['hit']).sum()),
                          losses=int((a['use']&a['hit']&~b['hit']).sum()))
                totals[0].update(aa)
                totals[1].update(bb)
                details.append(dict(id=r['id'],repeat=rep,ticks=bb['ticks'],before=aa['hit'],
                                    after=bb['hit'],gains=bb['gains'],losses=bb['losses'],changed=changed))
            if k%25==0:
                print(site,k+1,round(perf_counter()-start,1),'s',flush=True)
    if len(output)!=len(keys):raise ValueError("Missing rows")
    np.savez_compressed(target/f'{site}.npz',keys=keys,estimate=np.concatenate(output))
    (target/f'{site}-walks.json').write_text(json.dumps(details,indent=2),encoding='utf8')
    print(site,totals[1]['hit'],totals[1]['ticks'],'changed',totals[1]['changed_nodes'],flush=True)
    return totals


def run(out, mode='replay', cfg=None, sites=stations, jobs=1):
    if mode not in ('replay','rescore','candidate') or not sites or len(sites)!=len(set(sites)) or not set(sites)<=set(stations):
        raise ValueError("Invalid mode or stations")
    if mode=='rescore' and cfg:raise ValueError('Rescoring uses stored node sequences only')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    tasks=[(s,mode,cfg or {},out) for s in sites]
    if jobs==1:
        rows=list(map(one,tasks))
    else:
        with ProcessPoolExecutor(min(jobs,len(tasks))) as pool:
            rows=list(pool.map(one,tasks))
    def pair(row):
        return dict(before=summary(row[0]),after=summary(row[1]))
    # Counter.__add__ silently drops zero-valued fields such as changed_nodes.
    combined=[Counter(),Counter()]
    for before,after in rows:
        combined[0].update(before)
        combined[1].update(after)
    total=pair(combined)
    complete=set(sites)==set(stations)
    result=dict(mode=mode, config=cfg or {}, complete=complete,
                sites={site:pair(row) for site,row in zip(sites,rows)},total=total)
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    a,b=total['before'],total['after']
    print(mode,'total',a['hit'],b['hit'],b['ticks'],b['hit_pct'],'%',flush=True)
    if complete and mode!='candidate' and (a['hit'],b['hit'],b['ticks'],b['walks']) != tuple(EXPECTED.values()):
        raise AssertionError("Frozen benchmark changed. See result.json")
    if mode=='replay' and b['changed_nodes']:
        raise AssertionError("Predicted node mismatch. See *-walks.json")
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--mode',choices=('rescore','replay'),default='replay')
    cli.add_argument('--site',choices=stations)
    cli.add_argument('--jobs',type=int,default=1,choices=(1,2,3))
    args=cli.parse_args()
    run(args.out,args.mode,sites=[args.site] if args.site else stations,jobs=args.jobs)
