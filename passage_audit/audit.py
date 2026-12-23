"""Observe the published transfer replay, without replacing its decisions."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from arc_match import transfer as tr
from .geometry import Tagged,diagnosis

HERE=Path(__file__).resolve().parent
FILE=HERE/'aggregate.json'


def version():
    names=('PLAN.md __init__.py geometry.py audit.py ../arc_match/transfer.py '
           '../arc_match/transfer.json ../station_passages/graph.py '
           '../station_candidates/local.py ../station_candidates/aggregate.json '
           '../station_candidates/audit.py ../signal_sequence/prepare.py')
    return {k:sha256((HERE/k).read_bytes()).hexdigest() for k in names.split()}


class Observer:
    def __init__(self,graph,lines):
        self.graph=graph
        self.lines=graph.lines
        self.full=Tagged(lines)
        self.walk=Tagged(graph.lines)
        for a,b in [(self.full,graph.complete),(self.walk,graph.walk)]:
            tr.check(a._positions==b._positions and a._adj==b._adj,'Tagged graph differs')
        self.events=[]
        self.steps=0
        self.via=None

    def propose(self,start,delta,budget,prior):
        if prior is None:
            self.steps=0
            self.via=None
        result=self.graph.propose(start,delta,budget,prior)
        if result.status=='ambiguous':
            info=diagnosis(self.full,self.walk,start,delta,prior,budget,self.via)
            self.events.append(dict(info,steps=self.steps))
        if result.choices:
            self.via=result.choices[0].via
            self.steps+=1
        return result


def aggregate(rows):
    out=dict(n=len(rows))
    for graph in ('full','walk'):
        fields=defaultdict(Counter)
        for r in rows:
            x=r[graph]
            for k,v in x.items():
                fields[k][str(v)]+=1
            fields['shape_source'][x['shape']+' / '+x['source']]+=1
            fields['shape_native'][x['shape']+' / '+x['native']]+=1
        out[graph]=dict(fields)
    for key in ('overlap','ingress','steps'):
        out[key]=Counter(str(r[key]) for r in rows)
    for key in ('walk_agrees','all_agree','all_proven','native_1mm'):
        out[key]=sum(bool(r[key]) for r in rows)
    out['proof_by_source']=Counter(r['full']['source'] for r in rows if r['all_proven'])
    out['proof_by_shape']=Counter(r['full']['shape'] for r in rows if r['all_proven'])
    out['ingress_by_shape']=Counter(r['walk']['shape'] for r in rows if r['ingress']=='unique')
    return out


def main():
    src=version()
    old=tr.read('transfer')
    ev=tr.read('../station_candidates/aggregate')
    app=tr.audit.APP
    tr.check(old['source']==tr.stamp(' '.join(old['source'])) and
             ev['source']==tr.audit.version() and ev['app']==tr.audit.signature(app),'Changed sources')
    samples=tr.material()
    masks=tr.audit.proofs(app)
    seen=set()
    sites={}
    for s in ('gangnam','ddp'):
        graph,lines,_=tr.audit.local_map(app,s,masks)
        observed=Observer(graph,lines)
        outcome,used=tr.test_site(observed,samples,np.random.default_rng(71420))
        seen.update(used)
        tr.check(outcome==old['sites'][s] and len(observed.events)==outcome['terminal'].get('ambiguous',0),
                 'Replay mismatch')
        rows=observed.events
        before=aggregate([x for x in rows if not x['steps']])
        after=aggregate([x for x in rows if x['steps']])
        sites[s]=dict(replay=outcome,all=aggregate(rows),initial=before,later=after)
        print(s,before,after,flush=True)
        del graph,observed,lines
    pool=dict(pool=len(samples),unique=len(seen),walks=len({samples[i][2] for i in seen}))
    tr.check(all(old[k]==v for k,v in pool.items()) and len(samples)==1805
             and sites['gangnam']['all']['n']==598 and sites['ddp']['all']['n']==0
             and src==version() and ev['app']==tr.audit.signature(app),'Different replay')
    result=dict(source=src,sites=sites,**pool)
    if FILE.exists():
        old=json.loads(FILE.read_text('utf8'))
        if old==result:
            return
        tr.check('native_1mm' not in old['sites']['gangnam']['all'] and
                 all(x['replay']==old['sites'][s]['replay'] for s,x in sites.items()),
                 'Existing results differ')
    with FILE.open('w',encoding='utf8',newline='\n') as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write('\n')


if __name__=='__main__':
    main()
