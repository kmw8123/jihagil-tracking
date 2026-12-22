"""Generate shape matches in the same training folds and ticks as the old matcher."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from field_timing import crossfit as old
from field_timing.train import read as history,verified
from motion_consistency import fit
from motion_consistency.shape import match,local
from stride_field.records import ROOT,hashfile,YEARS,N,manifest,get
from stride_field.signature import stack

HERE=Path(__file__).resolve().parent
OUT=ROOT/'track-pool'


def read(k):
    return json.loads((OUT/(k+'.json')).read_text('utf8'))


def path(year,i,kind):
    if year not in YEARS or i not in range(N[year]) or kind not in old.KINDS:
        raise ValueError('Only training walks')
    return OUT/f'{year}-{kind}-{i}.npz'


def signature():
    return dict(old.signature(),relative=fit.signature(),pool=hashfile(HERE/'crossfit.py'))


def build(year,sig,model,prior):
    markers,rows=old.surveys(year,sig)
    data=[old.query_walk(get((year,'train',i),sig),y) for i,y in enumerate(markers)]
    digest={}
    for kind,split in old.KINDS.items():
        seen=set()
        for _,ref,held in split(markers):
            if set(ref)&set(held) or seen&set(held) or len(ref)+len(held)!=len(rows):
                raise ValueError('Validation survey in reference')
            seen.update(held)
            bank=local(stack([rows[j][0] for j in ref]))
            query=local(stack([data[j][1] for j in held]))
            matches=match(query,bank,model)
            start=0
            for j in held:
                ticks=data[j][0]
                stop=start+len(ticks)
                o=verified(old.file(year,j,kind),prior)
                np.testing.assert_array_equal(ticks,o['ticks'])
                dst=path(year,j,kind)
                np.savez(dst,ticks=ticks,**{k:matches[k][start:stop] for k in ('z','route')})
                digest[dst.name]=hashfile(dst)
                start=stop
            if start!=len(query['floor']):
                raise ValueError('Lost signals')
        if len(seen)!=len(rows):
            raise ValueError('Missing training walk')
        print('matched',year,kind,flush=True)
    return digest


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    sig=manifest()
    prior=history('crossfit')
    if old.signature()!=prior['source']:
        raise ValueError('Changed original estimates')
    pairs={}
    log=dict(source=signature(),pairs={},files={})
    for year in YEARS:
        pairs[year],count=fit.one(year,sig)
        log['pairs'][year]=count['pairs']
        print('samples',year,count['pairs'],flush=True)
    if sum(log['pairs'].values())!=55616:
        raise ValueError('Pair training changed')
    for year in YEARS:
        # Shape models for this year have never seen any label from this building.
        log['files'].update(build(year,sig,old.fit_other(pairs,year),prior['files']))
    if len(log['files'])!=622 or log['source']!=signature():
        raise ValueError('Incomplete reconstruction')
    (OUT/'crossfit.json').write_text(json.dumps(log,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
