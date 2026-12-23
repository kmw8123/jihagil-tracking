"""Contrast steering with better storey estimates and swapping just the displayed storey."""
from collections import defaultdict,Counter
from . import propagate as g,evaluate as e,stamp,save,check,read,SITES
import numpy as np


def version():
    return e.version()|g.version('full')|stamp('score.py JOINT.md results.json '+' '.join(
        kind+'.json' for kind in g.OPTIONS))


def report(sources,base,masks,screens):
    rows=[]
    motion=defaultdict(lambda:defaultdict(Counter))
    for site in SITES:
        for i in range(g.rec.N[site]):
            prev=e.d.prior.load('phone',site,i,base)
            a=e.d.replay.load(site,i,masks)
            old=e.d.load(site,i,screens)
            paths=dict(masked=old,original=prev['base'])
            tag='removed' if a['present'] else 'absent'
            for kind in g.OPTIONS:
                y=g.load(kind,site,i,sources[kind])
                paths[kind]=y
                paths[kind+'_floor_only']=e.swap(old,y)
            np.testing.assert_array_equal(paths['restored'][:,2],paths['original'][:,2])
            for k,v in paths.items():
                if not k.endswith('_floor_only'):
                    motion[tag][k].update(e.counts(v))
            rows.append(e.row(site,i,a['t'],prev['origin'],a['present'],paths))
    return e.subset(rows),motion


def main():
    src=version()
    sources={k:g.ready(k) for k in g.OPTIONS}
    base=e.d.prior.ready('phone')
    masks=e.d.replay.ready()
    screens=e.d.ready()
    groups,motion=report(sources,base,masks,screens)
    ref=read('results')
    for name,b in groups.items():
        prev=ref['groups'][name]
        check(b['routes']==prev['routes'] and b['walks']==prev['walks']
              and all(b['scores'][k]==prev['scores'][k] for k in ('original','masked'))
              and b['scores']['restored_floor_only']==prev['scores']['masked_original_level'],
              'Different control')
        print(name,[(k,r['floor_count'],r['pass3'],r['pass5'],r['change_floor'],r['changes_joint'])
                    for k,r in b['scores'].items()],flush=True)
    check(groups['absent']['scores']['restored']==groups['absent']['scores']['masked']
          and src==version() and sources=={k:g.ready(k) for k in g.OPTIONS}
          and base==e.d.prior.ready('phone') and masks==e.d.replay.ready() and screens==e.d.ready(),
          'Changed tracking results')
    save('comparison',dict(source=src,groups=groups,motion=motion))


if __name__=='__main__':
    main()
