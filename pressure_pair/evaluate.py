"""After all prediction files are sealed, compare floor-only swaps and full replays."""
from collections import Counter,defaultdict
import numpy as np
from . import display as d, SITES,read,save,stamp,check

ev=d.c.ev


def version():
    return d.version()|stamp('evaluate.py display.json ../tracking/evaluate.py ../route_transfer/evaluate.py '
                             '../paired/score.py ../walk_graph/pressure.json ../floorflow/validation_v3.json')


def markers(t,path,y,origin):
    m=ev.evaluate(t,path,y,origin)
    check(len(m)==len(y)-1 and np.isfinite(m).all(),'Missing observation')
    return m


def stats(m):
    record=ev.tables(m)
    change=m[:,2]==1
    record.update(change_floor=int(m[change,1].sum()),
                  change_pass3=int(ev.success(m[change],3.).sum()))
    return record


def group(row):
    by={key:np.vstack([x['values'][key] for x in row]) for key in row[0]['values']}
    scores={key:stats(x) for key,x in by.items()}
    ids={}
    groups=[]
    for x in row:
        n=len(next(iter(x['values'].values())))
        groups.extend([ids.setdefault(x['route'],len(ids))]*n)
    paired={}
    for key in by:
        if key=='masked':
            continue
        a,b=by['masked'],by[key]
        paired[key]=ev.paired(a,b,np.asarray(groups))
        for name,mask in (('floor',np.ones(len(a),bool)),('switch',a[:,2]==1)):
            delta=b[mask,1]-a[mask,1]
            paired[key][name]=dict(gain=int((delta>0).sum()),loss=int((delta<0).sum()))
    return dict(walks=len(row),routes=len(ids),scores=scores,paired=paired)


def subset(rows):
    parts={'all':rows,'removed':[r for r in rows if r['pressure']],
           'absent':[r for r in rows if not r['pressure']]}
    parts.update({s:[r for r in parts['removed'] if r['site']==s] for s in SITES})
    return {k:group(w) for k,w in parts.items()}


def row(site,i,t,origin,pressure,paths):
    # No sensor replay or choice of weights in this function.
    y=ev.truth(site,i)
    z=ev.points(y)
    return dict(site=site,pressure=pressure,route=(site,min(z,z[::-1])),
                values={k:markers(t,v,y,origin) for k,v in paths.items()})


def swap(base,other):
    if (base.shape!=other.shape or base.ndim!=2 or base.shape[1]!=3
            or not np.isfinite(base).all() or not np.isfinite(other).all()):
        raise ValueError('Mismatched positions')
    return np.c_[base[:,:2],other[:,2]]


def counts(path):
    floor=path[:,2]
    j=np.flatnonzero(floor[1:]!=floor[:-1])+1
    back=(floor[j[1:]]==floor[j[:-1]-1])&(np.diff(j)<=20)
    return Counter(ticks=len(path),walks=1,switches=len(j),returns10=int(back.sum()))


def main():
    src=version()
    sig=d.replay.ready()
    frozen=d.prior.ready('phone')
    displayed=d.ready()
    rows=[]
    motion=defaultdict(Counter)
    for s in SITES:
        for i in range(d.replay.rec.N[s]):
            raw=d.replay.load(s,i,sig)
            view=d.load(s,i,displayed)
            base=d.prior.load('phone',s,i,frozen)
            np.testing.assert_array_equal(raw['t'],base['t'])
            paths=dict(original=base['base'],floor_only=swap(base['base'],view),
                       masked=view,masked_original_level=swap(view,base['base']))
            if raw['present']:
                for k in ('original','masked'):
                    motion[k].update(counts(paths[k]))
            rows.append(row(s,i,raw['t'],base['origin'],bool(raw['present']),paths))
    groups=subset(rows)
    ref=read('../walk_graph/pressure')['results']['phone']
    for key,tag in (('removed','with'),('absent','none'),('2022','with2022')):
        c=groups[key]['scores']['original']
        check(c['references']==ref[tag]['marks'] and c['pass5']==ref[tag]['joint'] and
              c['floor_count']==ref[tag]['right_floor'],'Different previous screen')
    check(groups['absent']['scores']['masked']==groups['absent']['scores']['original'],'Natural control')
    known=read('../floorflow/validation_v3')['metrics']['selected']
    for k in ('2019','2020','2022','2025','absent'):
        match=known[{'2022':'masked22','absent':'natural22'}.get(k,k)]
        q=groups[k]['scores']['masked']
        check(q['floor_count']==match['hits'] and q['change_floor']==match['changed_hits'],'Changed v3')
    check(src==version() and sig==d.replay.ready() and frozen==d.prior.ready('phone') and
          displayed==d.ready(),'Changed source')
    for key,b in groups.items():
        print(key,[(k,z['floor_count'],z['pass3'],z['pass5'],z['changes_joint']) for k,z in b['scores'].items()])
    save('results',dict(source=src,groups=groups,motion=motion))


if __name__=='__main__':
    main()
