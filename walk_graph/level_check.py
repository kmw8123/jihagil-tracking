"""Replay the same received packets with and without a cross-level window."""
import sys,hashlib
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import live_check as stream,stamp,save,check,read,SITES,level
r=stream.r


def version(case):
    return stream.version(case)|stamp('level.py level_check.py LEVEL.md ../signal_sequence/history.py '
                                      '../motion_radius/learn.py')


def show(a,p,fresh,atlas,grid,graph):
    peak,power=atlas.decode(p,a['base'][:,2])
    z,q=peak[:,0],power[:,0]
    trail=r.s.field.replay(grid,p,a['base'],a['v'],fresh)
    previous=r.s.recover.apply(a|trail,z,q)
    tracks,_=r.predict.transition.replay(graph,p,a['base'],a['v'],fresh)
    return r.merge(a,r.quality.xy(tracks['raw_graph']),trail['z'],z,q,previous)


def main(case):
    check(case in ('timed','full'),'Only received radio')
    ref=read('radio-'+case)
    src=version(case)
    files=r.predict.inputs('phone')
    check(ref['source']==r.version(case),'Stale reception inputs')
    grade=r.e.Grade('phone')
    samples=Counter()
    signature=hashlib.sha256()
    for site in SITES:
        net=r.s.r.load(site)
        grid,keys=r.g.survey(r.g.p.train(site,files[0]),net,'research')
        atlas=r.s.Atlas(net)
        graph=r.predict.transition.Map(r.learn.load(site),net)
        for i,w,b in r.predict.data('phone',site,*files):
            a={k:b[k] for k in ('t','v','base')}
            obs=stream.inputs(case,w,(site,'validation',i),keys,signature)
            p,fresh=r.predict.score_stream(obs,a,net,'research',keys)
            revised,d=level.update(obs,a,net,keys)
            samples.update(d)
            old=show(a,p,fresh,atlas,grid,graph)
            new=show(a,revised,fresh,atlas,grid,graph) if d['affected'] else old.copy()
            if not d['affected']:
                np.testing.assert_allclose(p,revised,atol=1.e-6,rtol=0.)
            np.testing.assert_array_equal(new[:,2],old[:,2])
            grade.add(site,i,b,dict(prior=a['base'],fusion=old,restarted=new))
        print(case,site,grade.walks,flush=True)
    result=grade.result((('fusion','restarted'),))
    check(src==version(case) and files==r.predict.inputs('phone')
          and all(result['values'][k]==ref['values'][k] and result['stats'][k]==ref['stats'][k]
                  for k in ('prior','fusion')),'Changed control')
    for k,row in result['values'].items():
        z=row['scores']
        print(case,k,z['pass3'],z['pass5'],z['changes_joint'],z['p90_m'],result['stats'][k]['reverse'])
    print(samples,flush=True)
    save('level-'+case,dict(source=src,schedule=case,samples=samples,
                             clock=signature.hexdigest() if case=='timed' else None,**result))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
