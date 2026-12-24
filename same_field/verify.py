"""Validate public counts and implementation fingerprints without raw records."""
import json
from . import HERE,check,digest


def verify(mode='session'):
    check(mode in ('session','route'),'Bad split')
    doc=json.loads((HERE/(mode+'.json')).read_text('utf8'))
    check(doc['split']==mode and {'cache.py','__init__.py','../walking_signal/fit.py'}
          <=set(doc['source']),'Incomplete model metadata')
    check(all(digest(HERE/k)==v for k,v in doc['source'].items()),'Stale sources')
    check(doc['settings']==dict(n_estimators=64,max_depth=12,min_samples_leaf=4,
          random_state=17113,n_jobs=1,class_weight='balanced'),'Wrong estimator')
    totals=doc['total']
    check((totals['walks'],totals['marks'],totals['ticks'],totals['fits'],totals['cuts'])
          ==(311,4032,139021,20,20),'Unexpected coverage')
    sites=doc['sites']
    check(set(sites)=={'2018','2019','2020','2022','2025'} and
          all(sum(a.get(k,0) for a in sites.values())==v for k,v in totals.items()),'Site totals')
    check(totals['prior_pass5']==2976,'Wrong priors')
    for a in sites.values():
        check(a['fits']==a['cuts']==4 and a['prior_floor']==a['base_floor'] and
              a['prior_pass5']+a.get('gained',0)-a.get('lost',0)==a['base_pass5'],'Comparisons')
        for k in ('base','prior'):
            check(0<=a[k+'_pass3']<=a[k+'_pass5']<=a[k+'_floor']<=a['marks'],'Counts')
        if mode=='route':
            check(not a.get('repeated',0),'Repeated route')


if __name__=='__main__':
    verify()
    print('same_field metadata verified')
