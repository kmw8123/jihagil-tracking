"""Portable consistency checks. No development cache is read here."""
from math import isfinite
from . import TRAIN,check,read,hashes,HERE

EXPECTED={'research':(63,56533,28281),'external':(9,14739,7372)}
COVERAGE={'research':(226248,226184,0,8),'external':(58920,58731,7,7)}
MISMATCH='different_xy different_mask different_feature different_raw different_score different_frozen'.split()


def verify(doc=None):
    doc=read('parity') if doc is None else doc
    model=read('joint')
    check(set(model)=={'kind','model','source'} and model['kind']=='joint'
          and model['source']==hashes(TRAIN) and (HERE/'joint.json').stat().st_size<200000,
          'Unexpected model metadata')
    trees=model['model']['trees']
    check(len(trees)==100 and sum(map(len,trees))==3500,'Unexpected model dimensions')
    check(set(doc)=={'source','raw_atol','groups'} and doc['source']==hashes(),'Replay source changed')
    check(doc['raw_atol']==1.e-12 and set(doc['groups'])==set(EXPECTED),'Replay configuration')
    for key,(walks,ticks,windows) in EXPECTED.items():
        g=doc['groups'][key]
        c=g['counts']
        e=g['max_abs']
        check(set(g)=={'counts','max_abs'} and set(c)==
              set('walks ticks windows slots features valid unmapped empty'.split()+MISMATCH)
              and set(e)=={'raw','feature'},'Unexpected aggregates')
        check(all(type(v) is int and v>=0 for v in c.values()),'Invalid counts')
        check((c['walks'],c['ticks'],c['windows'])==(walks,ticks,windows),'Incomplete schedule')
        check((c['slots'],c['valid'],c['unmapped'],c['empty'])==COVERAGE[key],
              'Unexpected mapped or supported evidence')
        mapped=windows-c['unmapped']
        check(c['unmapped']<=c['empty']<=windows and mapped<=c['slots']<=8*mapped
              and c['features']==31*c['slots'] and 0<c['valid']<=c['slots'],'Grid counts')
        check(all(isfinite(v) for v in e.values()) and 0<=e['raw']<=doc['raw_atol']
              and e['feature']==0 and not any(c[k] for k in MISMATCH),'Numerical disagreement')
    return {k:sum(g['counts'][k] for g in doc['groups'].values()) for k in
            ('walks','ticks','windows','slots','features','valid','unmapped','empty',*MISMATCH)}


if __name__=='__main__':
    print(verify())
