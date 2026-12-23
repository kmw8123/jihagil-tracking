"""Offline regression checks with aggregate counts, code and weights only."""
from collections import Counter
from field16.verify import sources
from segment_motion.verify import score,pair
from . import HERE,SITES,read,check,trees


def report(name,needs):
    doc=read(name)
    check(set(needs.split())<=set(doc['source']),'Missing source '+name)
    sources(doc,HERE)
    return doc


def verify_fit(mode):
    r=report('training-'+mode,'PLAN.md fit.py features.py ../survey_mix/survey.json')
    exported=trees.load(mode)
    parity=report('parity-'+mode,'parity.py trees.py fit.py weights-'+mode+'.json')
    check(r['walks']==311 and mode==parity['mode']==r['mode'],'Wrong training group')
    for sec,m in exported.items():
        h=r['summary'][str(sec)]
        v=parity['checks'][str(sec)]
        total=h['total']
        o=h['oof']
        check(set(h['sites'])==set(SITES) and sum(map(Counter,h['sites'].values()),Counter())==total
              and total['marks']==4032 and total['rows']+total['before']<=total['marks']
              and 0<=o['hit']<=o['alarm']<=total['rows'] and o['hit']<=total['miss']==o['positive']
              and o['cutoff']==m['cutoff'],'Training counts')
        check(v['risk']['n']==total['rows'] and v['gain']['n']==total['pairs']
              and all(0.<=x['max_abs']<1.e-12 for x in v.values()),'Prediction parity')


def verify_alarm(q,base):
    check(q['total']==base['references'] and q['same']==base['floor_count']
          and q['miss']==base['wrong_xy_only'] and q['hit']+q['false']+q['other']==q['alarm']
          and q['lost']+q['available_miss']==q['miss'] and 0<=q['hit']<=q['available_miss']
          and 0<=q['false']<=base['pass5'] and 0<=q['other']<=q['total']-q['same']
          and 0<=q['lost']<=q['unavailable']<=q['same'],'Invalid warning counts')
    check(q['precision']==round(q['hit']/max(1,q['hit']+q['false']),6)
          and q['recall']==round(q['hit']/max(1,q['miss']),6),'Warning metric')


def verify_result(mode):
    kind='phone' if mode=='phone' else 'research'
    r=report('result-'+mode,'evaluate.py controller.py features.py trees.py weights-'+kind+'.json')
    ref=read('../history_rank/metrics')['modes'][mode]
    c=r['counts']
    check(r['mode']==mode and r['model']==kind and r['primary']=='warn4'
          and c['walks']==ref['walks'] and c['cuts']==2*c['walks']
          and c['ticks']==(14739 if mode=='external' else 56533),'Development coverage')
    groups=r['groups']
    check(groups['all']['scores']['previous']==ref['scores'][ref['primary']]
          and groups['all']['scores']['base']==ref['scores']['baseline'],'Control changed')
    for k,stats in r['activity'].items():
        check(0<=stats['cancel']<=stats['requests']<=stats['active']<=c['ticks']
              and stats['active']<=(int(k[-1])*2+1)*stats['requests']
              and r['motion'][k]['ticks']==c['ticks'],'Invalid commands')
    for key,g in groups.items():
        previous=g['scores']['previous']
        for method,v in g['scores'].items():
            score(v,previous['references'])
            check(v['floor_count']==previous['floor_count'] and v['missing']==previous['missing'],
                  'Changed floors or availability')
            if method not in ('base','previous'):
                pair(g['delta'][method],previous,v)
            if key=='all':
                for name in ('pass3','pass5','references','floor_count','missing'):
                    check(v[name]==sum(groups[p]['scores'][method][name] for p in ('multi','single')),
                          'Partition changed')
        for sec in ('4','8'):
            for base in ('previous','base'):
                verify_alarm(g['alerts'][sec][base],g['scores'][base])
    return groups


def verify_actions():
    old=report('held','held.py ../history_rank/estimator.py ../survey_mix/survey.json')
    check(old['walks']==311 and old['ticks']==139021 and set(old['sites'])==set(SITES),'Held displays')
    for key in ('research','phone'):
        stats=report('action-training-'+key,'action.py ACTION.md action_fit.py held.json')
        name='action-weights-'+key
        check(stats['weights']==trees.digest(HERE/(name+'.json')),'Unexpected action weights')
        model=read(name)
        check(set(model)=={'half','full'} and max(stats['max_abs'].values())<1.e-12,'Missing action')
        for variant,m in model.items():
            check(m['variant']==variant and m['width']==201 and m['format']==1 and trees.finite(m['bias'])
                  and len(m['trees'])==72,'Bad action model')
            for tree in m['trees']:
                seen={0}
                check(1<=len(tree)<=17,'Tree width')
                for j,node in enumerate(tree):
                    check(j in seen,'Unreachable node')
                    if trees.finite(node):
                        continue
                    check(type(node) is list and len(node)==4 and type(node[0]) is int
                          and 0<=node[0]<201 and trees.finite(node[1]),'Bad split')
                    for i in node[2:]:
                        check(type(i) is int and j<i<len(tree) and i not in seen,'Bad child')
                        seen.add(i)
        a=stats['total']
        check(a==sum(map(Counter,stats['sites'].values()),Counter()) and
              0<=a['opportunities']<=a['failures']<=a['rows']<=a['marks']==4032 and
              a['rows']<=a['pairs']<=12*a['rows'],'Invalid action totals')
        for site,b in old['sites'].items():
            check(set(b['fit_sites'])==set(SITES)-{site},'Building overlap')
    for mode in ('research','phone','external'):
        data=report('action-result-'+mode,'action_eval.py action.py held.json result-'+mode+'.json')
        base=read('result-'+mode)
        check(data['primary']=='selected' and data['counts']=={k:base['counts'][k]
              for k in ('cuts','walks','ticks')},'Action replay mismatch')
        for tag,g in data['groups'].items():
            b=g['scores']['previous']
            check(b==base['groups'][tag]['scores']['previous'],'Proxy changed')
            for k in ('selected','half','ungated'):
                s=g['scores'][k]
                score(s,b['references'])
                pair(g['delta'][k],b,s)
                check(s['floor_count']==b['floor_count'] and s['missing']==b['missing'],'Changed availability')
                c=data['activity'][k]
                check(c['half']+c['full']<=c['active']<=9*(c['half']+c['full'])
                      and (k!='half' or c['full']==0),'Action counters')


def main():
    verify_actions()
    for k in ('research','phone'):
        verify_fit(k)
    for mode in ('research','phone','external'):
        groups=verify_result(mode)
        if mode=='research':
            audit=report('diagnosis','diagnose.py result-research.json controller.py')
            for sec,parts in audit['summary'].items():
                for key,both in parts.items():
                    a=groups[key]['alerts'][sec]['previous']
                    delta=groups[key]['delta']['warn'+sec]['5']
                    miss,ok=map(Counter,(both['miss'],both['ok']))
                    check(a['hit']==miss['warn'] and a['false']==ok['warn']
                          and delta['gain']==miss['rescued'] and delta['loss']==ok['harmed'],
                          'Command outcomes')
                    for row in (miss,ok):
                        check(row['n']>=row['warn']>=row['positive']>=row['paired']>=row['agree']>=row['issued']
                              and row['eligible']>=row['some_candidate']>=row['chosen_candidate']
                              and row['warn']>=row['warn_eligible']>=row['warn_some']>=row['warn_chosen']
                              and row['warn_eligible']==row['warn_chosen']+row['warn_chosen_bad'],
                              'Decision stages')
    print('OK: four forecasts, eight benefit models, six paired replays, action diagnosis')


if __name__=='__main__':
    main()
