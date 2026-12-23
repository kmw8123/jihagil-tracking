"""Verify public score tables, thresholds and file hashes without private sensor files."""
from field16.verify import sources,check
from . import HERE,SITES,MODES,read

BASE={'prior','plain','support','learned'}
MOTION=BASE|{'recovery'}
EXTRA=('CAR','UJITI','UJIUB')


def confirm(doc,files):
    sources(doc,HERE)
    check(set(files)<=set(doc['source']),'Source coverage')


def training(mode,fit):
    for part,n,frames,missing in (('train',311,139021,4),('validation',63,56533,0)):
        doc=read(part+'-'+mode)
        confirm(doc,['PLAN.md','generate.py','field.py','../radius_trail/folds-'+mode+'.json'])
        check(doc['part']==part and doc['mode']==mode and len(doc['index'])==64 and
              doc['counts']==dict(walks=n,ticks=frames,missing=missing),'Generated inputs')
    confirm(fit,['CHOICE.md','decision.py','train.py','train-'+mode+'.json'])
    check(fit['mode']==mode and len(fit['weights'])==64 and fit['features']==114 and
          fit['cuts']==[1.1,.35,.2,.1,.03] and len(fit['counts'])==5 and set(fit['sites'])==set(SITES),
          'Decisions')
    c=fit['counts']
    old=c[0]
    for j,r in enumerate(c):
        check((r['walks'],r['n'],r['eligible'])==(311,4032,3958) and
              r['correct']==old['correct']-r['losses']+r['gains'] and
              0<=r['near']<=r['correct']<=r['eligible'],'Training rows')
        for name,value in r.items():
            check(value==sum(group[j][name] for group in fit['sites'].values()),'Training fold total')
    def objective(i):
        r=c[i]
        return (r['correct']+.2*r['near']-.4*r['losses']-.01*max(0,r['reverse']-old['reverse']),
                -r['losses'],-r['reverse'])
    choice=max(range(5),key=objective)
    check(fit['selected']==choice and fit['cut']==fit['cuts'][choice],'Training selection')


def check_values(values,stats,external=False):
    n,r,t,miss,no_fix=(607,5,14739,13,2) if external else (691,25,56533,0,0)
    sites=EXTRA if external else SITES
    prior=values['prior']
    for k,item in values.items():
        s=item['scores']
        check(s['references']==n and s['missing']==s['no_fix']==no_fix and
              0<=s['pass3']<=s['pass5']==s['joint']<=s['floor_count']<=n and
              s['floor_count']==prior['scores']['floor_count'] and
              s['joint_pct']==round(s['joint']*100/n,2) and
              s['joint_3m_pct']==round(s['pass3']*100/n,2) and
              s['pass5']+s['wrong_xy_only']==s['floor_count'] and
              s['wrong_both']+s['wrong_floor_only']+s['floor_count']+no_fix==n,'Score totals '+k)
        sets=item['subsets']
        check(sets['change']['n']==(39 if external else 98) and
              sets['change']['hit']==s['changes_joint'] and
              sets['single']['n']==(222 if external else 216) and
              (sets['no_gyro']['n']==238 and sets['unrepeated_walk']['n']==385 if external
               else sets['hand_protocol']['n']==260 and sets['negative']['n']==20),'Subgroups')
        for g,a in sets.items():
            base=prior['subsets'][g]
            check(a['n']==base['n'] and 0<=a['near']<=a['hit']<=a['floor']==base['floor']<=a['n']
                  and 0<=a['loss']<=base['hit']<=a['n']-a['gain']<=a['n']
                  and a['hit']==base['hit']+a['gain']-a['loss'],'Subset '+g)
        for rad in ('3','5'):
            diff=item['paired'][rad]
            before=prior['scores']['pass'+rad]
            after=s['pass'+rad]
            check(before+diff['gain']-diff['loss']==after and
                  diff['delta_pp']==round(100*(after-before)/n,4) and
                  0<=diff['loss']<=before<=n-diff['gain']<=n and
                  0<=diff['better_routes']<=r-diff['worse_routes']<=r,'Pair totals')
        for parts in (sites,('single','multi')):
            for key,val in [('n',n),('hit',s['pass5']),('near',s['pass3']),('floor',s['floor_count']),
                            ('gain',item['paired']['5']['gain']),('loss',item['paired']['5']['loss'])]:
                check(sum(sets[u][key] for u in parts)==val,'Partition '+key)
        if not k.startswith('raw'):
            m=stats[k]
            check(m['ticks']==t and m['missing']==miss and 0<=m['reverse']<=t and
                  0<=m['reverse_2s']<=t,'Motion output')


def main_check(mode):
    fit=read('fit-'+mode)
    training(mode,fit)
    a=read('results-'+mode)
    confirm(a,['decision.py','evaluate.py','fit-'+mode+'.json','validation-'+mode+'.json'])
    check(a['values']['prior']['scores']==read('../radius_trail/results-'+mode)['values']['prior']['scores']
          and a['cut']==fit['cut'] and a['checks']==63 and a['routes']==25 and a['mode']==mode
          and set(a['values'])==BASE|{'raw','raw_plain'},'Primary comparison')
    check_values(a['values'],a['stats'])
    d=a['diagnostics']
    check(a['values']['prior']['scores']['floor_count']+d['floor_gain']-d['floor_loss']==d['free_floor']
          and 0<=d['free_floor']<=691 and 0<=d['plain_free_floor']<=691,'Alternative levels')


def recovery(mode):
    a=read('after-'+mode)
    confirm(a,['RECOVERY.md','after.py','recover.py'])
    ex=mode=='external'
    check(set(a['values'])==MOTION and a['mode']==mode and
          (a['routes'],a['checks'])==((5,9) if ex else (25,63)),'Recovery replays')
    check_values(a['values'],a['stats'],ex)
    if ex:
        survey=read('external')
        confirm(survey,['external.py','../route_transfer/site17.py','fit-research.json'])
        sites=survey['sites']
        check(set(sites)==set(EXTRA) and sum(s['n'] for s in sites.values())==25 and
              sum(s['walks'] for s in sites.values())==9 and sum(s['ticks'] for s in sites.values())==14739
              and a['values']['prior']['scores']==read('../route_transfer/combined')['modes']['external']['scores'],
              'Additional sites')
    else:
        ref=read('results-'+mode)['values']
        check(all(ref[k]==a['values'][k] for k in BASE),'Changed controls')


def reception():
    fit=read('receiver')
    confirm(fit,['receiver.py','RECEPTION.md'])
    sites=fit['sites']
    check(set(sites)==set(SITES) and fit['epochs']==24 and
          sum(q['walks'] for q in sites.values())==311 and
          sum(q['ticks'] for q in sites.values())==80896,'Neural coverage')
    cases=('off','sparse','full')
    for s in sites.values():
        check(s['used']==s['walks'] and s['features']>182 and s['cells']>0 and
              len(s['weights'])==64 and set(s['schedules'])==set(cases) and
              min(s['schedules'].values())>0 and sum(s['schedules'].values())==s['ticks'],
              'Site training totals')
    control=read('results-phone')
    seen={}
    for case in cases:
        a=read('schedule-'+case)
        confirm(a,['receiver.json','schedules.py','recover.py'])
        check(a['schedule']==case and a['routes']==25 and
              a['values']['prior']==control['values']['prior'] and a['stats']['prior']==control['stats']['prior']
              and set(a['values'])=={'prior','support','raw','recovery'},'Changed schedule')
        check_values(a['values'],a['stats'])
        seen[case]=n=a['samples']
        check(n['walks']==63 and n['ticks']==56533 and 0<=n['ticks_with_reception']<=n['times']
              <=n['wifi']+n['ble'] and n['ticks_with_reception']<=n['ticks'],'Packet counts')
    off,sparse,full=[seen[k] for k in cases]
    check(off['times']==off['wifi']==off['ble']==sparse['ble']==0 and
          0<sparse['times']==sparse['ticks_with_reception']<=full['ticks_with_reception'] and
          0<sparse['wifi']<=full['wifi'] and full['ble']>0,'Reception controls')


def channels():
    control=read('schedule-full')
    full=control['samples']
    for case in ('wifi','ble'):
        a=read('ablation-'+case)
        confirm(a,['ablation.py','ABLATION.md','schedule-full.json','receiver.json'])
        n=a['samples']
        check(a['schedule']==case and a['routes']==25 and n['walks']==63 and n['ticks']==56533
              and a['values']['prior']==control['values']['prior'] and
              a['stats']['prior']==control['stats']['prior'] and set(a['values'])==set(control['values'])
              and n[case]==n['wifi']+n['ble']==full[case] and
              0<n['ticks_with_reception']<=n['times']<=full['times'] and
              n['ticks_with_reception']<=full['ticks_with_reception'],'Single channel')
        check_values(a['values'],a['stats'])


def timed():
    control=read('schedule-full')
    a=read('timed')
    confirm(a,['timed.py','TIMED.md','ablation.py','../signal_match/extract.py','receiver.json'])
    n=a['samples']
    d=a['diagnostics']
    total=d['total']
    check(a['schedule']=='timed' and a['routes']==25 and n['walks']==d['prefix_checks']==63
          and n['ticks']==56533 and d['period_s']==30 and d['max_delay_s']==5
          and a['values']['prior']==control['values']['prior'] and
          a['stats']['prior']==control['stats']['prior'] and set(a['values'])==set(control['values'])
          and n['ble']==0 and set(d['by_site'])==set(SITES) and
          0<n['ticks_with_reception']==n['times']==total['usable']<=n['wifi']<=control['samples']['wifi']
          and n['ticks']/60<=total['scheduled']<n['ticks']/60+n['walks'],'Sampling clock')
    bins=('no_recent','no_registered_rows','all_filtered','usable')
    for part in [total,*d['by_site'].values()]:
        check(all(part[k]>=0 for k in bins) and
              sum(part[k] for k in bins)==part['scheduled']==part['empty']+part['usable']>0 and
              round(100.*part['usable']/part['scheduled'],4)==part['usable_pct'],'Clock breakdown')
    for k in bins:
        check(sum(part[k] for part in d['by_site'].values())==total[k],'Site count')
    check_values(a['values'],a['stats'])


def display():
    for case in ('off','full'):
        ref=read('schedule-'+case)
        a=read('lag-'+case)
        confirm(a,['lag.py','follow.py','FOLLOW.md','schedule-'+case+'.json','receiver.json'])
        v=a['values']
        check(a['schedule']==case and a['routes']==25 and a['walks']==63 and
              set(v)=={'prior','recovery','raw','limit','track'} and
              all(v[k]==ref['values'][k] for k in ('prior','recovery','raw')) and
              a['stats']['recovery']==ref['stats']['recovery'],'Display controls')
        check_values(v,a['stats'])
        for key in ('raw-limit','limit-recovery','recovery-track'):
            i,j=key.split('-')
            for radius in ('3','5'):
                p=a['paired'][key][radius]
                left,right=[v[k]['scores']['pass'+radius] for k in (i,j)]
                check(0<=p['loss']<=left<=691-p['gain']<=691 and
                      right-left==p['gain']-p['loss'] and p['delta_pp']==round(100*(right-left)/691,4)
                      and 0<=p['better_routes']<=25-p['worse_routes']<=25,'Display paired')


def streaming():
    a=read('stream')
    confirm(a,['live.py','stream_test.py','results-phone.json'])
    b=read('results-phone')
    check(a['walks']==63 and a['stats']=={k:b['stats']['support'][k] for k in
          ('ticks','reverse','reverse_2s','missing')} and
          a['scores']==b['values']['support']['scores'],'Frame results')
    d=a['differences']
    check(d['flips']=={'3':0,'5':0} and 0<=d['max_m']<=.001 and
          d['over_cm']==d['over_m']==d['over_millimetre']==0,'Streaming consistency')
    t=a['ms']
    check(0<t['50']<=t['95']<=t['99']<=t['100'],'Timing order')


def verify():
    for mode in MODES:
        main_check(mode)
        recovery(mode)
    recovery('external')
    reception()
    channels()
    timed()
    display()
    streaming()
    print('Checked training choices, 691 paired markers on 5 sites and 607 additional development markers.')


if __name__=='__main__':
    verify()
