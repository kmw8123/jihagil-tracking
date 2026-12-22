"""Offline integrity checks for survey alignment, policy and the ablation tables."""
from pathlib import Path
from collections import Counter
import json
import hashlib
from signal_sequence.verify import load,runs,check

HERE=Path(__file__).resolve().parent


def digest(root,k):
    return hashlib.sha256((root/(k+'.py')).read_bytes()).hexdigest()


def code(a,keys):
    for k in keys.split():
        check(digest(HERE,k)==a[k],'Modified '+k)


def report(name):
    return load('../sequence_match/'+name+'.json')


def main():
    a=report('metrics')
    b=report('checks')
    d=report('coverage')
    stream=report('stream')
    code(stream['source'],'stream_eval online')
    check(stream['source']['replay']==a['source'] and stream['weights']==a['training']['weights'],'Streaming version')
    check(stream['counts']['runs']==7 and stream['modes']==dict(fast=5,sparse=1,none=1),'Stream sample')
    check(0<stream['counts']['different']<=stream['counts']['ticks'],'Tracker inactive')
    strict=report('strict_stream')
    check(strict['strict']==digest(HERE,'strict_stream') and strict['source']==stream['source'],'Stream variant')
    check(strict['weights']==stream['weights'] and strict['counts']['runs']==5 and
          0<strict['counts']['different']<=strict['counts']['ticks'],'Active strict replay')
    prior=load('metrics.json')
    location=HERE.parent/'signal_sequence'
    runs(a,prior['modes'])
    runs(b,a['modes'])
    src=a['source']
    code(src,'evaluate policy')
    code(src['model'],'learn features')
    code(src['model']['retrieval'],'collect samples align')
    code(b['source'],'check diagnose')
    check(b['source']['diagnose']==d['source'] and b['source']['model']==src==d['evaluation'],'Stale scores')
    check(src['base']==prior['source'] and b['source']['external']==prior['prediction']['source'],'Prior model')
    check(b['weights']==prior['training']['weights'],'External landmarks')
    check(b['source']['reversal']==digest(HERE.parent/'wall_field','reversal'),'Reversal model')
    check(src['model']['retrieval']['history']==digest(location,'history'),'Previous radio encoder')
    check(src['model']['retrieval']['splits']==digest(location,'train'),'Fold generator')
    check(a['training']['source']==src['model'] and a['alignment_checks']==189,'Training provenance')
    n=0
    for split in ('route','session'):
        v=sum((Counter(row[split]) for row in a['training']['training'].values()),Counter())
        check(v['marks']==4032 and v['first']<=v['pool']<=v['available']<=v['same_level']<=v['marks'],'Query labels')
        n+=v['pairs']
    check(n==a['training']['pairs'] and a['training']['features']==70,'Training size')
    check(d['proxy']['marks']==4032 and d['proxy']['pass5']<=d['proxy']['floor'],'Training prior')
    for m,rows in d['modes'].items():
        total=rows['all']
        for parts in [('familiar','unseen'),('pressure','no_pressure'),
                      ('unfamiliar_same_floor','familiar_same_floor','transition')]:
            check(sum((Counter(rows[t]) for t in parts),Counter())==Counter(total),'Subsets')
        check(rows['hand_protocol']['marks']==260 and rows['no_pressure']['marks']==144,'Conditions')
        check(total['marks']==691 and total['raw']<=total['pool']<=total['floor'],'Eligibility')
        for k in ('baseline','strict','value'):
            check(total[k]==a['modes'][m]['scores'][k]['pass5'],'Policy reproduction')
        check(a['modes'][m]['scores']['strict']==b['modes'][m]['scores']['strict'],'Control reproduction')
        check(total['value']-total['baseline']==total['gain']-total['loss'],'Outcome delta')
        check(b['counts'][m]['veto']+b['counts'][m]['trust']==b['counts'][m]['strict'],'Veto counts')
        check(a['counts'][m]['ticks']==56533 and a['counts'][m]['arrivals']<=a['counts'][m]['bins'],'Windows')
    check(a['counts']['none']['arrivals']==0,'Hidden receiver data')
    print('Verified four receiver masks, 189 retrieval and 504 display prefixes, 4032 training and 691 development points.')


if __name__=='__main__':
    main()
