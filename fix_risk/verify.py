"""Verify the experiment aggregates and source versions without private data."""
from pathlib import Path
from hashlib import sha256
import json


HERE = Path(__file__).resolve().parent


def check(value):
    if not value:
        raise ValueError('Experiment integrity check failed')


def read(name):
    r=json.loads((HERE/(name+'.json')).read_text('utf8'))
    for key,want in r.get('source',r.get('inputs',{})).items():
        p=(HERE/key).resolve()
        check(HERE.parent in p.parents)
        check(sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==want)
    return r


def main():
    fit=read('training')
    forecasts=read('predictions')
    live=read('stream')
    score=read('scores')
    n=lambda part,k: sum(x[k] for x in part['counts'].values())
    check(n(fit,'walks')==311 and n(fit,'markers')==4032)
    check(n(fit,'examples')==fit['crossfit']['pooled']['examples'])
    check(n(fit,'supervised')<=n(fit,'markers'))
    check(fit['threshold']==.5 and fit['columns']==67)
    for site,row in fit['counts'].items():
        check(row['failure']<=row['examples']==fit['crossfit'][site]['examples'])
    for key,count in live['stats'].items():
        check(n(forecasts,key)==count)
    check(n(forecasts,'walks')==n(forecasts,'control')==n(forecasts,'prefix')==63)
    check(n(forecasts,'ticks')==score['context']['ticks'])
    check(sum(score['by_walk'].values())==63 and score['routes']==25)
    old=json.loads((HERE.parent/'route_transfer/combined.json').read_text('utf8'))
    check((score['scores']['on'] | dict(over10=None)) ==
          (old['modes']['research']['scores'] | dict(over10=None)))
    for arm,a in score['scores'].items():
        check(a['references']==691 and a['level_changes']==98)
        check(a['pass5']==a['joint'] and a['pass3']<=a['pass5'])
        check(a['wrong_floor_only']+a['wrong_both']+a['missing']+a['floor_count']==691)
        check(a['wrong_xy_only']+a['pass5']==a['floor_count'])
        check(a['over10']<=691-a['pass5'])
        check(score['motion'][arm]['ticks']==n(forecasts,'ticks'))
        for key in ('pass5','pass3','over10','floor_count','references'):
            check(sum(score['groups'][s][arm][key] for s in fit['counts'])==a[key])
        check(score['groups']['change'][arm]['pass5']==a['changes_joint'])
    for key,both in score['paired'].items():
        base,new=key.split('_')
        for r in ('3','5'):
            change=score['scores'][new]['pass'+r]-score['scores'][base]['pass'+r]
            a=both[r]
            check(a['gain']-a['loss']==change)
            check(abs(100.*change/691-a['delta_pp'])<=.000051)
    if (HERE/'effects.json').is_file():
        buckets=read('effects')['buckets']
        check(sum(row['n'] for row in buckets.values())==691)
        for key in ('gain','loss'):
            check(buckets[key]['n']==score['paired']['on_gate']['5'][key])
    if (HERE/'calibration.json').is_file():
        d=read('calibration')
        check(0<sum(d['markers'].values())<=691)
        rows=d['performance']
        check(sum(v['examples'] for k,v in rows.items() if k!='pooled')==rows['pooled']['examples'])
    print('Verified',n(fit,'examples'),'training pairs, 63 replays,',n(forecasts,'ticks'),
          'risk checks, and 691 markers across three displays.')


if __name__=='__main__':
    main()
