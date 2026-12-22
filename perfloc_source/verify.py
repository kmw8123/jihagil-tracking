"""Verify development reports offline, without the original scans."""
from pathlib import Path
import json
from . import inspect_development as survey


def check(ok):
    if not ok:
        raise ValueError('PerfLoc development reports disagree')


def read(key):
    return json.loads(Path(__file__).with_name(key+'.json').read_text('utf8'))


def main():
    counts=read('channels')
    h=read('height')
    s=read('initial')
    check(counts['streams']==24 and counts['scenarios']==6)
    check(set(h)==set(s)=={'AS4','AS5'})
    check(counts['events']==sum(counts['channel_counts'].values()))
    for k,total in counts['channel_counts'].items():
        cells=[q[k] for v in counts['by_scenario_device'].values() for q in v.values()]
        check(len(cells)==24 and sum(cells)==total)
        check(sum(n>0 for n in cells)==counts['streams_with_channel'][k])
    for key,table in h.items():
        check(len(table)==4 and set(table)==set(s[key]))
        for phone,item in table.items():
            model=survey.MODELS[phone.lower()]
            cnt=counts['by_scenario_device'][key][model]
            check(cnt['pressure']==item['pressure'])
            output=s[key][phone]
            check(item==dict(pressure=cnt['pressure'],**output['before']))
            if not output['corrected']:
                check(output['before']==output['after'])
            for row in (item,output['after']):
                check(row['up']+row['down']==row['segments'])
                check(row['right_direction']==row['right_up']+row['right_down']<=row['segments'])
                n=row['references']-row['missing']
                check(0<=row['within_1m']<=row['within_1_5m']<=n)
                if not item['pressure']:
                    check(n==0 and row['right_direction']==0)
    drift=read('drift')
    check(set(drift)=={k for k,v in h['AS4'].items() if v['pressure']})
    for key,rows in drift.items():
        check(sum(x['n'] for x in rows)==h['AS4'][key]['references'])
        check(sum(x['missing'] for x in rows)==h['AS4'][key]['missing'])
        check([x['after_s'] for x in rows]==[0,30,120,300,600])
    print('Verified', counts['events'], 'events, 24 development streams and 8 height traces.')


if __name__=='__main__':
    main()
