"""Aggregates only. No per-site coordinates, per-walk data or individual measurements."""
import json
import numpy as np
from .data import HERE, YEARS, collect

METHODS=('line','walk','legacy','direct','gyro','mean','cross','relative','trend','blend')


def groups(data):
    s=data['seconds']
    far=data['center']&(s>=24.)
    legacy=data['use_legacy']
    strict=data['use_strict']
    relaxed=data['use_relaxed']
    pressure=data['pressure']
    short=data['meters']<6.
    straight=data['straightness']>=.85
    cross=data['use_cross']
    agree=data['use_agree']
    tight=data['use_tight']
    extended=data['use_extended']
    combo=data['use_combined']
    common=far & (s<=90.) & ~short
    return dict(same_endpoints=np.ones(len(s),bool),over_24=s>=24.,interior=far,
                interior_short_chord=far&short,interior_over90=far&(s>90),
                eligible=common,legacy=legacy,strict=strict,relaxed=relaxed,
                both=legacy&strict,strict_extra=strict&~legacy,legacy_only=legacy&~strict,
                relaxed_extra=relaxed&~legacy,strict_pressure=strict&pressure,
                strict_no_pressure=strict&~pressure,strict_direct=strict&straight,
                strict_bending=strict&~straight,legacy_no_pressure=legacy&~pressure,
                legacy_bending=legacy&~straight,legacy_direct=legacy&straight,
                cross=cross,agree=agree,tight=tight,extended=extended,combined=combo,
                cross_new=cross&~legacy,extended_new=extended&~legacy,
                cross_pressure=cross&pressure,cross_no_pressure=cross&~pressure,
                cross_short=cross&(s<=45.),cross_long=cross&(s>45.),
                cross_direct=cross&straight,cross_bending=cross&~straight,
                cross_legacy=cross&legacy, cross_without_2025=cross&(data['yr']!='2025'),
                legacy_without_2025=legacy&(data['yr']!='2025'))


def stats(data,m,key):
    e=data['err_'+key][m]
    good=data['good_floor'][m]
    if not len(e):return {}
    if not np.isfinite(e).all():raise ValueError('Missing estimate')
    return dict(**{f'hit{int(r)}':int((good&(e<=r)).sum()) for r in (2,3,5)},
                median_xy=round(float(np.median(e)),3),p90_xy=round(float(np.percentile(e,90)),3),
                beyond10=int((e>10.).sum()))


def summary(data,m,keys=METHODS):
    return dict(n=int(m.sum()),floor=int(data['good_floor'][m].sum()),
        walks=len(set(zip(data['yr'][m],data['walk'][m]))),
        **{k:stats(data,m,k) for k in keys})


def report(data,coverage,models):
    masks=groups(data)
    main=('interior','legacy','strict','relaxed','cross','agree','tight','extended','combined','both')
    measures={k:summary(data,m,METHODS if k in main else ('legacy','mean','cross','blend'))
              for k,m in masks.items()}
    sites={y:{k:summary(data,masks[k]&(data['yr']==y),('legacy','mean','cross','blend'))
              for k in ('interior','legacy','both','cross','agree','tight','extended','combined')} for y in YEARS}
    counts=coverage['all']
    if not (counts['walks']==311 and counts['adjacent']==4032 and
            counts['legacy_weak']==2561 and counts['legacy_spans']==552):
        raise ValueError('Published control mismatch')
    return dict(adjacent=coverage,omitted=measures,sites=sites,cross_training=models)


def robustness(d):
    # Reporting only. Hidden distance is never an interpolation feature.
    mask=groups(d)
    out={}
    for yr in ('all', *YEARS):
        base=(d['yr']==yr) if yr!='all' else np.ones(len(d['yr']),bool)
        out[yr]={}
        for group in ('cross','legacy','tight','combined'):
            keep=base&mask[group]
            key='legacy' if group=='legacy' else 'cross'
            for period,sel in [('short',d['seconds']<=45.),('long',d['seconds']>45.)]:
                m=keep&sel
                z=summary(d,m,(key,))
                z['at_least_5m_away']=summary(d,m&d['away'],(key,))
                out[yr][group+'_'+period]=z
    return out


def save(data,name='scores.json'):
    if name not in ('scores.json','robustness.json'):raise ValueError('Aggregate only')
    body=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    out=HERE/name
    if out.exists() and json.loads(out.read_text('utf8'))!=data:
        raise ValueError('Aggregate changed')
    if not out.exists():
        out.write_text(body,encoding='utf8',newline='\n')


if __name__=='__main__':
    data,counts,models=collect()
    result=report(data,counts,models)
    save(result)
    save(robustness(data),'robustness.json')
    print(result['adjacent']['all'])
    for k in ('legacy','strict','relaxed'):
        print(k,result['omitted'][k])
