"""Verify pairing before publishing anonymous, aggregate-only evidence."""
import json
from field_timing.report import check
from . import predict,near,evaluate,gap,native,stream,running,audit,radio,reach,train
from .collect import prepared,hashfile,HERE,OUT,read


def base(r):
    return {k:v for k,v in r.items() if k!='vs_baseline'}


def validate(m,prior,pop):
    for group,n in [('scores',691),('hands',260)]:
        check(m[group],n)
        if base(m[group]['baseline'])!=base(prior[group]['single']):
            raise ValueError('Control prediction drift')
    if m['strata']['baseline']!=pop:
        raise ValueError('Changed denominator')
    for k,a in m['scores'].items():
        s=m['strata'][k]
        if (s['places']['groups']!=163 or s['routes']['groups']!=25 or
                s['xy_only']['count']!=a['wrong_xy_only'] or sum(s['xy_error_bands'])!=a['wrong_xy_only'] or
                s['places']['hits']!=a['pass5'] or s['routes']['hits']!=a['pass5'] or
                m['motion'][k]['ticks']!=56533 or a['changes']!=98):
            raise ValueError('Strata mismatch')
        u=s['subsets']
        if (u['unfamiliar']['count'],u['unfamiliar']['place_count'],u['changed']['pass5'])!=(6,3,a['changes_joint']):
            raise ValueError('Exposure mismatch')
        for loc in ['count','pass5','wrong_xy_only']:
            if sum(u[y][loc] for y in train.YEARS)!=(691 if loc=='count' else a[loc]):
                raise ValueError('Wrong total across buildings')
        delta=a['vs_baseline']['5m']
        if delta['routes_better']+delta['routes_equal']+delta['routes_worse']!=25:
            raise ValueError('Different routes')


def report():
    control=json.loads((HERE.parent/'track_pool'/'metrics.json').read_text('utf8'))
    raw=prepared()
    trained=train.trained()[0]
    found=predict.matches()
    r=dict(sensor_counts=raw['counts'],training=trained,source=hashfile(HERE/'report.py'))
    for year in train.YEARS:
        if hashfile(train.name(year))!=trained['sites'][year]['atlas']:
            raise ValueError('Different gallery')
    for record in (near,evaluate,gap,native,stream,running,audit,radio,reach):
        key='evaluation' if record is evaluate else record.__name__.split('.')[-1]
        stats=read(key)
        if stats['source']!=record.signature():
            raise ValueError('Changed '+key)
        if 'weights' in stats and stats['weights']!=found['weights']:
            raise ValueError('Different ranks')
        r[key]=stats
    view=r['evaluation']
    if (view['rankers']!=trained['weights'] or view['controller']!=control['primary']['training']['weights']
            or len(view['files'])!=252 or r['native']['ticks']!=56533 or r['native']['walks']!=63):
        raise ValueError('Incomplete comparison')
    for files in (view.pop('files'),found['files']):
        for f,h in files.items():
            if hashfile(OUT/f)!=h:
                raise ValueError('Unverified replay cache')
    x=r['stream']
    if (x['counts']['ticks']!=56533 or x['counts']['checks']!=189 or x['counts']['walks']!=63 or
        x['worst']>1.e-6 or not x['counts']['active'] or not x['counts']['changes']):
        raise ValueError('Incomplete stream test')
    for m in evaluate.MODES:
        prior=control['primary']['modes'][m]
        group=r['audit']['modes'][m]['single']
        for name in ('evaluation','near','gap','native','radio'):
            validate(r[name]['modes'][m],prior,group)
        for label in ('hands','scores','motion','strata'):
            if r['near']['modes'][m][label]['turn']!=r['native']['modes'][m][label]['turn']:
                raise ValueError('Turn replay disagreement')
        d=view['modes'][m]
        for label,category in [('errors','miss'),('far','far')]:
            bound=r['reach']['modes'][m][label]
            if bound['count']!=d['retrieval'][category]['n'] or bound['whole_all']>bound['count']:
                raise ValueError('Candidate reach mismatch')
        for title in ('miss','far','all'):
            sub=d['retrieval'][title]
            for k in ('power','turn'):
                if not (0<=sub[k+'_top']<=sub[k+'_any']<=sub['n'] and
                        0<=sub[k+'_qualified']<=sub[k+'_selected']<=sub['n'] and
                        0<=sub[k+'_extra']<=sub['n']-sub['any_previous']):
                    raise ValueError('Candidate selection')
                if title=='all' and sub[k+'_final']!=d['scores'][k]['pass5']:
                    raise ValueError('Mismatched display')
                if title=='miss' and sub[k+'_final']!=d['scores'][k]['vs_baseline']['5m']['gain']:
                    raise ValueError('Mismatched recovery')
        if d['retrieval']['miss']['n']!=d['scores']['baseline']['wrong_xy_only']:
            raise ValueError('Wrong subset')
    rank=r['native']['retrieval']
    if (rank['turn_first']!=view['modes']['fast']['retrieval']['all']['turn_top'] or
            rank['native_first']!=rank['turn_first']+rank['gain']-rank['loss']):
        raise ValueError('Different retrieval labels')
    if len(r['running']['sessions'])!=4:
        raise ValueError('Hand and pocket running coverage')
    return r


def main():
    data=report()
    out=HERE/'metrics.json'
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    print('verified',out.name,hashfile(out))


if __name__=='__main__':
    main()
