"""Produce non-identifying status for local drawing, route and phone-intake tests."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text('utf-8-sig'))


def desktop(app, evidence):
    """Verify exact route keys and visible checkpoints against both copies of the map."""
    validation=load(evidence/'jongno3/stage/validation.json')
    audit=load(evidence/'jongno3/stage/audit.json')
    assert not audit['errors'] and audit['source']==validation['candidate']
    assert all(r[k]['paid']==1 and (r[k]['rides']>0)==r['stepFree']
               for r in validation['regression'] for k in ('normal','diverted'))
    assert all(r['diverted']['off'] and not r['normal']['off'] for r in validation['regression'])
    cd=load(evidence/'approach2/coverage.json')['1']
    assert cd['previousMeshTest']['inSolid']>0 and cd['candidate']['inSolid']==0
    assert cd['candidate']['inStair']==0 and cd['candidate']['ground']
    tables={
        'st-0412':('cd','survey',{
            'cd-1-2-local-elevator':('2','방학','1F',3),
            'cd-1-2-express-elevator':('2','도봉산','1F',3),
            'cd-1-3-local-elevator':('3','녹천','1F',3),
            'cd-1-3-express-elevator':('3','광운대','1F',3),
            'cd-1-노원-local-elevator':('노원','노원','3F',2),
            'cd-1-쌍문-local-elevator':('쌍문','쌍문','3F',2)}),
        'st-0153':('jn','expansion',{
            f'exp-153-{n}-line{line}-{i}':(stop,stop,{3:'B4',5:'B5'}[line],0)
            for n in ('3','6','7','8') for line,i,stop in [
                (3,66,'안국'),(3,71,'을지로3가'),(5,76,'광화문'),(5,81,'을지로4가')]})}
    assert {(r['number'],r['next']) for r in validation['impacted']}=={
        (k.split('-')[2],v[1]) for k,v in tables['st-0153'][2].items()}
    assert len(tables['st-0412'][2])==cd['menus']
    result={}
    builds=set()
    for sid,(run,group,expect) in tables.items():
        entries=load(evidence/(run+'-window.json'))
        rows={k.split('/',1)[1]:v for k,v in entries.items() if k.startswith(sid+'/')}
        assert rows.keys()==expect.keys()
        stamps={'/'.join(hashlib.sha256((app/base/'line1-physical'/sid/k).read_bytes()).hexdigest()
                         for k in ('walk.json','scene.bin','surface.bin'))
                for base in ('public','release/StationGuide/resources/app/dist')}
        assert len(stamps)==1
        if sid=='st-0153':
            assert validation['candidate'] in stamps
        for key,v in rows.items():
            builds.add(v['build'])
            assert v['key']==sid+'/'+key and v['stamp'] in stamps
            assert v['ok'] and v['moved']>.1 and v['rideClock']=='60Hz accelerated'
            assert [v[k]['paid'] for k in ('start','gate','end')]==[0,0,1]
            assert all(v[k]['pixels']>0 for k in ('start','gate','end'))
            platform,stop,floor,lifts=expect[key]
            end=v['end']
            assert end['arrived'] and not v['start']['arrived'] and not v['gate']['arrived']
            assert end['floor']==floor and end['platform']==platform
            assert end['sign'].split(' → ')[-1]==stop+'역'
            assert ('급행' in end['label'])==('express' in key)
            assert len(v['lifts'])==lifts
            for ride in v['lifts']:
                assert [p['ride'] for p in ride[:2]]==['ready','moving']
                assert len(ride)==3 and ride[2]['ride'] in ('completed','approach')
                assert ride[0]['floor']!=ride[2]['floor']
            checkpoints=['start','gate','arrival']+['lift'+str(i) for i in range(lifts)]
            assert set(v['shots'])=={f'{sid}-{key}-{s}.jpg' for s in checkpoints}
            for shot in v['shots']:
                picture=(evidence.parent/group/'single-screens'/shot).read_bytes()
                assert picture.startswith(b'\xff\xd8') and picture.endswith(b'\xff\xd9')
        result[sid]=dict(menus=len(rows),lifts=sum(len(v['lifts']) for v in rows.values()),
                         screenshots=sum(len(v['shots']) for v in rows.values()),
                         max_ms=max(v['ms'] for v in rows.values()),
                         max_avatar_ms=max(v['avatarReadyMs'] for v in rows.values()))
    assert len(builds)==1
    parts=audit['summary'].values()
    return dict(windows=result,jn_regression=len(validation['regression']),
                geometry_checks=sum(r['count'] for r in parts),wall_hits=sum(r['wallHits'] for r in parts),
                max_gap_m=max(r['maxGapM'] for r in parts),cd_in_solid=cd['candidate']['inSolid'])


def build(app):
    evidence=app/'artifacts/line1/dec25'
    metro=evidence/'metro-index'
    coverage=load(HERE/'coverage.json')['stations']
    report=load(evidence/'placement-review.json')
    active={sid:r for sid,r in report.items() if not r['reason']}
    rows=[b for r in active.values() for b in r['rows']]
    first=load(evidence/'entry-check.json')
    assert all(r['exact'] and r['span']>=25 and len(r['rows'])>=2 for r in active.values())
    assert all(0<=r['viewer']<=20 and r['viewer']<r['base'] for r in rows)
    assert first['checks']==first['after']==len(rows) and not first['regression']
    assert first['before']==sum(q['base']<=55 for q in rows)
    assert first['independentWalks']==0 and first['kind']=='OSM_first_fix_only'
    placement=dict(checked=len(report),applied=sorted(active),first=first,
        exclusions=dict(Counter(r['reason'] for r in report.values() if r['reason'])),
        median_before_m=round(median(q['base'] for q in rows),3),
        median_after_m=round(median(q['viewer'] for q in rows),3))
    models=load(metro/'glb-list.json')
    index=load(metro/'index.json')
    pairs=load(metro/'identity.json')
    drawings=load(metro/'drawing-audit.json')
    assert set(index)==set(pairs)==set(drawings['layers'])
    assert drawings['drawing_only'] and drawings['field_walks']==0
    checked={}
    for code,entry in index.items():
        row=pairs[code]
        assert row['consistent'] and row['shp_sha']==entry['sha256']
        assert hashlib.sha256((metro.parent/entry['archive']).read_bytes()).hexdigest()==entry['sha256']
        assets={str(b['level']):b for b in models if b['code']==code}
        assert set(assets)==set(drawings['layers'][code])==set(row['glb']['floors'])==set(row['shp']['floors'])
        for level,asset in assets.items():
            assert hashlib.sha256((metro/asset['file']).read_bytes()).hexdigest()==asset['sha256']==row['glb']['floors'][level]
        ok=row['nameMatch']
        if ok:
            assert entry['name']==row['shp']['station']==row['glb']['station']
        checked[code]=dict(id=entry['station'],floors=len(assets),archive_code=row['shp']['code'],
            matched=ok,registration='unverified' if ok else 'quarantined')
    assert len(models)==sum(d['floors'] for d in checked.values())
    assert all(not t['fieldVerified'] for t in coverage.values())
    slope=load(evidence/'slope-review/summary.json')
    with (evidence/'slope-review/station-results.csv').open(encoding='utf-8-sig') as f:
        grades={r['id']:{k:int(r[k]) for k in ('routes','net12','net30','roughOnly')} for r in csv.DictReader(f)}
    for k in ('routes','net12','net30','roughOnly'):
        assert sum(r[k] for r in grades.values())==slope['total'][k]
    assert len(grades)==102 and all(coverage[k]['elevator']==r['routes'] for k,r in grades.items())
    assert all(0<=r['net30']<=r['net12']<=r['routes'] for r in grades.values())
    checks=load(evidence/'seoul-probe/walks.json')['counts']
    assert checks['skippedGate']==checks['intersections']==0
    assert checks['paid']==checks['replanned']==checks['routes']
    normal=load(evidence/'daebang/normal-7-validated.json')
    assert normal['after'].split('/')[0]==hashlib.sha256((app/'public/line1-physical/st-1005/walk.json').read_bytes()).hexdigest()
    summary=dict(original=drawings['summary'],matches=checked,
        platforms_named=sum(r['families'].get('psd',0) for r in models),
        kisa_drawing_only=drawings['comparison'])
    return dict(desktop=desktop(app,evidence),placement=placement,official=summary,slope=grades,
                seoul=checks,daebang_added_cells=[q['additionalSteps'] for q in normal['result']],
                independent_walks=0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('app',type=Path)
    p.add_argument('--write',action='store_true')
    cfg=p.parse_args()
    out=build(cfg.app)
    destination=HERE/'geometry.json'
    if cfg.write:
        with destination.open('x',encoding='utf8',newline='\n') as file:
            file.write(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    assert load(destination)==out
    print('Verified source drawings, first fixes, grades and corrected maps.')
