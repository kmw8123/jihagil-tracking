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
    return dict(placement=placement,official=summary,slope=grades,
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
