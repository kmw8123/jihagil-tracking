"""Verify offline construction alternatives and preserve deployed/independent counts."""
from pathlib import Path
from hashlib import sha256
import json
import argparse

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def build(app):
    study=app/'artifacts/line1/dec25/sinseol'
    local=study/'afc'
    cad=study.parent/'sinseol-outside'
    base=app/'public/line1-physical/st-0156'
    digest='/'.join(sha256((base/name).read_bytes()).hexdigest()
                    for name in ('walk.json','scene.bin','surface.bin'))
    design=read(cad/'fare.json')
    assert not any(design[k] for k in ('enabled','surveyed','asBuilt'))
    assert design['pdfHash']==sha256((cad/'electronics.pdf').read_bytes()).hexdigest()
    assert design['glbHash']==sha256((cad.parent/'metro-index/0246-B2.glb').read_bytes()).hexdigest()
    assert len(design['design']['posts'])==4
    assert all(x['laneWidth']==.95 for x in design['design']['lanes'])
    sides={x['id'] for x in design['design']['lanes']}
    poses={'wallAlignedXYZ','glbDoorAlignedXYZ'}
    ground=read(cad/'ground.json')
    assert ground['designOnly'] and not ground['fieldChecked']
    contact=read(cad/'contact.json')
    assert contact['testOnly'] and not contact['publicConnectionVerified']
    assert set(contact['variants'])==poses
    for key in poses:
        walk=read(local/key/'connected/walk.json')
        assert walk['studyOnly']['source']==sha256((cad/'contact.json').read_bytes()).hexdigest()
        assert not walk['studyOnly']['enabled'] and not walk['studyOnly']['streetLinked']
        assert walk['routes']==read(base/'walk.json')['routes']
        assert len(walk['studyOnly']['contactCells'])==contact['variants'][key]['grid']['newCount']
    checks=read(local/'audit.json')
    assert not checks['asBuilt'] and not checks['appPublished']
    assert len(checks['variants'])==2
    for v in checks['variants']:
        assert v['regression']==v['regressionReplans']==86
        assert v['results']['prior']['passed']+len(v['nearWall'])+len(v['excluded'])==45
        assert v['results']['door']['passed']==v['results']['door']['apronDetours']==25
    ramps=read(local/'upper.json')
    assert not ramps['published'] and not ramps['fromExit9']
    assert all(x['offArrived'] and x['frames']>=300 and x['peak']<.22
               and abs(x['crossing'])<.475 for x in ramps['routes'])
    paired=[]
    full=read(local/'linked.json')
    candidate=read(local/'protected.json')
    for experiment in [full,candidate]:
        assert not experiment['active'] and not experiment['surveyed'] and experiment['prior']==digest
        assert len(experiment['runs'])==4
        assert {(r['name'],r['lane']) for r in experiment['runs']}=={(x,y)for x in poses for y in sides}
    for a,b in zip(full['runs'],candidate['runs'],strict=True):
        assert a['prior']==86 and a['changed']==a['unpaid']==0
        assert (a['name'],a['lane'])==(b['name'],b['lane'])
        assert [x['exit'] for x in b['tests']]==list(range(1,13))
        for x,y in zip(a['tests'],b['tests'],strict=True):
            assert x['exit']==y['exit']
            for v in (x,y):
                assert v['ok'] and v['paid']==v['board']==1 and v['arrival']=='용두'
                assert v['frames']>=300 and v['peak']<.22 and v['maxRise']<=.065
                assert abs(v['side'])<.475 and max(v['ms'],v['replanMs'])<5000
            assert y['after']>=.45
            paired.append(y)
    snapshot=read(study/'operations/신설동-20261225T080918Z.json')
    unavailable=sorted(r['OPR_SEC'] for r in snapshot['rows'] if r['STN_CD']=='0246'
                       and '9번' in r['INSTL_PSTN'] and r['USE_YN']=='보수중')
    rows=[r for r in read(HERE.parent/'stepfree_audit/rows.json') if r['station']=='st-0156']
    assert len(rows)==12 and all(r['reason']=='platform' for r in rows)
    return dict(evidence='construction_design_only',deployed=0,independent=0,
        combinations=len(rows),historical_service=dict(at=snapshot['responseDate'],repair=unavailable),
        ramp_only=len(ramps['routes']),paired=len(paired),old_menus=86,
        old_probe_under45=sum(x['before']<.45 for x in paired),
        proposed_probe_under45=sum(x['after']<.45 for x in paired),
        min_before=min(x['before'] for x in paired),min_after=min(x['after'] for x in paired),
        worst_search_ms=max(x['ms'] for x in paired),worst_replan_ms=max(x['replanMs'] for x in paired),
        door_cases=[v['results']['door']['passed'] for v in checks['variants']],
        old_points=[v['results']['prior']['passed'] for v in checks['variants']])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('app',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    out=build(args.app)
    p=HERE/'sinseol.json'
    if args.write:
        with p.open('x',encoding='utf8',newline='\n') as dst:dst.write(json.dumps(out,indent=2)+'\n')
    # Runtime duration depends on the machine. Each replay must meet the
    # limit above, but a fresh measurement need not match the previous clock.
    prev=read(p)
    for k in ('worst_search_ms','worst_replan_ms'):
        assert 0<=prev[k]<5000 and 0<=out[k]<5000
        prev[k]=out[k]
    assert prev==out
    print(out)
