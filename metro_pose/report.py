"""Create an aggregate-only review of official drawing pairs without raw maps."""
from pathlib import Path
import json
import argparse
import math

HERE=Path(__file__).resolve().parent

def load(p):
    return json.loads(p.read_text('utf-8-sig'))

def build(metro):
    identity=load(metro/'identity.json')
    poses=load(metro/'alignment.json')
    edges=load(metro/'outlines.json')
    index=load(metro/'index.json')
    assert set(identity)==set(poses)==set(index)
    assert set(edges)=={k for k,r in identity.items() if r['nameMatch']}
    rows=[]
    withheld=[]
    for code,meta in sorted(index.items()):
        if not identity[code]['nameMatch']:
            assert poses[code]=={'quarantined':True}
            withheld.append(dict(code=code,actual=identity[code]['shp']['code'],floors=len(meta['2D'])))
            continue
        p=poses[code]
        assert set(edges[code])==set(p['checks'])==set(map(str,meta['2D']))
        [[c,s],[x,y]]=p['matrix']
        assert math.isclose(math.hypot(c,s),p['scale'],abs_tol=1e-6) and x==-s and y==c
        for level,check in p['checks'].items():
            v=edges[code][level]
            assert check['vertices']==v['vertices'] and abs(v['vertex']-check['matched'])<=1
            assert 0<=v['vertex']<=v['combined']<=v['vertices']
            assert 0<=v['fold']<=v['combined'] and v['shift5Max']<=v['vertices']
            rows.append(dict(code=code,level=int(level),fit=int(level)==p['base'],**v))
    def stats(group):
        return dict(layers=len(group),**{k:sum(r[k] for r in group) for k in ('vertices','vertex','combined','shift5Max')},
                    under99=[[r['code'],r['level']] for r in group if r['combined']<.99*r['vertices']])
    return dict(scope='horizontal drawing consistency only',field_walks=0,app_changes=0,quarantine=withheld,
        all=stats(rows),fit=stats([r for r in rows if r['fit']]),other=stats([r for r in rows if not r['fit']]),rows=rows)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('metro',type=Path)
    arg.add_argument('--write',action='store_true')
    a=arg.parse_args()
    report=build(a.metro)
    p=HERE/'aggregate.json'
    if a.write:
        p.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8',newline='\n')
    assert load(p)==report
    print({k:v for k,v in report.items() if k!='rows'})
