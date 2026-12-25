"""Run the trusted local app. Export counts and public station IDs, never coordinates."""
import argparse
import json
from pathlib import Path
import subprocess
from collections import Counter
from hashlib import sha256
from station_trial import inventory,parse

HERE=Path(__file__).resolve().parent


def files():
    names=['../GOAL.md','../temporal_vote/time.json','../temporal_live/live.mjs',
           '../temporal_input/stream.mjs','../station_trial/score.py','../station_trial/audit.py',
           'registry.py','source.mjs','inventory.mjs','tracking.mjs','exercise.mjs','gangnam.mjs','run.mjs','frame.mjs']
    return {f:sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in names}


def require(cond,why):
    if not cond:
        raise ValueError(why)


def summary(rows):
    ids=[r['id'] for r in rows]
    empty=inventory(ids)
    totals=Counter()
    out={}
    for r in rows:
        key=r['id']
        diag=r['replay']
        require(diag['ticks']==25*diag['started'] and diag['missing']==diag['started']
                and diag['moving']<=diag['started']<=diag['origins']*4
                and diag['ticks']==sum(diag.get(k,0) for k in
                    ('mapped','blocked','missing','level_pending','unresolved')),'Replay accounting')
        require(not r['fieldVerified'] and not r['mobileTrial'] and r['frame']=='unverified','Unverified geometry')
        require(r['xyRoundTrip']['points']>0,'No coordinate check')
        line=r['key'].startswith('l1-')
        if line:
            require(len(r['choices'])==r['normal']+r['elevator'] and r['choices'],'Menu count')
        faces=Counter()
        for exit_no,rail,face,toward,service,mode,numbered,closed in r['choices']:
            # Public station metadata only; no user visit, coordinate or scan.
            faces[' / '.join(str(v) for v in (rail,face,toward,service or 'unspecified'))]+=1
        totals.update(stations=1,android=int(r['mobileMenu']),station_replay=int(diag['moving']>0),
                      pending_stations=int(bool(r['pending'])),points=r['xyRoundTrip']['points'],
                      conversion_failed=r['xyRoundTrip']['failed'],menu=len(r['choices']) if line else 0)
        totals.update({k:r[k] or 0 for k in ('normal','elevator','express','alternative','simulated','pending')})
        totals.update(diag)
        rec={k:v for k,v in r.items() if k not in ('choices','id')}
        rec.update(faces=dict(sorted(faces.items())),field=empty['per_station'][key]['status'],joint5_pct=None)
        out[key]=rec
    return dict(schema=1,source=files(),totals=dict(totals),stations=out)


def text_report(doc):
    lines=['# 지하길 역별 지도와 현장 시험 현황','',
       '앱의 실제 메뉴와 지도에서 자동 생성한 개발 점검표다. 수치는 관련 자료의 개수다. —는 미집계다. '
       '0은 해당 파일에서 찾지 못한 경우이며 시설이 없다는 뜻은 아니다. 현장 정확도는 모두 미측정이다. '
       '[읽는 법](README.md) · [노선·방면·서비스별 내역](coverage.json)','',
       '| 역 | 지도 | 보행면 | 벽 | 출입 | 게이트 | 경계 | 승차 | 일반 이동 | 승강기 우선 | 급행 | 계단 | 에스컬레이터 | 승강기 | 검토 | 이동 시작점 | Android 메뉴 | 좌표 검증 | 실측 5m |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    for r in doc['stations'].values():
        source={'smap_available':'S-MAP 보유','base':'기본','plan':'안내도 등'}[r['source']]
        u={'cells':'칸','triangles':'삼각형','polygons':'도형'}[r['unit']]
        q=r['replay']
        values=[r['label'],source,str(r['walkable'])+u]+[r[k] for k in
            ('wall','exits','gates','fareReturn','boarding','normal','elevator','express','stairs',
             'escalators','lifts','pending')]+[str(q['reachable'])+'/'+str(q['origins']),
             '있음' if r['mobileMenu'] else '없음','미검증','미측정']
        lines.append('| '+' | '.join('—' if v is None else str(v) for v in values)+' |')
    return '\n'.join(lines)+'\n'


def artifacts(doc):
    pack=lambda x:json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    return {'coverage.json':pack(doc),'stations.json':pack(list(doc['stations'])),'STATUS.md':text_report(doc)}


def verify(doc):
    rows=doc['stations']
    require(doc['source']==files() and list(rows)==parse((HERE/'stations.json').read_text('utf8')),'App evidence changed')
    base=inventory(list(rows))
    require(doc['totals']['stations']==base['station_count'] and
            all(r['field']=='no_test' and r['joint5_pct'] is None and not r['fieldVerified'] for r in rows.values()),
            'No field measurements in a map audit')
    require(len({r['registration'] for r in rows.values()})==len(rows) and
            all(len(r['registration'])==64 and r['registration']!=r['digest'] for r in rows.values()),
            'Coordinate registration version missing')
    require(all(not r['issues'] and r['xyRoundTrip']['failed']==0 and r['xyRoundTrip']['maxMm']<=10 and
                r['replay']['reachable']==r['replay']['origins']>0 and not r['replay']['unknownFloor'] and
                r['replay']['evaluated']>0 and r['walkable']>0 for r in rows.values()),'Station regression')
    for name,text in artifacts(doc).items():
        require(text==(HERE/name).read_text('utf8'),'Stale '+name)
    return doc['totals']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--app',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    if args.app:
        result=subprocess.run(['node',str(HERE/'run.mjs'),str(args.app.resolve())],capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr.decode('utf8',errors='replace')[-1200:])
        doc=summary([parse(line) for line in result.stdout.decode('utf8').splitlines()])
        if args.write:
            for name,data in artifacts(doc).items():
                (HERE/name).write_text(data,encoding='utf8',newline='\n')
    else:
        require(not args.write,'Supply the trusted app root')
        doc=parse((HERE/'coverage.json').read_text('utf8'))
    print(verify(doc))


if __name__=='__main__':
    main()
