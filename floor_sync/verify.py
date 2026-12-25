"""Verify all synthetic windows and the PC fix without exporting user or map coordinates."""
from pathlib import Path
from hashlib import sha256
import sys,json

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text('utf-8-sig'))

def check(ok,reason='Inconsistent evidence'):
    if not ok:raise ValueError(reason)

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def verify():
    original,first,other,pace=[read(HERE/f) for f in ['report.json','isolated.json','additional.json','pace.json']]
    registry=read(HERE.parent/'station_system/coverage.json')
    for doc in [original,first,other,pace]:
        check(doc['engine']==original['engine'])
        for name,digest in doc['inputs'].items():
            check(sha256((HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest,name)
    ids={k for k,d in registry['stations'].items() if d['key'].startswith('l1-')}
    for doc in [original,first,pace]:
        check({v['id'] for v in doc['stations']}==ids and len(doc['stations'])==102)
    check(original['total']['normal']==registry['totals']['normal']==1987)
    check(original['total']['errors']==original['total']['unlabelled']==0)
    check(sum(original['total'][k] for k in ['test','short','nearby'])==6068)
    check({r['id'] for r in other['stations']}=={r['id'] for r in original['stations']
            if r['stats']['short']+r['stats']['nearby']})
    for doc,size in [(first,1140),(other,256)]:
        check(sum(v['count'] for v in doc['stations'])==size==doc['counts']['total'])
        for name,c in doc['cases'].items():
            check(c['n']==size and c['old']+c['fixed']-c['lost']==c['trial'])
            for i,key in enumerate(['old','trial','fixed','lost','wrong','pending']):
                check(sum(v['cases'][name][i] for v in doc['stations'])==c[key])
            for key,n in c.items():
                check(sum(t[name][key] for t in doc['kinds'].values())==n)
            check(c['trial3']<=c['trial5']<=c['ticks']-c['pending']-c['wrong'])
            check(c['old3']<=c['old5']<=c['ticks']-c['oldPending']-c['oldWrong'])
    for name,c in pace['cases'].items():
        check(c['n']==1140 and c['resume']==sum(r['counts'][name] for r in pace['stations']))
        check(c['pass3']<=c['pass5']<=c['ticks']-c['pending']-c['wrong'])
    out={}
    for name,r in first['cases'].items():
        b=other['cases'][name]
        q={k:v+b[k] for k,v in r.items()}
        q['joint5']=round(100*q['trial5']/q['ticks'],3)
        q['prior5']=round(100*q['old5']/q['ticks'],3)
        q['end_pct']=round(100*q['trial']/q['n'],3)
        out[name]=q
    return out

def current(app):
    folder=app/'artifacts/line1/dec25'
    ny=folder/'namyeong-boundary'
    station=Path('line1-physical/st-1002')
    meta=read(ny/'report.json')
    before=ny/'prior/st-1002/surface.bin'
    after=app/'public'/station/'surface.bin'
    for key,digest in read(ny/'released.json').items():
        check(sha(app/key)==digest)
    for prefix in ['dist','release/StationGuide/resources/app/dist']:
        for k in ['surface.bin','walk.json','scene.bin']:
            check(sha(app/prefix/station/k)==sha(app/'public'/station/k))
    old,new=before.read_bytes(),after.read_bytes()
    check(len(old)==len(new)==58350*8)
    changed=[i for i,(a,b) in enumerate(zip(old,new,strict=True)) if a!=b]
    check(len(changed)==46 and all(i%8==6 and old[i]==0 and new[i]==1 for i in changed))
    check(changed==[8*i+6 for i in read(ny/'evidence.json')['cells']])
    check([v['sameLevelHeight'] for v in meta['views']]==[48,0])
    check(len(meta['newTests'])==6 and len(meta['controls'])==2)
    for row in meta['controls']:
        check(row['phases']==[['1F','2F','1F','2F'],['1F','2F']])
        check(row['original']==row['trial'] and all(t['paid']==1 and not t['rides'] for t in row['trial']))
    # Keep archived lift runs immutable. The only geometry version change is
    # at the station without lift links. Do not assert that those runs are new.
    locked=read(HERE.parent/'lift_map/report.json')['stats']
    reg=read(HERE.parent/'station_system/coverage.json')['stations']
    check(locked['st-1002']['links']==0==reg['st-1002']['lifts'])
    check([c['digest'] for c in meta['checks']]==[locked['st-1002']['map'],reg['st-1002']['digest']])
    for t in read(HERE/'report.json')['stations']:
        key=t['id']
        window=folder/'floor-clock-02'/(key+'.json')
        check(t['source']==sha(window) and read(window)['digest']==reg[key]['digest'],key)
    j5=folder/'jongno3-transfer'
    stage=read(j5/'chain.json')
    check(not stage['public'] and stage['endToEnd']==0 and len(stage['rows'])==18)
    check(sha(app/'src/domain/physicalWalk.ts')==stage['sourceHash'] or
          sha256((app/'src/domain/physicalWalk.ts').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==stage['sourceHash'])
    for r in stage['rows']:
        check(r['outside480']==83 and r['maxDeltaMm']<=8)
        for name in ('solo','detour'):
            check(r[name]['paid']==1 and r[name]['rides']==2 and r[name]['off']==(name=='detour'))
    trial=read(j5/'regression.json')
    check(not trial['errors'] and len(trial['rows'])==128 and trial['normalCount']==96)
    check(sum(len(r[0]['wallHits']) for r in read(j5/'check.json').values())==2)
    check(all(not r[1]['wallHits'] for r in read(j5/'check.json').values()))
    j3=read(folder/'jongno3-exit8/corridor.json')['results']
    check(len(j3)==2)
    for v in j3:
        check(v['reachable']==v['scanned']==38 and v['bypass']==0 and len(v['example'])==3)
        for q in v['example']:
            for label in ['normal','detour']:
                check(q[label]['paid']==q[label]['rides']==1 and q[label]['off']==(label=='detour'))
    return dict(changed=len(changed),existing=len(trial['rows']),conditional=len(stage['rows']),
                registered_change=0,independent_field_evidence=False)

if __name__=='__main__':
    for name,row in verify().items():
        print(name,*(row[k] for k in ['n','trial','old','lost','end_pct','ticks','trial5','prior5','joint5','wrong']))
    if len(sys.argv)>1:print(current(Path(sys.argv[1]).resolve()))
