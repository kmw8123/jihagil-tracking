"""Apply the frozen radio-only level policy before opening validation references."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import sklearn

from route_transfer import site17 as site
from altitude_transfer.pressure import switches,require
from altitude_transfer.study import compare,latency
from survey_reverse import cross
from paired.score import evaluate
from . import model

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'aggregate.json'
ARMS = ('damp','scan','trace')


def source():
    names = ('PLAN.md model.py study.py ../survey_reverse/cross.py ../survey_reverse/cross-external.json '
             '../survey_reverse/fusion.py ../survey_reverse/replay.py ../route_transfer/site17.py '
             '../signal_sequence/history.py ../slot_signal/extract.py ../tracking/evaluate.py '
             '../altitude_transfer/study.py ../altitude_transfer/pressure.py ../heldout_sources/ipin2017.py')
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in names.split()}


def features(w,stop):
    t = w['t'][:stop]
    keep = w['time']<=t[-1]
    return dict(t=t,**{k:w[k][keep] for k in model.FIELDS[1:]})


def display(net,w,base,p,power):
    t = w['t'][:len(base)]
    obs = features(w,len(t))
    output = {'damp':base}
    stats = Counter(ticks=len(t),walks=1,scans=0)
    if len(net['levels'])>1 and (not len(p) or p[0,0]>t[0]):
        events = model.scans(obs,net)
        stats.update(scans=len(events[0]))
    else:
        events = None
    for key,exponent in [('scan',None),('trace',power)]:
        votes = model.track(net,events,w['start'][3],len(t),exponent) if events is not None else np.full(len(t),np.nan)
        q,used = model.overlay(base,t,votes,p)
        np.testing.assert_array_equal(base[:,:2],q[:,:2])
        np.testing.assert_array_equal(np.isfinite(base),np.isfinite(q))
        output[key] = q
        stats.update({key+'_eligible':used,key+'_altered':int(((base[:,2]!=q[:,2])&np.isfinite(q[:,2])).sum())})
    return output,stats


def replay(models,meta,manifest):
    locked = []
    counts = defaultdict(Counter)
    _,rows = cross.prepare('external')
    for s,i,row,views in rows:
        name = site.codes(s,'validation')[i]
        w = site.load(s,name,manifest)
        require(not {'mark','z','POSI'}&set(w),'Reference in query')
        np.testing.assert_array_equal(row['t'],w['t'])
        t = w['t']
        with np.load(site.release.SITE/'validation'/(name+'.npz'),allow_pickle=False) as f:
            p = f['PRES']
        require(len(p)==0 or p[0,0]<=t[0],'Late onset requires a separate group')
        eligible = not len(p) and len(models[s]['levels'])>1
        base = views['damp']
        out,stats = display(models[s],w,base,p,meta['power'])
        n = len(t)//2
        short,_ = display(models[s],w,base[:n],p[p[:,0]<=t[n-1]],meta['power'])
        for key in ARMS:
            np.testing.assert_array_equal(short[key],out[key][:n])
            if not eligible:
                np.testing.assert_array_equal(base,out[key])
        group = 'pressure' if len(p) else 'absent'
        for part in ('all',group,*(['eligible'] if eligible else [])):
            counts[part].update(stats)
        locked.append((s,name,t,row['origin'],out,group,eligible))
    return locked,dict(counts)


def grade(locked):
    scores = defaultdict(list)
    flags = defaultdict(list)
    movement = defaultdict(lambda:defaultdict(Counter))
    for s,name,t,origin,out,group,eligible in locked:
        require(name in site.codes(s,'validation'),'Development only')
        with np.load(site.release.SITE/'validation'/(name+'.npz'),allow_pickle=False) as file:
            y = file['POSI']
        change = np.diff(y[:,3])!=0
        for key,test in [('all',True),('pressure',group=='pressure'),('absent',group=='absent'),
                         ('eligible',eligible),*((k,k==s) for k in site.SITES)]:
            flags[key].append(np.full(len(change),test,bool))
            if test:
                for arm,view in out.items():
                    movement[key][arm].update(switches(view[:,2]))
        flags['change'].append(change)
        flags['same'].append(~change)
        flags['eligible_change'].append(change & eligible)
        flags['eligible_same'].append(~change & eligible)
        for arm,view in out.items():
            e = evaluate(t,view,y,origin)
            scores[arm].append(e)
            for k in ('all',group,*(['eligible'] if eligible else [])):
                movement[k][arm].update(latency(t,view[:,2],y,e[:,1]))
    x = {k:np.vstack(r) for k,r in scores.items()}
    results = {}
    for key,masks in flags.items():
        take = np.concatenate(masks)
        results[key] = {arm:compare(x['damp'][take],x[arm][take]) for arm in ARMS[1:]}
    return results,{k:dict(v) for k,v in movement.items()}


def verify(doc):
    train = doc['training']
    groups = doc['groups']
    counts = doc['counts']
    require(doc['source']==source() and model.choose(train['cv'])==train['power'] and
            sum(v['records'] for v in train['buildings'].values())==25 and
            all(v['walks']==16 for v in train['cv'].values()),'Source or fit drift')
    require(counts['all']['ticks']==14739 and counts['all']['walks']==9 and
            counts['pressure']['walks']==5 and counts['absent']['walks']==4 and
            counts['eligible']['walks']==2,'Unexpected input population')
    controls = json.loads((HERE.parent/'survey_reverse/cross-external.json').read_text('utf8'))
    frozen = controls['groups']['altitude']['groups']['all']['damp']
    for arm in ARMS[1:]:
        a = groups['all'][arm]
        require(a['n']==frozen['points']==607 and a['missing']==frozen['missing']==2 and
                a['floor']['old']==frozen['floor']==543 and a['joint3']['old']==frozen['pass3']==327 and
                a['joint5']['old']==frozen['pass5']==441 and groups['change'][arm]['n']==39 and
                groups['change'][arm]['joint5']['old']==frozen['change5'] and
                groups['absent'][arm]['n']==312 and groups['eligible'][arm]['n']==164,'Changed controls')
        require(counts['all'][arm+'_altered']==counts['eligible'][arm+'_altered'],'Scope')
        for name,methods in groups.items():
            entry = methods[arm]
            for key in ('floor','joint3','joint5'):
                v = entry[key]
                require(v['old']+v['gain']==v['new']+v['loss'] and 0<=v['loss']<=v['old']
                        and 0<=v['gain']<=entry['n']-entry['missing']-v['old'],'Unpaired counts')
                if name in ('pressure','CAR','UJITI'):
                    require(v['gain']==v['loss']==0,'Guarded floor changed')
        for full,parts in [('all',site.SITES),('all',('pressure','absent')),('all',('change','same')),
                           ('eligible',('eligible_change','eligible_same'))]:
            for key in ('floor','joint3','joint5'):
                for label,n in groups[full][arm][key].items():
                    require(sum(groups[x][arm][key][label] for x in parts)==n,'Nonadditive scores')
    for key,c in [('all','change'),('eligible','eligible_change')]:
        for arm in ARMS:
            v = doc['activity'][key][arm]
            g = groups[c]['trace' if arm=='damp' else arm]
            require(v['first']==g['n']==v['hit']+v['by10']+v['censored']+v['not_seen'] and
                    v['hit']==g['floor']['old' if arm=='damp' else 'new'] and
                    0<=v['returns10']<=v['switches'] and v['by5']<=v['by10'],'Activity')


def main():
    stamp = source()
    manifest = site.ready()
    models,training = model.fit({s:site.training(s,manifest) for s in site.SITES})
    print('Training',training,flush=True)
    locked,counts = replay(models,training,manifest)
    groups,activity = grade(locked)
    doc = dict(source=stamp,training=training,counts=counts,groups=groups,
               activity=activity,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__))
    verify(doc)
    if OUTPUT.exists():
        require(doc==json.loads(OUTPUT.read_text('utf8')),'Changed aggregate')
    else:
        with OUTPUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write('\n')
    print('Verified all references',groups['all'],activity['all'])


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
