"""Freeze paired support screens without opening any development labels."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from moving_grid import LOCAL as GRID, SITES, check, digest, schedules as s

HERE=Path(__file__).resolve().parent
LOCAL=GRID.parent/'radio-gate-fixed-v1'
INDEX=LOCAL/'index.json'
REPORT=HERE/'fixed.json'
MODES=('off','sparse','full','dropout')
COMMON=('t','v','base','origin')
PACKET=s.g.learn.h.PACKET
SENSOR=('t','mag','valid')
N=s.g.c.infer.rec.N
ATOL=2.e-4


def version():
    dependencies=('fixed.py ../moving_grid/schedules.py ../moving_grid/receiver.py '
                  '../moving_grid/receiver.json ../moving_grid/generate.py '
                  '../moving_grid/field.py ../moving_grid/decision.py ../route_transfer/infer.py '
                  '../route_transfer/online.py ../motion_radius/learn.py ../station_radius/network.py '
                  '../signal_sequence/history.py ../signal_sequence/prepare.py '
                  '../radius_trail/cache.py ../radius_trail/cache-phone.json')
    return {k:digest(HERE/k) for k in dependencies.split()}


def path(site,i):
    check(site in SITES and type(i) is int and 0<=i<N[site],'Development only')
    return LOCAL/f'{site}-{i}.npz'


def ready():
    info=json.loads(REPORT.read_text('utf8'))
    check(info['source']==version() and info['modes']==list(MODES) and
          info['walks']==63 and info['ticks']==56533 and info['prefix_checks']==252
          and info['index']==digest(INDEX),'Stale support screens')
    index=json.loads(INDEX.read_text('utf8'))
    check(set(index)=={path(site,i).name for site in SITES for i in range(N[site])}
          and len(index)==63,'Incomplete support screens')
    return index


def verify(d):
    expected=set(COMMON)|{m+k for m in MODES for k in ('_view','_pulse')}
    check(set(d)==expected,'Unexpected cache field')
    t=d['t']
    n=len(t)
    check(n>=2 and t.shape==d['v'].shape==(n,) and d['base'].shape==(n,3)
          and all(np.isfinite(d[k]).all() for k in COMMON)
          and (abs(np.diff(t)-.5)<=1.e-6).all(),'Irregular baseline')
    for mode in MODES:
        view,pulse=d[mode+'_view'],d[mode+'_pulse']
        check(view.shape==(n,3) and np.isfinite(view).all() and pulse.shape==(n,2)
              and pulse.dtype==bool,'Malformed support data')
        np.testing.assert_array_equal(view[:,2],d['base'][:,2])
        np.testing.assert_array_equal(view[0],d['base'][0])
        check(not np.any(pulse & ~d['full_pulse']),'Suppression added a packet')
    check(not d['off_pulse'].any() and not d['sparse_pulse'][:,1].any(),'Wrong channel')


def load(site,i,index):
    f=path(site,i)
    check(index[f.name]==digest(f),'Changed support screen')
    with np.load(f,allow_pickle=False) as data:
        d=dict(data)
    verify(d)
    return d


def received_window(t,when):
    """Decide on the receipt clock before rounding to display ticks."""
    elapsed=when-(t[0]-.5)
    return (elapsed>0.) & (when<=t[-1]) & (np.remainder(elapsed,75.)<30.)


def select(w,keys,mode):
    check(mode in MODES and set(w)==set(SENSOR+PACKET),'Unexpected receiver inputs')
    check(w['time'].ndim==1 and np.isfinite(w['time']).all()
          and (np.diff(w['time'])>=0.).all()
          and all(w[k].shape==w['time'].shape for k in PACKET),'Bad packet order')
    if mode!='dropout':
        selected=s.r.select(w,keys,mode)
    else:
        keep=received_window(w['t'],w['time'])
        sliced={k:w[k] for k in SENSOR}|{k:w[k][keep] for k in PACKET}
        selected=s.r.select(sliced,keys,'full')
        # Suppression commutes with training-vocabulary, age and strength filters.
        all_rows=s.r.select(w,keys,'full')
        mask=received_window(w['t'],all_rows['time'])
        for k in PACKET:
            np.testing.assert_array_equal(all_rows[k][mask],selected[k])
    event=selected['time']
    kind=selected['kind']
    ticks=w['t']
    check(((event>ticks[0]-.5)&(event<=ticks[-1])).all() and
          (selected['age']<=5.).all() and (selected['db']>-104.).all() and
          np.isin(kind,[0,1]).all() and all(np.isin(selected['source'][kind==j],keys[j]).all()
                                           for j in (0,1)),'Ineligible packet')
    if mode=='sparse':
        check((kind==0).all() and (np.diff(np.unique(event))>=30.).all(),'Sparse schedule')
    if mode=='off':
        check(not len(event),'Off leakage')
    pulse=np.zeros((len(ticks),2),bool)
    pulse[ticks.searchsorted(event),kind.astype(int)]=True
    return selected,pulse


def support(w,a,net,grid,keys,pulse):
    # Same forward pass as schedules.predict. Peak decoding and recovery are unused.
    p,fresh=s.g.observations(w,a,net,'research',keys)
    np.testing.assert_array_equal(pulse.any(1),fresh)
    track=s.field.replay(grid,p,a['base'],a['v'],fresh)
    return s.e.d.screen(a|track,s.e.d.deterministic(track['x']))


def compare(w,a,mode,net,grid,keys):
    obs,pulse=select(w,keys,mode)
    view=support(obs,a,net,grid,keys,pulse)
    n=len(a['t'])//2
    early,small=select(s.g.c.infer.truncate(w,n),keys,mode)
    cut=s.g.c.infer.truncate(obs,n)
    for key in cut:
        np.testing.assert_array_equal(cut[key],early[key])
    np.testing.assert_array_equal(pulse[:n],small)
    short=support(early,{k:x[:n] for k,x in a.items()},net,grid,keys,small)
    np.testing.assert_allclose(view[:n],short,rtol=0.,atol=ATOL)
    events=obs['time']
    stats=Counter(walks=1,ticks=len(view),ticks_with_reception=int(pulse.any(1).sum()),
                  wifi=int((obs['kind']==0).sum()),ble=int((obs['kind']==1).sum()),
                  times=len(np.unique(events)),wifi_ticks=int(pulse[:,0].sum()),
                  ble_ticks=int(pulse[:,1].sum()),both_ticks=int(pulse.all(1).sum()))
    return view,pulse,stats,float(np.max(abs(view[:n]-short)))


def inputs(site,i,files,prepared):
    # Read only the four common arrays, the field and packet columns.
    f=s.e.cache.path(site,i,'phone')
    check(digest(f)==files[f.name],'Changed prior')
    with np.load(f,allow_pickle=False) as pack:
        common={k:pack[k] for k in COMMON}
    source=s.g.p.path((site,'validation',i))
    check(s.g.p.hashfile(source)==prepared[source.name],'Changed sensor input')
    with np.load(source,allow_pickle=False) as pack:
        check(not {'mark','POSI','z','f'}&set(pack.files),'Unexpected labels')
        w={k:pack[k] for k in SENSOR+PACKET}
    np.testing.assert_array_equal(w['t'],common['t'])
    return common,w


def main():
    check(not LOCAL.exists() and not REPORT.exists() and
          not LOCAL.resolve().is_relative_to(HERE.parent),'Refuse existing or public cache')
    stamp=version()
    prepared=s.g.p.ready()
    files=s.e.cache.ready('phone')
    records={}
    totals={m:Counter() for m in MODES}
    peak={m:0. for m in MODES}
    started=time.monotonic()
    for site in SITES:
        net=s.r.load(site)
        grid,keys=s.g.survey(s.g.p.train(site,prepared),net,'research')
        for i in range(N[site]):
            common,w=inputs(site,i,files,prepared)
            a={k:common[k] for k in ('t','v','base')}
            data=common.copy()
            for mode in MODES:
                view,pulse,stats,error=compare(w,a,mode,net,grid,keys)
                data[mode+'_view']=view
                data[mode+'_pulse']=pulse
                totals[mode].update(stats)
                peak[mode]=max(peak[mode],error)
            verify(data)
            records[site,i]=data
            if len(records)==1 or len(records)%5==0 or i==N[site]-1:
                print('Completed',len(records),totals['full']['ticks'],
                      round(time.monotonic()-started,1),'seconds',flush=True)
    check(len(records)==63 and all(v['walks']==63 and v['ticks']==56533 for v in totals.values())
          and prepared==s.g.p.ready() and files==s.e.cache.ready('phone') and stamp==version(),
          'Missing walks or changed source')
    for mode in s.r.MODES:
        old=s.read('schedule-'+mode)
        check(old['source']==s.version() and all(totals[mode][k]==v for k,v in old['samples'].items()),
              'Different control reception')
    index={}
    LOCAL.mkdir(parents=True,exist_ok=False)
    for (site,i),d in records.items():
        f=path(site,i)
        with f.open('xb') as stream:
            np.savez(stream,**d)
        index[f.name]=digest(f)
        copy=load(site,i,index)
        for key in d:
            np.testing.assert_array_equal(d[key],copy[key])
    with INDEX.open('x',encoding='utf8') as stream:
        json.dump(index,stream,sort_keys=True)
    check(stamp==version(),'Source changed')
    report=dict(source=stamp,index=digest(INDEX),modes=MODES,walks=len(records),ticks=56533,
                prefix_checks=len(records)*len(MODES),prefix_peak_m=peak,counts=totals)
    with REPORT.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    check(index==ready(),'Different saved index')
    print(totals,peak,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
