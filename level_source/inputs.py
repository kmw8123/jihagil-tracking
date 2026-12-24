"""Collect previously frozen trajectories, before reading any scoring marks."""
import numpy as np
from paired import cache as paired
from floorflow import v3
from radio_shadow import streams as bridge
from segment_motion import prepare as motion
from reception_path import replay as screens
from signal_match import baseline
from signal_match.train import train_fixes,VAL
from turn_arrival import geometry,replay
from passage_match import selection
from gap_control import prepare as gap
from magnetic_fix import availability as av
from path_align import cache
from . import check,digest

SITE='2022'


def values(path,*keys):
    with np.load(path,allow_pickle=False) as f:
        return tuple(f[k] for k in keys)


def imulevel(o,start):
    cfg=v3.decision().copy()
    wt=cfg.pop('teacher_weight')
    wb=cfg.pop('tree_weight')
    check(wb==0 and not np.isfinite(o['p']).any(),'Unexpected inertial branch')
    p=(1-wt)*v3.model.linear_prob(o)+wt*v3.teacher_prob(o)
    floor=v3.decode(p,o['valid'],start,[0.,1.,2.],o['turn'],**cfg)
    return floor,v3.smooth(p,5)


def freeze():
    early=bridge.ready()
    times=motion.ready()
    controls=screens.ready()
    manifests=replay.read('replay')
    check(manifests['source']==replay.signature(),'Changed controls')
    sealed={}
    for site in VAL:
        for i in range(VAL[site]):
            job=(site,'validation',i)
            plain=baseline.path(job)
            have,=values(plain,'pressure')
            if bool(have):
                continue
            check(site==SITE,'Only 2022 lacked starting pressure')
            t,start,origin,raw,old=values(plain,'t','start','origin','plain','prior')
            t0,data=av.audit.read_walk(site,i)
            check(t0==start[0] and not len(data['PRES']),'Unexpected late pressure')
            flags=av.flags(t0,data,t)
            observed=paired.files(job)[0]
            obs={k:a for k,a in zip(('X','valid','turn','p','t'),values(observed,
                        'obs_X','obs_valid','obs_turn','obs_p','obs_t'),strict=True)}
            np.testing.assert_array_equal(obs['t'],t)
            level,prob=imulevel(obs,start[3])
            np.testing.assert_array_equal(level,raw[:,2])
            sent=bridge.get(job,early)
            sm=motion.load(site,i,times)
            layer=screens.load(site,i,controls)
            for d in (sent,sm,layer):
                np.testing.assert_array_equal(d['t'],t)
                np.testing.assert_allclose(d['origin'],origin,rtol=0.,atol=1.e-8)
            stages={'inertial':raw,'wifi_confirm':old}
            extras={}
            for mode in ('none','sparse','full'):
                prior,view=values(gap.cache(job,mode),'prior','view')
                final,=values(selection.final_file(job,mode),'screen')
                path=replay.path(job,mode)
                check(replay.hashfile(path)==manifests['files'][path.name],'Changed baseline')
                nav,direct,wind=values(path,'baseline','directlink','turnlink')
                stages.update({mode+'_prior':prior,mode+'_view':view,mode+'_select':final,
                        mode+'_pre_ext':nav,mode+'_post_ext':sent[mode],mode:layer[mode+'_'+mode]})
                extras[mode]=(direct,wind,layer[mode+'_pulse'].any(1))
            stages.update(early=sm['early'],grid=sm['grid'],research=sm['ranked'])
            flags.update(valid=obs['valid'],usable_gps=trailing_gps(data,t0,t))
            check(all(x.shape==(len(t),3) and np.isfinite(x).all() for x in stages.values()),
                  'Missing position')
            sealed[site,i]=dict(t=t,origin=origin,start=start,stages=stages,prob=prob,
                     turn=obs['turn'],flags=flags,events=extras,steps=layer['none_v'])
    check(len(sealed)==12 and sum(len(r['t']) for r in sealed.values())==15101,'Coverage')
    for mode in ('none','sparse','full','research'):
        count=0
        for s,i,w in cache.walks(mode):
            if (s,i) not in sealed:
                continue
            row=sealed[s,i]
            np.testing.assert_array_equal(row['t'],w['t'])
            np.testing.assert_array_equal(row['stages'][mode][:,2],w['base'][:,2])
            row['stages'][mode]=w['base']
            count+=1
        check(count==len(sealed),'Cached references')
    return list(sealed.items())


def trailing_gps(data,t0,t):
    raw=av.audit.deduplicate(data['GNSS'],t,t0)
    valid=np.zeros(len(t),bool)
    valid[t.searchsorted(raw[raw[:,3]<=50.,0])]=True
    return av.trailing(valid,20)


def train_map(origin):
    marks=list(train_fixes(SITE))
    check(len(marks)==89,'Training count')
    bank=geometry.fit_map(marks,origin)
    check(len(bank)==13 and sum(a.support for a in bank)==192,'Map changed')
    return bank
