"""Replay the two mobile IMU branches without receiver events."""
from collections import defaultdict,Counter
import numpy as np
from threadpoolctl import threadpool_limits
from magnetic_visits import strata,stability
from magnetic_visits.replay import OUT,sha,rec,base,baseline,measure,tables,evaluate
from . import streams as st,phone


def source():
    return st.code('PHONE.md','phone.py','mobile.py','streams.py','../magnetic_visits/motion.json',
                   '../magnetic_visits/strata.py','../magnetic_visits/smooth.py',
                   '../magnetic_visits/locate.py','../wall_field/reversal.py','../recorder_channels/evaluate.py')


def main():
    files=source()
    saved=base.read_cache()
    cache=st.jsonfile(OUT/'outputs.json')
    historic=st.jsonfile(st.HERE.parent/'magnetic_visits/motion.json')
    if cache['source']!=stability.signature()['prior']:
        raise ValueError('Frozen visit score changed')
    rows=defaultdict(list)
    motion,switches={},{}
    route,groups=[],{}
    masks=defaultdict(list)
    usage=Counter()
    peak=0.
    checks=0
    for year,n in rec.N.items():
        origin=rec.geo(year)[0]['origin']
        for i in range(n):
            job=year,'validation',i
            path=OUT/f'{year}-{i}.npz'
            raw=rec.file(year,i)
            if sha(path)!=cache['files'][path.name] or sha(raw)!=saved['files'][raw.name]:
                raise ValueError('Changed inputs')
            with np.load(path,allow_pickle=False) as f:
                r={key:f[key] for key in ('z','multi','valid','radio')}
            with np.load(raw,allow_pickle=False) as f:
                gps,off,t=f['both'],f['rotation'],f['t']
            with np.load(baseline.path(job),allow_pickle=False) as f:
                np.testing.assert_allclose(t,f['t'],atol=1.e-7,rtol=0.)
                np.testing.assert_allclose(gps,f['plain'],atol=1.e-6,rtol=0.)
                # First estimate is 0.5s after the shared start. The two filters
                # have already seen one observation and can legitimately differ.
                if max(abs(phone.xy(x)[0]-complex(f['ref'].item())) for x in (gps,off))>1.50001:
                    raise ValueError('Invalid start step')
                v=f['v']
            views,weights=phone.choose(gps,off,v,r)
            end=len(v)//2
            early,c=phone.choose(gps[:end],off[:end],v[:end],{k:x[:end] for k,x in r.items()})
            for a,q in [(views,early),(weights,c)]:
                for k,x in a.items():
                    np.testing.assert_array_equal(x[:end],q[k])
            checks+=1
            for k,value in weights.items():
                usage[k]+=int((value>0.).sum())
            for view in views.values():
                if not np.isfinite(view).all() or not np.array_equal(view[:,2],gps[:,2]):
                    raise ValueError('Missing values or changed levels')
                peak=max(peak,float(abs(np.diff(phone.xy(view))).max()))
            measure(dict(screen=gps,active=v),views,motion,switches)
            # Evaluation only below this point.
            with np.load(rec.source(year,i),allow_pickle=False) as f:
                y=f['POSI']
                gnss=f['GNSS']
            points=base.points(y)
            route.extend([groups.setdefault((year,min(points,points[::-1])),len(groups))]*(len(y)-1))
            masks['below_zero'].append(y[1:,3]<0)
            masks['gap30'].append(~strata.recent(y[1:,0],gnss,30.))
            masks['hand_protocol'].append(np.full(len(y)-1,year in ('2018','2019')))
            masks['change'].append(y[1:,3]!=y[:-1,3])
            masks[year].append(np.ones(len(y)-1,bool))
            for yr in rec.N:
                if yr!=year:
                    masks[yr].append(np.zeros(len(y)-1,bool))
            for k,x in views.items():
                rows[k].append(evaluate(t,x,y,origin))
    data={k:np.vstack(v) for k,v in rows.items()}
    scores={k:tables(v) for k,v in data.items()}
    for key,tag in [('gps','both'),('off','rotation')]:
        if historic['modes'][tag]['scores']['corrected']!=scores[key]:
            raise ValueError('Unpaired observation')
    paired={mode:{k:base.paired(data[mode],x,np.array(route)) for k,x in data.items()} for mode in ('gps','off')}
    groupscores={}
    for k,mask in masks.items():
        ix=np.concatenate(mask)
        groupscores[k]=dict(total=int(ix.sum()),pass5={key:tables(x[ix])['pass5'] for key,x in data.items()})
    for k,s in scores.items():
        info=motion[k]
        info['ratio']=round(info.pop('distance')/info.pop('imu'),6)
        gain=paired['off'][k]['5']
        print(k,s['pass3'],s['pass5'],s['changes_joint'],gain['gain'],gain['loss'],info['reverse'],info['reverse_2s'])
    if len(groups)!=25 or files!=source() or checks!=63 or peak>1.50001:
        raise ValueError('Mobile replay incomplete')
    st.dump(st.HERE/'mobile.json',dict(source=files,checks=checks,peak_step=round(peak,8),gps_positive=usage,
           scores=scores,motion=motion,paired=paired,groups=groupscores))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
