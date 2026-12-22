"""Check low-motion and timing hypotheses on the same every-seventh training sample."""
import json
try:
    from . import check_imu as d
except ImportError:
    import check_imu as d
np=d.np

def signal_state(a,g,o):
    # Empty bins cannot count as stationary evidence.
    grid=o['t'][:,None]-np.arange(d.HZ-1,-1,-1)[None,:]/d.HZ
    acc,va=d.at(a,grid,.16);gyro,vg=d.at(g,grid,.16)
    sd=d.norm(acc).std(1)
    spin=np.sqrt(np.mean(d.norm(gyro)**2,axis=1))
    quiet=(sd<.13)&(spin<.12)&np.all(va&vg,axis=1)
    return quiet

def run():
    net=dict(np.load(d.NET,allow_pickle=False))
    rows=d.defaultdict(list);N=d.Counter()
    quiet_speeds=[];segments=d.defaultdict(list)
    for path in sorted((d.CACHE/'records/train').glob('*.npz'))[::7]:
        with np.load(d.CACHE/'features/train'/path.name,allow_pickle=False) as f:o=dict(f)
        if not len(o['t']):continue
        with np.load(path,allow_pickle=False) as raw:
            a,g=raw['ACCE'],raw['GYRO']
        still=signal_state(a,g,o)
        v=np.where(o['valid'],d.speed(o['X'],net),0.)
        N['valid_ticks']+=int(o['valid'].sum())
        N['quiet_ticks']+=int(still.sum())
        N['any_quiet_paths']+=int(still.any())
        N['paths']+=1
        quiet_speeds.extend(v[still])
        candidates={'base':v,'zero_quiet':np.where(still,0.,v),'fixed_90pct':.9*v}
        for name,s in candidates.items():
            q=d.evaluate_turns(o,o['turn'],s)
            if q is not None:rows[name].append(q)
        seg=d.segment_check(o,v)
        for key,s in [('all',np.ones(len(seg),bool)),('before30',o['y'][1:,0]<=30),
                      ('after30',o['y'][1:,0]>30),('after60',o['y'][1:,0]>60)]:
            segments[key].append(seg[s])
    counts={}
    for key,mats in segments.items():
        span,truth,estimate,valid=np.vstack(mats).T
        counts[key]={}
        for kind,i in [('any',valid>0),('low_chord',(valid>0)&(truth/span<=.65)),
                       ('high_chord',(valid>0)&(truth/span>1.05))]:
            counts[key][kind]=dict(chord_mps=d.distribution(truth[i]/span[i]),
                    bias_mps=d.distribution((estimate[i]-truth[i])/span[i]),
                    average_bias_mps=float((estimate[i]-truth[i]).sum()/span[i].sum()))
    if len(set(len(r) for r in rows.values()))>1:raise ValueError('Support mismatch')
    result=dict(source='train only, every seventh path',counts=N,quiet_speed_mps=d.distribution(quiet_speeds),
        quiet_distance_m=float(np.sum(quiet_speeds)*.5),chords=counts,variants=d.assess(rows))
    (d.HERE/'low_motion.json').write_text(json.dumps(d.clean(result),indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(result['counts'],result['quiet_speed_mps'])
    print({k:(q['all']['pct5'],q['late']['pct5']) for k,q in result['variants'].items()})
    print(d.clean({t:{k:q['average_bias_mps'] for k,q in m.items()}for t,m in counts.items()}))
if __name__=='__main__':run()
