"""Cross-runtime replay using private local pipes. No scoring markers are read."""
from collections import Counter
from contextlib import contextmanager
import json
import subprocess
from . import HERE,ARMS,MODES,ATOL,check,read,hashes


@contextmanager
def worker():
    # The adapter sees only a walk's estimated inputs. No keys or source clocks.
    with subprocess.Popen(['node',str(HERE/'check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                          encoding='ascii',bufsize=1) as proc:
        def compare(stress,start,rows):
            message=dict(stress=stress,start=[start.real,start.imag],rows=rows)
            proc.stdin.write(json.dumps(message,allow_nan=False,separators=(',',':'))+'\n')
            line=proc.stdout.readline()
            check(line.endswith('\n'),'No JS reply')
            return json.loads(line)
        try:
            yield compare
        finally:
            proc.stdin.close()
            check(proc.wait(timeout=30)==0,'Local adapter error')


def observations(s,i,t):
    import numpy as np
    from yaw_anchor import switch
    a,b,c,_=switch.sensors.paths((s,'validation',i))
    with np.load(a if s=='2018' else b,allow_pickle=False) as f,np.load(c,allow_pickle=False) as m:
        h=f['AHRS' if s=='2018' else 'a'][:,0]
        magnetic=m['MAGN'][:,0]
    def events(x):
        check(np.all(np.isfinite(x)) and np.all(np.diff(x)>=0),'Unordered observations')
        # Place each observation on the first completed tick at or after receipt.
        present=np.zeros(len(t)+1,bool)
        present[np.searchsorted(t,x)]=True
        return present[:-1]
    return events(h),events(magnetic),switch.missing(t,h,magnetic)


def replay(compare,start,base,target,level,h,m,active,stress):
    import numpy as np
    from yaw_anchor import motion
    rows=np.column_stack((base.real,base.imag,level,target.real,target.imag)).tolist()
    for row,heading,magnetic in zip(rows,h,m,strict=True):
        row.extend((bool(heading),bool(magnetic)))
    actual=compare(stress,start,rows)
    check(set(actual)==set(ARMS),'Incomplete controls')
    summary={}
    for arm in ARMS:
        expected,brakes=motion.display(start,base,active,target,arm)
        x=np.asarray(actual[arm],float)
        check(x.shape==(len(base),5) and np.isfinite(x).all(),'Unexpected display output')
        xy=x[:,0]+1j*x[:,1]
        discrepancy=float(np.max(abs(xy-expected)))
        check(discrepancy<=ATOL,'Position mismatch')
        check(np.array_equal(active,x[:,3]),'Branch mismatch')
        check(np.array_equal(level,x[:,4]),'Level mismatch')
        before=np.r_[start,expected[:-1]]
        prev=np.r_[0j,np.diff(before)]
        held=active & motion.reverse(prev,target-before) & (arm=='brake')
        check(int(held.sum())==brakes and np.array_equal(held,x[:,2]),'Brake mismatch')
        check(np.max(abs(np.diff(np.r_[start,xy])))<=1.5+ATOL,'Step exceeded speed limit')
        counts=motion.stats(xy,brakes,active,target)
        summary[arm]={k:int(counts[k]) for k in ('ticks','changes','brakes','direct','within_two')}
        summary[arm]['max_abs_m']=discrepancy
    return summary


def run():
    import numpy as np
    from yaw_anchor import motion,switch,freeze
    src=hashes()
    saved=read('../yaw_anchor/motion')
    check(saved['source']==motion.version() and read('../yaw_anchor/switch')['source']==switch.version(),
          'Outdated reference')
    rows=freeze.all_paths()
    originals,_=switch.prev.prepare()
    totals=Counter()
    result={k:{m:{a:Counter() for a in ARMS} for m in modes} for k,modes in MODES.items()}
    with worker() as compare:
        for (s,i),(w,path) in rows.items():
            t=w['t']
            h,b,missing=observations(s,i,t)
            totals.update(walks=1,ticks=len(t),affected=int(missing.any()),active=int(missing.sum()))
            for group,modes in MODES.items():
                stress=group=='stress'
                for k in modes:
                    if stress:
                        start=w['begin'].item()
                        base=np.full(len(t),start)
                        level=w['f']
                        active=np.ones(len(t),bool)
                        target=path[k+'_joint']
                    else:
                        times,origin,_,methods=originals[k][s,i]
                        check(np.allclose(times,t,atol=1.e-7,rtol=0.) and
                              np.allclose(origin,w['origin'],atol=1.e-7,rtol=0.),'Timeline changed')
                        old=methods['location']
                        base=old[:,0]+1j*old[:,1]
                        start=base[0]
                        level=old[:,2]
                        active=missing
                        target=path[switch.MAP[k]+'_joint']
                    summary=replay(compare,start,base,target,level,h,b,active,stress)
                    for arm,values in summary.items():
                        counter=result[group][k][arm]
                        counter['max_abs_m']=max(counter['max_abs_m'],values.pop('max_abs_m'))
                        counter.update(values)
            if totals['walks']%15==0:
                print('Compared',totals['walks'],'walks',flush=True)
    for group,modes in result.items():
        for k,arms in modes.items():
            for arm,c in arms.items():
                ref=saved['groups'][group][k][arm]
                check(all(ref[key]==v for key,v in c.items() if key!='max_abs_m'),'Display counters changed')
    check(src==hashes(),'Source changed during replay')
    return dict(source=src,controls=totals,groups=result,tolerance_m=ATOL)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        report=run()
    path=HERE/'parity.json'
    if path.exists():
        check(read('parity')==report,'Replay changed')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')
    print(dict(report['controls']))
