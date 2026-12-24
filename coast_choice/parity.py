"""Compare JS and Python on the same development input, with no reference labels."""
from collections import Counter
import json
import os
import subprocess
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import evaluate as ev,engine,model as m,check,stamp,save,read,HERE,MODES


def vec(x):
    return [float(a) for a in x] if np.isfinite(x).all() else None


def pair(z):
    return [float(z.real),float(z.imag)] if np.isfinite(z) else None


def packet(a,view,old):
    frames=[]
    for k,t in enumerate(a['t']):
        frame=dict(t=float(t),old=vec(old[k]),view=vec(view[k]),s=vec(a['s'][k]),v=pair(a['v'][k]),
                   z=None,score=None)
        if k%2==0:
            frame['z']=[pair(z) for z in a['z'][k//2]]
            frame['score']=[float(q) if np.isfinite(q) else None for q in a['score'][k//2]]
        frames.append(frame)
    return frames


def compare(a,view,old,reply,predict,boundary):
    check(len(reply)==len(old),'Missing replies')
    choice=m.rank(a,view,old,predict)
    target,gain,col=choice
    primary=m.display(a,old,choice,boundary)[0]
    fixed=m.display(a,old,choice,.05)[0]
    count=Counter(ticks=len(old),walks=1)
    peak=Counter()
    for j,(screen,score,index,goal,fallback) in enumerate(reply):
        for key,x,y in (('primary',screen,primary[j]),('fixed',fallback,fixed[j])):
            check((x is None)==(not np.isfinite(y).all()),'Availability changed')
            if x is not None:
                check(len(x)==3 and x[2]==y[2],'Floor mismatch')
                d=abs(complex(x[0]-y[0],x[1]-y[1]))
                peak[key]=max(peak[key],d)
                count[key+'_different']+=int(d>1.e-6)
        valid=np.isfinite(gain[j])
        count['valid']+=int(valid)
        if valid and score is not None and index is not None and goal is not None:
            difference=abs(gain[j]-score)
            shift=abs(target[j]-complex(*goal))
            peak['score']=max(peak['score'],float(difference))
            peak['goal']=max(peak['goal'],float(shift))
            count['index_diff']+=int(index!=col[j])
            count['goal_diff']+=int(shift>1.e-6)
            count['score_diff']+=int(difference>1.e-10)
        elif not valid and score is None and index is None and goal is None:
            continue
        else:
            count['availability_diff']+=1
    return count,peak


def main(mode):
    check(mode in MODES,'Wrong data')
    kind='phone' if mode=='phone' else 'research'
    source=ev.version(mode,kind)|stamp('parity.py parity.mjs stream.mjs')
    doc=read('weights-'+kind)
    predict=engine.compile_bank(doc['model'])
    counts=Counter()
    peaks=Counter()
    env=dict(os.environ,NODE_DISABLE_COMPILE_CACHE='1')
    env.pop('NODE_OPTIONS',None)
    with subprocess.Popen(['node',str(HERE/'parity.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          text=True,encoding='utf8',env=env) as node:
        def send(val):
            node.stdin.write(json.dumps(val,allow_nan=False,separators=(',',':'))+'\n')
            node.stdin.flush()
            return node.stdout.readline().strip()
        check(send(doc)=='ready','Invalid JS model')
        for site,i,a,view,old,_ in ev.prior.inputs(mode):
            out=json.loads(send(packet(a,view,old)))
            tally,peak=compare(a,view,old,out,predict,doc['threshold'])
            counts.update(tally)
            for k,v in peak.items():
                peaks[k]=max(peaks[k],v)
            if i==0:
                print(mode,site,counts['ticks'],flush=True)
        node.stdin.close()
        check(node.wait(timeout=60)==0,'Node failed')
    print(mode,counts,peaks,flush=True)
    check(counts['ticks']==(14739 if mode=='external' else 56533)
          and counts['walks']==(9 if mode=='external' else 63),'Incomplete stream')
    check(source==stamp(' '.join(source)),'Sources changed')
    save('parity-'+mode,dict(source=source,mode=mode,counts=counts,max_abs=peaks))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
