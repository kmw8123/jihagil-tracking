"""Check JavaScript confidence and display with live-format messages and real sensor replays."""
import struct,subprocess,sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import bundle,calibrate as c,quality,portable,stamp,read,save,check,HERE


def version(mode):
    return c.version(mode)|stamp('mobile.mjs node_replay.mjs bundle.py portable.py browser_check.py '
                                 'release.json calibrated-'+mode+'.json')


def pack_frame(a,chart):
    v=a['v']
    frame=np.c_[a['t'],a['base'][:,2],a['base'][:,:2],a['raw_graph'][:,:2],
                a['raw_near'][:,:2],v.real,v.imag,a['fresh'],a['x_graph'],a['x_near'],chart]
    check(frame.shape==(len(v),29),'Input mismatch')
    return struct.pack('<I',len(frame))+frame.astype('<f8').tobytes()


def execute(blob,frames):
    source=struct.pack('<I',len(blob))+blob+b''.join(frames)
    proc=subprocess.run(['node',str(HERE/'node_replay.mjs')],input=source,stdout=subprocess.PIPE,check=True)
    return np.frombuffer(proc.stdout,dtype='<f8').reshape(-1,6)


def main(mode):
    version0=version(mode)
    key=c.training(mode)
    model=portable.load(key)
    blob=bundle.pack(key)
    files=c.e.p.ready(mode)
    grade=c.e.Grade(mode)
    checks=frames=0
    timings=[]
    diffs=[]
    pred_diffs=[]
    flips={'3':0,'5':0}
    for s in c.e.p.sites(mode):
        layers=c.t.load(s) if mode!='external' else {}
        walks=[]
        payload=[]
        for i in range(c.e.p.count(s)):
            a=c.e.p.load(mode,s,i,files)
            x=quality.features(quality.inputs(a),layers)['drawing']
            payload.append(pack_frame(a,x[:,90:96]))
            prob=model.predict(x)
            reference=quality.display(a,prob)
            walks.append((a,reference,prob))
        out=execute(blob,payload)
        j=0
        for i,(a,ref,score) in enumerate(walks):
            n=len(ref)
            received=out[j:j+n]
            j+=n
            view=received[:,:3]
            np.testing.assert_array_equal(ref[:,2],view[:,2])
            valid=np.isfinite(ref).all(1)
            check(np.array_equal(valid,np.isfinite(received[:,3:5]).all(1)),'Missing predictions')
            diffs.append(np.linalg.norm(view[valid,:2]-ref[valid,:2],axis=1))
            pred_diffs.append(abs(received[valid,3:5]-score[valid]).max(1))
            timings.append(received[:,5])
            grade.add(s,i,a,dict(prior=a['base'],reference=ref,browser=view))
            for r in flips:
                old=grade.records['reference'][-1]
                new=grade.records['browser'][-1]
                flips[r]+=int((c.e.ev.success(old,float(r))!=c.e.ev.success(new,float(r))).sum())
            frames+=n
            checks+=1
        check(j==len(out),'Dropped frame')
        print(mode,s,frames,max(d.max() for d in diffs),flips,flush=True)
    result=grade.result([('reference','browser')])
    ref=read('calibrated-'+mode)
    check(result['values']['reference']==ref['values']['drawing'] and version0==version(mode)
          and files==c.e.p.ready(mode),'Changed baseline')
    error=np.concatenate(diffs)
    post=np.concatenate(pred_diffs)
    ms=np.concatenate(timings)
    stats=dict(ticks=frames,walks=checks,valid=len(error),flips=flips,max_m=float(error.max()),
               over_mm=int((error>.001).sum()),different_scores=int((post>1.e-10).sum()),
               peak_score_difference=float(post.max()),ms={str(i):round(float(np.percentile(ms,i)),6)
                                                          for i in (50,95,99,100)})
    print(stats)
    save('browser-'+mode,dict(source=version0,playback=stats,**result))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
