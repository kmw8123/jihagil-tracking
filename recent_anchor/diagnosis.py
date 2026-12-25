"""Post-freeze decomposition of missed horizontal recovery, using no test walks."""
from collections import Counter,defaultdict
import json
import numpy as np
from threadpoolctl import threadpool_limits
from altitude_transfer.pressure import require
from tracking.evaluate import evaluate
from tracking.filter import xy
from . import floor,run,model
from recovery_map import replay,study


def diagnostics(rows,seal):
    proof=json.loads((run.HERE/'floor_freeze.json').read_text('utf8'))
    score=json.loads((run.HERE/'floor.json').read_text('utf8'))
    require(proof==seal and score['signature']==proof['outputs'],'Missing screen freeze')
    idx=run.site.ready()
    groups={s:run.site.training(s,idx) for s in run.site.SITES}
    reg,stat=model.train(groups)
    require(stat==json.loads((run.HERE/'freeze.json').read_text('utf8'))['train'],'Training changed')
    result=defaultdict(Counter)
    for s,i,d,views in rows:
        w=run.site.load(s,run.site.codes(s,'validation')[i],idx)
        b=views['weak_hybrid']
        flag=floor.permit(b)[:,0]
        f=np.where(np.isfinite(b).all(1),b[:,2],np.nan)
        y=study.truth(s,i)
        target=xy(y[1:],d['origin'])
        err=evaluate(w['t'],b,y,d['origin'])
        final=evaluate(w['t'],views['after_transition'],y,d['origin'])
        t=w['t'].searchsorted(y[1:,0],side='right')-1
        q=model.local.inputs(w,len(b))
        z,valid,x=model.context(q,f,t,model.gallery(groups[s]))
        scores=np.zeros(valid.shape)
        scores[valid]=reg.predict(x[valid])
        for k,(pre,same,_) in enumerate(err):
            if not same:
                result['other']['wrong_floor' if np.isfinite(pre) else 'missing']+=1
                continue
            row=result['far' if pre>10. else 'middle' if pre>5. else 'good']
            row['n']+=1
            truth=complex(*target[k])
            distance=abs(z[k]-truth)
            near=valid[k]&(distance<=5.)
            row['at_least_one']+=int(near.any())
            row['two_walks']+=int(near.any(axis=0).sum()>=2)
            row['two_strong']+=int((near&(scores[k]>=.35)).any(axis=0).sum()>=2)
            row['enabled']+=int(flag[t[k]])
            row['final5']+=int(final[k,0]<=5.)
            row['final3']+=int(final[k,0]<=3.)
            row['final_far']+=int(final[k,0]>10.)
            answer=model.vote(z[k],scores[k],valid[k])
            if answer is None:
                row['no_vote']+=1
                continue
            center,peers,quality=answer
            for name,ok in [('winner',abs(center-truth)<=5.),
                      ('supported',peers>=2),('supported_winner',peers>=2 and abs(center-truth)<=5.),
                      ('allowed_winner',flag[t[k]] and peers>=2 and abs(center-truth)<=5.)]:
                row[name]+=int(ok)
            idx_best=np.argmax(np.where(valid[k],scores[k],-1))
            row['highest5']+=int(near.flat[idx_best])
    require(sum(result[k]['n'] for k in ('good','middle','far'))==593 and
            sum(result[k]['final5'] for k in ('good','middle','far'))==524,'Outcome mismatch')
    record=dict(frozen=proof['outputs'],source=replay.stamp('../recent_anchor/diagnosis.py ../recent_anchor/DIAGNOSIS.md'),
                breakdown=dict(result))
    replay.old.save(run.HERE/'diagnosis.json',record)
    print(record)


if __name__=='__main__':
    with threadpool_limits(limits=1):diagnostics(*floor.prepare())
