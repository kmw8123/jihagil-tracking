"""Use the independent bearing filter as a velocity observation only."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from turn_arrival.evaluate import measure
from aihub71420.glide import cap
from . import control as c,particles,train,score,radio


def render(s,v):
    y=s.copy()
    pos=complex(*s[0,:2])
    for i in range(1,len(s)):
        raw=complex(*s[i,:2])
        target=raw if s[i,2]!=s[i-1,2] else raw+cap(.5*(pos+v[i]-raw),1.5)
        pos+=cap(target-pos,1.5)
        y[i,:2]=pos.real,pos.imag
    return y


def views(s,v,particle=None,mask=None):
    states=dict(baseline=s,ema=render(s,np.zeros_like(v)),step=render(s,v))
    if particle is not None:
        drift=particle[1]
        states.update(fill=render(s,np.where(mask,drift,v)),bank=render(s,drift))
    return states


def source():
    return {k:c.hashfile(c.HERE/(k+'.py')) for k in ('velocity','particles')}|dict(
        radio=radio.signature(),control=c.source())


def main():
    ctrl,_=train.check()
    obs=c.load('radio')
    src=source()
    if obs['source']!=src['radio']:
        raise ValueError('Radio changed')
    stats={m:{} for m in c.MODES}
    counts={m:{} for m in c.MODES}
    rows={m:[] for m in c.MODES}
    solo=[]
    checks=0
    stress=[]
    host=score.prior()
    out=dict(source=src,modes={})
    for i,job in enumerate(c.pm.jobs()):
        w=c.inputs(job,ctrl['files'])
        r=c.verified(radio.path(job),obs['files'])
        s=w['fast']
        np.testing.assert_array_equal(w['full'][:,2],s[:,2])
        np.testing.assert_allclose(w['full'][0],s[0],atol=1.e-6)
        bank=particles.propose(complex(*s[0,:2]),s[:,2],r,{})
        stress.append(c.ctl.score_walk(job,w,dict(baseline=particles.render(s,bank,None))))
        blank=(r['active']==0j)&r['absent']&(abs(r['arc'])>1.e-6)
        for j,m in enumerate(c.MODES):
            a=w[m]
            v=w['v'][j]
            use=m in ('full','fast')
            if use:
                np.testing.assert_array_equal(r['active'],v)
            result=views(a,v,bank if use else None,blank)
            n=len(s)//2
            early=views(a[:n],v[:n],tuple(x[:n] for x in bank) if use else None,blank[:n])
            for k,part in early.items():
                np.testing.assert_allclose(result[k][:n],part,atol=1.e-8,rtol=0)
            checks+=1
            measure(dict(screen=a,active=v),result,stats[m],counts[m])
            entry=c.ctl.score_walk(job,w,result)
            rows[m].append(entry)
            if m=='fast' and blank.any():
                solo.append(entry)
        if i%10==0:
            print('walks',i+1,flush=True)
    compare=json.loads((c.HERE/'particles.json').read_text('utf8'))['forced']['scores']['bank']
    alignment=c.ctl.summary(stress)['baseline']
    if any(alignment[k]!=v for k,v in compare.items() if k!='vs_baseline'):
        raise ValueError('Different bearing stream')
    out.update(checks=checks,affected=c.ctl.summary(solo))
    for m in c.MODES:
        summary=c.ctl.summary(rows[m])
        ref=host[m]['scores']['propagated']
        if any(summary['baseline'][k]!=v for k,v in ref.items() if k!='vs_baseline'):
            raise ValueError('Different baseline')
        for name,r in summary.items():
            a=stats[m][name]
            a['ratio']=round(a.pop('distance')/a.pop('imu'),6)
            print(m,name,r['pass3'],r['pass5'],r['changes_joint'],a['reverse'],a['reverse_2s'])
        out['modes'][m]=dict(scores=summary,motion=stats[m])
    if src!=source() or checks!=252:
        raise ValueError('Source changed')
    (c.HERE/'velocity.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
