"""Post-hoc diagnostics of the immutable development replay. No live gate."""
from . import run
from .signals import HERE, require, prior
import json
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits

PATH=HERE/'review.json'
PLAN=HERE/'REVIEW_PLAN.md'


def stamp(path):
    return sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def read(path):
    return json.loads(path.read_text('utf8'))


def first_alarm(rows,t,mask):
    require(len(rows)==len(t)==len(mask),'Cohort')
    use=mask&(t!=0)
    first=np.array([e[0,1] if len(e) else 0 for e,_ in rows],int)
    both=run.flags(rows,'stream').all(1)
    def metrics(z):
        return dict(n=int(z.sum()),right_first=int(np.sum(z&(first==t))),
                    wrong_first=int(np.sum(z&(first==-t))),no_alarm=int(np.sum(z&(first==0))))
    return dict(all=metrics(use),both=metrics(use&both))


def inspect(doc,rows):
    run.verify(doc)
    require(run.signature(rows)==doc['seal']['signature'],'Sealed replay required')
    x,y,who,_=prior.rows('validation',prior.assignment())
    t=run.directions(y)
    missing=x[:,24]==0
    findings={}
    for k,m in [('insufficient_pressure',missing),('with_pressure',~missing),('all',np.ones_like(missing))]:
        findings[k]=dict(people=len(set(who[m])),riders=len(set(who[m&(t!=0)])),
                         records=int(m.sum()),first=first_alarm(rows,t,m))
    g=doc['groups']
    a=g['insufficient_pressure']['stream']['totals']
    b=g['with_pressure']['prior']
    require(a.keys()==b.keys(),'Incompatible aggregates')
    return dict(source=stamp(HERE/'review.py'),plan=stamp(PLAN),original=stamp(run.REPORT),
                sealed=doc['seal']['signature'],subsets=findings,
                participants_both_groups=len(set(who[missing])&set(who[~missing])),
                hindsight_only={k:a[k]+b[k] for k in a},live_gate=False,station_accuracy=False)


def verify(analysis):
    doc=read(run.REPORT)
    run.verify(doc)
    require(analysis['source']==stamp(HERE/'review.py') and analysis['plan']==stamp(PLAN)
            and analysis['sealed']==doc['seal']['signature'] and analysis['original']==stamp(run.REPORT)
            and not analysis['live_gate'] and not analysis['station_accuracy'],'Modified review')
    s=analysis['subsets']
    g=doc['groups']
    for k,b in s.items():
        first=b['first']
        row=g[k]['stream']
        for v in first.values():
            require(v['n']==v['right_first']+v['wrong_first']+v['no_alarm'],'First alarm totals')
        a=first['all']
        d=first['both']
        t=row['totals']
        require(d['no_alarm']==0 and d['n']==row['both'] and
                a['n']==t['elevator'] and a['no_alarm']==t['omitted'] and
                a['right_first']==t['correct_direction_only']+d['right_first'] and
                b['riders']==row['detected']['people'] and
                b['records']==t['other']+t['elevator'] and b['people']==g[k]['people'],'Review mismatch')
    i,j=s['insufficient_pressure'],s['with_pressure']
    require(i['records']+j['records']==s['all']['records']==943 and
            i['people']+j['people']-analysis['participants_both_groups']==s['all']['people']==21,
            'Participant overlap')
    a=g['insufficient_pressure']['stream']['totals']
    b=g['with_pressure']['prior']
    require(analysis['hindsight_only']=={k:a[k]+b[k] for k in a},'Hindsight partition')


def main():
    with threadpool_limits(limits=1):
        doc=read(run.REPORT)
        run.verify(doc)
        rows,seal=run.replay(*run.fit())
        require(seal==doc['seal'],'Replay changed')
        analysis=inspect(doc,rows)
        verify(analysis)
        run.save(PATH,analysis)
        print(analysis['subsets'],analysis['hindsight_only'])


if __name__=='__main__':
    main()
