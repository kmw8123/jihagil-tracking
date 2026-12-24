"""Training-map and sensor diagnosis of previously frozen development predictions."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from radio_gate.evaluate import ev
from . import HERE,check,digest,read,seal
from . import inputs as src,diagnostics as d

ORDER={
    'none':('inertial','none_prior','none_view','none_select','none_pre_ext','none_post_ext','none'),
    'sparse':('inertial','sparse_prior','sparse_view','sparse_select','sparse_pre_ext','sparse_post_ext','sparse'),
    'full':('inertial','wifi_confirm','full_prior','full_view','full_select','full_pre_ext','full_post_ext','full')}
ORDER['research']=ORDER['full']+('early','grid','research')


def version():
    names=('__init__.py inputs.py diagnostics.py audit.py verify.py ../tests/test_level_source.py '
           '../paired/cache.py ../floorflow/v3.py ../floorflow/model.py ../floors/model.py '
           '../floorflow/teacher_v3.json ../floorflow/decision_v3.json ../floors/linear_2022.json '
           '../signal_match/baseline.py ../step_vector/run.py ../paired/channel.py ../fix_trust/validate.py '
           '../gap_control/prepare.py ../passage_match/selection.py ../route_lattice/joint.py '
           '../landing_context/guard.py ../landing_context/corroborated.py ../turn_arrival/geometry.py '
           '../turn_arrival/replay.py ../turn_arrival/guard.py ../turn_arrival/exterior.py '
           '../wall_field/control.py ../radio_shadow/streams.py ../reception_path/replay.py '
           '../reception_path/screens.json ../route_transfer/combined.py ../route_transfer/handoff.py '
           '../history_rank/diagnose.py ../segment_motion/prepare.py ../segment_motion/streams.json '
           '../path_align/cache.py ../route_transfer/evaluate.py ../tracking/train.py '
           '../timing_guard/audit.py ../magnetic_fix/availability.py ../magnetic_fix/availability.json ')
    return {k:digest(HERE/k) for k in (names+' '.join('../path_align/dev-'+m+'.json' for m in ORDER)).split()}


def trace(stages,names,j,y):
    truth=y[1:,3]
    changed=np.diff(y[:,3])!=0
    prev=None
    out={}
    owner=np.full(len(j),-1)
    for rank,key in enumerate(names):
        f=stages[key][:,2]
        bad=f[j]!=truth
        c=Counter(errors=int(bad.sum()),changed_errors=int((changed&bad).sum()),
                  switches=int((np.diff(np.r_[y[0,3],f])!=0).sum()))
        if prev is not None:
            previous=prev[j]!=truth
            c.update(gained=int((previous&~bad).sum()),lost=int((~previous&bad).sum()),
                     altered=int((prev!=f).sum()),marker_changes=int((prev[j]!=f[j]).sum()))
        owner[(owner<0)&bad]=rank
        owner[~bad]=-1
        prev=f
        out[key]=c
    for rank,key in enumerate(names):
        out[key]['unresolved']=int((owner==rank).sum())
    return out


def conditions(w,mode,j,y):
    branch='full' if mode=='research' else mode
    xy=d.xy(y[1:],w['origin'])
    q=w['stages'][mode][j]
    gap=np.linalg.norm(q[:,:2]-xy,axis=1)
    changed=np.diff(y[:,3])!=0
    error=q[:,2]!=y[1:,3]
    match=gap<=5.
    attrs={k:w['flags'][k] for k in ('heading','valid','gps_10s','usable_gps')}
    pulse=w['events'][branch][2]
    attrs['radio_10s']=src.av.trailing(pulse,20)
    attrs['changed']=changed
    attrs['all']=np.ones(len(j),bool)
    out={}
    for key,val in attrs.items():
        values=val if key in ('changed','all') else val[j]
        for yes in ((True,) if key=='all' else (True,False)):
            mask=values==yes
            out[key+('' if yes else '_absent')]=Counter(
                    marks=int(mask.sum()),floor_error=int((mask&error).sum()),
                    both_wrong=int((mask&~match&error).sum()),
                    only_floor=int((mask&match&error).sum()),
                    only_xy=int((mask&~match&~error).sum()),
                    pass5=int((mask&match&~error).sum()))
    return out


def merge(dst,rows):
    for key,c in rows.items():
        dst.setdefault(key,Counter()).update(c)


def analyze(records,bank):
    details={k:dict(stages={},sensors={},persistence=Counter(),longest=0) for k in ORDER}
    evidence={k:{} for k in ('none','research')}
    paired=Counter()
    coverage=Counter(survey_links=len(bank),training_support=sum(a.support for a in bank))
    for (site,i),w in records:
        y=ev.truth(site,i)
        t=w['t']
        j=d.indices(t,y)
        check(site==src.SITE and y[0,3]==w['start'][3] and not w['flags']['pressure'].any(),
              'Wrong record')
        states=d.state(w)
        coverage.update(walks=1,ticks=len(t),marks=len(j),changed=int((np.diff(y[:,3])!=0).sum()))
        for mode,trail in ORDER.items():
            dest=details[mode]
            merge(dest['stages'],trace(w['stages'],trail,j,y))
            merge(dest['sensors'],conditions(w,mode,j,y))
            pulses,longest=d.mistake(t,j,y,w['stages'][mode])
            dest['persistence'].update(pulses)
            dest['longest']=max(dest['longest'],longest)
            if mode in evidence:
                for key,counts in d.geometry_evidence(bank,w,y,j,mode,states):
                    evidence[mode].setdefault(key,Counter()).update(counts)
        no,yes=[w['stages'][m][j,2]!=y[1:,3] for m in ('none','research')]
        paired.update(neither=int((~no&~yes).sum()),both=int((no&yes).sum()),
                      none_only=int((no&~yes).sum()),research_only=int((~no&yes).sum()))
    return dict(coverage=coverage,branches=details,evidence=evidence,paired_errors=paired)


def main():
    from .verify import verify
    src_hash=version()
    rows=src.freeze()
    origin=rows[0][1]['origin']
    for _,r in rows:
        np.testing.assert_array_equal(r['origin'],origin)
    bank=src.train_map(origin)
    report=dict(source=src_hash,**analyze(rows,bank))
    verify(report)
    seal('results',report)
    print(report['coverage'],report['paired_errors'])
    for key in ('none','research'):
        print(key,report['branches'][key]['persistence'],report['evidence'][key]['change_error'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
