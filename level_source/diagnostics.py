"""Post-score diagnostics. No estimate is updated with a validation marker."""
from collections import Counter
import numpy as np
from tracking.train import xy
from . import check
from .inputs import geometry,v3


def indices(t,y):
    i=t.searchsorted(y[1:,0],side='right')-1
    check((i>=0).all() and (np.diff(i)>0).all() and (y[1:,0]-t[i]<=.501).all(),'Clock')
    return i


def state(w):
    """Instrument the fixed floorflow.v3.decode policy and verify the replay."""
    cfg=v3.decision()
    p=w['prob']
    signs=np.where(p[:,2]>=p[:,0],1,-1)
    signs*=np.maximum(p[:,2],p[:,0])>=cfg['threshold']
    floor=w['start'][3]
    direction=age=quiet=phase=0
    yaw=0.
    last=-1000
    values=np.zeros((len(p),6))
    for i,signal in enumerate(signs):
        blocked=0
        if not w['flags']['valid'][i]:
            direction=age=quiet=phase=0
            yaw=0.
        elif not signal:
            quiet+=1
            if quiet>12:
                direction=age=phase=0
        else:
            if signal!=direction:
                direction=signal
                age=phase=0
                yaw=0.
            age+=1
            quiet=0
            yaw+=w['turn'][i]
            required=cfg['duration']*(2 if phase else 1)
            if age>=required:
                if i-last<24:
                    blocked=1
                elif phase and abs(yaw)<cfg['repeat']:
                    blocked=2
                else:
                    floor=max(0,min(2,floor+direction))
                    age=0
                    yaw=0.
                    phase=1
                    last=i
        values[i]=floor,signal,direction,age,phase,blocked
    np.testing.assert_array_equal(values[:,0],w['stages']['inertial'][:,2])
    return values


def gate(bank,screen):
    """Map suggestions for both directions. No truth, actual arrival, or destination."""
    targets=np.full((len(screen),2),np.nan)
    for index in range(len(screen)):
        for k,sign in enumerate((-1,1)):
            edge=geometry.lookup(bank,screen,index,sign)
            if edge is not None:
                targets[index,k]=edge.dest
    return targets


def geometry_evidence(bank,w,y,j,mode,states):
    branch='none' if mode=='none' else 'full'
    screen=w['stages'][branch+'_pre_ext']
    possible=gate(bank,screen)
    direct,wind,_=w['events'][branch]
    points=xy(y,w['origin'])
    z=points[:,0]+1j*points[:,1]
    display=w['stages'][mode][:,2]
    for k,i in enumerate(j):
        start=0 if k==0 else j[k-1]+1
        a,b=y[k:k+2,3]
        direction=int(np.sign(b-a))
        mismatch=display[i]!=b
        since=max(start,i-15)
        candidates=possible[since:i+1]
        seen=candidates[np.isfinite(candidates)]
        signals=states[start:i+1,1]
        flags=Counter(marks=1,wrong=int(mismatch),
             map_any=int(bool(len(seen))),map_points_elsewhere=int((seen!=b).any()),
             direct_any=int((direct[since:i+1]!=0).any()),
             turn_any=int((wind[since:i+1]!=0).any()))
        signal=states[since:i+1,1].astype(int)
        armed=signal!=0
        observed=candidates[np.arange(len(signal)),(signal>0).astype(int)]
        wrong=armed&np.isfinite(observed)&(observed!=b)
        flags.update(map_wrong_with_imu=int(wrong.any()),
                     map_wrong_and_unique=int(wrong.any() and np.unique(seen).size==1))
        if direction:
            same=[edge for edge in bank if (edge.origin,edge.dest)==(a,b)]
            support=[max(abs(edge.entry-z[k]),abs(edge.leave-z[k+1])) for edge in same]
            hit=possible[:,int(direction>0)]==b
            aligned=(signals==direction)&hit[start:i+1]
            recent_aligned=(states[since:i+1,1]==direction)&hit[since:i+1]
            late=states[i,2]==direction and states[i,3]>0
            correct=signals==direction
            opposite=signals==-direction
            streak=states[start:i+1]
            rising=streak[(streak[:,2]==direction)&(streak[:,4]==0),3]
            flags.update(known_pair=int(bool(same)),
                        train_endpoints_5m=int(min(support,default=np.inf)<=5.),
                        map_to_truth=int(hit[since:i+1].any()),
                        map_to_truth_now=int(hit[i]),
                        map_to_truth_interval=int(hit[start:i+1].any()),
                        map_unambiguous_truth=int(len(seen)>0 and np.all(seen==b)),
                        direct_sign=int((direct[since:i+1]==direction).any()),
                        turn_sign=int((wind[since:i+1]==direction).any()),
                        same_sign_imu=int(correct.any()),opposite_sign_imu=int(opposite.any()),
                        imu_26=int(correct.sum()>=26),imu_8=int(correct.sum()>=8),
                        imu_partial=int((rising>=8).any()),
                        imu_waiting=int(late),imu_first=int(late and states[i,4]==0),
                        imu_repeat=int(late and states[i,4]>0),
                        map_and_imu=int(aligned.any()),map_and_imu_recent=int(recent_aligned.any()),
                        map_imu_consistent=int(recent_aligned.any() and np.all(seen==b)),
                        multi_floor=int(abs(b-a)>1),
                        imu_blocked=int((streak[:,5]>0).any()))
        yield ('change' if direction else 'level')+('_error' if mismatch else '_ok'),flags


def streaks(errors):
    """Counts observed adjacent marker misses, not inferred duration between marks."""
    edges=np.diff(np.r_[0,errors.astype(int),0])
    return np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)


def mistake(t,j,y,screen):
    f=screen[:,2]
    pred=f[j]
    truth=y[1:,3]
    wrong=pred!=truth
    before=np.r_[y[0,3],pred[:-1]]
    runs=streaks(wrong)
    counts=Counter(walks=1,affected=int(wrong.any()),marks=len(j),errors=int(wrong.sum()),
          single=int((runs==1).sum()),pair=int((runs==2).sum()),longer=int((runs>=3).sum()),
          episodes=len(runs),end_wrong=int(wrong[-1]))
    for k in np.flatnonzero(wrong):
        i=j[k]
        a,b=y[k:k+2,3]
        prev_wrong=before[k]!=a
        persisted=pred[k]==before[k]
        up=b>a
        label=('up' if up else 'down') if b!=a else 'level'
        kind='continued' if prev_wrong else 'new'
        left=max(0,i-10)
        right=min(len(t),i+11)
        past=f[left:i]
        after=f[i+1:right]
        counts.update({label:1,kind:1,kind+'_'+label:1})
        counts.update(above=int(pred[k]>b),below=int(pred[k]<b),
                      off_one=int(abs(pred[k]-b)==1),retained=int(persisted),
                      new_retained_transition=int(not prev_wrong and a!=b and persisted),
                      same_prior_error=int(prev_wrong and a==b and persisted),
                      current_correct_prior5=int((past==b).any()),
                      current_correct_after5=int((after==b).any()),
                      brief_return=int((past==b).any() and (after==b).any()),
                      stable_wrong_pm5=int(len(past)==len(after)==10 and
                                       np.all(f[left:right]==pred[k])),
                      next_marker_ok=int(k+1<len(j) and not wrong[k+1]),
                      next_same_ok=int(k+1<len(j) and not wrong[k+1] and truth[k+1]==b))
    return counts,int(runs.max(initial=0))
