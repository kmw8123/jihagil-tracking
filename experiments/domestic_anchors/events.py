"""Causal plateau detection and odometry timestamps, 2 Hz local clock."""
from dataclasses import dataclass
import numpy as np
from experiments.domestic_vertical.stream import replay
from experiments.domestic import motion
from experiments.domestic.escalator import Belt

class DelayedBelt(Belt):
    """Expose a second clock only for odometry already revised on receipt."""
    def integrate(self,x,u,v,diagnostics=None):
        path=super().integrate(x,u,v,diagnostics)
        late=self.velocities(v,x["late"],x["late"][:,22],x["head"])[0]
        increments=.5*x["head"]*late
        increments[:int(2*x["start"])+1]=0
        diagnostics["retimed"]=np.cumsum(increments)
        return path

@dataclass(frozen=True)
class Passage:
    tick:int       # when we can act, at or after confirmation
    begin:int      # estimated start of incline (not a prediction timestamp)
    end:int
    dz:float
    quiet:float
    axis:complex
    straight:float

def passages(baro,now,head):
    """Never emit a historical correction. Missing/reversed/partial flights fail closed."""
    n=len(head)
    alarms=replay(baro,n).alarms
    lower=4
    for alarm in alarms:
        if alarm.settled is None:
            continue
        confirmed=int(2*alarm.settled)
        early=int(2*alarm.seconds)
        # Operate on the packet prefix available at confirmation. Sort by
        # measurement time only after filtering by reception and freshness.
        b=baro[(baro[:,1]<=confirmed*5e8)&(baro[:,0]<=confirmed*5e8)&
               (baro[:,1]-baro[:,0]<=4e9)&(baro[:,0]>=max(0,early-160)*5e8)]
        b=b[np.argsort(b[:,0])]
        if len(b)<5:
            yield confirmed,None
            continue
        last=int(b[-1,0]/5e8)
        z=np.interp(np.arange(last+1)*5.e8,b[:,0],8434.5*np.log(b[0,2]/b[:,2]))
        # Find a sustained run containing the slope which fired this alarm.
        rate=np.convolve(np.pad(z,2,mode="edge"),[.2,.1,0,-.1,-.2],"valid")*2
        strong=np.flatnonzero(rate*alarm.direction>=.14)
        runs=np.split(strong,np.flatnonzero(np.diff(strong)>5)+1)
        runs=[r for r in runs if len(r)>=6 and r[0]<early and r[-1]>=early-20 and r[-1]>lower]
        if not runs:
            yield confirmed,None
            continue
        r=max(runs,key=lambda r:alarm.direction*(z[r[-1]]-z[r[0]]))
        i,j=max(lower,int(r[0])),int(r[-1])
        if (j-i<6 or (z[j]-z[i])*alarm.direction<1.8 or
            np.any((np.diff(b[:,0])>2.5e9)&(b[:-1,0]<j*5e8)&(b[1:,0]>i*5e8))):
            yield confirmed,None
            continue
        lower=j
        tick=max(confirmed,j+motion.LAG)
        if tick>=n:
            continue
        avg=head[i+1:j+1].mean()
        yield tick,Passage(tick,i,j,float(z[j]-z[i]),
            float(np.mean(now[i+1:j+1,0]<.8)),avg/max(abs(avg),1e-9),float(abs(avg)))
