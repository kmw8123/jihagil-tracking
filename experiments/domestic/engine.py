"""Sensor-only model, portable parameters, no saved traces or external weights."""
from dataclasses import dataclass
import numpy as np
from . import learn, motion, drift, state, rhythm

def front(acc,gyro,baro,t,start=2.):
    x=motion.encode(acc,gyro,baro,t,start)
    x["slope"]=state.slope_window(baro,t)
    return x

@dataclass
class Pedestrian:
    instant: np.ndarray
    delayed: np.ndarray
    rates: np.ndarray
    supported: np.ndarray
    pace: np.ndarray

    @classmethod
    def train(cls,training,inputs,require_coverage=True):
        keys=sorted(training)
        b=learn.build(training,inputs,keys)
        fitted=learn.fit(b,kinds=["ridge"])[0]["ridge"]
        rates=drift.calibrate(training,inputs,keys)
        supported=np.array([any(bool(a["ios"])==os for a in training.values()) for os in (False,True)])
        shared=[drift.rate(training[k],inputs[k]) for k in keys]
        pooled=float(np.median([v for v in shared if v is not None] or [0.]))
        rates=np.where(supported,[rates[False],rates[True]],pooled)
        from .kinetics import body
        views={}
        for k in keys:
            a,x=training[k],inputs[k]
            views[k]=x if "slow" in x else dict(x,slow=body(
                a["acc"],a["gyro"],a["t"],x["head"],motion.LAG))
        if require_coverage:
            for os in (False,True):
                same=[k for k in keys if bool(training[k]["ios"])==os]
                # Avoid applying an amplitude-sensitive stride calibration to
                # a domain with no recorded change between walking regimes.
                examples=[inputs[k]["late"][np.isfinite(motion.labels(training[k]))] for k in same]
                if examples:
                    z=np.concatenate(examples)
                    walking=learn.activity(z)>.9
                    supported[int(os)]=(sum(walking&(z[:,21]<.09))>=10 and
                                   sum(walking&(z[:,21]>.25))>=10)
        pace,_=rhythm.train(training,views,keys)
        return cls(fitted[0].beta,fitted[1].beta,rates,supported,pace)

    def save(self,file):
        np.savez(file,instant=self.instant,delayed=self.delayed,rates=self.rates,
                 supported=self.supported,pace=self.pace)

    @classmethod
    def load(cls,file):
        with np.load(file,allow_pickle=False) as weights:
            return cls(**dict(weights))

    def estimate(self,acc,gyro,baro,t,ios,start=2.):
        x=front(acc,gyro,baro,t,start)
        return self.from_features(x,ios)

    def with_locations(self,acc,gyro,baro,t,ios,fixes,start=2.):
        """Return adjusted path and number of accepted relative fixes.
        fixes columns are measurement ns, receipt ns, latitude, longitude, accuracy m.
        """
        from .radio import pace
        return pace(self.estimate(acc,gyro,baro,t,ios,start),t,fixes)

    def with_escalator(self,acc,gyro,baro,t,ios,*,fixes=None,start=2.,config=None):
        """Opt-in escalator mode. Uses the same trained gait weights and clock."""
        from .escalator import Belt
        from .radio import pace
        x=front(acc,gyro,baro,t,start)
        path=self.from_features(x,ios,escalator=config or Belt())
        return path if fixes is None else pace(path,t,fixes)[0]

    def from_features(self,x,ios,*,escalator=None,diagnostics=None):
        x=drift.apply(x,self.rates[int(ios)],"head")
        z,m=x["now"],x["late"]
        u=np.clip(learn.design(z,True,True)@self.instant,0,2.6)
        v=np.clip(learn.design(m,True,True)@self.delayed,0,2.6)
        if not self.supported[int(ios)]:
            # With limited platform coverage, infer level walking from
            # step rhythm. Reduce sensitivity to absolute sensor amplitude.
            u=self.rhythm_velocity(u,z,abs(x["slope"]))
            v=self.rhythm_velocity(v,m,m[:,21])
        if escalator is not None:
            return escalator.integrate(x,u,v,diagnostics)
        now=state.transport(u,z,abs(x["slope"]),np.sqrt(3.))
        late=state.transport(v,m,m[:,21],np.sqrt(3.))
        return motion.integrate(x,now,late)



    def rhythm_velocity(self,speed,z,s):
        f=np.clip(z[:,15],1.45,2.25)
        strength=np.clip((z[:,18]-.35)/.6,0,1)
        f=f*strength+1.8*(1-strength)
        level=learn.activity(z)*f*(self.pace[0]+self.pace[1]*(f-1.8))
        h=np.clip((s-.08)/.18,0,1)
        return level*(1-h)+h*speed
