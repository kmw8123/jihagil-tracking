"""Online localization using an inertial model, pressure, plans, GNSS and optional scans."""
import numpy as np
from tracking.train import xy
from tracking.filter import resample
from route_transfer.online import cap
from . import vertical, landings


def evidence(scan, level, move, learned=True):
    z, f, p, sim, age = scan
    if learned:
        # A model trained from matched and mismatched survey scans.
        score = np.maximum(0.,p) * np.clip(sim,0.,1.)**2
    else:
        # Control, no model. Cosine alone determines similarity.
        score = np.maximum(0.,sim)**6
    valid = np.flatnonzero((f==level) & (score>.0001))
    if not len(valid):
        return None
    idx = valid[np.argsort(-score[valid],kind='stable')[:12]]
    conf = min(1., np.sqrt(score[idx[0]])*1.45)
    z = z[idx]+move*min(2.*age,4.)
    weight = score[idx]**1.55
    weight /= weight.sum()
    peak = (np.exp(-.5*(abs(z[:,None]-z[None,:])/7.)**2)@weight).max()
    return z,weight,conf*np.sqrt(peak)


class Cloud:
    """One sample per half second. The clock never depends on a future sample."""
    def __init__(self, point, level, plan, count=640):
        rng = np.random.default_rng(163650)
        self.rng = rng
        self.level = level
        self.position = point
        self.plan = plan
        self.size = count
        self.z = np.full(count, point, dtype=complex)
        self.w = np.full(count, 1./count)
        self.scale = rng.normal(1.,.10,count)
        self.bearing = None
        self.tick = -1
        self.gps_tick = -100
        self.last = -1
        self.carry = 0j
        self.arrival = -100

    def landing(self, cores):
        # At a confirmed level change only, allow recovery at a compatible
        # vertical passage. Rank alternatives with the complete particle cloud.
        if cores is None or not len(cores):
            return
        d = abs(self.z[:,None]-cores[None,:])
        support = self.w @ np.exp(-.5*(d/10.)**2)/self.w.sum()
        if support.max()<.13:
            return
        prob = support**2
        prob /= prob.sum()
        n = self.size//3
        ids = np.argpartition(self.w,n)[:n]
        chosen = self.rng.choice(len(cores),size=n,p=prob)
        self.z[ids] = cores[chosen]+self.rng.normal(0.,1.45,n)+1j*self.rng.normal(0.,1.45,n)
        self.bearing[ids] += self.rng.normal(0.,.68,n)
        self.w[ids] = self.w.sum()/n*2.5*support.max()

    def correct(self, proposal):
        rng = self.rng
        z,prob,confidence = proposal
        if confidence < .10:
            return
        # Force no jumps. A small alternative cluster can recover after drift.
        n = int(.10*self.size)
        ids = np.argpartition(self.w, n)[:n]
        dist = abs(self.z[:,None]-z[None,:])
        match = np.exp(-.5*(dist/6.5)**2)@prob
        update = (1.-.94*confidence)+confidence*4.*match
        self.w *= update
        if confidence > .25 and self.tick>12:
            replace = rng.choice(len(z),size=n,p=prob)
            self.z[ids] = z[replace]+rng.normal(0.,3.,n)+1j*rng.normal(0.,3.,n)
            self.bearing[ids] = self.bearing[rng.choice(self.size,n,p=self.w/self.w.sum())]+rng.normal(0.,.32,n)
            self.scale[ids] = rng.normal(1.,.10,n)
            self.w[ids] = self.w.sum()/n*(.012+.085*confidence**2)

    def update(self, delta, turn, quality, level, gps, scan=None, learned=True, available=True, rise=0., cores=None):
        self.tick += 1
        rng, n = self.rng,self.size
        step = min(1.5,abs(delta))*(1.-.58*rise)
        motion = min(1.,step/.38)
        if self.bearing is None:
            angle = np.angle(delta)
            self.bearing = angle+rng.normal(0.,.47,n)
            self.bearing[:n//4] = rng.uniform(-np.pi,np.pi,n//4)
        else:
            self.bearing += turn+rng.normal(0.,.017+.045*min(1.5,abs(turn)),n)
        confidence = np.clip(quality,0.,1.)*motion
        if confidence>0.:
            rel = np.angle(delta*np.exp(-1j*self.bearing))
            self.bearing += .115*confidence*rel
            self.w *= (1.+(rel/.50)**2)**(-.25*confidence)
        self.scale = np.clip(.991*self.scale+.009+rng.normal(0.,.009,n),.66,1.38)
        d = np.exp(1j*self.bearing)*self.scale*step*rng.normal(1.,.08,n)
        self.z += d
        self.carry = .45*self.carry+.55*delta
        if level != self.level:
            self.carry = 0j
            self.level = level
            self.arrival = self.tick
            self.landing(cores)
        if self.plan is not None and motion>0:
            cost = self.plan.penalty(np.r_[self.z, self.z-.5*d], level).reshape(2,n)
            intensity = (1.-rise)*(.12 if self.tick-self.arrival<8 else 1.)
            self.w *= np.exp(-motion*intensity*1.45*cost.max(0))
        x,y,r = gps
        if 0 < r <= 40. and self.tick-self.gps_tick>=6:
            self.w *= (1.+(abs(self.z-complex(x,y))/max(9.,1.2*r))**2)**(-.67)
            self.gps_tick = self.tick
        self.w /= self.w.sum()
        if scan is not None:
            vote = evidence(scan, level, self.carry, learned)
            if vote is not None:
                self.correct(vote)
        self.w /= self.w.sum()
        # Reweight around a compact consensus so opposed corridors do not average freely.
        centre = self.w@self.z
        for _ in range(2):
            weights = self.w/(1.+(abs(self.z-centre)/6.)**2)
            centre = weights @ self.z/weights.sum()
        if self.w@self.w>1.95/n:
            j = resample(self.w,rng)
            self.z = self.z[j]+rng.normal(0.,.22,n)+1j*rng.normal(0.,.22,n)
            self.bearing = self.bearing[j]+rng.normal(0.,.046,n)
            self.scale = self.scale[j]+rng.normal(0.,.015,n)
            self.w.fill(1./n)
        if not available:
            return (np.nan,)*3
        if self.tick:
            self.position += cap(centre-self.position,1.5*(self.tick-self.last))
        self.last = self.tick
        return self.position.real,self.position.imag,level


def estimate(a, plan, inertial, events, learned=True, cores=None):
    t = a['t']
    if any(k in a for k in ('mark','reference','POSI','route','device')):
        raise ValueError('Forbidden query context')
    level = vertical.predict(a['pressure'], a['start'][3], float(a['height']), a['s'][:,2])
    initial = complex(*xy(a['start'][None],a['origin'])[0])
    cloud = Cloud(initial,a['start'][3],plan)
    n = len(t)
    change = landings.activity(a['pressure'],float(a['height']))
    # The bearing at a half-step centre changes by the average of the two turns.
    turns = inertial['turn']
    turns = .5*(turns+np.r_[0.,turns[:-1]])
    if any(np.shape(inertial[k]) != (n,) for k in ('v','turn','quality')):
        raise ValueError('Incompatible motion clock')
    out = np.empty_like(a['s'])
    for i in range(n):
        ok = np.isfinite(a['s'][i]).all()
        out[i] = cloud.update(inertial['v'][i],turns[i],inertial['quality'][i],
                              level[i],a['gps'][i],events.get(i),learned,ok,change[i],cores)
    return out
