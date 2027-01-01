"""Two forward filters on a common map. Metres, phone +i forward, map x-i*z."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Pose:
    frame: int
    floor: str
    point: complex
    confidence: float


def likelihood(plan, a, b, distance):
    """Intersect the *whole* displacement. Missing floor has weak evidence only."""
    span = float(np.max(abs(b-a), initial=0.))
    if span < 1e-8:
        return np.ones(len(b))
    n = int(np.ceil(span/(.5*plan.pitch)))
    line = a[:, None] + (b-a)[:, None]*(np.arange(1, n+1)/n)
    collision = plan.sample(line, wall=True).any(axis=1)
    clear = plan.sample(b)
    # A mapped landing may be outside the flat walk mesh. Never infer
    # an obstacle from a hole, and don't reward lingering at a fixed point.
    power = min(1., distance/.5)
    return np.exp(-5.*collision - power*(.48*np.clip(1.-clear/.6, 0., 1.)))


class Bank:
    """One filter per inter-landing leg. Mass is joint over all frames.

    The discrete chain indexes (frame, scale index, angular index). Each
    state corresponds to a concrete reachable pose given current odometry.
    The continuous particle state integrates varying per-step scale/heading.
    """
    def __init__(self, plans, frames, method, seed=7):
        if method not in ("pf", "hmm") or not frames:
            raise ValueError("A method and at least one landing are required")
        self.method = method
        self.frames = tuple(frames)
        self.plans = plans
        self.rng = np.random.default_rng(seed)
        self.raw = 0j
        self.length = 0.
        self.resamples = 0
        count = len(frames)
        prior = np.array([f.cost for f in frames], float)
        prior = np.exp(-(prior-prior.min()))
        prior /= prior.sum()
        if method == "hmm":
            self.side = 9
            axis = np.arange(-4, 5)
            speed, angle = np.meshgrid(axis, axis)
            self.scale = np.tile(1. + .05*speed.ravel(), count)
            self.yaw = np.tile(np.deg2rad(4.*angle.ravel()), count)
            kernel = np.exp(-.5*((speed/2.)**2+(angle/2.)**2)).ravel()
            self.w = (prior[:, None]*(kernel/kernel.sum())).ravel()
        else:
            # Stratify by entrance and mirror particle pairs to avoid a
            # random speed drift before any discriminating observation.
            pairs = max(32, 192//count)
            sample = self.rng.normal(size=(2, pairs)).clip(-2.3, 2.3)
            speed, angle = np.tile(np.c_[sample, -sample], (1, count))
            self.scale = 1.+.10*speed
            self.yaw = np.deg2rad(8.*angle)
            self.w = np.repeat(prior/(2*pairs), 2*pairs)
        self.ids = np.repeat(np.arange(count), len(self.w)//count)
        self.origin = np.array([f.edge.b for f in frames])
        self.rotation = np.array([f.turn for f in frames])
        self.floors = np.array([f.edge.dest for f in frames])
        self.layers = np.unique(self.floors)
        self.walled = [s for s in self.layers if s in plans and plans[s].structure.any()]
        self.xy = self.origin[self.ids]
        self.gain = np.zeros(len(self.w), complex)
        self.support = np.zeros(len(self.w), bool)
        self._resample = False

    def mass(self):
        return np.bincount(self.ids, weights=self.w, minlength=len(self.frames))

    def _predict_hmm(self, step):
        # A sparse stochastic transition matrix. Reflect mass on grid
        # boundaries and suppress changes requiring a large position jump.
        w = self.w.reshape(-1, self.side, self.side)
        previous = self.xy.reshape(w.shape)
        old = w.copy()
        for axis, gap in ((1, np.deg2rad(4.)), (2, .05)):
            p = .045*min(1., abs(step)/.5)*np.exp(-.5*(gap*abs(self.raw)/.65)**2)
            hi, lo = [slice(None)]*3, [slice(None)]*3
            hi[axis], lo[axis] = slice(1, None), slice(None, -1)
            hi, lo = tuple(hi), tuple(lo)
            if p<1e-9:
                continue
            # A state switch must be feasible on the *previous* map slice,
            # before applying the new displacement. Block transitions across
            # real walls, retaining the omitted mass on the diagonal.
            transfer = np.full(old[hi].shape, p)
            for name in self.walled:
                plan = self.plans[name]
                include = self.floors==name
                a = previous[hi][include]
                b = previous[lo][include]
                parts = max(1, int(np.ceil(2.*np.max(abs(a-b))/plan.pitch)))
                line = a[...,None]+(b-a)[...,None]*np.linspace(0.,1.,parts+1)
                transfer[include] *= ~plan.sample(line,wall=True).astype(bool).any(axis=-1)
            exchange = transfer*(old[hi]-old[lo])
            w[lo] += exchange
            w[hi] -= exchange
        self.gain = (self.scale-1.)*self.raw
        return self.origin[self.ids]+self.raw*self.scale*np.exp(1j*self.yaw)/self.rotation[self.ids]

    def _predict_pf(self, step):
        if self._resample:
            points = (np.arange(len(self.w))+self.rng.random())/len(self.w)
            ix = np.searchsorted(np.cumsum(self.w), points).clip(max=len(self.w)-1)
            for field in ("xy", "ids", "scale", "yaw", "gain"):
                setattr(self, field, getattr(self, field)[ix])
            self.w.fill(1./len(self.w))
            self.resamples += 1
        noise = self.rng.normal(size=(2, len(self.w)))*np.sqrt(min(abs(step), 1.))
        self.scale = (self.scale+.009*noise[0]).clip(.72, 1.28)
        self.yaw = (self.yaw+.018*noise[1]).clip(-.45, .45)
        self.gain += step*(self.scale-1.)
        return self.xy+step*self.scale*np.exp(1j*self.yaw)/self.rotation[self.ids]

    def advance(self, step):
        if not np.isfinite(step):
            raise ValueError("Invalid displacement")
        if abs(step)<1e-8:
            return
        self.raw += step
        self.length += abs(step)
        b = self._predict_pf(step) if self.method=="pf" else self._predict_hmm(step)
        weights = np.ones(len(b))
        self.support.fill(False)
        levels = self.floors[self.ids]
        for name in self.layers:
            plan = self.plans.get(name)
            if plan is None:
                continue
            use = levels==name
            weights[use] = likelihood(plan, self.xy[use], b[use], abs(step))
            self.support[use] = plan.sample(b[use])>0
        self.w *= weights
        self.w /= self.w.sum()
        self.xy = b
        self._resample = self.w @ self.w > 2./len(self.w)

    def pose(self):
        """Representative actual hypothesis, never an average across aisles."""
        if not np.any(self.support):
            return None
        mass = self.mass()
        frame = int(np.argmax(mass))
        ix = np.flatnonzero((self.ids==frame)&self.support)
        if not len(ix):
            return None
        # Select the mode of supported two-metre neighbourhoods.
        cloud = self.xy[ix]
        density = (abs(cloud[None,:]-cloud[:,None])<=1.) @ self.w[ix]
        mode = int(np.argmax(density))
        return Pose(frame, self.floors[frame], complex(cloud[mode]), float(density[mode]))

    def estimate(self):
        """Only transfer a supported scale correction to phone coordinates.
        A map-registration yaw difference need not be a phone heading error.
        """
        if self.length < 2. or self.w[self.support].sum()<.55:
            return 0j
        frame = int(np.argmax(self.mass()))
        keep = self.ids==frame
        if self.w[keep & self.support].sum()<.5*self.w[keep].sum():
            return 0j
        correction = np.average(self.gain[keep], weights=self.w[keep])
        return complex(correction)*min(1., 3./max(abs(correction), 1.e-8))
