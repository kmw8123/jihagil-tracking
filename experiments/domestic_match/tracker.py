"""Station matching API. No camera poses, reference trajectories or destinations."""
from dataclasses import replace
import numpy as np

from experiments.domestic import engine, motion
from experiments.domestic_anchors.anchor import correction, prepare
from experiments.domestic_anchors.matching import Start, edges, match
from experiments.domestic_planar.confirmed import guarded, links
from experiments.domestic_planar.turns import turns
from .filters import Bank

CONTROL = "validated"
FILTERS = ("pf", "hmm")
GUARDS = ("pf_guard", "hmm_guard", "agreement_guard")
MODES = (CONTROL, *FILTERS, "agreement", *GUARDS, "stable")
DEFAULT = "pf_guard"


def validated(s, station, plans, start):
    path, history = correction(s, station, start)
    observations = [(t, []) for t in turns(s, station, start)]
    matches = links(s, station, plans, observations, history, start)
    return guarded(path, [], matches, s.events, direct=False)[0], history


def posterior_frames(bank):
    # Carry the posterior through the existing directed landing transition
    # test. A direct map between arbitrary parent and child is never allowed.
    mass = bank.mass()
    costs = -np.log(np.maximum(mass/mass.max(), 1e-12))
    return [replace(f, cost=float(c)) for f,c,p in zip(bank.frames,costs,mass) if p>0]


def combine(p, h):
    # Both see the same evidence. Do not multiply correlated scores.
    if abs(p-h)>.85 or (p*h.conjugate()).real<=0:
        return 0j
    return (p+h)*.5


def stable(banks, offsets):
    """Both filters must localize the same landing, with compatible drift."""
    frames = []
    for bank in banks.values():
        if bank is None:
            return 0j
        w = bank.mass()
        if w.max()<.8:
            return 0j
        frames.append(bank.frames[w.argmax()].edge)
    return offsets["agreement"] if frames[0]==frames[1] else 0j


def replay(s, station, plans, start=Start(), *, seed=7, modes=MODES, audit=None):
    """Replay in receipt order. Only revised odometry at or before tick-LAG is available.
    Optional audit(tick,method,bank) sees the posterior at that time only.
    """
    if not modes or not set(modes).issubset(MODES):
        raise ValueError("Unknown filter")
    base, history = validated(s, station, plans, start)
    uncertain = {int(2*r["t"]) for r in history if r["reason"]=="ambiguous"}
    unresolved = False
    out = {k:base.copy() for k in modes}
    dual = bool(set(modes).intersection(("agreement", "agreement_guard", "stable")))
    needed = [k for k in FILTERS if k in modes or k+"_guard" in modes or dual]
    if not needed:
        return out
    anchors = list(edges(station))
    banks = {k:None for k in needed}
    shown = {k:0j for k in modes if k!=CONTROL}
    for tick in range(len(base)):
        j = tick-motion.LAG
        offsets = {}
        for key in needed:
            bank = banks[key]
            if tick in s.events:
                flight = s.events[tick]
                prev = posterior_frames(bank) if bank is not None else []
                frames = [] if flight is None else match(anchors, start, prev, flight, s.revised[:j+1])
                bank = banks[key] = Bank(plans, frames, key, seed+tick) if frames else None
                if bank:
                    for k in range(flight.end+1, j+1):
                        bank.advance(s.revised[k]-s.revised[k-1])
            elif bank is not None:
                bank.advance(s.revised[j]-s.revised[j-1])
            if audit is not None:
                audit(tick, key, bank)
            offsets[key] = bank.estimate() if bank else 0j
        if tick in s.events:
            start = Start()
            unresolved = tick in uncertain
        if dual:
            offsets["agreement"] = combine(offsets["pf"], offsets["hmm"])
        if "stable" in modes:
            offsets["stable"] = stable(banks, offsets) if abs(s.slope[tick])<.1 else 0j
        # Avoid competing with the baseline's own facility length or
        # inter-landing corrections if the previous span was resolved.
        for name in GUARDS:
            if name in modes:
                offsets[name] = offsets[name[:-6]] if unresolved else 0j
        for key in shown:
            d = offsets[key]-shown[key]
            shown[key] += d*min(1., .25/max(1e-9, abs(d)))
            out[key][tick] += shown[key]
    return out


def estimate(model, acc, gyro, baro, t, ios, station, plans, start=Start(), *,
             fixes=None, register_at=2., mode=DEFAULT, seed=7, audit=None):
    """Run on a complete recording or its received prefix. t is the 2 Hz time axis."""
    x = engine.front(acc, gyro, baro, t, register_at)
    s = prepare(model, x, ios, baro, fixes)
    return replay(s, station, plans, start, seed=seed, modes=(mode,), audit=audit)[mode]
