"""Frozen three-station tracker. Inputs contain no routes or facility labels."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from map_core import FOLDS, guide, load_weights, observe

from .candidates import Proposals
from .capture import capture
from .progress import Pace, Reach, _inputs, design, make
from .ranking import baseline
from .solver import Solver

WEIGHTS = Path(__file__).resolve().parent / "weights"


def load(name):
    with np.load(WEIGHTS / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


def subset(params, tag):
    return {k[len(tag) + 1 :]: v for k, v in params.items() if k.startswith(tag + "_")}


class Engine:
    """Use a context manager, one Engine per worker. Each track resets per-walk state."""

    def __init__(self, site, graph, *, threshold=None, weights=None):
        if site not in FOLDS:
            raise ValueError("Invalid station")
        self.site = site
        net, trees, cfg = weights if weights is not None else load_weights(site)
        active = {**FOLDS[site], **cfg}
        if threshold is not None:
            if not np.isfinite(threshold):
                raise ValueError("Invalid threshold")
            active["threshold"] = float(threshold)
        self.weights = net, trees, active
        self.network = load("trust")
        cfg = json.loads((WEIGHTS / (site + ".json")).read_text(encoding="utf8"))
        data = load(site)
        self.st = Solver(graph, data, load("response"), cfg["weights"])
        self.previous = SimpleNamespace(
            row=cfg,
            choice=cfg,
            maker=Proposals(self.st),
            models=[subset(data, f"select{i}") for i in range(cfg["select"])],
            weights=subset(data, "score"),
        )
        self.setting = cfg["setting"]
        self.old_model = Pace(self.st.lib, data) if self.setting[0] != "prior" else None
        self.reach = Reach(self.st)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.reach.tree.cache_clear()
        self.st.close()

    def inputs(self, b, y, aim, obs, steps):
        return make(self.st, b, y, aim, obs, steps, self.reach, extras=False)

    def prepare(self, b, y, aim, o, steps):
        m = self.inputs(b, y, aim, o, steps)
        # Rebuild the exact stage 10 guide. Keep the same clipping, and the same
        # relaxed speed/budget caps when the earlier policy had selected them.
        old = m.aim.copy()
        kind, _, gain = self.setting
        if kind != "prior":
            d = self.old_model(design(m, "P"))
            d = np.where(m.same & (m.j - m.landing >= 2), np.clip(d * gain, -10.0, 10.0), 0.0)
            old += d * m.ax
        if kind == "joint":
            u = m.region
            motion = np.cumsum(m.features["P"][:, 0]) * 0.5
            m.region = dict(
                u,
                global_cap=np.minimum(
                    1.5 * m.j, np.maximum(u["global_cap"] * 1.25, 1.26 * motion + 4.0)
                ),
                local_cap=np.minimum(
                    1.5 * (m.j - m.landing),
                    np.maximum(u["local_cap"] * 1.25, 1.26 * (motion - motion[m.landing]) + 2.0),
                ),
            )
            old = self.reach.limit(m, old)[0]
        return m, SimpleNamespace(old=old)

    def project(self, b, m, a, guide):
        if self.setting[0] == "joint" and guide is not a.old:
            # Preserve guides already clipped by the original policy, including holds at landing.
            g = self.reach.limit(m, guide)[0]
            guide = np.where(abs(guide - a.old) > 0.0001, g, a.old)
        return self.st.project(b, (guide - m.z, m.z, m.floor), 1.0, True)[:, 0]

    def track(
        self, t, raw, obs, pressure, start_floor, steps, *, details=False, use_intake=True, use_gait=True
    ):
        """Return online vertex IDs, or a trace for debugging. Input t starts at 0 s."""
        if not self.st.handle:
            raise RuntimeError("Closed engine")
        if set(obs) != {"index", "z", "acc"}:
            raise ValueError("Only received position fixes are accepted")
        raw, i, z, s, _, _ = _inputs(raw, obs, steps)
        n = len(raw)
        p = np.asarray(pressure, float)
        t = np.asarray(t, float)
        if (
            p.shape != (n,)
            or t.shape != (n,)
            or not np.allclose(t, np.arange(n) * 0.5)
            or not np.isfinite(p).all()
            or np.any(p <= 0)
            or np.any(i <= 0)
            or start_floor not in self.st.level
        ):
            raise ValueError("Invalid clock, pressure or start floor")
        fixes = dict(index=i, z=z, acc=s)
        gait, kept, gains = observe(raw, steps, fixes, self.weights)
        active = kept if use_intake else fixes
        b, _ = capture(self.st, t, raw, active, p, start_floor, self.network)
        y, aim = baseline(self.st, self.previous, b)
        m, a = self.prepare(b, y, aim, active, steps)
        guided = guide(m.raw, a.old, gait["speed"], self.weights[2], m.landing) if use_gait else a.old
        ids = self.project(b, m, a, guided).copy()
        if details:
            return dict(
                ids=ids,
                accepted=active["index"],
                scores=gains,
                speed=gait["speed"],
                guide=guided,
                floor=self.st.g["floor"][ids],
                xy=self.st.g["xy"][ids],
                prior=y[:, 0].copy(),
                landing=m.landing,
            )
        return ids
