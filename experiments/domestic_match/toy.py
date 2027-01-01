"""A deterministic 2 Hz fixture for causal matching in parallel corridors.

Run python -B -m experiments.domestic_match.toy for a geometry smoke test.
Distances are in metres. The layout and the walk are entirely synthetic.
"""

import numpy as np

from experiments.domestic_anchors.matching import Edge, Frame
from experiments.domestic_planar.geometry import Plan


def parallel() -> tuple[dict[str, Plan], list[Frame], np.ndarray, np.ndarray, int]:
    """Return plans, equal-cost starts, relative observations, truth and turn tick.

    Use only the first three values in a tracker. The first start is correct.
    The two eastbound lanes have the same width. Only the upper lane opens
    north at the junction. A wall closes the corresponding lower opening.
    Beyond that wall, even the wrong endpoint is on valid floor, so checking
    only the last point would miss the impossible crossing.
    """
    level = "L0"
    pitch, x0, z0 = .1, -2., -21.
    # Map coordinates are x - i*z. Use integer decimetres for exact boundaries.
    y, x = np.ogrid[210:-71:-1, -20:301]
    upper = np.abs(y - 50)
    lower = np.abs(y + 22)
    north = np.abs(x - 190)
    extent = (x >= 0) & (x <= 280)
    lane = extent & ((upper <= 18) | (lower <= 18))
    branch = (north <= 20) & (y >= -4) & (y <= 195)
    # The lower barrier is continuous, including the gap in the upper wall.
    wall = extent & (((abs(upper - 18) <= 1) & (north >= 20))
                     | (abs(lower - 18) <= 1))
    wall |= (abs(north - 20) <= 1) & (y >= -4) & (y <= 195) & (upper >= 18)
    plan = Plan.build(level, x0, z0, pitch, lane | branch, wall)

    # Two previous stair landings. Neither heading nor cost favours a start.
    frames = []
    for i, start in enumerate((4 + 5j, 4 - 2.2j)):
        edge = Edge(f"steps/{i}", "stairs", f"landing-{i}", "L1", level,
                    start - 5, start, 3., -3.)
        frames.append(Frame(edge, end=0, turn=1+0j, cost=0.))

    # 1.2 m/s, 15 m east then 12 m north. No duplicated pause at the turn.
    corner = 25
    displacement = np.r_[np.zeros(1, complex), np.full(corner, .6), np.full(20, .6j)]
    walked = np.cumsum(displacement)
    observed = .92 * walked
    truth = frames[0].edge.b + walked
    return {level: plan}, frames, observed, truth, corner


def _check():
    plans, frames, observed, truth, corner = parallel()
    plan = plans[frames[0].edge.dest]
    assert observed[0] == 0j and len(truth) == len(observed) == 46
    assert np.isclose(abs(np.diff(truth)).sum(), 27.)
    assert np.allclose(abs(np.diff(observed)), .92 * abs(np.diff(truth)))
    assert np.all(plan.sample(truth) > 0)
    hypotheses = np.array([f.edge.b + observed / f.turn for f in frames])
    assert np.all(plan.sample(hypotheses[:, :corner+1]) > 0)
    assert np.all(plan.sample(hypotheses[:, -1]) > 0)
    assert np.all(plan.sample(hypotheses[0]) > 0)
    collisions = np.flatnonzero(plan.sample(hypotheses[1], wall=True))
    assert len(collisions) and collisions[0] > corner
    assert plan.branches(hypotheses[:, corner], 1+0j, 1j).tolist() == [True, False]
    north = plan.wall_distance(hypotheses[:, corner], 1j)
    assert np.isinf(north[0]) and np.isfinite(north[1])
    print(f"27 m, 2 Hz, turn at tick {corner}, blocked candidate at tick {collisions[0]}")
    from .filters import Bank
    for method in ("pf", "hmm"):
        bank = Bank(plans, frames, method)
        for k,step in enumerate(np.diff(observed), 1):
            bank.advance(step)
            if k==corner:
                before = bank.mass()[0]
        pose = bank.pose()
        print(f"{method}  correct lane mass {before:.3f} -> {bank.mass()[0]:.3f}, "
              f"endpoint error {abs(pose.point-truth[-1]):.2f} m")
        assert pose.frame==0 and bank.mass()[0]>.9


if __name__ == "__main__":
    _check()
