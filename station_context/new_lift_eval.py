"""Run original scenarios plus a paired synthetic replication on a new seed."""
from collections import Counter
from pathlib import Path
import argparse
import json

import numpy as np

from . import Context, load_links
from .check import scenarios
from .new_lift import LiftContext
from .noise import BIAS, KEYS, RHO, SIGMA_H, SIGMA_XY, ar, outcome

SEED = 614257


def table():
    return {k: Counter(dict.fromkeys(KEYS, 0)) for k in
            ("all", "stairs", "escalator", "elevator", "lift_up", "lift_down")}


def replay(cls, links, link, xy, heights, positive, part):
    tracker = cls(links, link.source)
    events = []
    for i, (pos, h) in enumerate(zip(xy, heights, strict=True)):
        msg = tracker.step(i*.5, *pos, relative_height_m=h)
        if msg.changed:
            events.append(msg)
    status = outcome(link, positive, events)
    part["all"][status] += 1
    part[link.kind][status] += 1
    if link.kind == "elevator":
        part["lift_up" if link.target > link.source else "lift_down"][status] += 1


def run(app):
    rng = np.random.default_rng(SEED)
    clean = table()
    parts = {str(b): {"base": table(), "lift": table()} for b in BIAS}
    scaled = {str(g): {"base": table(), "lift": table()} for g in (.85, 1.15)}
    for key in ("gangnam", "ddp", "wangsimni"):
        links = load_links(app, key)
        for link in links:
            for mode, positions, heights, positive in scenarios(link):
                replay(LiftContext, links, link, positions, heights, positive, clean)
                angle = rng.uniform(0., 2*np.pi)
                direction = np.array([np.cos(angle), np.sin(angle)])
                noise = ar(rng, len(positions))
                for b in BIAS:
                    xy = positions + b*direction + noise[:, :2]
                    for gain in (1., .85, 1.15):
                        if gain != 1. and (link.kind != "elevator" or b != .6):
                            continue
                        record = parts[str(b)] if gain == 1. else scaled[str(gain)]
                        h = [None if z is None else z*gain+n for z, n in
                             zip(heights, noise[:, 2], strict=True)]
                        replay(Context, links, link, xy, h, positive, record["base"])
                        replay(LiftContext, links, link, xy, h, positive, record["lift"])
        print(key, dict(clean["all"]), flush=True)
    if clean["all"]["exact"] != 258 or clean["all"]["true_negative"] != 840:
        raise AssertionError("Original clean checks failed")
    for group, expected in ((parts, 1098), (scaled, 330)):
        for key, pair in group.items():
            print(key, {m: [p["all"]["exact"], p["elevator"]["exact"],
                            p["all"]["false_positive"]] for m, p in pair.items()}, flush=True)
            if any(sum(p["all"].values()) != expected for p in pair.values()):
                raise AssertionError("Unexpected sample count")
    return dict(synthetic=True, seed=SEED, seconds_per_frame=.5, sigma_per_axis_m=SIGMA_XY,
                sigma_height_m=SIGMA_H, rho=RHO, clean_new=clean, bias_m=parts,
                lift_height_gain_at_bias_0_6m=scaled)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("app")
    report = run(cli.parse_args().app)
    Path(__file__).with_name("new_lift.json").write_text(json.dumps(report, indent=2) + "\n",
                                                        encoding="utf8", newline="\n")
