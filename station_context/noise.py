"""Paired synthetic stress test. Does not read measured trajectories or labels."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import Context, load_links
from .check import scenarios

SEED = 472393
BIAS = (.2, .6, 1.)
RHO = .85
SIGMA_XY = .15
SIGMA_H = .1
KEYS = ("exact", "miss", "wrong_floor", "wrong_facility", "multiple",
        "false_positive", "true_negative")


def ar(rng, size):
    x = rng.normal(size=(size, 3))
    for i in range(1, size):
        x[i] = RHO * x[i-1] + np.sqrt(1-RHO**2) * x[i]
    return x * [SIGMA_XY, SIGMA_XY, SIGMA_H]


def outcome(link, should_change, events):
    if not should_change:
        return "false_positive" if events else "true_negative"
    if not events:
        return "miss"
    if len(events) > 1:
        return "multiple"
    event = events[0]
    if event.level != link.target:
        return "wrong_floor"
    if event.kind != link.kind or event.direction != ("up" if link.target > link.source else "down"):
        return "wrong_facility"
    return "exact"


def run(app):
    rng = np.random.default_rng(SEED)
    results = {str(b): {"all": Counter(), "facility": {}, "scenario": {}, "station": {}}
               for b in BIAS}
    for station in ("gangnam", "ddp", "wangsimni"):
        links = load_links(app, station)
        for link in links:
            for mode, positions, heights, positive in scenarios(link):
                angle = rng.uniform(0., 2*np.pi)
                direction = np.array([np.cos(angle), np.sin(angle)])
                noise = ar(rng, len(positions))
                h = [None if z is None else z + n for z, n in zip(heights, noise[:, 2], strict=True)]
                for b in BIAS:
                    xy = positions + b * direction + noise[:, :2]
                    ctx = Context(links, link.source)
                    events = []
                    for i, (p, z) in enumerate(zip(xy, h, strict=True)):
                        state = ctx.step(i*.5, *p, relative_height_m=z)
                        if state.changed:
                            events.append(state)
                    result = outcome(link, positive, events)
                    part = results[str(b)]
                    part["all"][result] += 1
                    for group, name in (("facility", link.kind), ("scenario", mode), ("station", station)):
                        part[group].setdefault(name, Counter())[result] += 1
        print(station, "complete", flush=True)
    for b, part in results.items():
        for row in (part["all"], *part["facility"].values(), *part["scenario"].values(),
                    *part["station"].values()):
            for key in KEYS:
                row.setdefault(key, 0)
        counts = part["all"]
        if sum(counts.values()) != 1098 or counts["true_negative"] + counts["false_positive"] != 840:
            raise ValueError("Unexpected map counts. Review protocol before reporting.")
        for group in ("facility", "scenario", "station"):
            if sum(part[group].values(), Counter()) != counts:
                raise ValueError("Group mismatch")
        print(b, dict(counts), flush=True)
    return dict(synthetic=True, seed=SEED, seconds_per_frame=.5, rho=RHO,
                sigma_per_axis_m=SIGMA_XY, sigma_height_m=SIGMA_H, bias_m=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app")
    data = run(parser.parse_args().app)
    Path(__file__).with_name("noise.json").write_text(json.dumps(data, indent=2) + "\n",
                                                      encoding="utf8", newline="\n")
