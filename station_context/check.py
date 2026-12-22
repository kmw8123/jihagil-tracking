"""Synthetic crossing checks on app geometry. No measured tracks or truth inputs."""
import argparse
from collections import Counter
import numpy as np

from . import Context, load_links


def walk(e):
    p = e.xyz[:, :2]
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    samples = np.linspace(0., s[-1], max(12, int(s[-1]*2)))
    return np.column_stack([np.interp(samples, s, col) for col in p.T])


def scenarios(e):
    start, end = e.xyz[[0, -1], :2]
    if e.kind == "elevator":
        # An artificial altimeter trace drives a causal tracker. No level IDs
        # are passed to step(), including on a multi-stop shaft.
        rise = np.r_[0, np.linspace(0, 1, 14), np.ones(6)] * e.rise
        xy = np.linspace(start, end, len(rise))
        xy[14:] = end
        xy[-4:, 0] += [.45, .90, 1.35, 1.8]
        yield "lift_exit", xy, rise, True
        yield "lift_no_height", xy, [None]*len(xy), False
        yield "lift_wrong_sign", xy, -rise, False
        xy[-4:] = end
        yield "lift_stay", xy, rise, False
        yield "lift_flat", xy, np.zeros(len(xy)), False
    else:
        xy = walk(e)
        trail = np.vstack([xy, xy[-1], xy[-1]])
        yield "cross", trail, [None]*len(trail), True
        yield "flat_pressure", trail, np.zeros(len(trail)), False
        half = xy[:len(xy)//2+1]
        back = np.vstack([half, half[::-1]])
        yield "reverse", back, [None]*len(back), False
        dx, dy = (end-start)/np.linalg.norm(end-start)
        passing = start + np.arange(-4, 4.1, .5)[:, None] * [-dy, dx]
        yield "pass", passing, [None]*len(passing), False


def run(app):
    for key in ("gangnam", "ddp", "wangsimni"):
        links = load_links(app, key)
        counts = Counter()
        errors = Counter()
        for e in links:
            for mode, xy, heights, should_change in scenarios(e):
                c = Context(links, e.source)
                events = []
                for i, (p, h) in enumerate(zip(xy, heights, strict=True)):
                    event = c.step(i*.5, *p, relative_height_m=h)
                    if event.changed:
                        events.append((event.level, event.kind, event.direction))
                expected = [(e.target, e.kind, "up" if e.target > e.source else "down")]
                if events != (expected if should_change else []):
                    errors[mode] += 1
                counts[mode] += 1
        print(key, len(links), "directed", len(set(e.physical_id for e in links)),
              "pairs", dict(counts), "errors", dict(errors), flush=True)
        if errors:
            raise AssertionError("Synthetic regression on " + key)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("app")
    run(cli.parse_args().app)
