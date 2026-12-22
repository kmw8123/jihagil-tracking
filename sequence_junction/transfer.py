"""One cross-walk step via a shared, measured training landmark. No query markers."""
from collections import defaultdict
import numpy as np
from signal_match.score import seq
from signal_sequence import history as h
from sequence_match import align


def build(rows, banks):
    by_level = defaultdict(lambda: defaultdict(list))
    for walk, row in enumerate(rows):
        t = row['t']
        y = row['mark']
        for label, stamp, z in zip(seq(y), y[:, 0], row['z'], strict=True):
            by_level[label[-1]][label].append((walk, stamp, z, t))
    return {f: connect(a, by_level[f]) for f, a in banks.items()}


def connect(a, labels):
    """Use just one nearby sample per survey and marker. No gaps across floor changes."""
    n = len(a['walk'])
    lookup = {(w, t): i for i, (w, t) in enumerate(zip(a['walk'], a['tick'], strict=True))}
    groups = []
    for label in sorted(labels):
        choices = {}
        for walk, stamp, z, t in labels[label]:
            pos = int(t.searchsorted(stamp, side='right') - 1)
            for k in (pos - pos % 2, pos - pos % 2 + 2):
                i = lookup.get((walk, k))
                if i is None or abs(t[k] - stamp) > .500001 or abs(a['z'][i] - z) > 1.5:
                    continue
                rank = (abs(t[k] - stamp), abs(a['z'][i] - z), i)
                if walk not in choices or rank < choices[walk]:
                    choices[walk] = rank
        if len(choices) >= 2:
            groups.append([rank[2] for rank in choices.values()])
    if not groups:
        return None
    starts = np.r_[0, np.cumsum([2 * len(g) for g in groups])[:-1]]
    src = np.array([u for g in groups for i in g for u in (i, 2*n - 1 - i)])
    group = np.repeat(np.arange(len(groups)), [2 * len(g) for g in groups])
    dst = src + 1
    via = np.flatnonzero((dst < 2*n) & (a['step1'][dst % (2*n)] == 0))
    return dict(starts=starts, src=src, group=group, dst=dst[via], to=group[via],
                ix=np.arange(len(src)), z=np.r_[a['z'], a['z'][::-1]],
                own=np.r_[a['walk'], a['walk'][::-1]])


def inject(best, root, base, links, evidence):
    """Compare pre-emission costs. Donors always come from unmodified DP at t-1."""
    r, wifi, ble, angle, _ = evidence
    dst = links['dst']
    good = (r[dst] > 0) & (angle[dst] >= .35) & ((wifi[dst] >= .45) | (ble[dst] >= .35))
    if not good.any():
        return 0
    score = base[links['src']]
    peak = np.maximum.reduceat(score, links['starts'])
    leader = np.minimum.reduceat(np.where(score == peak[links['group']], links['ix'], len(score)),
                                  links['starts'])
    src = links['src'][leader[links['to'][good]]]
    dst = dst[good]
    z, own = links['z'], links['own']
    ok = ((own[src] != own[dst]) & (abs(z[src] - z[dst]) <= 3.5)
          & (base[src] - 1.2 > np.maximum(0., best[dst])))
    if not ok.any():
        return 0
    src, dst = src[ok], dst[ok]
    # Adjacent measured labels can coincide on the same sampled tick.
    order = np.argsort(-base[src], kind='stable')
    dst, pick = np.unique(dst[order], return_index=True)
    src = src[order[pick]]
    best[dst] = base[src] - 1.2
    root[dst] = own[src]
    return len(dst)


def advance(state, roots, base, a, speed, links, evidence):
    """Preserve the winning donor through the original pause and 1/2/3-step transitions."""
    best = state - (.18 + speed * .65)
    root = roots.copy()
    for stride in (1, 2, 3):
        score = state[:-stride] - a[f'step{stride}'][stride:]
        win = score > best[stride:]
        np.copyto(root[stride:], roots[:-stride], where=win)
        np.maximum(best[stride:], score, out=best[stride:])
    count = inject(best, root, base, links, evidence)
    out = np.maximum(0., .94 * np.maximum(best, 0.) + evidence[0])
    np.copyto(root, links['own'], where=(best <= 0.) | (out <= 0.))
    return out, root, count


def distinct(state, a, root):
    """First select one winner per recipient, then retain at most one per donor."""
    i, j = align.choose(state, a)
    changed = root[j] != a['walk'][i]
    if changed.any():
        keep = np.sort(np.unique(root[j], return_index=True)[1])
        i, j, changed = i[keep], j[keep], changed[keep]
    return i, j, int(changed.sum())


def search(q, banks, joins):
    size = (len(q['tick']), align.KEEP)
    out = {key: np.zeros(size, 'f4') for key in
           ('score', 'error', 'wifi', 'ble', 'direction', 'mag', 'instant', 'reverse')}
    out['z'] = np.zeros(size, complex)
    injections = switched = used = 0
    for level, a in banks.items():
        links = joins[level]
        ix = np.flatnonzero(q['level'] == level)
        prev = -100
        base = np.zeros(len(a['step1']), 'f4')
        for off in range(0, len(ix), 32):
            spans = ix[off:off+32]
            fields = align.fields(h.pick(q, spans), a)
            for k, t in enumerate(spans):
                if t != prev + 1 or q['reset'][t]:
                    base.fill(0)
                    if links is not None:
                        state, roots = base.copy(), links['own'].copy()
                prev = t
                ev = tuple(mat[k] for mat in fields)
                speed = q['speed'][t]
                if links is not None:
                    state, roots, count = advance(state, roots, base, a, speed, links, ev)
                    injections += count
                    i, j, n = distinct(state, a, roots)
                    switched += n
                    used += int(n > 0)
                base = align.step(base, ev[0], a, speed)
                if links is None:
                    state = base
                    i, j = align.choose(state, a)
                s = slice(0, len(i))
                out['z'][t, s] = a['z'][i]
                out['score'][t, s] = state[j]
                out['error'][t, s] = a['err'][j]
                out['reverse'][t, s] = i != j
                for key, mat in zip(('instant', 'wifi', 'ble', 'direction', 'mag'), ev, strict=True):
                    out[key][t, s] = mat[j]
    out['fresh'] = q['wifi'].any(1) | q['ble'].any(1)
    out['ticks'] = q['tick']
    return out, dict(injections=injections, switched=switched, bins_with_switch=used)
