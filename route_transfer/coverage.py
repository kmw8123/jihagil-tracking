"""Post-replay support of consecutive measured marker pairs, for one site at a time.

Only training marker sequences enter the index. A pair with a short sequence of
training chords between its endpoints may have been sampled less densely during
evaluation. This does not establish which corridor was taken, whether a wall or
another level was crossed between fixes, or whether a route is walkable.
"""
import numpy as np
from signal_match.score import seq, undirected
from tracking.train import xy


GROUPS = ('adjacent', 'skipped', 'linked', 'disconnected', 'unseen', 'vertical')
MAX_EDGES = 4
MAX_METRES = 80.


def _keys(marks):
    marks = np.asarray(marks)
    if (marks.ndim != 2 or marks.shape[1] < 4 or not len(marks)
            or not np.isfinite(marks[:, 1:4]).all()):
        raise ValueError('Expected finite POSI latitude, longitude and floor')
    # Preserve the existing seven-decimal endpoint identity and floor convention.
    return seq(marks)


def _local(a, b, length, positions):
    # Reject sizeable detours, allowing 2 m slack for close marker pairs.
    return a != b and length <= min(MAX_METRES, 1.5 * abs(positions[b] - positions[a]) + 2.)


def _same_walk(keys, positions):
    """Contiguous 2–4-edge subchains, all markers distinct and on one level."""
    for i, start in enumerate(keys):
        seen = {start}
        distance = 0.
        previous = start
        for end in keys[i + 1:i + MAX_EDGES + 1]:
            if end[2] != start[2] or end in seen:
                break
            distance += abs(positions[end] - positions[previous])
            if distance > MAX_METRES:
                break
            if len(seen) >= 2 and _local(start, end, distance, positions):
                yield undirected((start, end))
            previous = end
            seen.add(end)


def _graph_pairs(graph, positions):
    """Minimum length at each edge count, allowing joins only at identical marks."""
    for start in graph:
        frontier = {start: 0.}
        for hops in range(1, MAX_EDGES + 1):
            following = {}
            for node, length in frontier.items():
                for end, delta in graph[node].items():
                    total = length + delta
                    if end != start and total <= MAX_METRES and total < following.get(end, np.inf):
                        following[end] = total
            if not following:
                break
            if hops >= 2:
                for end, length in following.items():
                    if _local(start, end, length, positions):
                        yield undirected((start, end))
            frontier = following


class Coverage:
    """Index a site's training rows from signal_sequence.prepare.train.

    'adjacent' always wins, including a recorded transition between floors.
    Otherwise 'unseen' means at least one unknown endpoint, and 'vertical'
    means both endpoints known but the levels differ. Of the remaining pairs,
    'skipped' requires one continuous subchain in a single training record.
    'linked' permits joining same-floor training edges from different records.
    Both use undirected paths of 2–4 edges, chord sum at most 80 m and at most
    1.5 times the endpoint chord plus 2 m. These conservative diagnostic limits
    cap skipped markers and detours. 'disconnected' means no such short witness,
    which also includes longer connected paths and non-adjacent self-pairs.
    """

    def __init__(self, rows, origin):
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError('Expected latitude and longitude origin')
        self._adjacent = set()
        self._skipped = set()
        positions, graph = {}, {}
        for row in rows:
            keys = _keys(row['mark'])
            canonical = np.column_stack((np.zeros(len(keys)), np.asarray(keys)))
            for key, pair in zip(keys, xy(canonical, origin), strict=True):
                positions[key] = complex(*pair)
                graph.setdefault(key, {})
            for a, b in zip(keys, keys[1:]):
                self._adjacent.add(undirected((a, b)))
                if a[2] == b[2] and a != b:
                    graph[a][b] = graph[b][a] = abs(positions[b] - positions[a])
            self._skipped.update(_same_walk(keys, positions))
        self._known = set(positions)
        self._linked = set(_graph_pairs(graph, positions))

    def _group(self, a, b):
        pair = undirected((a, b))
        if pair in self._adjacent:
            return 'adjacent'
        if a not in self._known or b not in self._known:
            return 'unseen'
        if a[2] != b[2]:
            return 'vertical'
        if pair in self._skipped:
            return 'skipped'
        if pair in self._linked:
            return 'linked'
        return 'disconnected'

    def classify(self, y):
        """Read evaluation fixes after prediction. Never add them to the index."""
        keys = _keys(y)
        masks = {name: np.zeros(len(keys) - 1, dtype=bool) for name in GROUPS}
        for i, pair in enumerate(zip(keys, keys[1:])):
            masks[self._group(*pair)][i] = True
        return masks


def classify(rows, y, origin):
    return Coverage(rows, origin).classify(y)
