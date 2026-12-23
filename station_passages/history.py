"""Causal, set-valued passage proof for one local crossing window."""
from dataclasses import dataclass
from heapq import heappush, heappop
from itertools import count

from .graph import _number, _point


@dataclass(frozen=True)
class Observation:
    status: str
    reason: str
    locations: int
    hypotheses: int


def _cross(previous, a, b):
    # None = no complete passage. Empty tuple = multiple passages.
    return (a, b) if previous is None else ()


class PassageHistory:
    """Keep all reachable (location, entrance side, completed passage) hypotheses.

    'crossed' is evidence in the current window, not a repeated fare event. Call
    reset for a new window. A missing fix or impossible transition breaks the chain.
    """
    def __init__(self, graph, *, tolerance_m=1.e-7):
        if not _number(tolerance_m) or not 0 <= tolerance_m <= 1:
            raise ValueError('Invalid tolerance')
        self._graph = graph
        self._tol = tolerance_m
        self.reset()

    def reset(self):
        self._states = set()
        self._positions = {}
        self._level = None

    def _on(self, edge, t, r):
        a, b = edge if r >= t else edge[::-1]
        for other, cost, gate, step in self._graph._adj.get(a, ()):
            if other == b and not step:
                yield abs(t-r)*cost, gate

    def _reachable(self, target, level, limit):
        # A bounded search is required. Globally shortest-only would silently
        # discard a longer but still feasible entrance or an uncharged bypass.
        queue, visited, result = [], set(), set()
        serial = count()

        def push(j, d, passed):
            if d <= limit and (j, passed) not in visited:
                heappush(queue, (d, next(serial), j, passed))

        for edge, entered, passed in self._states:
            t, loss = self._positions[edge]
            if edge[0] == edge[1]:
                push(edge[0], loss, passed)
                continue
            if edge in target:
                r, error = target[edge]
                if t == r and loss+error <= limit:
                    result.add((edge, entered, passed))
                for d, gate in self._on(edge, t, r):
                    if d+loss+error <= limit and (gate or entered is None):
                        result.add((edge, entered, passed))
            for stop, i in enumerate(edge):
                for d, gate in self._on(edge, t, stop):
                    if not gate and entered is not None:
                        continue
                    completed = gate and entered is not None and entered != i
                    push(i, d+loss, _cross(passed, entered, i) if completed else passed)

        while queue:
            d, _, i, passed = heappop(queue)
            if (i, passed) in visited:
                continue
            visited.add((i, passed))
            for edge, (r, error) in target.items():
                if i not in edge:
                    continue
                if edge[0] == edge[1]:
                    if d+error <= limit:
                        result.add((edge, None, passed))
                    continue
                for cost, gate in self._on(edge, edge.index(i), r):
                    if d+error+cost <= limit:
                        result.add((edge, i if gate else None, passed))
            for j, cost, gate, step in self._graph._adj.get(i, ()):
                if step and self._level == level:
                    continue
                push(j, d+cost, _cross(passed, i, j) if gate else passed)
        return result

    def tick(self, point, budget_m):
        """Supply one EN+level fix per tick or None at any gap, even a short gap."""
        if not _number(budget_m) or budget_m < 0:
            raise ValueError('Invalid distance budget')
        fix = _point(point)
        target = {} if fix is None else self._graph._locations(fix, self._tol)
        if not target:
            self.reset()
            return Observation('unknown', 'missing' if fix is None else 'unmapped', 0, 0)
        if not self._states:
            self._positions = target
            self._level = fix[2]
            self._states = {(edge, None, None) for edge in target}
            return Observation('unknown', 'start', len(target), len(target))
        states = self._reachable(target, fix[2], budget_m+1.e-8)
        if not states:
            self.reset()
            return Observation('unknown', 'disconnected_or_short', 0, 0)
        self._states = states
        self._positions = {key: target[key] for key, _, _ in states}
        self._level = fix[2]
        if len(states) != 1:
            return Observation('unknown', 'ambiguous', len(self._positions), len(states))
        _, _, proof = next(iter(states))
        if proof == ():
            return Observation('unknown', 'multiple_crossings', 1, 1)
        if proof is not None:
            return Observation('crossed', 'single_passage', 1, 1)
        return Observation('connected', 'no_complete_passage', 1, 1)
