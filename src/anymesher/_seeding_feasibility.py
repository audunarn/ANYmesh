"""Exact test for opposite-side seeding equations that have no solution.

Used only after the seeding repair has already given up.  The equations are
relaxed to rational counts of at least one division per unpinned class, so a
system reported here has no integer solution either.  The converse is not
claimed: ``None`` means "not shown to be infeasible".

Every report rests on a Farkas certificate that is verified in exact rational
arithmetic against the original equations: multipliers ``w`` with
``w.A >= 0`` and ``w.b < 0`` rule out ``A y = b`` with ``y >= 0``.  A defect
in the simplex search can therefore only lose a report, not invent one.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

# One equation ``sum(coefficient * n[variable]) + constant == 0`` with ``n >= 1``.
Equation = Tuple[Mapping[int, int], int]

# Work and cancellation contract (owner decision 2026-12-04), failing path only.
# The budget and the polling cover the proof search: components, pivots and
# trimming, counted in equation terms and tableau entries.  Running out anywhere in
# it leaves the answer unknown.  It is a count, not a time, so the answer is the
# same on every machine.  Cancellation is polled on entry and exit, before every
# pivot and between rows; one row is not interrupted.  The caller's one linear pass
# that writes down the equations is outside the budget (the repair that has just
# given up made one such pass per sweep).
_MAX_WORK = 1_000_000
_POLL_EVERY = 256
_MAX_FILTERED_ROWS = 64


class _Exhausted(Exception):
    pass


class _Meter:
    """The one place where work is charged and cancellation is polled."""

    def __init__(self, check: Callable[[], None] | None) -> None:
        self.left = _MAX_WORK
        self._check = check
        self._since = 0

    def poll(self) -> None:
        self._since = 0
        if self._check is not None:
            self._check()

    def charge(self, units: int) -> None:
        """Pay for work before doing it."""
        if units > self.left:
            raise _Exhausted
        self.left -= units
        self._since += units
        if self._since >= _POLL_EVERY:
            self.poll()


def contradictory_equations(
    equations: Sequence[Equation], *, check: Callable[[], None] | None = None,
) -> Tuple[int, ...] | None:
    """Indices of equations that cannot all hold, or ``None``.

    The set is irreducible (dropping any member removes the proof) unless it has
    more than ``_MAX_FILTERED_ROWS`` members.
    """

    meter = _Meter(check)
    meter.poll()
    try:
        found = _search(equations, meter)
    except _Exhausted:
        found = None
    meter.poll()
    return found


def _search(equations: Sequence[Equation], meter: _Meter) -> Tuple[int, ...] | None:
    for component in _components(equations, meter):
        support = _certificate_support(equations, component, meter)
        if support is None:
            continue
        if len(support) <= _MAX_FILTERED_ROWS:
            kept = list(support)
            for index in support:
                if index not in kept:
                    continue
                trial = [item for item in kept if item != index]
                smaller = _certificate_support(equations, trial, meter)
                if smaller is not None:
                    kept = list(smaller)
            support = tuple(kept)
        return tuple(sorted(support))
    return None


def _components(equations: Sequence[Equation], meter: _Meter) -> List[List[int]]:
    parent = list(range(len(equations)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    first: Dict[int, int] = {}
    for index, (terms, _) in enumerate(equations):
        meter.charge(1 + len(terms))
        for variable, coefficient in terms.items():
            if coefficient:
                other = first.setdefault(variable, index)
                parent[find(index)] = find(other)
    groups: Dict[int, List[int]] = {}
    for index in range(len(equations)):
        groups.setdefault(find(index), []).append(index)
    return [groups[root] for root in sorted(groups)]


def _certificate_support(
    equations: Sequence[Equation], indices: Sequence[int],
    meter: _Meter,
) -> Tuple[int, ...] | None:
    """Phase-one simplex with Bland's rule; return the proving rows."""

    meter.charge(sum(1 + len(equations[i][0]) for i in indices))
    variables = sorted({v for i in indices for v, c in equations[i][0].items() if c})
    column = {variable: position for position, variable in enumerate(variables)}
    width = len(variables)
    # Shift n = 1 + y, y >= 0: A y = b.
    matrix = [{column[v]: c for v, c in equations[i][0].items() if c} for i in indices]
    bound = [-(equations[i][1] + sum(row.values())) for i, row in zip(indices, matrix)]
    signs = [-1 if value < 0 else 1 for value in bound]
    rows: List[Dict[int, Fraction]] = []
    rhs: List[Fraction] = []
    cost: Dict[int, Fraction] = {}
    for position, (row, value, sign) in enumerate(zip(matrix, bound, signs)):
        meter.charge(1 + 2 * len(row))
        tableau = {j: Fraction(sign * c) for j, c in row.items()}
        for j, c in tableau.items():
            cost[j] = cost.get(j, Fraction(0)) - c
        tableau[width + position] = Fraction(1)
        rows.append(tableau)
        rhs.append(Fraction(sign * value))
    basis = [width + position for position in range(len(rows))]

    while True:
        meter.poll()
        # Pricing, the ratio test and the elimination scan.
        meter.charge(len(cost) + 2 * len(rows))
        entering = min((j for j, d in cost.items() if d < 0), default=None)
        if entering is None:
            break
        leaving = min(
            (i for i, row in enumerate(rows) if row.get(entering, 0) > 0),
            key=lambda i: (rhs[i] / rows[i][entering], basis[i]),
            default=None,
        )
        if leaving is None:  # impossible for a bounded phase-one objective
            return None
        scale = rows[leaving][entering]
        meter.charge(len(rows[leaving]))
        pivot_row = {j: c / scale for j, c in rows[leaving].items()}
        pivot_rhs = rhs[leaving] / scale
        rows[leaving], rhs[leaving] = pivot_row, pivot_rhs
        basis[leaving] = entering
        for i, row in enumerate(rows):
            factor = row.get(entering)
            if i != leaving and factor:
                meter.charge(len(pivot_row))
                _subtract(row, pivot_row, factor)
                rhs[i] -= factor * pivot_rhs
        meter.charge(len(pivot_row))
        _subtract(cost, pivot_row, cost[entering])

    meter.charge(len(rows) + sum(len(row) for row in matrix))
    # Dual of artificial i is 1 - reduced cost; undo the row sign and negate.
    weights = [
        -signs[i] * (Fraction(1) - cost.get(width + i, Fraction(0)))
        for i in range(len(rows))
    ]
    combined: Dict[int, Fraction] = {}
    for weight, row in zip(weights, matrix):
        if weight:
            for j, c in row.items():
                combined[j] = combined.get(j, Fraction(0)) + weight * c
    if sum(w * b for w, b in zip(weights, bound)) >= 0 or any(g < 0 for g in combined.values()):
        return None
    return tuple(index for index, weight in zip(indices, weights) if weight)


def _subtract(target: Dict[int, Fraction], source: Mapping[int, Fraction], factor: Fraction) -> None:
    for j, c in source.items():
        value = target.get(j, Fraction(0)) - factor * c
        if value:
            target[j] = value
        else:
            target.pop(j, None)
