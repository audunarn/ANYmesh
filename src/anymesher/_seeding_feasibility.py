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

# Bounds on the failing path only.  One call may touch this many tableau rows and
# entries in total, over every component and retry; running out leaves the answer
# unknown.  It is a count, not a time, so the answer is the same on every machine.
_MAX_WORK = 1_000_000
_MAX_FILTERED_ROWS = 64


def contradictory_equations(
    equations: Sequence[Equation], *, check: Callable[[], None] | None = None,
) -> Tuple[int, ...] | None:
    """Indices of equations that cannot all hold, or ``None``.

    The set is irreducible (dropping any member removes the proof) unless it has
    more than ``_MAX_FILTERED_ROWS`` members.
    """

    work = [_MAX_WORK]
    for component in _components(equations):
        support = _certificate_support(equations, component, check, work)
        if support is None:
            continue
        if len(support) <= _MAX_FILTERED_ROWS:
            kept = list(support)
            for index in support:
                if index not in kept:
                    continue
                trial = [item for item in kept if item != index]
                smaller = _certificate_support(equations, trial, check, work)
                if smaller is not None:
                    kept = list(smaller)
            support = tuple(kept)
        if check is not None:
            check()
        return tuple(sorted(support))
    if check is not None:
        check()
    return None


def _components(equations: Sequence[Equation]) -> List[List[int]]:
    parent = list(range(len(equations)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    first: Dict[int, int] = {}
    for index, (terms, _) in enumerate(equations):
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
    check: Callable[[], None] | None, work: List[int],
) -> Tuple[int, ...] | None:
    """Phase-one simplex with Bland's rule; return the proving rows."""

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
        tableau = {j: Fraction(sign * c) for j, c in row.items()}
        for j, c in tableau.items():
            cost[j] = cost.get(j, Fraction(0)) - c
        tableau[width + position] = Fraction(1)
        rows.append(tableau)
        rhs.append(Fraction(sign * value))
    basis = [width + position for position in range(len(rows))]

    while True:
        if check is not None:
            check()
        # Rows scanned by the ratio test and the elimination, plus the pricing.
        work[0] -= 2 * len(rows) + len(cost)
        if work[0] < 0:
            return None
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
        pivot_row = {j: c / scale for j, c in rows[leaving].items()}
        pivot_rhs = rhs[leaving] / scale
        rows[leaving], rhs[leaving] = pivot_row, pivot_rhs
        basis[leaving] = entering
        for i, row in enumerate(rows):
            factor = row.get(entering)
            if i != leaving and factor:
                work[0] -= len(pivot_row)
                _subtract(row, pivot_row, factor)
                rhs[i] -= factor * pivot_rhs
        _subtract(cost, pivot_row, cost[entering])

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
