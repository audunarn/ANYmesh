"""M3a-2: contradictory opposite-side equations are refused as such, not as a sweep cap."""

from __future__ import annotations

import itertools
import math
import random

import numpy as np
import pytest

from anygeometry.model import GeometryModel
from anygeometry.surfaces import Plane

import anymesher.seeding as seeding_module
from anymesher import generate_mesh, refine_at, solve_seeding
from anymesher.seeding import SeedingConflict

R, A, H = 0.010, 0.040, 0.160  # end radius, half slot length, half plate width
YB, C = A - R, math.cos(math.radians(45.0))


def contradictory_equations(equations):
    from anymesher._seeding_feasibility import contradictory_equations as check
    return check(equations)


def slot_plate(drops=None):
    """Four quads beside a rounded slot and four pentagons round its ends.

    ``drops`` gives, per pentagon, which of its five turns is not a corner;
    ``None`` keeps the corners ANYgeometry picks, which contradict each other.
    """
    g = GeometryModel()
    points, edges = {}, {}

    def point(p):
        key = (round(p[0], 9), round(p[1], 9))
        if key not in points:
            points[key] = g.add_point(p[0], p[1], 0.0)
        return points[key], key

    def edge(spec):
        a, ka = point(spec[1])
        if spec[0] == "L":
            b, kb = point(spec[2])
            key = ("L", frozenset((ka, kb)))
            if key not in edges:
                edges[key] = g.add_line(a, b)
        else:
            m, km = point(spec[2])
            b, kb = point(spec[3])
            key = ("A", frozenset((ka, kb)), km)
            if key not in edges:
                edges[key] = g.add_arc(a, m, b)
        return edges[key]

    quadrant = [
        [("L", (R, 0), (H, 0)), ("L", (H, 0), (H, YB)), ("L", (H, YB), (R, YB)), ("L", (R, YB), (R, 0))],
        [("A", (R, YB), (R * C, YB + R * C), (0, A)), ("L", (0, A), (0, H)), ("L", (0, H), (H, H)),
         ("L", (H, H), (H, YB)), ("L", (H, YB), (R, YB))],
    ]
    plane = Plane((-H, -H, 0.0), (2 * H, 0.0, 0.0), (0.0, 2 * H, 0.0))
    pentagon = 0
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        for spec in quadrant:
            ids = [edge(tuple([e[0]] + [(sx * p[0], sy * p[1]) for p in e[1:]])) for e in spec]
            if sx * sy < 0:
                ids.reverse()
            face = g.add_face(ids, surface=plane)
            if len(ids) == 5:
                if drops is not None:
                    loop = g.faces[face].loop
                    g.remove_face(face)
                    g.add_face_from_loop(
                        loop, tuple(k for k in range(5) if k != drops[pentagon]), surface=plane)
                pentagon += 1
    return g


@pytest.mark.parametrize("request_mesh", [
    lambda g: solve_seeding(g, target_size=0.03),
    lambda g: generate_mesh(g, target_size=0.03, strategy="auto"),
    lambda g: generate_mesh(g, target_size=0.03, strategy="native",
                            refinements=[refine_at((0.0, A, 0.0), 0.01, radius=0.04)]),
], ids=["solve_seeding", "auto", "native-refined"])
def test_contradictory_slot_faces_are_named(request_mesh):
    # PR B changes which of these requests still refuse.
    with pytest.raises(Exception) as caught:
        request_mesh(slot_plate())
    error = caught.value
    refusal = error if isinstance(error, SeedingConflict) else error.__cause__
    assert "did not settle" not in str(error)
    assert type(refusal).__name__ == "SeedingInfeasible"
    assert "no solution" in str(refusal)
    assert len(refusal.face_ids) == 2
    assert set(refusal.face_ids) <= set(slot_plate().faces)
    assert refusal.edge_ids
    for face_id in refusal.face_ids:
        assert f"face {face_id}:" in str(refusal)


def test_successful_seeding_never_runs_the_check(monkeypatch):
    calls = []
    monkeypatch.setattr(seeding_module, "_refuse_if_infeasible", lambda *a: calls.append(a))
    solve_seeding(slot_plate((2, 2, 2, 2)), target_size=0.03)
    assert calls == []


def test_all_corner_choices():
    """Of the 625 corner choices 595 seed and 30 are reported as having no solution."""
    from anymesher.seeding import SeedingInfeasible

    solved = infeasible = 0
    for drops in itertools.product(range(5), repeat=4):
        g = slot_plate(drops)
        try:
            solve_seeding(g, target_size=0.03)
        except SeedingInfeasible:
            infeasible += 1
        else:
            solved += 1
    assert (solved, infeasible) == (595, 30)


def test_check_agrees_with_exhaustive_search():
    """Small random systems: never report one that has an integer solution."""
    rng = random.Random(20261204)
    reported = solvable = 0
    for _ in range(1500):
        width = rng.randint(1, 4)
        equations = []
        for _ in range(rng.randint(1, 4)):
            terms = {v: rng.choice((-2, -1, 1, 2)) for v in range(width) if rng.random() < 0.6}
            constant = rng.randint(-4, 4)
            if terms or constant:
                equations.append((terms, constant))
        found = contradictory_equations(equations)
        witness = any(
            all(sum(c * n[v] for v, c in terms.items()) + k == 0 for terms, k in equations)
            for n in itertools.product(range(1, 8), repeat=width))
        solvable += witness
        if found is not None:
            reported += 1
            assert not witness, equations
            kept = [equations[i] for i in found]
            assert contradictory_equations(kept) is not None
            for drop in range(len(kept)):
                assert contradictory_equations(kept[:drop] + kept[drop + 1:]) is None, equations
    assert reported > 100 and solvable > 100


def test_rationally_solvable_system_is_not_reported():
    # 2 n = 3 has no integer solution; the check does not claim it.
    assert contradictory_equations([({0: 2}, -3)]) is None


def test_growing_pair_is_infeasible():
    # n0 = n2 + n1 and n1 = n3 + n0 force n2 + n3 = 0.
    assert contradictory_equations(
        [({0: 1, 1: -1, 2: -1}, 0), ({1: 1, 0: -1, 3: -1}, 0)]) == (0, 1)


def test_exhausted_but_unproven_refusal_is_unchanged(monkeypatch):
    monkeypatch.setattr(seeding_module, "contradictory_equations", lambda *a, **k: None)
    with pytest.raises(SeedingConflict, match="did not settle"):
        solve_seeding(slot_plate(), target_size=0.03)


def split_side_face():
    """A rectangle whose bottom side has two edges: n(top) = n(left half) + n(right half)."""
    g = GeometryModel()
    points = [g.add_point(x, y, 0.0) for x, y in ((0, 0), (1, 0), (2, 0), (2, 1), (0, 1))]
    edges = [g.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])]
    face = g.add_face(edges, surface=Plane((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    loop = g.faces[face].loop
    g.remove_face(face)
    g.add_face_from_loop(loop, (0, 2, 3, 4), surface=Plane((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    return g, edges


def test_narrow_integer_pins_do_not_overflow_into_a_report():
    g, edges = split_side_face()
    pins = {edges[0]: np.int8(70), edges[1]: np.int8(70)}  # the top can take 140
    with pytest.raises(SeedingConflict) as caught:
        solve_seeding(g, target_size=1.0, overrides=pins, max_sweeps=0)
    assert type(caught.value) is SeedingConflict


def test_cancellation_during_the_last_pivot_is_seen():
    from anymesher import _seeding_feasibility as module

    class Cancelled(Exception):
        pass

    polls = []
    equations = [({0: 1, 1: -1, 2: -1}, 0), ({1: 1, 0: -1, 3: -1}, 0)]
    module.contradictory_equations(equations, check=lambda: polls.append(None))
    for stop_at in range(1, len(polls) + 1):
        seen = []

        def check():
            seen.append(None)
            if len(seen) == stop_at:
                raise Cancelled

        with pytest.raises(Cancelled):
            module.contradictory_equations(equations, check=check)
    # one poll per pivot and one on the way out, not one per 64
    assert len(polls) >= 4


def test_work_is_bounded_across_the_whole_call(monkeypatch):
    from anymesher import _seeding_feasibility as module

    # Provably infeasible: n0 = ... = n40, with 3 at one end and 4 at the other.
    equations = [({i: 1, i + 1: -1}, 0) for i in range(40)]
    equations += [({40: 1}, -3), ({0: 1}, -4)]
    assert module.contradictory_equations(equations) is not None
    monkeypatch.setattr(module, "_MAX_WORK", 100, raising=False)
    assert module.contradictory_equations(equations) is None


def test_one_pivot_cannot_exceed_the_budget(monkeypatch):
    from anymesher import _seeding_feasibility as module

    equations = [({v: 1 for v in range(20)}, -20) for _ in range(6)]
    real_subtract, real_charge = module._subtract, module._Meter.charge
    charged, eliminated, before_first = [0], [], []

    def charge(meter, units):
        real_charge(meter, units)
        charged[0] += units

    def subtract(target, source, factor):
        if not before_first:
            before_first.append(charged[0])
        eliminated.append(len(source))
        real_subtract(target, source, factor)

    monkeypatch.setattr(module._Meter, "charge", charge)
    monkeypatch.setattr(module, "_subtract", subtract)
    module.contradictory_equations(equations)
    full = len(eliminated)
    # Enough for the setup and the first eliminations of the first pivot only.
    budget = before_first[0] + 2 * eliminated[0]
    monkeypatch.setattr(module, "_MAX_WORK", budget)
    charged[0] = 0
    eliminated.clear()
    assert module.contradictory_equations(equations) is None
    assert 0 < len(eliminated) < min(full, 5)
    assert charged[0] <= budget


def test_exhaustion_while_trimming_keeps_the_answer_unknown(monkeypatch):
    from anymesher import _seeding_feasibility as module

    equations = [({0: 1}, -1), ({0: 1}, -2)]
    answers = []
    for budget in range(1, 200):
        monkeypatch.setattr(module, "_MAX_WORK", budget)
        answers.append(module.contradictory_equations(equations))
    first = next(i for i, answer in enumerate(answers) if answer is not None)
    # A report only once the whole job, trimming included, fits the budget.
    assert all(answer == (0, 1) for answer in answers[first:])
    full = []
    monkeypatch.setattr(module, "_MAX_WORK", first + 1)
    real = module._Meter.charge

    def watch(meter, units):
        real(meter, units)
        full.append(meter.left)

    monkeypatch.setattr(module._Meter, "charge", watch)
    assert module.contradictory_equations(equations) == (0, 1)
    assert min(full) >= 0


def test_cancellation_is_seen_during_setup():
    from anymesher import _seeding_feasibility as module

    class Cancelled(Exception):
        pass

    class Counted(dict):
        reads = 0

        def items(self):
            Counted.reads += 1
            return super().items()

    def check():
        raise Cancelled

    with pytest.raises(Cancelled):
        module.contradictory_equations([(Counted({i: 1, i + 1: -1}), 0) for i in range(100)], check=check)
    assert Counted.reads == 0


def test_non_integral_pins_still_poll_cancellation():
    class Cancelled(Exception):
        pass

    def cancel(stage):
        if stage == "seeding feasibility":
            raise Cancelled

    g, edges = split_side_face()
    with pytest.raises(Cancelled):
        solve_seeding(g, target_size=1.0, max_sweeps=0, cancellation_check=cancel,
                      overrides={edges[0]: np.float64(70), edges[1]: np.float64(70)})


def test_early_return_polls_cancellation_on_the_way_out():
    class Cancelled(Exception):
        pass

    polls = []

    def cancel(stage):
        if stage == "seeding feasibility":
            polls.append(stage)
            if len(polls) > 1:  # requested just after the first poll
                raise Cancelled

    g, edges = split_side_face()
    with pytest.raises(Cancelled):
        solve_seeding(g, target_size=1.0, max_sweeps=0, cancellation_check=cancel,
                      overrides={edges[0]: 1.5})

