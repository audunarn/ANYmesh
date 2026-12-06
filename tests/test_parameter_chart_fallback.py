"""The planar parameter-chart fallback must not add boundary stations.

It runs in (u, v) with the target size of the physical (metre) chart. With
Plane vectors shorter than one it used to subdivide the boundary, so the
splittable node-index keys no longer named an edge ("mutable T3 topology lost
splittable edges").
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest
from anygeometry.model import GeometryModel
from anygeometry.surfaces import Plane

import anymesher.hybrid as hybrid
from anymesher.hybrid import generate_hybrid_mesh_result
from anymesher.native_v2 import NativeMeshingOptions
from anymesher.structured import StructuredMeshingOptions
from anymesher.surface_mesh import mesh_planar_surface

TWO_PLATES = (((0, 0), (1, 0), (1, 1), (0, 1)), ((1, 0), (2, 0), (2, 1), (1, 1)))


def _two_plates(side):
    geometry = GeometryModel()
    points, edges = {}, {}
    for ring in TWO_PLATES:
        ids = []
        for x, y in ring:
            if (x, y) not in points:
                points[(x, y)] = geometry.add_point(x * side, y * side, 0.0)
            ids.append(points[(x, y)])
        loop = []
        for first, second in zip(ids, ids[1:] + ids[:1]):
            key = frozenset((first, second))
            if key not in edges:
                edges[key] = geometry.add_line(first, second)
            loop.append(edges[key])
        face = geometry.add_face(loop)
        origin = np.array(geometry.vertex_position(ids[0]))
        geometry._put_entity("face", replace(
            geometry.faces[face], surface=Plane(origin, (side, 0, 0), (0, side, 0))))
    return geometry


def _mesh(side, monkeypatch):
    """Strict-policy native mesh; also return the uv-chart mesher call count."""
    calls = []
    original = hybrid.mesh_planar_surface

    def counted(outer, *args, **kwargs):
        # The parameter chart is the only caller that omits constraints.
        if "constraints" not in kwargs:
            calls.append(len(outer))
        return original(outer, *args, **kwargs)

    monkeypatch.setattr(hybrid, "mesh_planar_surface", counted)
    base = StructuredMeshingOptions()
    strict = replace(base, quality_policy=replace(
        base.quality_policy, maximum_aspect_ratio=1.000001))
    result = generate_hybrid_mesh_result(
        _two_plates(side), target_size=min(0.1 * side, 0.1), strategy="native",
        recombine=True, _native_surface_options=strict,
        native_options=NativeMeshingOptions(
            point_placement="frontal_delaunay", metric_mode="isotropic_spatial"))
    return result.mesh, len(calls)


def _connectivity(mesh):
    return (sorted(tuple(map(int, c)) for c in mesh.quads.values()),
            sorted(tuple(map(int, c)) for c in mesh.tris.values()))


def test_short_plane_vectors_keep_the_physical_candidate(monkeypatch):
    mesh, parameter_calls = _mesh(0.5, monkeypatch)
    unit, _ = _mesh(1.0, monkeypatch)

    assert parameter_calls == 0
    assert len(mesh.nodes) == len(unit.nodes)
    assert len(mesh.quads) + len(mesh.tris) > 0
    use = {}
    for cell in [*mesh.quads.values(), *mesh.tris.values()]:
        for first, second in zip(cell, [*cell[1:], cell[0]]):
            key = tuple(sorted((int(first), int(second))))
            use[key] = use.get(key, 0) + 1
    assert set(use.values()) <= {1, 2}
    # Two 0.5 m squares side by side, 0.05 m stations: 60 outline segments.
    assert sum(count == 1 for count in use.values()) == 60


def test_parameter_chart_still_runs_when_it_needs_no_new_station(monkeypatch):
    _, parameter_calls = _mesh(2.0, monkeypatch)
    assert parameter_calls == 2


@pytest.mark.parametrize("registered", (True, False))
def test_accepted_fallback_needs_a_registered_boundary(monkeypatch, registered):
    """Force the quality gates open: only the registration check then decides."""
    import anymesher.surface_mesh as surface_mesh

    consulted, cores = [], []
    original = hybrid.mesh_planar_surface

    def accepted(outer, *args, **kwargs):
        core = original(outer, *args, **kwargs)
        if "constraints" not in kwargs:
            kwargs["diagnostics"]["quality_policy"] = {"accepted": True}
            cores.append(len(core.node_coordinates))
        return core

    def check(core, input_rows, shared_rows):
        # The uv candidate just meshed, with that face's registered row count.
        assert len(core.node_coordinates) == cores[-1] and 0 < input_rows < cores[-1]
        consulted.append(input_rows)
        return registered

    monkeypatch.setattr(hybrid, "mesh_planar_surface", accepted)
    monkeypatch.setattr(surface_mesh, "_quality_not_worse", lambda *_: True)
    monkeypatch.setattr(hybrid, "_boundary_is_registered", check)
    mesh, _ = _mesh(2.0, monkeypatch)

    assert len(consulted) == len(cores) == 2
    # Physical candidate: 1037 nodes. The coarser uv candidate has fewer.
    assert (len(mesh.nodes) < 1037) == registered


# Only the closing segment is longer than the target, so the added point is
# appended after the input rows and the "first rows" ordering check passes.
CLOSING_LONG = np.array(
    [(0, 0), (.09, 0), (.18, 0), (.18, .09), (.14, .15), (.07, .15), (0, .15)], float)


def test_added_boundary_point_is_not_a_registered_station():
    densified = mesh_planar_surface(CLOSING_LONG, target_size=0.1, recombine=False)
    assert np.allclose(densified.node_coordinates[:len(CLOSING_LONG), :2], CLOSING_LONG,
                       rtol=0, atol=2e-14)
    assert hybrid._would_add_boundary_stations((CLOSING_LONG,), 0.1)
    assert not hybrid._boundary_is_registered(densified, len(CLOSING_LONG), ())

    kept = mesh_planar_surface(CLOSING_LONG, target_size=0.2, recombine=False)
    assert not hybrid._would_add_boundary_stations((CLOSING_LONG,), 0.2)
    assert hybrid._boundary_is_registered(kept, len(CLOSING_LONG), ())


@pytest.mark.parametrize("recombine", (False, True))
@pytest.mark.parametrize("order", ("linear", "quadratic"))
def test_registered_boundary_accepts_either_order(recombine, order):
    square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    core = mesh_planar_surface(square, target_size=1.5, recombine=recombine, order=order)
    assert hybrid._boundary_is_registered(core, len(square), ())
    assert not hybrid._boundary_is_registered(core, len(square) - 1, ())
    assert hybrid._boundary_is_registered(core, len(square) - 1, (len(square) - 1,))


@pytest.mark.parametrize("size", (0.1, 0.07, 1.0 / 3.0, 0.2 * (1 + 2**-52), 0.2 * (1 - 2**-52)))
def test_station_prediction_matches_densification(size):
    from anymesher.surface_mesh import _densify_loop

    rng = np.random.default_rng(3)
    for _ in range(200):
        ring = rng.integers(0, 6, size=(5, 2)) * (size / rng.integers(1, 4))
        ring = np.asarray(ring, float) + rng.integers(0, 2) * 0.3
        assert hybrid._would_add_boundary_stations((ring,), size) == (
            len(_densify_loop(ring, size)) != len(ring))


def test_station_prediction_is_cheap_for_a_large_face():
    angle = np.linspace(0.0, 2.0 * np.pi, 10_000, endpoint=False)
    ring = np.column_stack((np.cos(angle), np.sin(angle)))
    started = perf_counter()
    for _ in range(5):
        assert not hybrid._would_add_boundary_stations((ring,), 0.01)
    assert (perf_counter() - started) / 5 < 0.05  # criterion is 5 ms; CI slack
