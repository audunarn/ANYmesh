"""Regression (GUI tripod, 2026-11-28): frontal refinement on a stretched planar strip chart.

Working face 57 of the floating tripod is a flat 0.319 m x 19 m web strip meshed on a unit-square
chart. Angles are judged in physical coordinates and points proposed in the chart, so the queue keeps
refining one spot; on ANYmesh b16ac98 it inserted near-duplicate points (1e-7 m apart against a 0.5 m
target) and published zero-area triangles. The boundary rows below are the captured chart boundary.
"""
from __future__ import annotations

import numpy as np
import pytest

from anymesher import NativeMeshingOptions
from anymesher.native_v2 import frontal_delaunay_refine
from anymesher.triangulation import triangulate_polygon

_ORIGIN = np.array((51.19615, 3.0, 5.6376))
_ACROSS = np.array((50.93634, 2.85, 5.52998)) - _ORIGIN      # 0.319 m
_ALONG = np.array((37.6376, 3.0, 19.19615)) - _ORIGIN        # 19.17 m
_TARGET = 0.5045971393782972


_RIGHT = (0.02602, 0.05204, 0.07806, 0.10408, 0.1301, 0.15612, 0.18214, 0.20816, 0.23418, 0.2602, 0.28622, 0.31224, 0.33827, 0.36429, 0.39031, 0.41633, 0.44235, 0.46837, 0.49439, 0.52041, 0.54643, 0.57245, 0.59847, 0.62449, 0.65051, 0.67653, 0.70255, 0.72857, 0.75459, 0.78061, 0.80663, 0.83265, 0.85867, 0.88469, 0.91071, 0.93673, 0.96275, 0.98878)
_LEFT = (0.97368, 0.94737, 0.92105, 0.89474, 0.86842, 0.84211, 0.81579, 0.78947, 0.76316, 0.73684, 0.71053, 0.68421, 0.65789, 0.63158, 0.60526, 0.57895, 0.55263, 0.52632, 0.5, 0.47368, 0.44737, 0.42105, 0.39474, 0.36842, 0.34211, 0.31579, 0.28947, 0.26316, 0.23684, 0.21053, 0.18421, 0.15789, 0.13158, 0.10526, 0.07895, 0.05263, 0.02632)


def _outer():
    return np.asarray([(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), *((1.0, y) for y in _RIGHT), (0.5, 0.99439),
                       (0.0, 1.0), *((0.0, y) for y in _LEFT)])


def _to_physical(points):
    points = np.asarray(points, dtype=np.float64)
    return _ORIGIN[None] + points[:, 0, None] * _ACROSS[None] + points[:, 1, None] * _ALONG[None]


def test_stretched_strip_frontal_refinement_never_inserts_near_duplicates():
    outer = _outer()
    assert len(outer) == 80
    triangulation = triangulate_polygon(outer, backend="python")
    refined, report = frontal_delaunay_refine(
        triangulation,
        NativeMeshingOptions(point_placement="frontal_delaunay", metric_mode="isotropic_spatial",
                             max_insertions=2000, max_topology_operations=1_000_000),
        target_size=_TARGET,
        metric_to_physical=_to_physical,
        metric_jacobian=np.column_stack((_ACROSS, _ALONG)),
    )
    points = np.asarray(refined.points, dtype=np.float64)
    corners = points[np.asarray(refined.triangles)]
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    # The validator's zero-area tolerance for this chart (extent 1): 1e-14.
    assert int(np.count_nonzero(area <= 1.0e-14)) == 0
    # No edge shorter than the guard distance in the refinement's own metric (here isotropic in the
    # chart with length metric_target_minimum); on b16ac98 chart edges reached about 1e-9.
    chart_target = report["metric_target_minimum"]
    edges = {tuple(sorted((int(a), int(b)))) for tri in refined.triangles
             for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))}
    shortest = min(float(np.linalg.norm(points[a] - points[b])) for a, b in edges)
    assert shortest >= 1.0e-3 * chart_target * 0.5
    assert report.get("near_duplicate_rejections", 0) > 0


def test_legacy_metric_frontal_refinement_never_joins_a_near_duplicate_cavity_vertex():
    """Codex r1: the guard must cover every vertex the new node joins, not only the proposing triangle."""
    square = np.asarray(((0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)))
    refined, report = frontal_delaunay_refine(
        triangulate_polygon(square, backend="python"),
        NativeMeshingOptions(point_placement="frontal_delaunay", metric_mode="legacy",
                             max_insertions=200, max_topology_operations=100_000),
        target_size=0.8,
    )
    points = np.asarray(refined.points, dtype=np.float64)
    corners = points[np.asarray(refined.triangles)]
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    assert int(np.count_nonzero(area <= 9.0e-14)) == 0  # validator tolerance, extent 3; b16ac98: 6
    edges = {tuple(sorted((int(a), int(b)))) for tri in refined.triangles
             for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))}
    assert min(float(np.linalg.norm(points[a] - points[b])) for a, b in edges) >= 1.0e-3 * 0.8 * 0.5
    assert report.get("near_duplicate_rejections", 0) > 0


def _square_frontal_options(**changes):
    from anymesher import MetricFieldSpec
    from anymesher.surface_mesh import SurfaceMeshOptions
    return SurfaceMeshOptions(target_size=0.45, backend="python", **{"recombine": False, **changes},
        native_options=NativeMeshingOptions(point_placement="frontal_delaunay", metric_mode="isotropic_spatial",
                                            metric_field=MetricFieldSpec.uniform(0.20), max_insertions=24,
                                            max_topology_operations=2_000))


def _invalid_publication(monkeypatch, route, published=3, spent=True, seed_valid=True, gates_fail=True):
    """Label the frontal report (route, published insertions, budget spent) and make every validity gate fail.

    Test-side isolation of the publication mapping only; the frontal path itself runs unchanged."""
    import anymesher.surface_mesh as surface_mesh
    from anymesher.quality_v2 import MeshValidityError
    real_path = surface_mesh._run_frontal_quality_path
    real_quality_path = surface_mesh._run_quality_path

    def labelled(*args, **kwargs):
        path, report = real_path(*args, **kwargs)
        if route is not None:
            report["selected_route"] = route
            report["published_insertions"] = published
            report["insertions"] = report["insertion_budget"] if spent else 1
            report["topology_operations"] = 0
            report.pop("reserved_node_reuses", None)
        return path, report

    def seed(*args, **kwargs):
        path = real_quality_path(*args, **kwargs)
        if not seed_valid:
            path["best"].report["invalid_element_count"] = 1
        return path

    def invalid(core, *args, **kwargs):
        raise MeshValidityError("triangle 1 has zero or non-finite area")

    monkeypatch.setattr(surface_mesh, "_run_frontal_quality_path", labelled)
    monkeypatch.setattr(surface_mesh, "_run_quality_path", seed)
    if gates_fail:
        monkeypatch.setattr(surface_mesh, "assert_valid_mesh", invalid)


_SQUARE = np.asarray(((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)))


@pytest.mark.parametrize("changes", [{}, {"recombine": True}, {"order": "quadratic"}],
                         ids=["linear", "recombination-gate", "quadratic-gate"])
def test_invalid_budget_limited_frontal_result_is_a_typed_recoverable_refusal(monkeypatch, changes):
    """Every validity gate after frontal refinement is classified (Codex r1), not only the last one."""
    from anymesher.errors import NativeSurfaceUnsupported
    from anymesher.quality_v2 import MeshValidityError
    from anymesher.recovery import _RECOVERABLE
    from anymesher.surface_mesh import FrontalRefinementExhausted, mesh_planar_surface
    _invalid_publication(monkeypatch, "frontal_delaunay_budget_limited")
    with pytest.raises(FrontalRefinementExhausted, match="exhausted its budget.*zero or non-finite area") as caught:
        mesh_planar_surface(_SQUARE, options=_square_frontal_options(**changes))
    assert isinstance(caught.value, NativeSurfaceUnsupported) and isinstance(caught.value, MeshValidityError)
    assert isinstance(caught.value, _RECOVERABLE)
    assert isinstance(caught.value.__cause__, MeshValidityError)


@pytest.mark.parametrize("route, changes", [
    (None, {}), ("frontal_delaunay", {}), ("frontal_delaunay_geometry_limited", {}),
    ("frontal_delaunay_budget_limited", {"published": 0}),        # retained seed (Codex r1)
    ("frontal_delaunay_budget_limited", {"spent": False}),        # budget not spent (Codex r2)
    ("frontal_delaunay_budget_limited", {"seed_valid": False}),   # defect already in the seed (Codex r2)
], ids=["no-label", "frontal", "geometry-limited", "seed-retained", "budget-not-spent", "invalid-seed"])
def test_other_invalid_frontal_results_keep_the_plain_validity_error(monkeypatch, route, changes):
    from anymesher.quality_v2 import MeshValidityError
    from anymesher.surface_mesh import FrontalRefinementExhausted, mesh_planar_surface
    _invalid_publication(monkeypatch, route, **changes)
    with pytest.raises(MeshValidityError) as caught:
        mesh_planar_surface(_SQUARE, options=_square_frontal_options())
    assert not isinstance(caught.value, FrontalRefinementExhausted)


def test_frontal_sink_is_internal():
    from anymesher.errors import MeshError
    from anymesher.surface_mesh import mesh_planar_surface
    with pytest.raises(MeshError, match="internal"):
        mesh_planar_surface(_SQUARE, options=_square_frontal_options(), _frontal_sink={})


def test_callback_validity_error_after_frontal_refinement_keeps_its_identity(monkeypatch):
    """Codex r2: a MeshValidityError raised by the cancellation callback is never reclassified."""
    from anymesher.quality_v2 import MeshValidityError
    from anymesher.surface_mesh import mesh_planar_surface
    _invalid_publication(monkeypatch, "frontal_delaunay_budget_limited", gates_fail=False)
    sentinel = MeshValidityError("callback sentinel")

    def callback(phase):
        if phase == "native surface quality candidate selection complete":
            raise sentinel

    with pytest.raises(MeshValidityError) as caught:
        mesh_planar_surface(_SQUARE, options=_square_frontal_options(), cancellation_check=callback)
    assert caught.value is sentinel


def test_public_signature_hides_the_internal_sink():
    import inspect
    from anymesher import surface_mesh as module
    for function in (module.mesh_planar_surface, module.surface_mesh, module.generate_surface_mesh):
        parameters = inspect.signature(function).parameters
        assert "_frontal_sink" not in parameters and "outer" in parameters and "options" in parameters
