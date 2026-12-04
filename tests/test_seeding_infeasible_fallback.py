"""M3a-2: requests whose mapped seeding has no solution recover, strict ones still refuse."""

from __future__ import annotations

import pytest

import anymesher.recovery as recovery_module
from anymesher import generate_mesh, refine_at
from anymesher.errors import MeshError
from anymesher.hybrid import generate_hybrid_mesh_result
from anymesher.recovery import MeshAutomationOptions, generate_automatic_mesh_result
from anymesher.seeding import SeedingConflict, SeedingInfeasible

from test_seeding_infeasible import A, slot_plate


def _refined():
    return dict(target_size=0.03, refinements=[refine_at((0.0, A, 0.0), 0.01, radius=0.04)])


def _infeasible(error):
    return isinstance(error, SeedingInfeasible) or isinstance(error.__cause__, SeedingInfeasible)


def test_native_releases_planar_faces_and_records_it():
    result = generate_hybrid_mesh_result(slot_plate(), strategy="native", **_refined())
    assert result.mesh.quads
    record = result.mesh.hybrid_diagnostics["seeding_release"]
    assert record["released_faces"] and "no solution" in record["reason"]


def test_direct_native_request_meshes():
    assert generate_mesh(slot_plate(), strategy="native", **_refined()).quads


def test_solvable_native_request_releases_nothing():
    result = generate_hybrid_mesh_result(slot_plate((2, 2, 2, 2)), strategy="native", **_refined())
    assert "seeding_release" not in result.mesh.hybrid_diagnostics


@pytest.mark.parametrize("options", [dict(target_size=0.03), _refined()], ids=["uniform", "refined"])
def test_automatic_falls_back_to_quad_first(options):
    selected = generate_automatic_mesh_result(slot_plate(), strategy="auto", **options)
    assert selected.selected_method == "quad_first"
    assert selected.result.mesh.quads
    assert [attempt["method"] for attempt in selected.attempts] == ["auto", "quad_first"]


def test_native_request_through_automation_releases():
    selected = generate_automatic_mesh_result(slot_plate(), strategy="native", **_refined())
    assert selected.selected_method == "native"
    assert selected.result.mesh.quads


@pytest.mark.parametrize("strategy", ["auto", "native"])
def test_strict_method_still_refuses(strategy):
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        generate_automatic_mesh_result(
            slot_plate(), strategy=strategy, automation=MeshAutomationOptions(strict_method=True), **_refined())
    assert _infeasible(caught.value)


def test_refused_fallback_reports_the_seeding_contradiction(monkeypatch):
    real = recovery_module.generate_hybrid_mesh_result
    seen = []

    def refuse_quad_first(geometry, **options):
        seen.append(options.get("quad_options") is not None)
        if seen[-1]:
            raise recovery_module.QuadPublicUnsupported("quad refused")
        return real(geometry, **options)

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", refuse_quad_first)
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        generate_automatic_mesh_result(slot_plate(), strategy="auto", **_refined())
    assert _infeasible(caught.value)
    assert seen == [False, True]  # never the all-triangle native recipe
