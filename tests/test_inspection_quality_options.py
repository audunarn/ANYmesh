"""An inspection-only result must not ignore an explicit quality request."""

from __future__ import annotations

import pytest

from anygeometry.model import GeometryModel
from anygeometry.surfaces import Plane

import anymesher.hybrid as hybrid_module
from anymesher.errors import MeshError
from anymesher.quad.options import QuadMeshingOptions
from anymesher.recovery import (MeshAutomationOptions, MeshRecoveryIncomplete,
                                generate_automatic_mesh_result)
from anymesher.s3_quality import S3QualityError
from anymesher.s3_repair import S3RepairError

STRICT = {"quality_policy": {"maximum_aspect_ratio": 1.01}}
LOOSE = {"quality_policy": {"maximum_aspect_ratio": 50.0}}


@pytest.fixture
def refused_repair(monkeypatch):
    """Qualified-S3 preparation fails, so quad-first hands its built mesh to recovery."""

    def refuse(*args, **kwargs):
        raise S3RepairError("repair refused", attempts=())

    monkeypatch.setattr(hybrid_module, "prepare_qualified_s3_mesh", refuse)


def _request(automation=None, **extra):
    g = GeometryModel()
    points = [g.add_point(x, y, 0.0) for x, y in ((0, 0), (1.0, 0), (1.0, 0.37), (0, 0.37))]
    edges = [g.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])]
    g.add_face(edges, surface=Plane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.37, 0.0)))
    return generate_automatic_mesh_result(
        g, target_size=0.25, strategy="native", quad_options=QuadMeshingOptions(), layout_policy="adaptive",
        native_backend="python", qualified_s3=True,
        automation=automation or MeshAutomationOptions(allow_inspection=True), **extra)


@pytest.mark.parametrize("option", ["quality_options", "structured_options"])
def test_refused_quality_is_not_published_for_inspection(refused_repair, option):
    with pytest.raises(MeshError) as caught:
        _request(**{option: STRICT})
    text = f"{caught.value} {getattr(caught.value, '__notes__', '')}"
    assert "explicit mesh quality policy failed" in text


@pytest.mark.parametrize("extra", [{}, {"quality_options": LOOSE}], ids=["no-request", "satisfied"])
def test_inspection_is_unchanged_when_quality_is_met_or_not_asked(refused_repair, extra):
    result = _request(**extra)
    assert (result.status, result.selected_method) == ("inspection_only", "quad_first")


def test_regenerated_candidate_failing_quality_keeps_the_original_refusal():
    # No carried mesh and no stubs: the candidate is regenerated and fails the requested aspect limit.
    g = GeometryModel()
    points = [g.add_point(x, y, 0.0) for x, y in ((0, 0), (1.0, 0), (1.0, 0.10))]
    edges = [g.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])]
    g.add_face(edges, surface=Plane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.10, 0.0)))
    with pytest.raises(S3QualityError) as caught:
        generate_automatic_mesh_result(
            g, target_size=1.0, strategy="native", recombine=False, native_backend="python", qualified_s3=True,
            quality_options=STRICT, automation=MeshAutomationOptions(allow_inspection=True))
    assert "explicit mesh quality policy failed" in " ".join(caught.value.__notes__)


def test_quality_request_is_the_one_given_at_entry(refused_repair):
    policy = {"quality_policy": {"maximum_aspect_ratio": 1.01}}

    def loosen(phase):
        if phase == "quad-first qualified S3 preparation start":
            policy["quality_policy"]["maximum_aspect_ratio"] = 50.0

    with pytest.raises(S3QualityError):
        _request(quality_options=policy, cancellation_check=loosen)


def test_no_new_callback_phase(refused_repair):
    phases = []
    assert _request(cancellation_check=phases.append).status == "inspection_only"
    assert not [phase for phase in phases if "inspection candidate quality" in phase]


def test_deadline_wins_over_the_quality_rejection(refused_repair, monkeypatch):
    import anymesher.recovery as recovery_module

    real, built = recovery_module.generate_hybrid_mesh_result, []
    clock = [0.0]

    def run(geometry, **options):
        try:
            return real(geometry, **options)
        finally:
            built.append(None)
            if len(built) == 3:  # quad-first, auto, native all refused
                clock[0] = 100.0

    monkeypatch.setattr(recovery_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", run)
    with pytest.raises(MeshRecoveryIncomplete):
        _request(quality_options=STRICT, automation=MeshAutomationOptions(allow_inspection=True, max_seconds=50.0))


@pytest.mark.parametrize("option", ["quality_options", "structured_options"])
def test_policy_loosened_by_the_first_callback_still_counts(refused_repair, option):
    policy = {"quality_policy": {"maximum_aspect_ratio": 1.01}}

    def loosen(phase):
        policy["quality_policy"]["maximum_aspect_ratio"] = 50.0

    with pytest.raises(S3QualityError):
        _request(cancellation_check=loosen, **{option: policy})


def test_deadline_wins_in_the_regeneration_path(monkeypatch):
    import anymesher.recovery as recovery_module

    clock = [0.0]
    monkeypatch.setattr(recovery_module, "monotonic", lambda: clock[0])
    g = GeometryModel()
    points = [g.add_point(x, y, 0.0) for x, y in ((0, 0), (1.0, 0), (1.0, 0.10))]
    edges = [g.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])]
    g.add_face(edges, surface=Plane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.10, 0.0)))

    def late(phase):
        if phase == "mesh quality validation complete":
            clock[0] = 100.0

    with pytest.raises(MeshRecoveryIncomplete):
        generate_automatic_mesh_result(
            g, target_size=1.0, strategy="native", recombine=False, native_backend="python", qualified_s3=True,
            quality_options=STRICT, cancellation_check=late,
            automation=MeshAutomationOptions(allow_inspection=True, max_seconds=50.0))


def test_certificate_fallback_is_judged_by_its_own_recipe(monkeypatch):
    import anymesher.recovery as recovery_module

    real = recovery_module.generate_hybrid_mesh_result

    def route(geometry, **options):
        if options.get("quad_options") is not None:
            raise recovery_module.QuadPublicUnsupported("quad refused")
        return real(geometry, **dict(options, qualified_s3=False))

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", route)
    monkeypatch.setattr(recovery_module, "_missing_extruded_quadratic_certificate", lambda *a: True)
    # The structured policy belongs to the quad request; the auto recipe asks for none.
    result = _request(structured_options=STRICT)
    assert (result.status, result.selected_method) == ("inspection_only", "auto")
