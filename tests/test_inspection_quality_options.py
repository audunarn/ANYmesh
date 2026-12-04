"""An inspection-only result must not ignore an explicit quality request."""

from __future__ import annotations

import pytest

from anygeometry.model import GeometryModel
from anygeometry.surfaces import Plane

import anymesher.hybrid as hybrid_module
from anymesher.errors import MeshError
from anymesher.quad.options import QuadMeshingOptions
from anymesher.recovery import MeshAutomationOptions, generate_automatic_mesh_result
from anymesher.s3_repair import S3RepairError

STRICT = {"quality_policy": {"maximum_aspect_ratio": 1.01}}
LOOSE = {"quality_policy": {"maximum_aspect_ratio": 50.0}}


@pytest.fixture
def refused_repair(monkeypatch):
    """Qualified-S3 preparation fails, so quad-first hands its built mesh to recovery."""

    def refuse(*args, **kwargs):
        raise S3RepairError("repair refused", attempts=())

    monkeypatch.setattr(hybrid_module, "prepare_qualified_s3_mesh", refuse)


def _request(**extra):
    g = GeometryModel()
    points = [g.add_point(x, y, 0.0) for x, y in ((0, 0), (1.0, 0), (1.0, 0.37), (0, 0.37))]
    edges = [g.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])]
    g.add_face(edges, surface=Plane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.37, 0.0)))
    return generate_automatic_mesh_result(
        g, target_size=0.25, strategy="native", quad_options=QuadMeshingOptions(), layout_policy="adaptive",
        native_backend="python", qualified_s3=True,
        automation=MeshAutomationOptions(allow_inspection=True), **extra)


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
