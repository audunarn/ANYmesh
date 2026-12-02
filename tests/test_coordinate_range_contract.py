"""Coordinates outside [2**-200, 2**200] (zero excepted) are refused, typed."""

from __future__ import annotations

import numpy as np
import pytest

from anymesher import native_cpp
from anymesher.errors import MeshError
from anymesher.triangulation import constrained_planar_triangulation

SQUARE = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.4, 0.3)))
BACKENDS = ["python"] + (["native"] if native_cpp.COMPILED_TRIANGULATION_AVAILABLE else [])


def _error():
    from anymesher.errors import CoordinateRangeError

    return CoordinateRangeError


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scale", (2.0**201, 2.0**-205))
def test_triangulation_refuses_out_of_range_coordinates(backend, scale):
    assert issubclass(_error(), MeshError)
    with pytest.raises(_error(), match="exact predicate range"):
        constrained_planar_triangulation(SQUARE * scale, range(4), backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scale", (2.0**-197, 1.0, 2.0**199))
def test_triangulation_inside_the_range_matches_the_unit_scale(backend, scale):
    # 0.3 * 2**-197 and 2**199 are close to both ends of the range.
    expected = constrained_planar_triangulation(SQUARE, range(4), backend=backend)
    # The default tolerance has an absolute floor, so tiny models pass their own.
    made = constrained_planar_triangulation(
        SQUARE * scale, range(4), backend=backend, tolerance=1.0e-12 * scale)
    assert np.array_equal(made.triangles, expected.triangles)


@pytest.mark.parametrize("name", ("orient2d", "incircle"))
def test_predicate_wrappers_refuse_out_of_range_coordinates(name):
    points = [(0.0, 0.0), (2.0**-210, 0.0), (0.0, 1.0), (1.0, 1.0)]
    count = 3 if name == "orient2d" else 4
    with pytest.raises(_error()):
        getattr(native_cpp, name)(*points[:count])


def test_insertion_result_orientation_refuses_out_of_range_coordinates():
    from anymesher._t3_insertion_result import _positive_cells
    from anymesher.triangulation import orient2d

    points = np.asarray(((0.0, 0.0), (2.0**-600, 0.0), (0.0, 2.0**-600)))
    with pytest.raises(_error()):
        _positive_cells(points, np.asarray(((0, 1, 2),)), orient2d, None)


@pytest.mark.skipif(
    not native_cpp.COMPILED_NATIVE_V2_AVAILABLE, reason="optional C++17 module absent"
)
def test_native_v2_insert_refuses_out_of_range_coordinates():
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))) * 2.0**250
    with pytest.raises(_error()):
        native_cpp.native_mutable_t3_insert(
            points, np.asarray(((0, 1, 2),)), np.empty((0, 2), dtype=np.int64),
            (2.0**248, 2.0**248),
        )


@pytest.mark.skipif(not native_cpp.COMPILED_TRIANGULATION_AVAILABLE, reason="optional C++17 module absent")
def test_compiled_kernel_itself_refuses_out_of_range_coordinates():
    outer = np.arange(4, dtype=np.int64)
    segments = np.column_stack((outer, np.roll(outer, -1)))
    with pytest.raises(RuntimeError, match="exact predicate range"):
        native_cpp._compiled.constrained_triangulate(
            np.ascontiguousarray(SQUARE[:4] * 2.0**250), np.ascontiguousarray(segments),
            outer, np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64), None,
        )


def test_batch_orientation_refuses_out_of_range():
    points = np.ascontiguousarray(SQUARE[:4] * 2.0**-600)
    with pytest.raises(_error()):
        native_cpp.orient2d_many(points, np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int64))


@pytest.mark.skipif(
    not native_cpp.COMPILED_QUALITY_PIPELINE_AVAILABLE, reason="optional C++17 module absent"
)
def test_standalone_pslg_helpers_refuse_out_of_range():
    points = np.ascontiguousarray(SQUARE[:4] * 2.0**-600)
    outer = np.arange(4, dtype=np.int64)
    segments = np.column_stack((outer, np.roll(outer, -1)))
    cells = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int64)
    for call in (
        lambda: native_cpp.pslg_segment_memberships(points, segments, 1.0e-12),
        lambda: native_cpp.pslg_domain_classification(points, outer, (), 1.0e-12),
        lambda: native_cpp.validate_native_triangulation(
            points, cells, segments, segments, np.empty((0, 2), dtype=np.int64),
            outer, (), 1.0e-12),
    ):
        with pytest.raises(_error()):
            call()


def test_python_insertion_refuses_an_out_of_range_candidate():
    from anymesher.native_v2 import MutableT3Topology

    topology = MutableT3Topology(SQUARE[:3], ((0, 1, 2),))
    with pytest.raises(_error()):
        topology._python_insert_with_owners(np.asarray((2.0**-201, 0.25)))
