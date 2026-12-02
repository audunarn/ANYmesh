"""The compiled in-circle filters must bound the products before they cancel.

Almost collinear stations cancel inside each cross product of the in-circle
determinant. A roundoff bound taken from the already-cancelled terms certified
signs that were pure roundoff; the Delaunay insertion then built overlapping
cells and native point location failed ("did not converge" / "left the
super-triangle").
"""

from __future__ import annotations

import numpy as np
import pytest

from anymesher import native_cpp
from anymesher.triangulation import constrained_planar_triangulation, incircle, orient2d

compiled = native_cpp._compiled
needs_compiled = pytest.mark.skipif(
    not native_cpp.COMPILED_TRIANGULATION_AVAILABLE, reason="optional C++17 module absent"
)


def _points(rows):
    return np.asarray([[float.fromhex(x), float.fromhex(y)] for x, y in rows])


# Eight stations of a model edge that is straight up to roundoff (y ~ 1e-19),
# reduced from a failing meshability case.
CHAIN = (
    ("-0x1.0000000000000p-58", "-0x1.f1c71c71c71c8p-114"),
    ("0x1.c8377630a17b0p-9", "0x1.bb8b41210ec5ep-64"),
    ("0x1.cdd64a0ef05a1p-8", "0x1.c1021d55a2907p-63"),
    ("0x1.61ce4fdf46ca4p-7", "0x1.57fa5be02f7d8p-62"),
    ("0x1.3f69b59532738p-6", "0x1.368a541829f06p-61"),
    ("0x1.9a5841338a2c4p-6", "0x1.8ef23f63e2c77p-61"),
    ("0x1.08e53bf121ed2p-5", "0x1.0189887fc48a2p-60"),
    ("0x1.76ccff41d0e0bp-4", "0x1.6c63bf47194c4p-59"),
)


@needs_compiled
def test_nearly_straight_boundary_chain_triangulates_like_the_reference():
    chain = _points(CHAIN)
    x0, x1 = -0.005, 0.1
    points = np.vstack((chain, ((x1, 0.001), (x0, 0.001))))
    outer = np.arange(len(points))

    native = constrained_planar_triangulation(points, outer, backend="native")
    reference = constrained_planar_triangulation(points, outer, backend="python")

    assert native.backend == "anymesher-cpp17"
    assert len(native.triangles) == len(points) - 2
    assert np.array_equal(native.triangles, reference.triangles)


# Triangle (counter-clockwise or not) and query point, all within roundoff
# noise of one line, for which the cancelled-term bound certified the wrong sign.
WRONG_SIGN_QUADS = (
    (
        ("0x1.5ca6334065110p+4", "0x1.dd71e7a75d174p+3"),
        ("-0x1.178fe0b915d50p+5", "-0x1.7ed6044171195p+4"),
        ("-0x1.1802203ab915ep+5", "-0x1.7f72782f65cfdp+4"),
        ("0x1.92e3f81ceebc0p+4", "0x1.13dca1cf14102p+4"),
    ),
    (
        ("0x1.53366b4326768p-3", "0x1.2baaca3375307p-5"),
        ("-0x1.70a5d1a45597ep-1", "-0x1.45abb6597017dp-3"),
        ("0x1.822609b77ff90p-4", "0x1.5521a088b0e9ap-6"),
        ("0x1.45c9c931571aap-1", "0x1.1fceccb8e259ep-3"),
    ),
)


def _sign(value):
    return (value > 0) - (value < 0)


@pytest.mark.parametrize("rows", WRONG_SIGN_QUADS)
def test_incircle_wrapper_sign_is_exact_after_cross_product_cancellation(rows):
    quad = _points(rows)
    # native_cpp.incircle is the raw determinant: not orientation-normalised.
    expected = _sign(incircle(*quad)) * _sign(orient2d(*quad[:3]))

    assert expected != 0
    assert _sign(native_cpp.incircle(*quad)) == expected


@pytest.mark.skipif(
    not native_cpp.COMPILED_NATIVE_V2_AVAILABLE, reason="optional C++17 module absent"
)
@pytest.mark.parametrize("rows", WRONG_SIGN_QUADS)
def test_native_v2_cavity_incircle_defers_to_the_adaptive_predicate(rows):
    quad = _points(rows)

    with pytest.raises(RuntimeError, match="in-circle test requires"):
        compiled.native_v2_mutable_t3_insert(
            np.ascontiguousarray(quad[:3]),
            np.asarray(((0, 1, 2),), dtype=np.int64),
            np.empty((0, 2), dtype=np.int64),
            orient2d,
            float(quad[3, 0]),
            float(quad[3, 1]),
        )


@pytest.mark.parametrize("compiled_path", (True, False))
def test_wrappers_bound_the_determinant_they_evaluated(monkeypatch, compiled_path):
    if not compiled_path:
        monkeypatch.setattr(native_cpp, "_compiled", None)
    big = 2.0**54
    # orient2d: the rounding of the first-anchored determinant was bounded by
    # the products of the third-anchored one.
    triple = ((big, big), (1.0, 0.0), (np.nextafter(1.0, np.inf), 0.5))
    assert _sign(native_cpp.orient2d(*triple)) == _sign(orient2d(*triple))
    # incircle: the NumPy fallback used a pivoted-LU determinant.
    quad = ((big, big), (1.0, 0.0), (1.1, 0.0), (0.0, 0.0))
    expected = _sign(incircle(*quad)) * _sign(orient2d(*quad[:3]))
    assert _sign(native_cpp.incircle(*quad)) == expected


@pytest.mark.skipif(
    not native_cpp.COMPILED_NATIVE_V2_AVAILABLE, reason="optional C++17 module absent"
)
def test_native_v2_overflowed_determinant_is_uncertain_not_outside():
    # Opposing overflowed terms give NaN, which must not count as certified.
    size = 1.0e100
    points = np.asarray(((0.0, 0.0), (size, 0.0), (0.0, size)))
    with pytest.raises(RuntimeError, match="requires the adaptive Python predicate"):
        compiled.native_v2_mutable_t3_insert(
            points,
            np.asarray(((0, 1, 2),), dtype=np.int64),
            np.empty((0, 2), dtype=np.int64),
            orient2d,
            0.25 * size,
            0.25 * size,
        )
