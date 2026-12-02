"""The coordinate range in which the triangulation predicates are exact.

Contract: every finite coordinate is zero or has ``2**-200 <= |x| <= 2**200``.
Differences of admitted binary64 values are multiples of ``2**-252``, so the
degree-four in-circle terms (and their error-free tails) neither underflow nor
overflow, super-triangle vertices included.  Outside the range the filtered
predicates can certify wrong signs, so the input is refused.  Non-finite values
are left to each caller's own check.  The check sits at the public Python
entries and at the compiled triangulation kernel; the other private
``_native`` bindings are internal and are not entries of this contract.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .errors import CoordinateRangeError

SMALLEST_COORDINATE = 2.0**-200
LARGEST_COORDINATE = 2.0**200


def require_coordinate_range(values: Any) -> None:
    magnitude = np.abs(np.asarray(values, dtype=np.float64))
    outside = ((magnitude > LARGEST_COORDINATE) & (magnitude < np.inf)) | (
        (magnitude < SMALLEST_COORDINATE) & (magnitude != 0.0)
    )
    if outside.any():
        raise CoordinateRangeError(
            "coordinate outside the exact predicate range: every coordinate must be "
            "zero or have a magnitude within [2**-200, 2**200]"
        )
