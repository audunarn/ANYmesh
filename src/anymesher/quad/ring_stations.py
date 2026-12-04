"""Common ring positions on the generator lines of trimmed cylindrical faces.

A cylinder face whose two axial sides end at different axial positions (a mitre
or another oblique trim) gets different node positions on each side when every
edge is divided evenly on its own, so cross edges never form rings.  The straight
edges parallel to the axis of such a connected set of faces share one axial grid
of pitch ``target_size`` instead; the end cells absorb the remainder (0.35 to 1.35
pitches).  Faces whose two sides already end together are left exactly as they
were.
"""
from __future__ import annotations

from math import ceil, floor

import numpy as np
from anygeometry.curves import Straight
from anygeometry.surfaces import Cylinder

from ..triangulation import orient2d
from .domain import CylindricalQuadDomain

_PARALLEL = 1.0e-9
# Shortest end cell in pitches. 0.5 leaves a sliver corner beside a short split
# of a slanted end (face corner below the 15 degree gate on the tripod hub).
_END = 0.35


def _canonical(axis):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    lead = next(value for value in axis if abs(value) > 1.0e-6)
    return axis if lead > 0.0 else -axis


def _ends(geometry, edge_id):
    edge = geometry.edges[edge_id]
    return (np.asarray(geometry.vertex_position(edge.start), dtype=float),
            np.asarray(geometry.vertex_position(edge.end), dtype=float))


def _parallel_edges(geometry, domain, axis):
    """Straight boundary edges of ``domain`` parallel to ``axis``."""
    found = []
    for loop in (domain.edge_uses, *domain.hole_edge_uses):
        for edge_id, _ in loop:
            if type(geometry.edges[edge_id].curve) is not Straight:
                continue
            start, end = _ends(geometry, edge_id)
            step = end - start
            length = float(np.linalg.norm(step))
            if length > 0.0 and float(np.linalg.norm(np.cross(step / length, axis))) <= _PARALLEL:
                found.append(int(edge_id))
    return found


def _sides_end_apart(geometry, edges, axis, tolerance):
    """True when the generator sides of one face do not span the same interval."""
    origin = _ends(geometry, edges[0])[0]
    sides: list[list] = []  # [point on the generator line, lowest, highest]
    for edge_id in edges:
        start, end = _ends(geometry, edge_id)
        low, high = sorted((float(start @ axis), float(end @ axis)))
        for side in sides:
            if np.linalg.norm(np.cross(start - side[0], axis)) <= tolerance:
                side[1], side[2] = min(side[1], low), max(side[2], high)
                break
        else:
            sides.append([start if len(sides) else origin, low, high])
    return len(sides) > 1 and any(
        abs(side[1] - sides[0][1]) > tolerance or abs(side[2] - sides[0][2]) > tolerance
        for side in sides[1:])


def ring_station_parameters(geometry, domains, target_size, *, skip=()):
    """Return ``{edge_id: station parameters}`` for the edges placed on rings."""
    h = float(target_size)
    tolerance = 1.0e-6 * h
    axes = []
    for domain in domains:
        surface = geometry.faces[domain.face_id].surface
        if isinstance(domain, CylindricalQuadDomain) and isinstance(surface, Cylinder):
            axes.append((domain, _canonical(surface.axis)))
    if not axes:
        return {}

    parent: dict[int, int] = {}

    def root(edge_id):
        parent.setdefault(edge_id, edge_id)
        while parent[edge_id] != edge_id:
            parent[edge_id] = parent[parent[edge_id]]
            edge_id = parent[edge_id]
        return edge_id

    direction: dict[int, np.ndarray] = {}
    trimmed: set[int] = set()
    for domain, axis in axes:
        edges = _parallel_edges(geometry, domain, axis)
        if not edges:
            continue
        for edge_id in edges:
            direction.setdefault(edge_id, axis)
            parent[root(edge_id)] = root(edges[0])
        # Only the outer loop says how the face ends; a hole must not.
        outer = {int(edge_id) for edge_id, _ in domain.edge_uses}
        sides = [edge_id for edge_id in edges if edge_id in outer]
        if sides and _sides_end_apart(geometry, sides, axis, tolerance):
            trimmed.add(sides[0])
    if not trimmed:
        return {}
    # A plate on a generator line (a longitudinal web) carries the same rings on
    # its other lines parallel to that axis, and so on through connected plates.
    plates = [{int(edge_id) for loop in (domain.edge_uses, *domain.hole_edge_uses)
               for edge_id, _ in loop} for domain in domains
              if not isinstance(domain, CylindricalQuadDomain)]
    by_edge: dict[int, list[int]] = {}
    for index, used in enumerate(plates):
        for edge_id in used:
            by_edge.setdefault(edge_id, []).append(index)
    by_index = [domain for domain in domains if not isinstance(domain, CylindricalQuadDomain)]
    pending = sorted(direction)
    done: set[tuple[int, int]] = set()
    while pending:
        edge_id = pending.pop()
        axis = direction[edge_id]
        for index in by_edge.get(edge_id, ()):
            parallel = _parallel_edges(geometry, by_index[index], axis)
            if (index, parallel[0] if parallel else -1) in done:
                continue
            done.add((index, parallel[0] if parallel else -1))
            for other in parallel:
                if other not in direction:
                    direction[other] = axis
                    pending.append(other)
                parent[root(other)] = root(edge_id)

    groups: dict[int, list[int]] = {}
    for edge_id in sorted(direction):
        groups.setdefault(root(edge_id), []).append(edge_id)
    active = {root(edge_id) for edge_id in trimmed}
    result: dict[int, tuple[float, ...]] = {}
    for key, edges in groups.items():
        if key not in active:
            continue
        axis = direction[edges[0]]
        spans = {edge_id: tuple(float(p @ axis) for p in _ends(geometry, edge_id))
                 for edge_id in edges}
        # Anchor on the end position most lines share (a square end), not on the
        # global origin, so a translated model meshes alike.
        values = np.sort(np.asarray([value for span in spans.values() for value in span]))
        clusters = np.split(values, np.flatnonzero(np.diff(values) > tolerance) + 1)
        anchor = float(max(clusters, key=len)[0])  # first (lowest) wins a tie
        for edge_id in edges:
            if edge_id in skip:
                continue
            first, last = spans[edge_id]
            low, high = sorted((first, last))
            lowest = ceil((low + _END * h - anchor - tolerance) / h)
            highest = floor((high - _END * h - anchor + tolerance) / h)
            if highest < lowest:
                continue  # too short to carry a ring: keep its own division
            inner = sorted((anchor + k * h - first) / (last - first)
                           for k in range(lowest, highest + 1))
            result[edge_id] = (0.0, *map(float, inner), 1.0)
    return result


def ring_interior_points(domain, registry, target_size, project, outer, budget):
    """``(points, rings)`` of a ringed strip, or ``None`` when it carries none.

    ``project`` maps a boundary station to chart coordinates.  Points lie on the
    axial positions both sides share, on the columns that divide the strip.  Each
    ring is the chain from one side station through its points to the other.
    """
    if not isinstance(domain, CylindricalQuadDomain) or domain.hole_edge_uses:
        return None
    ringed = [(edge_id, forward) for edge_id, forward in domain.edge_uses
              if edge_id in registry.ring_edges]
    if not ringed:
        return None
    h = float(target_size)
    # Over the seed's candidate budget: build nothing, the seed refuses it.
    extent = np.ptp(np.asarray(outer, dtype=float), axis=0)
    fine = np.maximum(1, np.ceil(extent / (h / 2.0)).astype(int))
    if int(fine[0]) * int(fine[1]) > budget:
        return None
    tolerance = 1.0e-6 * h
    chains = [np.asarray([project(station) for station in registry.chain(edge_id, forward)],
                         dtype=float) for edge_id, forward in ringed]
    along = int(np.argmax(np.abs(chains[0][-1] - chains[0][0])))
    across = 1 - along
    if any(np.ptp(chain[:, across]) > tolerance for chain in chains):
        return None
    positions = sorted(float(chain[0, across]) for chain in chains)
    low, high = positions[0], positions[-1]
    if high - low <= tolerance or any(
            min(value - low, high - value) > tolerance for value in positions):
        return None
    sides = [np.concatenate([chain for chain in chains
                             if abs(chain[0, across] - edge) <= tolerance])
             for edge in (low, high)]
    columns = max(1, int(round((high - low) / h)))
    positions = np.linspace(low, high, columns + 1)[1:-1]
    points, rings = [], []
    for first in sides[0][np.argsort(sides[0][:, along])]:
        match = np.flatnonzero(np.abs(sides[1][:, along] - first[along]) <= tolerance)
        if not len(match):
            continue
        ring = [(float(first[0]), float(first[1]))]
        for position in positions:
            point = [0.0, 0.0]
            point[along], point[across] = float(first[along]), float(position)
            ring.append((point[0], point[1]))
        points.extend(ring[1:])
        last = sides[1][match[0]]
        ring.append((float(last[0]), float(last[1])))
        rings.append(tuple(ring))
    return points, tuple(rings)


def _inside(ring, outer):
    """True when no segment of ``ring`` leaves the face outline ``outer``."""
    for i in range(len(ring) - 1):
        a, b = ring[i], ring[i + 1]
        for j in range(len(outer)):
            c, d = outer[j], outer[(j + 1) % len(outer)]
            if (orient2d(a, b, c) * orient2d(a, b, d) < 0.0
                    and orient2d(c, d, a) * orient2d(c, d, b) < 0.0):
                return False
        # A boundary vertex on the segment: it touches or leaves the face there.
        low = (min(a[0], b[0]), min(a[1], b[1]))
        high = (max(a[0], b[0]), max(a[1], b[1]))
        if any(p != a and p != b and orient2d(a, b, p) == 0.0
               and low[0] <= p[0] <= high[0] and low[1] <= p[1] <= high[1]
               for p in outer):
            return False
        x, y = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        winding = sum(
            (p[1] > y) != (q[1] > y) and x < p[0] + (y - p[1]) * (q[0] - p[0]) / (q[1] - p[1])
            for p, q in zip(outer, (*outer[1:], outer[0])))
        if not winding % 2:
            return False
    return True


def ring_constraints(rings, interior, outer):
    """Mandatory cross edges of every ring whose seed points were all accepted.

    Without them the front may pair triangles across a ring and lean a whole
    column of quads by one cell.
    """
    accepted = {(float(row[0]), float(row[1])) for row in interior}
    outline = tuple((float(row[0]), float(row[1])) for row in outer)
    return tuple(np.asarray((ring[i], ring[i + 1]), dtype=float)
                 for ring in rings
                 if all(point in accepted for point in ring[1:-1]) and _inside(ring, outline)
                 for i in range(len(ring) - 1))
