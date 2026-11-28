"""Qualified-S3 preparation checks quad owner authority after repair (option 4c).

Pass 1 evaluates only the triangles' owner normals (the only ones repair
uses).  Quads are covered by pass 2 when they reach it unchanged; otherwise,
and on any failure, the original full pass 1 is replayed so that refusals keep
the original type, message and element.  Only the refusal timing changes.
"""
import numpy as np
import pytest

from anymesher import s3_production as production
from anymesher.s3_repair import S3RepairError

from anygeometry import GeometryModel
from anygeometry.structural import Orientation
from anymesher.mesh import Mesh

QUAD, TRI = 10, 20


def mixed(*, quad_owner=True):
    """Admitted mixed Q4/S3 model: quad 10 on one plate, triangle 20 on another.

    Nodes 1 and 4 belong to the quad only, node 5 to the triangle only.
    """
    geometry = GeometryModel()
    points = geometry.add_points(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (2., .5, 0.)))
    quad_face = geometry.add_plate(points[:4])
    tri_face = geometry.add_plate((points[1], points[4], points[2]))
    if quad_owner:
        geometry.add_sheet((quad_face,))
    geometry.add_sheet((tri_face,))
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision,
                nodes={node: np.asarray(geometry.vertex_position(node), dtype=float) for node in points},
                quads={QUAD: tuple(points[:4])}, tris={TRI: (points[1], points[4], points[2])},
                elements_of_face={quad_face: [QUAD], tri_face: [TRI]})
    assert tuple(points) == (1, 2, 3, 4, 5)
    return geometry, mesh, quad_face, tri_face


def _original_pass_one_error(geometry, mesh):
    with pytest.raises(Exception) as caught:
        production._shell_owner_authority(geometry, mesh)
    return caught.value


def _same_refusal(made, expected):
    assert type(made) is type(expected)
    assert str(made) == str(expected)
    assert type(made.__cause__) is type(expected.__cause__)
    assert str(made.__cause__) == str(expected.__cause__)
    # Raised as the original route raises it: never inside another handler.
    assert type(made.__context__) is type(expected.__context__)


def _count_owner_normals(monkeypatch):
    calls = []
    original = production._physical_owner_normal

    def counting(*args, element_id, **kwargs):
        calls.append(int(element_id))
        return original(*args, element_id=element_id, **kwargs)

    monkeypatch.setattr(production, '_physical_owner_normal', counting)
    return calls


def test_pass_one_evaluates_only_triangle_owner_normals(monkeypatch):
    geometry, mesh, _, _ = mixed()
    calls = _count_owner_normals(monkeypatch)
    made, record = production.prepare_qualified_s3_mesh(mesh, geometry)
    assert record['status'] == 'ADMITTED'
    # The quad is evaluated once (pass 2), the triangle in both passes.
    assert calls.count(QUAD) == 1
    assert calls.count(TRI) == 2


def test_admitted_result_matches_the_original_full_pass():
    geometry, mesh, _, _ = mixed()
    made, record = production.prepare_qualified_s3_mesh(mesh, geometry)
    full, sources = production._shell_owner_authority(geometry, made)
    assert record['element_owner_normals'] == {
        str(element): [float(value) for value in full[element]] for element in sorted(full)}
    assert record['element_owner_sources'] == {str(element): sources[element] for element in sorted(sources)}
    assert made.quads == mesh.quads and made.tris == mesh.tris


@pytest.mark.parametrize('fault', ['missing', 'conflict', 'quad_coordinates', 'triangle_coordinates'])
def test_refusals_keep_the_original_error(fault):
    geometry, mesh, quad_face, _ = mixed(quad_owner=fault != 'missing')
    if fault == 'conflict':
        geometry.add_sheet((quad_face,), orientations=(Orientation.REVERSED,))
    elif fault == 'quad_coordinates':
        mesh.nodes[1] = np.array([np.nan, 0., 0.])
    elif fault == 'triangle_coordinates':
        mesh.nodes[5] = np.array([np.inf, .5, 0.])
    expected = _original_pass_one_error(geometry, mesh)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def _failing_repair(*args, **kwargs):
    raise S3RepairError('repair exhausted', attempts=())


@pytest.mark.parametrize('fault', ['missing', 'quad_coordinates'])
def test_quad_refusal_wins_over_a_later_repair_failure(monkeypatch, fault):
    geometry, mesh, _, _ = mixed(quad_owner=fault != 'missing')
    if fault == 'quad_coordinates':
        mesh.nodes[1] = np.array([np.nan, 0., 0.])
    expected = _original_pass_one_error(geometry, mesh)
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def test_repair_failure_is_kept_when_the_original_pass_one_succeeds(monkeypatch):
    geometry, mesh, _, _ = mixed()
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with pytest.raises(S3RepairError, match='repair exhausted') as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert made.value.__context__ is None


def _changing_repair(monkeypatch, change):
    original = production.repair_s3_admission

    def repair(mesh_, **kwargs):
        result = original(mesh_, **kwargs)
        change(result.mesh)
        return result

    monkeypatch.setattr(production, 'repair_s3_admission', repair)


def _without_quad(made):
    del made.quads[QUAD]
    made.elements_of_face = {face: [cell for cell in cells if cell != QUAD]
                             for face, cells in made.elements_of_face.items()}


@pytest.mark.parametrize('kind', ['moved_node', 'removed_quad'])
def test_a_quad_changed_by_repair_is_still_refused(monkeypatch, kind):
    geometry, mesh, _, _ = mixed()
    mesh.nodes[1] = np.array([np.nan, 0., 0.])
    expected = _original_pass_one_error(geometry, mesh)

    def change(made):
        if kind == 'moved_node':
            made.nodes[1] = np.array([0., 0., 0.])
        else:
            _without_quad(made)

    _changing_repair(monkeypatch, change)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def test_a_quad_moved_to_another_face_by_repair_is_still_refused(monkeypatch):
    geometry, mesh, quad_face, tri_face = mixed(quad_owner=False)
    expected = _original_pass_one_error(geometry, mesh)
    assert 'lacks authoritative' in str(expected)

    def change(made):
        made.elements_of_face = {quad_face: [], tri_face: [QUAD, TRI]}

    _changing_repair(monkeypatch, change)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def test_a_quad_whose_projection_differs_in_pass_two_is_rechecked(monkeypatch):
    """Pass 1 would refuse the quad at its pass-1 UV; pass 2 sees another UV."""
    geometry, mesh, _, _ = mixed()
    original = production._shell_owner_projection_uv
    bad, good = np.array([0.25, 0.5]), np.array([0.75, 0.5])
    state = {'input': mesh}

    def projection(geometry_, mesh_, elements):
        made = dict(original(geometry_, mesh_, elements))
        if QUAD in elements:
            made[QUAD] = bad if mesh_ is state['input'] else good
        return made

    real_normal = production._physical_owner_normal

    def normal(geometry_, mesh_, *, element_id, projected_uv=None, **kwargs):
        if element_id == QUAD and projected_uv is not None and np.array_equal(projected_uv, bad):
            raise production.S3OwnerAuthorityError('shell element 10 refused at pass-1 UV')
        return real_normal(geometry_, mesh_, element_id=element_id, projected_uv=projected_uv, **kwargs)

    monkeypatch.setattr(production, '_shell_owner_projection_uv', projection)
    monkeypatch.setattr(production, '_physical_owner_normal', normal)
    with pytest.raises(production.S3OwnerAuthorityError, match='pass-1 UV'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


@pytest.mark.parametrize('quad_owner', [False, True])
def test_geometry_changed_during_preparation_is_refused(monkeypatch, quad_owner):
    """Mutating the prepared geometry mid-call is not defended; it is refused, never admitted.

    The original pass 1 cannot be replayed against the geometry it would have
    seen, so a changed revision is a typed refusal.
    """
    geometry, mesh, quad_face, tri_face = mixed(quad_owner=quad_owner)
    original = production.repair_s3_admission

    def repair(mesh_, **kwargs):
        result = original(mesh_, **kwargs)
        geometry.add_sheet((quad_face if not quad_owner else tri_face,))
        return result

    monkeypatch.setattr(production, 'repair_s3_admission', repair)
    with pytest.raises(production.S3OwnerAuthorityError, match='geometry changed during'):
        production.prepare_qualified_s3_mesh(mesh, geometry)
