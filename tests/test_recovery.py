"""Small controls for the opt-in automatic recovery contract."""

from anygeometry import GeometryModel
import pytest

from anymesher import MeshAutomationOptions, generate_automatic_mesh_result
from anymesher.quad.options import QuadMeshingOptions
from anymesher.quad.public_integration import QuadCapabilityMissing


@pytest.mark.parametrize('kind',('quad','structured'))
def test_completed_quality_refusal_can_try_the_native_triangle_recipe(monkeypatch,kind):
    import anymesher.recovery as recovery
    from anymesher.errors import StructuredQualityRejected
    from anymesher.quad.validate import QuadQualityRejected
    generate=recovery.generate_hybrid_mesh_result
    calls=[]
    def reject_completed_candidate(geometry,**options):
        calls.append((options.get('strategy'),options.get('recombine')))
        if options.get('strategy')=='auto':
            error=QuadQualityRejected if kind=='quad' else StructuredQualityRejected
            raise error('completed candidate failed its existing quality gate')
        return generate(geometry,**options)
    monkeypatch.setattr(recovery,'generate_hybrid_mesh_result',reject_completed_candidate)
    result=generate_automatic_mesh_result(_plate(),automation=MeshAutomationOptions(),
        strategy='auto',target_size=.25,order='linear',native_backend='python')
    assert result.status=='ready' and result.selected_method=='native'
    assert calls[-1]==('native',False)
    assert result.mesh.tris and not result.mesh.quads
    assert result.attempts[0]['status']=='rejected'
    with pytest.raises((QuadQualityRejected,StructuredQualityRejected)):
        generate_automatic_mesh_result(_plate(),automation=MeshAutomationOptions(strict_method=True),
            strategy='auto',target_size=.25,order='linear',native_backend='python')


def _plate() -> GeometryModel:
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points((
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
    )))
    return geometry


def test_missing_preferred_capability_uses_existing_automatic_route(monkeypatch):
    import anymesher.recovery as recovery

    generate = recovery.generate_hybrid_mesh_result

    def without_quad_worker(geometry, **options):
        if options.get("quad_options") is not None:
            raise QuadCapabilityMissing("test worker unavailable")
        return generate(geometry, **options)

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", without_quad_worker)
    geometry = _plate()
    before = (str(geometry.model_id), geometry.revision)
    result = generate_automatic_mesh_result(
        geometry,
        automation=MeshAutomationOptions(),
        strategy="native", quad_options=QuadMeshingOptions(),
        target_size=0.25, order="linear", native_backend="python",
    )
    assert result.selected_method == "auto"
    assert result.status == "ready"
    assert [item["status"] for item in result.attempts] == ["rejected", "selected"]
    assert result.mesh.num_elements > 0
    assert (str(geometry.model_id), geometry.revision) == before
    with pytest.raises(QuadCapabilityMissing, match="worker unavailable"):
        generate_automatic_mesh_result(
            geometry,
            automation=MeshAutomationOptions(strict_method=True),
            strategy="native", quad_options=QuadMeshingOptions(),
            target_size=0.25, order="linear", native_backend="python",
        )


def test_automatic_analytic_trim_selects_chart_recipe_and_retains_budgets():
    from types import SimpleNamespace
    from anygeometry import EllipticArc
    from anymesher.native_v2 import NativeMeshingOptions
    from anymesher.recovery import _attempt_options,_prefer_analytic_trim_recipe
    arc=EllipticArc((0.,0.,0.),(2.,0.,0.),(0.,1.,0.),0.,1.)
    geometry=SimpleNamespace(edges={1:SimpleNamespace(curve=arc)}, faces={})
    settings=NativeMeshingOptions(max_insertions=37,max_topology_operations=129,
                                  cancellation_interval=7)
    first={'strategy':'auto','order':'linear','native_options':settings,'recombine':True}
    recipes=_attempt_options(first,None)
    chosen=_prefer_analytic_trim_recipe(geometry,first,recipes)
    assert [method for method,_ in chosen]==['native','auto']
    native=chosen[0][1]['native_options']
    assert native.point_placement=='frontal_delaunay' and native.metric_mode=='isotropic_spatial'
    assert (native.max_insertions,native.max_topology_operations,native.cancellation_interval)==(37,129,7)
    assert chosen[0][1]['recombine'] is False
    assert chosen[0][1]['_native_surface_options'].quality_policy.minimum_angle == 15.0
    assert first['native_options'] is settings and recipes[0][1]['native_options'] is settings
    for changes in ({'strategy':'native'},{'strategy':'mapped'},{'order':'quadratic'},
                    {'native_options':NativeMeshingOptions(point_placement='frontal_delaunay',
                                                           metric_mode='isotropic_spatial')}):
        requested={**first,**changes}
        original=_attempt_options(requested,None)
        assert _prefer_analytic_trim_recipe(geometry,requested,original) is original
    assert _prefer_analytic_trim_recipe(_plate(),first,recipes) is recipes


def test_authored_extrusion_selects_owner_region_recipe_before_preparation(monkeypatch):
    import anygeometry
    from anymesher.recovery import _attempt_options, _prefer_analytic_trim_recipe
    model = _plate()
    points = model.add_points(((0,0,0),(.5,.05,0),(1,.05,0),(1.5,0,0)))
    wall, = model.extrude((model.add_spline(points[0],points[1:-1],points[-1]),),(0,0,1))
    first = {'strategy':'auto','order':'linear'}
    recipes = _attempt_options(first,None)
    assert _prefer_analytic_trim_recipe(model,first,recipes)[0][0] == 'native'
    selected = {**first,'face_ids':tuple(face for face in model.faces if face != wall)}
    assert _prefer_analytic_trim_recipe(model,selected,recipes) is recipes
    monkeypatch.delattr(anygeometry,'query_material_surface_regions')
    assert _prefer_analytic_trim_recipe(model,first,recipes) is recipes


def test_strict_automatic_request_does_not_select_a_material_recipe(monkeypatch):
    import anymesher.recovery as recovery
    def forbidden(*args):
        raise AssertionError('strict request must not change discretization preference')
    monkeypatch.setattr(recovery,'_prefer_analytic_trim_recipe',forbidden)
    result=generate_automatic_mesh_result(_plate(),automation=MeshAutomationOptions(strict_method=True),
        strategy='auto',target_size=.25,order='linear',native_backend='python')
    assert result.status=='ready' and result.selected_method=='auto'


def test_automatic_region_hint_preserves_generator_face_selection(monkeypatch):
    import anymesher.recovery as recovery
    geometry = _plate()
    points = geometry.add_points(((0,0,0),(.5,.05,0),(1,.05,0),(1.5,0,0)))
    geometry.extrude((geometry.add_spline(points[0],points[1:-1],points[-1]),),(0,0,1))
    expected = tuple(geometry.faces)
    class Stop(BaseException):
        pass
    def capture(model, **options):
        assert options['strategy'] == 'native'
        assert options['face_ids'] == expected
        raise Stop
    monkeypatch.setattr(recovery,'generate_hybrid_mesh_result',capture)
    with pytest.raises(Stop):
        generate_automatic_mesh_result(geometry,strategy='auto',
            face_ids=(face for face in expected))


def _nonextruded_coons():
    from anygeometry import CoonsSurface
    import numpy as np
    surface = CoonsSurface(bottom=np.asarray(((0,0,0),(2,0,0))),
        right=np.asarray(((2,0,0),(2,1,.5))),
        top=np.asarray(((0,1,0),(2,1,.5))),left=np.asarray(((0,0,0),(0,1,0))))
    model = GeometryModel()
    points = model.add_points([surface.evaluate(*uv) for uv in ((0,0),(1,0),(1,1),(0,1))])
    edges = [model.add_line(points[i],points[(i+1)%4]) for i in range(4)]
    model.add_face(edges,corners=(0,1,2,3),surface=surface)
    return model


def test_nonextruded_coons_hint_can_recover_to_existing_automatic_route(monkeypatch):
    import anymesher.recovery as recovery
    generate = recovery.generate_hybrid_mesh_result
    generated = []

    def observe(geometry, **options):
        generated.append(options["strategy"])
        return generate(geometry, **options)

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", observe)
    model = _nonextruded_coons()
    result = generate_automatic_mesh_result(model,strategy='auto',target_size=.5,
        order='linear',native_backend='python',structural_preparation=False)
    assert result.status == 'ready' and result.selected_method == 'auto'
    assert result.attempts[0]['error_type'] == 'NativeSurfaceUnsupported'
    assert generated == ["auto"]


def test_coons_recovery_propagates_callback_resolution_error(monkeypatch):
    import anymesher.recovery as recovery
    from anymesher._material_region_binding import _SourceCellResolutionRequired

    failure = _SourceCellResolutionRequired("caller stopped")
    attempts = []

    def callback(phase):
        if phase == "inside automatic candidate":
            raise failure

    def run_candidate(geometry, **options):
        attempts.append(options["strategy"])
        options["cancellation_check"]("inside automatic candidate")

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", run_candidate)
    with pytest.raises(_SourceCellResolutionRequired) as raised:
        generate_automatic_mesh_result(_nonextruded_coons(), strategy="auto", target_size=.5,
                                       cancellation_check=callback)
    assert raised.value is failure and attempts == ["auto"]


def test_explicit_quad_first_request_is_attempted_before_the_analytic_native_recipe():
    """Regression (GUI tripod 2026-11-28): the analytic-trim hint must not displace
    an explicit quad-first request; it becomes the first fallback instead."""
    from types import SimpleNamespace
    from anygeometry import EllipticArc
    from anymesher.native_v2 import NativeMeshingOptions
    from anymesher.recovery import _attempt_options, _prefer_analytic_trim_recipe
    arc = EllipticArc((0., 0., 0.), (2., 0., 0.), (0., 1., 0.), 0., 1.)
    geometry = SimpleNamespace(edges={1: SimpleNamespace(curve=arc)}, faces={})
    settings = NativeMeshingOptions(max_insertions=37, max_topology_operations=129)
    for strategy in ('quad_first', 'auto'):
        first = {'strategy': strategy, 'quad_options': QuadMeshingOptions(), 'order': 'linear',
                 'native_options': settings, 'recombine': True}
        recipes = _attempt_options(first, None)
        chosen = _prefer_analytic_trim_recipe(geometry, first, recipes)
        assert [method for method, _ in chosen] == ['quad_first', 'native', 'auto']
        assert chosen[0] is recipes[0]
        native = chosen[1][1]['native_options']
        assert (native.point_placement, native.metric_mode) == ('frontal_delaunay', 'isotropic_spatial')
        assert (native.max_insertions, native.max_topology_operations) == (37, 129)
        assert chosen[1][1]['recombine'] is False
    # A bare quad_first strategy without quad_options is not executable by the hybrid
    # generator; it keeps the native-first order (Codex r4).
    bare = {'strategy': 'quad_first', 'order': 'linear', 'native_options': settings, 'recombine': True}
    assert [method for method, _ in _prefer_analytic_trim_recipe(geometry, bare, _attempt_options(bare, None))][0] == 'native'


def _plate_with_arc_edge() -> GeometryModel:
    from math import pi
    from anygeometry import EllipticArc
    geometry = _plate()
    start, end = geometry.add_points(((4.0, 0.0, 0.0), (3.0, 1.0, 0.0)))
    geometry.add_curve(start, end, EllipticArc((3.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.0, pi / 2))
    return geometry


def _quad_refuses_plainly(monkeypatch, error):
    import anymesher.recovery as recovery
    generate = recovery.generate_hybrid_mesh_result
    calls = []

    def fake(geometry, **options):
        calls.append(options.get("strategy"))
        if options.get("quad_options") is not None:
            raise error
        return generate(_plate(), **options)

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", fake)
    return calls


def test_reordered_quad_first_refusal_never_does_worse_than_native_first(monkeypatch):
    """Codex r5: the reorder exposed plain MeshErrors that native-first never reached (a literal
    quad_first strategy, NURBS with explicit native options, an empty face selection). A reordered
    quad-first attempt that raises a non-recoverable MeshError is recorded and the native recipe runs next."""
    from anymesher.errors import MeshError
    from anymesher.recovery import _attempt_options, _prefer_analytic_trim_recipe
    geometry = _plate_with_arc_edge()
    request = {'strategy': 'auto', 'quad_options': QuadMeshingOptions(), 'order': 'linear'}
    assert [m for m, _ in _prefer_analytic_trim_recipe(geometry, request, _attempt_options(request, None))][:2] \
        == ['quad_first', 'native']
    _quad_refuses_plainly(monkeypatch, MeshError("quad-first requires at least one selected face"))
    result = generate_automatic_mesh_result(geometry, automation=MeshAutomationOptions(), strategy="auto",
        quad_options=QuadMeshingOptions(), target_size=0.25, order="linear", native_backend="python")
    assert result.status == "ready" and result.selected_method == "native"
    assert [(a["method"], a["status"], a.get("error_type")) for a in result.attempts][:2] == [
        ("quad_first", "rejected", "MeshError"), ("native", "selected", None)]


def test_reordered_quad_first_plain_refusal_still_raises_when_strict_or_out_of_time(monkeypatch):
    from anymesher.errors import MeshError
    from anymesher.recovery import MeshRecoveryIncomplete
    plain = MeshError("plain quad refusal")
    _quad_refuses_plainly(monkeypatch, plain)
    with pytest.raises(MeshError) as caught:
        generate_automatic_mesh_result(_plate_with_arc_edge(), automation=MeshAutomationOptions(strict_method=True),
            strategy="auto", quad_options=QuadMeshingOptions(), target_size=0.25, order="linear",
            native_backend="python")
    assert caught.value is plain
    expired = MeshRecoveryIncomplete("automatic meshing time budget expired during test")
    _quad_refuses_plainly(monkeypatch, expired)
    with pytest.raises(MeshRecoveryIncomplete) as caught:
        generate_automatic_mesh_result(_plate_with_arc_edge(), automation=MeshAutomationOptions(),
            strategy="auto", quad_options=QuadMeshingOptions(), target_size=0.25, order="linear",
            native_backend="python")
    assert caught.value is expired


def test_unreordered_quad_first_plain_refusal_is_unchanged(monkeypatch):
    """Without the analytic hint nothing was reordered: a plain MeshError still stops recovery as on b16ac98."""
    from anymesher.errors import MeshError
    plain = MeshError("plain quad refusal")
    _quad_refuses_plainly(monkeypatch, plain)
    with pytest.raises(MeshError) as caught:
        generate_automatic_mesh_result(_plate(), automation=MeshAutomationOptions(), strategy="auto",
            quad_options=QuadMeshingOptions(), target_size=0.25, order="linear", native_backend="python")
    assert caught.value is plain
