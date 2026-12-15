"""Tests of the solvers of two spans joined by a jumper, ``beam.jumper``."""

from dataclasses import replace

import numpy as np
import pytest

from slenderpy.beam._energy import NAMES
from slenderpy.beam.jumper import (
    ParametersCoupled,
    solve_dynamic_coupled,
    solve_static_coupled,
)
from slenderpy.beam.static.shape import solve
from slenderpy.boundary_condition import BoundaryCondition, clamped, hinged
from slenderpy.components import Conductor, Span
from slenderpy.force.core import Gravity, PointExcitation

BEAMS = ("l", "r", "b")
CONDUCTOR = Conductor(
    mass=1.57,
    diameter=31.1e-3,
    ei_min=28.28,
    ei_max=2155.07,
    beta_flexion=6.437693e-07,
)
TENSION = 39e3
# the jumper is as long as the bending length of the spans
JUMPER = Span(
    length=CONDUCTOR.diameter * np.sqrt(TENSION / CONDUCTOR.mass),
    tension=80.0,
    boundary_conditions=clamped(),
)
# half-metre cells: the first nodes the jumper may hang on are 1 m from the tower
NS = {"l": 201, "r": 221, "b": 50}
GRAVITY = Gravity(CONDUCTOR.mass)
OFFSET = 0.4


def _spans(length_r=110.0):
    return {
        "l": Span(
            length=100.0,
            tension=TENSION,
            boundary_conditions=hinged(y_left=-1.0, y_right=0.0),
        ),
        "r": Span(length=length_r, tension=TENSION, boundary_conditions=hinged()),
        "b": JUMPER,
    }


def _symmetric_spans():
    spans = _spans(length_r=100.0)
    spans["l"] = replace(spans["l"], boundary_conditions=hinged())
    return spans


def _gravity_loads(ns=NS, factor=1.0):
    return {k: np.full(ns[k], -9.81 * CONDUCTOR.mass * factor) for k in BEAMS}


def _ei(models):
    """The soft stiffness on a constant jumper, as the studies take it."""
    return {"b": CONDUCTOR.ei_min} if models["b"] == "constant" else None


def _parameters(t0=0.0, tf=0.2, dt=2e-3, ns=NS, los=None):
    los = {k: ns[k] for k in BEAMS} if los is None else los
    return ParametersCoupled(
        ns_left=ns["l"],
        ns_right=ns["r"],
        ns_jumper=ns["b"],
        t0=t0,
        tf=tf,
        dt=dt,
        dr=dt,
        los_left=los["l"],
        los_right=los["r"],
        los_jumper=los["b"],
    )


def _at_rest(ns=NS):
    return {k: np.zeros(ns[k]) for k in BEAMS}


def _attachment(spans, ns, offset):
    """Nodes and weights the coupling rows interpolate l and r with."""
    ds_l = spans["l"].length / (ns["l"] - 1)
    ds_r = spans["r"].length / (ns["r"] - 1)
    xc = offset - spans["b"].length / 2
    xd = offset + spans["b"].length / 2
    xc_real = (xc + spans["l"].length) / ds_l
    xd_real = xd / ds_r
    xc_id = int(np.ceil(xc_real))
    xd_id = int(np.floor(xd_real))
    return xc_id, xc_id - xc_real, ds_l, xd_id, xd_real - xd_id, ds_r


def _junction_gap(y, spans, ns, offset):
    """Gap in value and centred slope between the ends of b and l / r."""
    xc_id, t_l, ds_l, xd_id, t_r, ds_r = _attachment(spans, ns, offset)
    ds_b = spans["b"].length / (ns["b"] - 1)

    def slope(z, i, ds):
        return (z[i + 1] - z[i - 1]) / (2.0 * ds)

    yl, yr, yb = y["l"], y["r"], y["b"]
    value_l = (1.0 - t_l) * yl[xc_id] + t_l * yl[xc_id - 1]
    value_r = (1.0 - t_r) * yr[xd_id] + t_r * yr[xd_id + 1]
    slope_l = (1.0 - t_l) * slope(yl, xc_id, ds_l) + t_l * slope(yl, xc_id - 1, ds_l)
    slope_r = (1.0 - t_r) * slope(yr, xd_id, ds_r) + t_r * slope(yr, xd_id + 1, ds_r)
    # one-sided second-order slopes of b at its supports, from the span nodes
    slope_b0 = (-3.0 * yb[0] + 4.0 * yb[1] - yb[2]) / (2.0 * ds_b)
    slope_b1 = (3.0 * yb[-1] - 4.0 * yb[-2] + yb[-3]) / (2.0 * ds_b)
    return (
        max(abs(yb[0] - value_l), abs(yb[-1] - value_r)),
        max(abs(slope_b0 - slope_l), abs(slope_b1 - slope_r)),
    )


def _clamped_with_slopes(y_left, y_right, dy_left, dy_right):
    """Clamped ends with prescribed values and slopes."""
    return BoundaryCondition(
        4,
        left=((1.0, 0.0, 0.0, y_left), (0.0, 1.0, 0.0, dy_left)),
        right=((1.0, 0.0, 0.0, y_right), (0.0, 1.0, 0.0, dy_right)),
    )


def _balance(res):
    """The quantity the energy balance of one beam keeps constant."""
    v = {name: res[name].values for name in NAMES + ("coupling_work",)}
    return (
        v["kinetic_energy"]
        + v["tension_energy"]
        + v["bending_energy"]
        + v["damping_work"]
        + v["hysteresis_work"]
        + v["curvature_work"]
        + v["numerical_work"]
        - v["external_work"]
        - v["boundary_work"]
        - v["coupling_work"]
    )


@pytest.fixture(
    params=["all_constant", "all_varying", "varying_jumper", "bilinear_jumper"]
)
def models(request):
    return {
        "all_constant": {"l": "constant", "r": "constant", "b": "constant"},
        "all_varying": {"l": "varying", "r": "varying", "b": "varying"},
        "varying_jumper": {"l": "constant", "r": "constant", "b": "varying"},
        "bilinear_jumper": {"l": "constant", "r": "constant", "b": "bilinear"},
    }[request.param]


# static solve


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_static_solve(models, approx_curvature):
    """Spans close to their standalone shape, jumper to its clamped one."""
    spans = _spans()
    offset = -1.2
    loads = _gravity_loads()
    ei = _ei(models)
    y = solve_static_coupled(
        CONDUCTOR,
        spans,
        loads,
        NS,
        models,
        approx_curvature,
        ei=ei,
        cable_center_offset=offset,
    )

    # the jumper alone, clamped with the values and slopes l and r give it
    xc_id, t_l, ds_l, xd_id, t_r, ds_r = _attachment(spans, NS, offset)

    def slope(z, i, ds):
        return (z[i + 1] - z[i - 1]) / (2.0 * ds)

    jumper = replace(
        spans["b"],
        boundary_conditions=_clamped_with_slopes(
            y["b"][0],
            y["b"][-1],
            (1.0 - t_l) * slope(y["l"], xc_id, ds_l)
            + t_l * slope(y["l"], xc_id - 1, ds_l),
            (1.0 - t_r) * slope(y["r"], xd_id, ds_r)
            + t_r * slope(y["r"], xd_id + 1, ds_r),
        ),
    )
    alone = {
        k: solve(
            CONDUCTOR,
            spans[k],
            loads[k],
            NS[k],
            models[k],
            approx_curvature=approx_curvature,
        )
        for k in ("l", "r")
    }
    alone["b"] = solve(
        CONDUCTOR,
        jumper,
        loads["b"],
        NS["b"],
        models["b"],
        None if ei is None else ei["b"],
        approx_curvature,
    )

    # half the weight of the jumper, a point load at a from the support,
    # deflects a span by at most load * a / tension
    load = 0.5 * CONDUCTOR.mass * 9.81 * JUMPER.length
    sag = load * max(JUMPER.length / 2 - offset, offset + JUMPER.length / 2) / TENSION
    assert np.allclose(y["l"], alone["l"], atol=sag, rtol=1e-2)
    assert np.allclose(y["r"], alone["r"], atol=sag, rtol=1e-2)
    assert np.allclose(y["b"], alone["b"], atol=1e-9, rtol=1e-3)


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_static_junction_is_continuous(models, approx_curvature):
    spans = _spans()
    gaps = []
    for nb in (50, 99):
        ns = dict(NS, b=nb)
        y = solve_static_coupled(
            CONDUCTOR,
            spans,
            _gravity_loads(ns),
            ns,
            models,
            approx_curvature,
            ei=_ei(models),
            cable_center_offset=OFFSET,
        )
        gaps.append(_junction_gap(y, spans, ns, OFFSET))
    assert all(value_gap <= 1e-9 for value_gap, _ in gaps)
    # the slope of b is the centred one of its ghost rows, out of the results;
    # the one-sided estimate from its span nodes differs from it at second
    # order in its cell: halving the cell divides the gap by four
    assert gaps[1][1] <= gaps[0][1] / 3.5


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_symmetry_static(models, approx_curvature):
    spans = _symmetric_spans()
    ns = {"l": 201, "r": 201, "b": 50}
    y = solve_static_coupled(
        CONDUCTOR,
        spans,
        _gravity_loads(ns),
        ns,
        models,
        approx_curvature,
        ei=_ei(models),
    )

    # l runs from its far support to the junction, r from the junction to its
    # far support: the symmetry about the junction mirrors one of them
    assert np.allclose(y["l"], y["r"][::-1], atol=1e-9, rtol=1e-2)


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_static_forces(models, approx_curvature):
    """A heavy jumper deflects the spans at its attachment points."""
    spans = _symmetric_spans()
    spans["b"] = replace(spans["b"], tension=80e2)
    ns = {"l": 201, "r": 201, "b": 50}
    loads = {
        "l": np.zeros(ns["l"]),
        "r": np.zeros(ns["r"]),
        "b": np.full(ns["b"], -200.0 * 9.81 * CONDUCTOR.mass),
    }
    y = solve_static_coupled(
        CONDUCTOR, spans, loads, ns, models, approx_curvature, ei=_ei(models)
    )
    xc_id, _, _, xd_id, _, _ = _attachment(spans, ns, 0.0)

    # unloaded, the spans alone stay straight
    assert y["l"][xc_id] <= -1e-1
    assert y["r"][xd_id] <= -1e-1


def test_static_linear_path_matches_the_exact_curvature_at_small_amplitude():
    """The linear first guess is the solution, the Newton path agrees with it."""
    constant = {k: "constant" for k in BEAMS}
    spans = _symmetric_spans()
    loads = _gravity_loads(factor=1e-3)
    approx, exact = (
        solve_static_coupled(
            CONDUCTOR, spans, loads, NS, constant, a, cable_center_offset=OFFSET
        )
        for a in (True, False)
    )
    scale = max(np.abs(approx[k]).max() for k in BEAMS)
    for k in BEAMS:
        assert np.allclose(exact[k], approx[k], atol=1e-6 * scale)


def test_static_non_convergence_returns_nan():
    varying = {k: "varying" for k in BEAMS}
    y = solve_static_coupled(
        CONDUCTOR, _spans(), _gravity_loads(), NS, varying, False, max_iter=1
    )
    assert all(np.isnan(y[k]).all() and y[k].shape == (NS[k],) for k in BEAMS)


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_static_bilinear_jumper_converges_on_a_fine_grid(approx_curvature):
    ns = dict(NS, b=2001)
    y = solve_static_coupled(
        CONDUCTOR,
        _spans(),
        _gravity_loads(ns),
        ns,
        {"l": "varying", "r": "varying", "b": "bilinear"},
        approx_curvature,
        cable_center_offset=OFFSET,
    )
    assert all(np.isfinite(y[k]).all() for k in BEAMS)


def test_static_options_are_keyword_only():
    with pytest.raises(TypeError):
        solve_static_coupled(
            CONDUCTOR, _spans(), _gravity_loads(), NS, {}, True, None, OFFSET
        )


# dynamic solve


def _static_rest(spans, models, approx_curvature, offset=OFFSET, ns=NS):
    return solve_static_coupled(
        CONDUCTOR,
        spans,
        _gravity_loads(ns),
        ns,
        models,
        approx_curvature,
        ei=_ei(models),
        cable_center_offset=offset,
    )


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_dynamic_solve_stays_at_the_static_equilibrium(models, approx_curvature):
    spans = _symmetric_spans()
    ns = {"l": 201, "r": 201, "b": 50}
    rest = _static_rest(spans, models, approx_curvature, ns=ns)
    res = solve_dynamic_coupled(
        CONDUCTOR,
        spans,
        _parameters(tf=0.2, ns=ns),
        models,
        {k: GRAVITY for k in BEAMS},
        approx_curvature,
        rest,
        _at_rest(ns),
        ei=_ei(models),
        cable_center_offset=OFFSET,
    )
    for k in BEAMS:
        z = getattr(res, k)["z"].values
        assert np.allclose(z, rest[k][None, :], atol=1e-5)


def _excited(models, approx_curvature, parameters, initial=None, **kwargs):
    """Spans under gravity, excited on l near the tower."""
    spans = _spans()
    if initial is None:
        rest = _static_rest(spans, models, approx_curvature)
        initial = {"initial_positions": rest, "initial_velocities": _at_rest()}
    excitation = PointExcitation(frequency=2.0, amplitude=200.0, position=90.0)
    return solve_dynamic_coupled(
        CONDUCTOR,
        spans,
        parameters,
        models,
        {"l": GRAVITY + excitation, "r": GRAVITY, "b": GRAVITY},
        approx_curvature,
        **initial,
        ei=_ei(models),
        cable_center_offset=OFFSET,
        **kwargs,
    )


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_dynamic_junction_is_continuous(models, approx_curvature):
    res = _excited(models, approx_curvature, _parameters(tf=0.4))
    for i in range(res.l["z"].shape[0]):
        y = {k: getattr(res, k)["z"].values[i] for k in BEAMS}
        value_gap, _ = _junction_gap(y, _spans(), NS, OFFSET)
        assert value_gap <= 1e-9


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_energy_balance_closes_on_each_beam(models, approx_curvature):
    res = _excited(models, approx_curvature, _parameters(tf=0.6), energy=True)
    for k in BEAMS:
        beam = getattr(res, k)
        scale = max(
            np.abs(beam[name].values).max() for name in NAMES + ("coupling_work",)
        )
        balance = _balance(beam)
        assert np.abs(balance - balance[0]).max() <= 1e-8 * scale, k
    assert np.all(res.b["coupling_work"].values == 0.0)


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_energy_exchanged_at_the_junction_cancels(models, approx_curvature):
    """What l and r lose at the attachment points is what b receives."""
    res = _excited(models, approx_curvature, _parameters(tf=0.6), energy=True)
    exchanged = res.l["coupling_work"].values + res.r["coupling_work"].values
    gap = exchanged + res.b["boundary_work"].values
    assert np.abs(gap).max() <= 1e-8 * np.abs(exchanged).max()


def test_dynamic_linear_path_matches_the_newton_path_at_small_amplitude():
    """Constant laws: one solve per step with the approximate curvature, Newton
    with the exact one, the same motion at small slopes."""
    constant = {k: "constant" for k in BEAMS}
    spans = _symmetric_spans()
    # released from the shape under a small load, with no force
    initial = solve_static_coupled(
        CONDUCTOR,
        spans,
        _gravity_loads(factor=1e-3),
        NS,
        constant,
        True,
        cable_center_offset=OFFSET,
    )
    no_force = {k: (lambda x, t, y, z, vy, vz: (0.0, 0.0)) for k in BEAMS}
    approx, exact = (
        solve_dynamic_coupled(
            CONDUCTOR,
            spans,
            _parameters(tf=0.3),
            constant,
            no_force,
            a,
            initial,
            _at_rest(),
            cable_center_offset=OFFSET,
        )
        for a in (True, False)
    )
    assert np.all(approx.l["n_iter"].values[1:] == 1)
    for k in BEAMS:
        z_approx = getattr(approx, k)["z"].values
        z_exact = getattr(exact, k)["z"].values
        motion = np.abs(z_approx - z_approx[0]).max()
        assert np.abs(z_exact - z_approx).max() <= 1e-2 * motion, k


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_damping_decays_every_mode_at_the_same_rate(approx_curvature):
    """With the same f0 on the three beams, the damping is proportional to the
    mass: the motion is the undamped one times exp(-2*pi*f0*zeta*t)."""
    constant = {k: "constant" for k in BEAMS}
    spans = _symmetric_spans()
    ns = {"l": 201, "r": 201, "b": 50}
    f0 = 0.5 / spans["l"].length * np.sqrt(TENSION / CONDUCTOR.mass)
    spans["b"] = replace(
        JUMPER, tension=TENSION * (JUMPER.length / spans["l"].length) ** 2
    )
    zeta = 0.05
    decay = 2.0 * np.pi * f0 * zeta
    initial = solve_static_coupled(
        CONDUCTOR,
        spans,
        _gravity_loads(ns, factor=1e-3),
        ns,
        constant,
        approx_curvature,
        cable_center_offset=OFFSET,
    )
    no_force = {k: (lambda x, t, y, z, vy, vz: (0.0, 0.0)) for k in BEAMS}

    def run(velocity_factor, **kwargs):
        return solve_dynamic_coupled(
            CONDUCTOR,
            spans,
            _parameters(tf=2.0, ns=ns),
            constant,
            no_force,
            approx_curvature,
            initial,
            {k: velocity_factor * initial[k] for k in BEAMS},
            cable_center_offset=OFFSET,
            **kwargs,
        )

    undamped = run(0.0)
    # the velocity that starts every mode on its damped cosine
    damped = run(-decay, zeta=zeta)
    envelope = np.exp(-decay * _parameters(tf=2.0).time_vector_output())
    for k in BEAMS:
        expected = envelope[:, None] * getattr(undamped, k)["z"].values
        gap = np.abs(getattr(damped, k)["z"].values - expected).max()
        assert gap <= 2e-2 * np.abs(initial[k]).max(), k


def test_energy_balance_closes_with_damping(models):
    res = _excited(models, False, _parameters(tf=0.6), energy=True, zeta=0.05)
    for k in BEAMS:
        beam = getattr(res, k)
        scale = max(
            np.abs(beam[name].values).max() for name in NAMES + ("coupling_work",)
        )
        balance = _balance(beam)
        assert np.abs(balance - balance[0]).max() <= 1e-8 * scale, k
        assert np.all(np.diff(beam["damping_work"].values) >= 0.0), k
        assert beam["damping_work"].values[-1] > 0.0, k


def test_no_damping_by_default():
    varying = {k: "varying" for k in BEAMS}
    res = _excited(varying, False, _parameters(tf=0.1), energy=True)
    for k in BEAMS:
        assert np.all(getattr(res, k)["damping_work"].values == 0.0), k


def test_restart_continues_the_run():
    """[0, T] in one run, or in two chained through the final state."""
    varying = {k: "varying" for k in BEAMS}
    full = _excited(varying, False, _parameters(tf=0.6))
    first = _excited(varying, False, _parameters(tf=0.3))
    state = {k: getattr(first, k).state for k in BEAMS}
    second = _excited(
        varying,
        False,
        _parameters(t0=0.3, tf=0.6),
        initial={
            "initial_positions": {k: state[k]["z"] for k in BEAMS},
            "initial_velocities": {k: state[k]["vz"] for k in BEAMS},
        },
        initial_bending_moment={k: state[k]["moment"] for k in BEAMS},
    )
    for k in BEAMS:
        z_full = getattr(full, k)["z"].values
        motion = np.abs(z_full - z_full[0]).max()
        # the restart takes the acceleration from the equation of motion, not
        # from the scheme: the runs differ at the order of the scheme error
        gap = np.abs(getattr(second, k)["z"].values[-1] - z_full[-1]).max()
        assert gap <= 1e-4 * motion, k


def test_dynamic_non_convergence_leaves_nan_and_no_state():
    varying = {k: "varying" for k in BEAMS}
    res = _excited(varying, False, _parameters(tf=0.1), max_iter=1)
    for k in BEAMS:
        beam = getattr(res, k)
        assert np.isnan(beam["z"].values[-1]).all()
        assert beam.state is None


# input validation


@pytest.mark.parametrize("offset", [-60.0, 60.0])
def test_jumper_outside_the_spans_is_rejected(offset):
    with pytest.raises(ValueError, match="outside span"):
        solve_static_coupled(
            CONDUCTOR,
            _spans(),
            _gravity_loads(),
            NS,
            {k: "constant" for k in BEAMS},
            True,
            cable_center_offset=offset,
        )


@pytest.mark.parametrize(
    "offset, match",
    [
        (JUMPER.length / 2 - 0.2, "left attachment"),
        (0.2 - JUMPER.length / 2, "right attachment"),
    ],
)
def test_attachment_on_the_nodes_next_to_the_tower_is_rejected(offset, match):
    with pytest.raises(ValueError, match=match):
        solve_static_coupled(
            CONDUCTOR,
            _spans(),
            _gravity_loads(),
            NS,
            {k: "constant" for k in BEAMS},
            True,
            cable_center_offset=offset,
        )


@pytest.mark.parametrize("side, end", [("left", -99.5), ("right", 109.5)])
def test_attachment_next_to_the_far_support_is_rejected(side, end):
    spans = _spans()
    # from the far support of one span to 10 m past the tower on the other
    spans["b"] = replace(JUMPER, length=abs(end) + 10.0)
    offset = (end - np.sign(end) * 10.0) / 2.0
    with pytest.raises(ValueError, match=f"far support of the {side}"):
        solve_static_coupled(
            CONDUCTOR,
            spans,
            _gravity_loads(),
            NS,
            {k: "constant" for k in BEAMS},
            True,
            cable_center_offset=offset,
        )


def test_load_of_the_wrong_size_is_rejected():
    loads = _gravity_loads()
    loads["b"] = loads["b"][:-1]
    with pytest.raises(ValueError, match=r"rhs\['b'\]"):
        solve_static_coupled(
            CONDUCTOR, _spans(), loads, NS, {k: "constant" for k in BEAMS}, True
        )


@pytest.mark.parametrize("field", ["initial_positions", "initial_velocities"])
def test_initial_field_of_the_wrong_size_is_rejected(field):
    initial = {"initial_positions": _at_rest(), "initial_velocities": _at_rest()}
    initial[field]["r"] = np.zeros(NS["r"] + 1)
    with pytest.raises(ValueError, match=rf"{field}\['r'\]"):
        _excited({k: "constant" for k in BEAMS}, True, _parameters(), initial)


def test_missing_boundary_conditions_are_rejected():
    spans = _spans()
    spans["r"] = replace(spans["r"], boundary_conditions=None)
    with pytest.raises(ValueError, match="boundary_conditions"):
        solve_static_coupled(
            CONDUCTOR, spans, _gravity_loads(), NS, {k: "constant" for k in BEAMS}, True
        )


def test_order_2_boundary_conditions_are_rejected():
    spans = _spans()
    spans["l"] = replace(spans["l"], boundary_conditions=BoundaryCondition(2))
    with pytest.raises(ValueError, match="order-4"):
        solve_static_coupled(
            CONDUCTOR, spans, _gravity_loads(), NS, {k: "constant" for k in BEAMS}, True
        )


def test_missing_beam_is_rejected():
    spans = _spans()
    del spans["b"]
    with pytest.raises(ValueError, match="keys"):
        solve_static_coupled(
            CONDUCTOR, spans, _gravity_loads(), NS, {k: "constant" for k in BEAMS}, True
        )


# parameters


def test_parameters_hold_one_grid_per_beam():
    parameters = ParametersCoupled(
        ns_left=21,
        ns_right=31,
        ns_jumper=11,
        los_left=5,
        los_right=1,
        los_jumper=[0.0, 0.3],
    )
    assert parameters.ns == {"l": 21, "r": 31, "b": 11}
    assert parameters.los == {
        "l": [0.0, 0.25, 0.5, 0.75, 1.0],
        "r": [0.5],
        "b": [0.0, 0.3],
    }


@pytest.mark.parametrize(
    "kwargs", [{"ns_jumper": 3}, {"los_right": [0.5, 0.2]}, {"ns_left": 11.0}]
)
def test_parameters_check_each_beam(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ParametersCoupled(**kwargs)
