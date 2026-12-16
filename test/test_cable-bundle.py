"""Tests for the bundle solver: sub-conductors coupled by spacers."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

from slenderpy.cable import bundle as bdl
from slenderpy.cable import dynamic
from slenderpy.cable._model import _geometry, _strain, _to_local
from slenderpy.cable.static import shape
from slenderpy.components import (
    Bundle,
    Conductor,
    PointMasses,
    Spacer,
    SpacerEdge,
    Span,
)
from slenderpy.force.bundle import PerConductor, WakeDrag
from slenderpy.force.core import Gravity, PointExcitation
from slenderpy.force.wind import ConstantWind, WindDrag
from slenderpy.simulation import Parameters

CONDUCTOR = Conductor(mass=1.571, diameter=0.0313, axial_stiffness=3.76e07)
LONG = Span(length=400.0, tension=3.7e04)
# tight span, sag / length = 0.3%: a taut string for the closed forms
TIGHT = Span(length=50.0, tension=3.0e04)
OFFSETS = ((0.0, 0.0), (0.4, 0.0))


def _twin(span=LONG, spacers=(), other=None, offsets=OFFSETS):
    return Bundle(CONDUCTOR, (span, other or span), offsets, tuple(spacers))


def _edge(**kwargs):
    return SpacerEdge(**({"i": 0, "j": 1, "k_n": 1.0e05, "k_b": 1.0e05} | kwargs))


def _parameters(tf=2.0, dt=2.0e-03, dr=2.0e-02, ns=101, los=(0.25, 0.5)):
    return Parameters(ns=ns, tf=tf, dt=dt, dr=dr, los=list(los))


def _bump(bundle, ns, amplitudes):
    """Equilibrium plus half-sines, ``amplitudes[i] = (y, z)`` (m)."""
    position = bdl.equilibrium(bundle, ns)
    for i, (ay, az) in enumerate(amplitudes):
        wave = np.sin(np.pi * np.linspace(0.0, 1.0, ns))
        position[i, 1] += ay * wave
        position[i, 2] += az * wave
    return position


def _gap(results, first, second, name="y"):
    return np.abs(results[first][name].values - results[second][name].values).max()


# --- geometry and degenerate bundles ---------------------------------------


def test_equilibrium_is_the_catenary_of_each_span_at_its_offset():
    other = Span(length=400.0, tension=3.0e04, sld=10.0)
    position = bdl.equilibrium(
        _twin(other=other, offsets=((0.0, 0.0), (0.4, -0.2))), 51
    )
    assert position.shape == (2, 3, 51)
    expected = np.stack(dynamic.equilibrium(CONDUCTOR, other, 51))
    expected += np.array([0.0, 0.4, -0.2])[:, None]
    assert position[1] == pytest.approx(expected)


def test_without_spacers_each_conductor_matches_the_cable_solver():
    """Different tensions and levels: each one keeps its own length scale."""
    spans = (LONG, Span(length=400.0, tension=2.5e04, sld=20.0))
    bundle = Bundle(CONDUCTOR, spans, OFFSETS)
    parameters = _parameters()
    drag = WindDrag(CONDUCTOR.diameter, ConstantWind(15.0))
    start = _bump(bundle, 101, [(0.3, 0.2), (-0.2, 0.4)])
    results = bdl.solve(
        bundle, parameters, force=drag, zeta=0.01, initial_position=start
    )
    for i, span in enumerate(spans):
        alone = dynamic.solve(
            CONDUCTOR,
            span,
            parameters,
            force=drag,
            zeta=0.01,
            initial_position=start[i] - np.array([0.0, *OFFSETS[i]])[:, None],
            implicit_strain=True,
        )
        y = alone["y"].values + OFFSETS[i][0]
        assert results[i]["y"].values == pytest.approx(y, abs=1.0e-07)
        assert results[i]["z"].values == pytest.approx(alone["z"].values, abs=1.0e-07)
        assert results[i]["dtension"].values == pytest.approx(
            alone["dtension"].values, abs=1.0e-02
        )


def test_identical_motions_do_not_load_a_massless_spacer():
    spacer = Spacer(130.0, (_edge(j_b=50.0, j_n=50.0, c_n=10.0, c_b=10.0),), width=0.5)
    start = _bump(_twin(), 101, [(0.2, 0.3)] * 2)
    free = bdl.solve(_twin(), _parameters(), initial_position=start)
    held = bdl.solve(_twin(spacers=[spacer]), _parameters(), initial_position=start)
    for a, b in zip(free, held):
        assert a["y"].values == pytest.approx(b["y"].values, abs=1.0e-08)
        assert a["z"].values == pytest.approx(b["z"].values, abs=1.0e-08)


# --- closed forms on a taut string -----------------------------------------


@pytest.mark.parametrize("position", [25.0, 17.3])
def test_static_deflection_with_a_spring(position):
    """Opposite uniform loads: each string sees a spring ``2 k`` to the ground."""
    k, load = 2.0e03, 1.0
    length, tension = TIGHT.length, TIGHT.tension
    bundle = _twin(TIGHT, [Spacer(position, (_edge(k_n=0.0, k_b=k),))])
    ns = 401
    rest = bdl.equilibrium(bundle, ns)
    found = bdl.solve_static(bundle, np.array([[load], [-load]]), 0.0, ns)

    a, b = position, length - position
    expected = (
        load * a * b / (2.0 * tension) / (1.0 + 2.0 * k * a * b / length / tension)
    )
    for i, sign in enumerate((1.0, -1.0)):
        y = found[i, 1] - rest[i, 1]
        assert np.interp(position, found[i, 0], y) == pytest.approx(
            sign * expected, rel=2.0e-03
        )


@pytest.mark.parametrize("stiffness", ["j_n", "j_b"])
def test_static_deflection_with_a_rotational_spring(stiffness):
    """Loads odd about mid-span and opposite on the two conductors.

    Each half string is pinned at both ends and held at the clamp by
    ``4 j u / width**2``.
    """
    # small load: the in-plane strain adds a gap that is quadratic in the load
    j, width, load = 2.0e04, 2.0, 0.1
    tension, half = TIGHT.tension, 0.5 * TIGHT.length
    edge = _edge(k_n=0.0, k_b=0.0, **{stiffness: j})
    bundle = _twin(TIGHT, [Spacer(half, (edge,), width=width)])
    ns = 401
    rest = bdl.equilibrium(bundle, ns)
    odd = load * np.sign(0.5 - np.linspace(0.0, 1.0, ns))
    odd[ns // 2] = 0.0
    loads = np.stack([odd, -odd])
    if stiffness == "j_n":
        found, axis = bdl.solve_static(bundle, loads, 0.0, ns), 1
    else:
        found, axis = bdl.solve_static(bundle, 0.0, loads, ns), 2

    a = half - 0.5 * width
    b = half - a
    expected = load * a * b / (2.0 * tension)
    expected /= 1.0 + 4.0 * j / width**2 * a * b / (half * tension)
    value = np.interp(a, found[0, 0], found[0, axis] - rest[0, axis])
    assert value == pytest.approx(expected, rel=5.0e-03)


def test_out_of_phase_frequency_with_a_mid_span_spring():
    """tan(beta L / 2) = -H beta / k for the out-of-phase horizontal mode."""
    k = 2.0e03
    length, tension = TIGHT.length, TIGHT.tension
    beta = brentq(
        lambda b: k * np.sin(0.5 * b * length) + tension * b * np.cos(0.5 * b * length),
        1.0001 * np.pi / length,
        1.9999 * np.pi / length,
    )
    period = 2.0 * np.pi / (beta * np.sqrt(tension / CONDUCTOR.mass))
    bundle = _twin(TIGHT, [Spacer(0.5 * length, (_edge(k_n=0.0, k_b=k),))])
    ns = 201
    start = bdl.equilibrium(bundle, ns)
    distance = np.minimum(start[0, 0], length - start[0, 0])
    start[0, 1] += 1.0e-03 * np.sin(beta * distance)
    start[1, 1] -= 1.0e-03 * np.sin(beta * distance)
    dt = period / 400.0
    results = bdl.solve(
        bundle,
        _parameters(tf=5.0 * period, dt=dt, dr=dt, ns=ns, los=[0.5]),
        initial_position=start,
    )
    y = results[0]["y"].values[:, 0]
    time = np.asarray(results[0].lot())
    crossings = np.flatnonzero(np.diff(np.sign(y)))
    zeros = time[crossings] - y[crossings] * dt / np.diff(y)[crossings]
    found = 2.0 * np.mean(np.diff(zeros))
    assert found == pytest.approx(period, rel=1.0e-03)
    assert results[1]["y"].values[:, 0] - 0.4 == pytest.approx(-y, abs=1.0e-08)


# --- mass, weight and rest configuration -----------------------------------


def test_spacer_weight_matches_point_masses_on_a_single_cable():
    mass, width = 20.0, 1.0
    bundle = _twin(spacers=[Spacer(150.0, (_edge(mass=mass),), width=width)])
    ns = 401
    found = bdl.solve_static(bundle, 0.0, 0.0, ns)
    x = dynamic.equilibrium(CONDUCTOR, LONG, ns)[0]
    geom = _geometry(CONDUCTOR, LONG, ns)
    points = PointMasses((149.5, 150.5), (0.25 * mass, 0.25 * mass))
    weight = -9.81 * points.lineic(x, geom.s * geom.length)
    alone = shape.solve(CONDUCTOR, LONG, 0.0, weight, ns)
    drop = alone[2] - geom.z
    assert drop.min() < -0.05
    for i in range(2):
        assert found[i, 2] - geom.z == pytest.approx(drop, abs=2.0e-03)


def test_stiff_spacer_levels_conductors_of_different_tensions():
    """``rest`` sets the relative position the spacer imposes."""
    other = Span(length=400.0, tension=3.6e04)
    hung = bdl.equilibrium(_twin(other=other), 201)
    assert hung[0, 2, 100] - hung[1, 2, 100] > 0.1
    edge = _edge(k_n=1.0e08, k_b=1.0e08, rest=(0.4, 0.0))
    bundle = _twin(other=other, spacers=[Spacer(200.0, (edge,))])
    found = bdl.solve_static(bundle, 0.0, 0.0, 201)
    assert found[1, 2, 100] - found[0, 2, 100] == pytest.approx(0.0, abs=1.0e-03)
    assert found[1, 1, 100] - found[0, 1, 100] == pytest.approx(0.4, abs=1.0e-03)


def test_spacer_is_at_rest_on_the_hung_conductors_by_default():
    other = Span(length=400.0, tension=3.6e04)
    bundle = _twin(other=other, spacers=[Spacer(200.0, (_edge(),))])
    found = bdl.solve_static(bundle, 0.0, 0.0, 101)
    assert found == pytest.approx(bdl.equilibrium(bundle, 101), abs=1.0e-12)


def test_default_start_is_the_static_shape_under_the_force():
    """Weight of the spacers, preload and force: the bundle stays at rest."""
    edge = _edge(mass=10.0, rest=(0.45, 0.0), j_b=10.0)
    bundle = _twin(spacers=[Spacer(130.0, (edge,), width=0.5)])
    results = bdl.solve(
        bundle, _parameters(), force=PerConductor((lambda *a: (2.0, 0.0), None))
    )
    for res in results:
        for name in ("y", "z"):
            values = res[name].values
            assert np.ptp(values, axis=0).max() < 1.0e-07


# --- dynamics --------------------------------------------------------------


def _energy(bundle, results, ns, width):
    """Energy (J) of the final state, from the local displacements."""
    total = 0.0
    rows = []
    for i, (span, res) in enumerate(zip(bundle.spans, results)):
        geom = _geometry(bundle.conductor, span, ns)
        position = res.state["position"] - np.array([0.0, *bundle.offsets[i]])[:, None]
        un, ub, vn, vb = _to_local(position, res.state["velocity"], geom)
        cell = geom.length / (ns - 1)
        vt2 = span.tension / (CONDUCTOR.mass * 9.81 * geom.length)
        strain = _strain(un / geom.length, ub / geom.length, geom, vt2)
        slopes = np.sum(np.diff(un) ** 2 + np.diff(ub) ** 2) / cell
        total += 0.5 * CONDUCTOR.mass * cell * np.sum(vn**2 + vb**2)
        total += 0.5 * span.tension * slopes
        total += 0.5 * CONDUCTOR.axial_stiffness * geom.length * strain**2
        ends = [
            [np.interp(s.position + side * 0.5 * width, geom.x, u) for u in (un, ub)]
            for s in bundle.spacers
            for side in (-1.0, 1.0)
        ]
        rows.append(np.array(ends).reshape(len(bundle.spacers), 2, 2))
    relative = rows[0] - rows[1]
    for spacer, gap in zip(bundle.spacers, relative):
        edge = spacer.edges[0]
        mean, slope = gap.mean(axis=0), (gap[1] - gap[0]) / width
        total += 0.5 * (edge.k_n * mean[0] ** 2 + edge.k_b * mean[1] ** 2)
        total += 0.5 * (edge.j_b * slope[0] ** 2 + edge.j_n * slope[1] ** 2)
    return total


@pytest.mark.parametrize("dt", [2.0e-03, 2.0e-02])
def test_energy_is_conserved_whatever_the_time_step(dt):
    edge = _edge(k_n=1.0e06, k_b=1.0e06, j_b=300.0, j_n=500.0)
    spacers = [Spacer(p, (edge,), width=0.6) for p in (90.0, 211.3)]
    bundle = _twin(spacers=spacers, other=Span(length=400.0, tension=3.0e04))
    start = _bump(bundle, 101, [(0.3, 0.4), (-0.2, 0.1)])
    short, long = (
        bdl.solve(bundle, _parameters(tf=tf, dt=dt, dr=dt), initial_position=start)
        for tf in (0.1, 10.0)
    )
    first, last = (_energy(bundle, res, 101, 0.6) for res in (short, long))
    assert last == pytest.approx(first, rel=1.0e-07)


def test_spacer_damping_dissipates_out_of_phase_motion_only():
    edge = _edge(k_n=0.0, k_b=0.0, c_n=200.0, c_b=200.0)
    bundle = _twin(TIGHT, [Spacer(25.0, (edge,))])
    parameters = _parameters(tf=3.0, dt=1.0e-03, dr=1.0e-02, los=[0.5])

    def final_amplitude(second):
        start = _bump(bundle, 101, [(1.0e-02, 0.0), (second, 0.0)])
        y = bdl.solve(bundle, parameters, initial_position=start)[0]["y"].values
        return np.abs(y[-40:]).max()

    assert final_amplitude(1.0e-02) == pytest.approx(1.0e-02, rel=2.0e-02)
    assert final_amplitude(-1.0e-02) < 1.0e-03


def test_order_of_the_spacers_does_not_matter():
    spacers = (
        Spacer(120.0, (_edge(mass=50.0),)),
        Spacer(280.0, (_edge(mass=1.0),)),
    )
    start = _bump(_twin(), 101, [(0.1, 0.0), (0.0, 0.1)])
    results = [
        bdl.solve(_twin(spacers=s), _parameters(), initial_position=start)
        for s in (spacers, spacers[::-1])
    ]
    for a, b in zip(*results):
        assert a["y"].values == pytest.approx(b["y"].values, abs=1.0e-09)


def test_three_conductors_linked_in_a_ring():
    """Swapping two conductors of a symmetric triangle swaps their motions."""
    offsets = ((-0.2, 0.0), (0.2, 0.0), (0.0, -0.35))
    edges = tuple(_edge(i=i, j=j) for i, j in ((0, 1), (1, 2), (2, 0)))
    bundle = Bundle(CONDUCTOR, (LONG,) * 3, offsets, (Spacer(200.0, edges),))
    runs = [
        bdl.solve(
            bundle,
            _parameters(),
            initial_position=_bump(bundle, 101, amplitudes),
        )
        for amplitudes in ([(0.0, 0.2), (0.0, 0.0), (0.0, 0.0)],
                           [(0.0, 0.0), (0.0, 0.2), (0.0, 0.0)])
    ]  # fmt: skip
    assert _gap([runs[0][0], runs[1][1]], 0, 1, "z") < 1.0e-08
    assert _gap([runs[0][2], runs[1][2]], 0, 1, "z") < 1.0e-08
    assert _gap(runs[0], 1, 2, "z") > 1.0e-03


def test_restart_from_the_final_state():
    bundle = _twin(spacers=[Spacer(200.0, (_edge(mass=3.0),))])
    start = _bump(bundle, 101, [(0.2, 0.1), (0.0, 0.0)])
    whole = bdl.solve(bundle, _parameters(tf=2.0), initial_position=start)
    half = bdl.solve(bundle, _parameters(tf=1.0), initial_position=start)
    rest = bdl.solve(
        bundle,
        _parameters(tf=1.0),
        initial_position=np.stack([r.state["position"] for r in half]),
        initial_velocity=np.stack([r.state["velocity"] for r in half]),
    )
    for a, b in zip(whole, rest):
        assert a["z"].values[-1] == pytest.approx(b["z"].values[-1], abs=1.0e-06)


def test_time_convergence_is_second_order():
    bundle = _twin(TIGHT, [Spacer(20.0, (_edge(k_n=5e3, k_b=5e3, c_b=20.0),))])
    start = _bump(bundle, 41, [(0.02, 0.01), (0.0, 0.0)])

    def final(steps):
        parameters = _parameters(tf=0.5, dt=0.5 / steps, dr=0.5 / steps, ns=41)
        res = bdl.solve(bundle, parameters, initial_position=start)
        return np.stack([r.state["position"] for r in res])

    reference = final(3200)
    errors = [np.abs(final(steps) - reference).max() for steps in (200, 400)]
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.2)


def test_wake_drag_and_an_excitation_run_together():
    bundle = _twin(spacers=[Spacer(200.0, (_edge(),))])
    force = WakeDrag(CONDUCTOR.diameter, ConstantWind(10.0)) + PerConductor(
        (PointExcitation(frequency=1.0, amplitude=20.0, position=100.0), None)
    )
    results = bdl.solve(bundle, _parameters(), force=force)
    blown = [res["y"].values[0, 1] - y for res, (y, _) in zip(results, OFFSETS)]
    assert blown[0] > 0.0 and blown[1] > 0.0
    assert all(np.all(np.isfinite(res["z"].values)) for res in results)


# --- failures and validation -----------------------------------------------


def test_a_step_that_does_not_converge_stops_the_run(capsys):
    start = _bump(_twin(), 101, [(0.3, 0.3), (0.0, 0.0)])
    results = bdl.solve(_twin(), _parameters(), initial_position=start, max_iter=0)
    assert "did not converge" in capsys.readouterr().out
    assert results[0].state is None
    assert np.all(np.isnan(results[0]["y"].values[-1]))


def test_no_static_shape_raises():
    force = PerConductor((lambda *a: (np.nan, 0.0), None))
    with pytest.raises(ValueError, match="no static shape"):
        bdl.solve(_twin(), _parameters(), force=force)


def test_weight_is_refused():
    with pytest.raises(ValueError, match="Gravity"):
        bdl.solve(_twin(), _parameters(), force=Gravity(1.0))


def test_axial_stiffness_is_required():
    bundle = Bundle(Conductor(mass=1.0), (LONG, LONG), OFFSETS)
    with pytest.raises(ValueError, match="axial_stiffness"):
        bdl.solve(bundle, _parameters())


def test_initial_position_is_checked():
    with pytest.raises(ValueError, match="shape"):
        bdl.solve(_twin(), _parameters(), initial_position=np.zeros((3, 101)))
    start = bdl.equilibrium(_twin(), 101)
    start[1, 1, 0] += 0.1
    with pytest.raises(ValueError, match="support"):
        bdl.solve(_twin(), _parameters(), initial_position=start)


def test_runs_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bdl.solve(_twin(spacers=[Spacer(200.0, (_edge(),))]), _parameters(tf=0.2))
