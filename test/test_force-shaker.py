"""Tests for slenderpy.force.shaker."""

import math

import numpy as np
import pytest

from slenderpy import simulation
from slenderpy._constant import _GRAVITY
from slenderpy.beam.dynamic import solve_dynamic
from slenderpy.beam.static.frequency import natural_frequencies_hinged
from slenderpy.boundary_condition import hinged
from slenderpy.cable import dynamic as cable_dynamic
from slenderpy.components import Conductor, Span
from slenderpy.force.core import Gravity
from slenderpy.force.shaker import ShakerExcitation, TargetExcitation

MASS = 1.571
# mode 3 on 601 nodes over 10 m: its antinodes and nodes are grid nodes
MODE, FREQUENCY, TARGET, LENGTH = 3, 1.0, 0.02, 10.0
X = np.linspace(0.0, LENGTH, 601)
ZEROS = np.zeros_like(X)
PHI = np.sin(MODE * np.pi * X / LENGTH)


def _state(amplitude, t, offset=0.0):
    """Position and velocity of a pure mode vibration at time t."""
    w = 2.0 * np.pi * FREQUENCY
    return offset + amplitude * np.sin(w * t) * PHI, amplitude * w * np.cos(w * t) * PHI


def _call(force, t, z, vz):
    return force(X, t, ZEROS, z, ZEROS, vz)


def _target(**kwargs):
    return TargetExcitation(MASS, MODE, FREQUENCY, TARGET, **kwargs)


def _shaker(**kwargs):
    kwargs.setdefault("position", 1.0)
    return ShakerExcitation(MASS, MODE, FREQUENCY, TARGET, **kwargs)


# --- inputs -------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mass": 0.0},
        {"mode": 0},
        {"mode": 1.5},
        {"frequency": -1.0},
        {"target": math.nan},
        {"relaxation": 0.0},
        {"ramp": -1.0},
        {"smoothing": math.inf},
    ],
)
def test_invalid_inputs_raise(kwargs):
    args = {"mass": MASS, "mode": MODE, "frequency": FREQUENCY, "target": TARGET}
    args.update(kwargs)
    with pytest.raises(ValueError):
        TargetExcitation(**args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"position": -1.0},
        {"position": math.nan},
        {"sensor": -1.0},
        {"sensor": 5.0, "monitor": 9.0},
        {"monitor": 9.0, "outer_relaxation": 10.0},
        {"sensor": 5.0, "monitor": 9.0, "outer_relaxation": 0.0},
    ],
)
def test_invalid_shaker_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        _shaker(**kwargs)


@pytest.mark.parametrize("name", ["position", "sensor"])
def test_past_the_span_raises(name):
    force = _shaker(**{name: LENGTH + 0.1})
    with pytest.raises(ValueError, match="past the span end"):
        _call(force, 0.0, *_state(TARGET, 0.1))


def test_shaker_on_a_mode_node_raises():
    force = _shaker(position=LENGTH / MODE)
    with pytest.raises(ValueError, match="node of mode"):
        _call(force, 0.0, *_state(TARGET, 0.1))


# --- distributed force ----------------------------------------------------------


def test_no_gain_at_target():
    """At the target, with no integral yet, the gain is zero."""
    force = _target()
    _, fz = _call(force, 0.0, *_state(TARGET, 0.3))
    assert force.gain == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(fz, 0.0, atol=1e-12)


@pytest.mark.parametrize("amplitude, sign", [(0.5 * TARGET, 1.0), (2.0 * TARGET, -1.0)])
def test_gain_sign(amplitude, sign):
    """Below the target the force pumps energy, above it it removes some."""
    force = _target()
    z, vz = _state(amplitude, 0.1)
    _, fz = _call(force, 0.0, z, vz)
    assert np.sign(force.gain) == sign
    assert np.sign(np.trapezoid(fz * vz, X)) == sign


def test_zero_on_a_span_at_rest():
    force = _target()
    _, fz = _call(force, 0.0, ZEROS, ZEROS)
    assert force.gain > 0.0
    np.testing.assert_array_equal(fz, 0.0)


def test_force_shape_and_rest():
    """fz = gain * qdot * phi, with z measured from rest."""
    rest = -0.1 * X * (LENGTH - X)
    z, vz = _state(0.5 * TARGET, 0.1)
    force = _target(rest=rest)
    _, fz = _call(force, 0.0, rest + z, vz)
    qdot = 2.0 / LENGTH * np.trapezoid(vz * PHI, X)
    np.testing.assert_allclose(fz, force.gain * qdot * PHI)
    assert force.gain == pytest.approx(2.0 * MASS * 2.0 * np.log(2.0) / 100.0)


def test_amplitude_before_a_period_is_the_largest_hypot():
    """Before a whole period, Y is the largest hypot(dz, vz / wn) on the span."""
    wn = 2.0 * np.pi * FREQUENCY
    dz = np.where(np.abs(X - 2.0) < 0.5, 0.3 * TARGET, 0.0)
    vz = np.where(np.abs(X - 7.0) < 0.5, 0.4 * TARGET * wn, 0.0)
    force = _target()
    _call(force, 0.0, dz, vz)
    assert force._smooth == pytest.approx(0.4 * TARGET)


def test_amplitude_after_a_period_is_half_the_peak_to_peak():
    """After a period, Y is half the range of dz over it: a mean offset is ignored."""
    force = _target()
    steps = 40
    for k in range(2 * steps + 1):
        t = k / (steps * FREQUENCY)
        _call(force, t, *_state(TARGET, t, offset=0.3 * TARGET * PHI**2))
    assert force._smooth == pytest.approx(TARGET, rel=1e-12)
    assert len(force._history) == steps + 1


def test_integral_only_advances_with_time():
    z, vz = _state(0.5 * TARGET, 0.1)
    force = _target()
    for t in (0.0, 0.0, 0.1, 0.1, 0.05):
        _call(force, t, z, vz)
    tr = force.relaxation / FREQUENCY
    assert force._integral == pytest.approx(np.log(2.0) * 0.1 / tr)


def test_ramp_moves_target_smoothly():
    """The reference goes from the first Y to the target on ln, as a cosine."""
    force = _target(ramp=10.0)
    _call(force, 0.0, *_state(0.01 * TARGET, 0.1))
    start = force._start[1]
    assert start == pytest.approx(0.01 * TARGET)
    assert force.gain == pytest.approx(0.0, abs=1e-12)
    assert force._goal(0.0) == pytest.approx(start)
    assert force._goal(5.0 / FREQUENCY) == pytest.approx(np.sqrt(start * TARGET))
    assert force._goal(10.0 / FREQUENCY) == pytest.approx(TARGET)
    assert force._goal(20.0 / FREQUENCY) == pytest.approx(TARGET)


def test_smoothing_filters_amplitude():
    """After a step of Y, the filtered Y moves by 1 - exp(-dt / tau)."""
    force = _target(smoothing=4.0)
    _call(force, 0.0, *_state(TARGET, 0.1))
    _call(force, 0.5, *_state(2.0 * TARGET, 0.1))
    expected = TARGET * (2.0 - np.exp(-0.5 / 4.0))
    assert force._smooth == pytest.approx(expected)


def test_reset_restores_the_initial_state():
    force = _target()
    for t in (0.0, 0.5, 1.0):
        _call(force, t, *_state(0.5 * TARGET, t))
    force.reset()
    fresh = _target()
    for f in (force, fresh):
        _call(f, 0.0, *_state(0.5 * TARGET, 0.1))
    assert force.gain == fresh.gain
    assert force._integral == fresh._integral == 0.0


def test_takes_part_in_a_sum():
    force = Gravity(MASS) + _target()
    _, fz = _call(force, 0.0, *_state(TARGET, 0.3))
    np.testing.assert_allclose(fz, -_GRAVITY * MASS, atol=1e-12)


# --- shaker ----------------------------------------------------------------------


def test_point_force_at_nearest_node():
    x = np.linspace(0.0, LENGTH, 101)
    phi = np.sin(MODE * np.pi * x / LENGTH)
    force = _shaker(position=1.04, sensor=5.0)
    _, fz = force(x, 0.0, 0 * x, 0.01 * phi, 0 * x, 0.01 * phi)
    assert np.flatnonzero(fz).tolist() == [10]


@pytest.mark.parametrize("position, node", [(0.0, 1), (LENGTH, 599)])
def test_never_on_a_support(position, node):
    _, fz = _call(_shaker(position=position), 0.0, *_state(0.5 * TARGET, 0.1))
    assert np.flatnonzero(fz).tolist() == [node]


def test_same_modal_power_as_distributed():
    """F phi(xs) qdot equals the power of the distributed force of same gain."""
    z, vz = _state(0.5 * TARGET, 0.1)
    force = _shaker(position=1.0, sensor=5.0)
    _, fz = _call(force, 0.0, z, vz)
    qdot = 2.0 / LENGTH * np.trapezoid(vz * PHI, X)
    modal = np.sum(fz * PHI) * (X[1] - X[0])
    assert modal == pytest.approx(force.gain * qdot * LENGTH / 2.0)


def test_amplitude_measured_at_sensor():
    """The control error uses the amplitude at the sensor node."""
    phi_sensor = np.sin(MODE * np.pi * 1.0 / LENGTH)
    force = _shaker(position=5.0, sensor=1.0)
    _call(force, 0.0, *_state(TARGET / phi_sensor, 0.1))
    assert force.gain == pytest.approx(0.0, abs=1e-12)


def test_no_sensor_uses_span_maximum():
    force = _shaker(sensor=None)
    _call(force, 0.0, *_state(0.5 * TARGET, 0.1))
    assert force._smooth == pytest.approx(0.5 * TARGET)


def _cascade():
    return _shaker(position=1.0, sensor=5.0, monitor=9.0, outer_relaxation=10.0)


def test_setpoint_follows_monitor_error():
    """ln(setpoint) moves by ln(target / Ym) dt / to, only when t advances."""
    phi_monitor = abs(np.sin(MODE * np.pi * 9.0 / LENGTH))
    z, vz = _state(0.5 * TARGET / phi_monitor, 0.1)
    force = _cascade()
    for t in (0.0, 0.0, 0.2, 0.2, 0.1):
        _call(force, t, z, vz)
    to = force.outer_relaxation / FREQUENCY
    assert force.setpoint == pytest.approx(TARGET * 2.0 ** (0.2 / to))


def test_inner_control_uses_setpoint():
    """The inner error is taken at the sensor against the setpoint."""
    phi_sensor = abs(np.sin(MODE * np.pi * 5.0 / LENGTH))
    force = _cascade()
    force._outer = np.log(2.0)
    _call(force, 0.0, *_state(2.0 * TARGET / phi_sensor, 0.1))
    assert force.gain == pytest.approx(0.0, abs=1e-12)


# --- in the solvers --------------------------------------------------------------

# mode 2 of a 20 m beam and of a 50 m cable, seeded with a small mode 2 velocity;
# the half peak-to-peak displacement of the last periods is compared to the target
N, PERIODS, STEPS = 2, 150, 50
CONDUCTOR = Conductor(
    mass=MASS,
    diameter=0.0313,
    ei_min=28.28,
    ei_max=2155.0,
    beta_flexion=6.437693e-07,
    axial_stiffness=3.76e07,
)


def _excitation(kind, frequency, length, rest=None):
    kwargs = {"rest": rest, "relaxation": 5.0}
    if kind == "target":
        return TargetExcitation(MASS, N, frequency, TARGET, **kwargs)
    return ShakerExcitation(
        MASS,
        N,
        frequency,
        TARGET,
        **kwargs,
        position=0.25 * length,
        sensor=0.25 * length,
    )


def _last_amplitude(res, frequency):
    t = np.array(res.lot())
    z = res["z"].values[t >= (PERIODS - 10) / frequency]
    return 0.5 * (z.max(axis=0) - z.min(axis=0))


@pytest.mark.parametrize("kind", ["target", "shaker"])
def test_holds_target_on_the_beam(kind):
    span = Span(length=20.0, tension=2.0e3, boundary_conditions=hinged())
    ns = 81
    fn = natural_frequencies_hinged(
        span.length, span.tension, MASS, CONDUCTOR.ei_max, N
    )[N - 1]
    x = np.linspace(0.0, span.length, ns)
    dt = 1.0 / (STEPS * fn)
    parameters = simulation.Parameters(
        ns=ns, tf=PERIODS / fn, dt=dt, dr=dt, los=[0.25, 0.75], pp=False
    )
    res = solve_dynamic(
        CONDUCTOR,
        span,
        parameters,
        force=_excitation(kind, fn, span.length),
        initial_position=0 * x,
        initial_velocity=2 * np.pi * fn * 1e-3 * np.sin(N * np.pi * x / span.length),
        zeta=0.01,
    )
    assert _last_amplitude(res, fn) == pytest.approx(TARGET, rel=5e-3)


@pytest.mark.parametrize("kind", ["target", "shaker"])
def test_holds_target_on_the_cable(kind):
    """The cable rises while it vibrates: the amplitude must ignore that offset."""
    span = Span(length=50.0, tension=5.0e3)
    ns = 101
    fn = N / (2.0 * span.length) * np.sqrt(span.tension / MASS)
    rest = np.stack(cable_dynamic.equilibrium(CONDUCTOR, span, ns))
    velocity = np.zeros((3, ns))
    velocity[2] = 2 * np.pi * fn * 1e-3 * np.sin(N * np.pi * rest[0] / span.length)
    # three times the beam steps: the cable CFL condition
    dt = 1.0 / (3 * STEPS * fn)
    parameters = simulation.Parameters(
        ns=ns, tf=PERIODS / fn, dt=dt, dr=dt, los=[0.25, 0.75], pp=False
    )
    res = cable_dynamic.solve(
        CONDUCTOR,
        span,
        parameters,
        force=_excitation(kind, fn, span.length, rest=rest[2]),
        initial_position=rest,
        initial_velocity=velocity,
        zeta=0.01,
        implicit_strain=True,
    )
    assert _last_amplitude(res, fn) == pytest.approx(TARGET, rel=5e-3)
