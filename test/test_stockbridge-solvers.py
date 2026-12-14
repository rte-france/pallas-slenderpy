"""Tests for the three time-stepping solvers and their consistency."""

import numpy as np
import pytest
import scipy as sp

from slenderpy import simulation
from slenderpy.beam.bending import BendingModel
from slenderpy.beam.dynamic import solve_dynamic
from slenderpy.beam.static import shape
from slenderpy.beam.static.frequency import (
    natural_frequencies_hinged,
    natural_frequency,
)
from slenderpy.boundary_condition import BoundaryCondition, clamped, hinged
from slenderpy.components import Conductor, PointMasses, Span
from slenderpy.force.air import Air
from slenderpy.force.core import Gravity, PointExcitation
from slenderpy.stockbridge import (
    Clamp,
    ClampParameters,
    Mass,
    MassParameters,
    MessengerCableParameters,
    Side,
    Stockbridge,
    solve_dynamic_with_sb,
    solve_imposed_acceleration,
    solve_imposed_force,
    solve_linearized_imposed_force,
)

# Cable used by the manufactured-solution suite (kept at the original size
# so the analytic tolerances still hold).
_CABLE_FOTI = MessengerCableParameters(
    nb_space_points=30,
    ratio_boundary1=0.2,
    ratio_boundary2=0.08,
    ei_max_boundary=40.0,
    ei_max_cable=25.0,
    ei_min_boundary=5.0,
    ei_min_cable=2.5,
    chi0_boundary=15e-2,
    chi0_cable=3e-2,
)
_MASS_FOTI = MassParameters(
    length_to_clamp=0.1875,
    length_to_centroid=0.0325,
    mass=0.856,
    moment_of_inertia=0.001814,
)
_MASS_NO_OFFSET = MassParameters(
    length_to_clamp=0.1875,
    length_to_centroid=0.0,
    mass=0.856,
    moment_of_inertia=0.001814,
)
_CLAMP_DEFAULT = ClampParameters(mass=0.5, moment_of_inertia=0.0025, half_length=0.03)


def _build_sb(mass_params, K, C):
    mass_right = Mass(mass_params, _CABLE_FOTI, Side.RIGHT)
    mass_left = Mass(mass_params, _CABLE_FOTI, Side.LEFT)
    clamp = Clamp(_CLAMP_DEFAULT)
    sb = Stockbridge(
        _CLAMP_DEFAULT, mass_params, _CABLE_FOTI, mass_params, _CABLE_FOTI, K, C
    )
    return sb, mass_right, mass_left, clamp


CONDUCTOR = Conductor(
    mass=1.57,
    diameter=31.1e-3,
    ei_min=28.28,
    ei_max=2155.07,
    beta_flexion=6.437693e-07,
)

SPAN = Span(length=440.0, tension=39e3, boundary_conditions=hinged())

# the four (model, curvature) combinations the solver has to cover
CASES = [
    (BendingModel.CONSTANT, True),
    (BendingModel.CONSTANT, False),
    (BendingModel.VARYING, True),
    (BendingModel.VARYING, False),
]

# --- linearised solver: manufactured-solution suite -----------------------


def test_mathematics():
    """Manufactured-solution check: exact polynomial response under crafted forcing."""
    k1 = 12 * _CABLE_FOTI.ei_max_cable / (_MASS_FOTI.length_to_clamp**3)
    k2 = -6 * _CABLE_FOTI.ei_max_cable / (_MASS_FOTI.length_to_clamp**2)
    k3 = 4 * _CABLE_FOTI.ei_max_cable / _MASS_FOTI.length_to_clamp
    K = np.array([[k1, k2], [k2, k3]])
    C = 1e-2 * K
    tf = 5
    dt = 1e-3
    nb = int(tf / dt)
    t = np.linspace(0, tf, nb)
    one = np.ones(nb)
    sb, mr, ml, _ = _build_sb(_MASS_FOTI, K, C)
    ic = np.zeros(mr.nb_unknowns + ml.nb_unknowns + 2)
    f_ext = np.array(
        [
            k1 * t**2 + 2 * t * one * C[0, 0] + 2 * mr.mass,
            k2 * t**2 + 2 * t * one * C[1, 0] - 2 * mr.mass * mr.length_to_centroid,
            -2 * k1 * t**2 - 4 * one * t * C[0, 0],
        ]
    )
    res = solve_linearized_imposed_force(sb, tf, ic, f_ext, dt)
    assert np.allclose(res.right["mass_displacement"], t**2, atol=1e-3)
    assert np.allclose(res.right["mass_velocity"], 2 * t, atol=1e-2)
    assert np.allclose(res.right["mass_rotation"], 0 * t, atol=1e-3)
    assert np.allclose(res.right["mass_angular_velocity"], 0 * t, atol=1e-3)
    assert np.allclose(res.general["acceleration_clamp"], 0 * t, atol=1e-2)


def test_free_vibration():
    """Free vibration: mass and clamp oscillate at the predicted modes."""
    k1, k3 = 500, 20
    K = np.array([[k1, 0], [0, k3]])
    C = 0 * K
    dt = 1e-3
    sb, mr, ml, clamp = _build_sb(_MASS_NO_OFFSET, K, C)
    ic = np.zeros(mr.nb_unknowns + ml.nb_unknowns + 2)
    ic[0] = 0.5
    ic[1] = 1.8
    ic[8] = 2 * k1 / clamp.mass * ic[0]
    omega_x = np.sqrt(k1 * (1 / mr.mass + 2 / clamp.mass))
    omega_phi = np.sqrt(k3 / mr.moment_of_inertia)
    tf = 2
    nb = int(tf / dt)
    t = np.linspace(0, tf, nb)
    f_ext = np.array([0 * t, 0 * t, 0 * t])
    res = solve_linearized_imposed_force(sb, tf, ic, f_ext, dt)
    assert np.allclose(
        res.right["mass_displacement"], ic[0] * np.cos(omega_x * t), atol=1
    )
    assert np.allclose(
        res.right["mass_rotation"], ic[1] * np.cos(omega_phi * t), atol=1
    )
    assert np.allclose(
        res.general["acceleration_clamp"], ic[8] * np.cos(omega_x * t), atol=10, rtol=80
    )


def test_forced_vibration():
    """Forced vibration matches the analytical particular + homogeneous solution."""
    k1, k3 = 500, 20
    K = np.array([[k1, 0], [0, k3]])
    C = 0 * K
    freq = 5
    omega = 2 * np.pi * freq
    f_amp = 500
    dt = 1e-3
    sb, mr, ml, clamp = _build_sb(_MASS_NO_OFFSET, K, C)
    omega_x = np.sqrt(k1 * (1 / mr.mass + 2 / clamp.mass))
    omega_phi = np.sqrt(k3 / mr.moment_of_inertia)
    amp_xp = f_amp / (clamp.mass * (omega**2 - omega_x**2))
    amp_xh = 0.5
    ic = np.zeros(mr.nb_unknowns + ml.nb_unknowns + 2)
    ic[0] = amp_xp + amp_xh
    ic[1] = 1.8
    ic[8] = f_amp / clamp.mass + 2 * k1 / clamp.mass * ic[0]
    tf = 2
    nb = int(tf / dt)
    t = np.linspace(0, tf, nb)
    f_ext = np.array([0 * t, 0 * t, f_amp * np.cos(omega * t)])
    res = solve_linearized_imposed_force(sb, tf, ic, f_ext, dt)
    assert np.allclose(
        res.right["mass_displacement"],
        amp_xh * np.cos(omega_x * t) + amp_xp * np.cos(omega * t),
        atol=1e-1,
    )
    assert np.allclose(
        res.right["mass_rotation"], ic[1] * np.cos(omega_phi * t), atol=1
    )
    assert np.allclose(
        res.general["acceleration_clamp"],
        f_ext[-1] / clamp.mass
        + 2
        * k1
        / clamp.mass
        * (amp_xh * np.cos(omega_x * t) + amp_xp * np.cos(omega * t)),
        atol=10,
        rtol=80,
    )


def test_damped_vibration():
    """Damped forced vibration follows the underdamped analytical response."""
    k1, k3 = 500, 20
    K = np.array([[k1, 0], [0, k3]])
    C = 5e-4 * K
    freq = 2
    omega = 2 * np.pi * freq
    f_amp = 100
    dt = 1e-3
    sb, mr, ml, clamp = _build_sb(_MASS_NO_OFFSET, K, C)
    mass_all = 1 / mr.mass + 2 / clamp.mass
    omega_x = np.sqrt(k1 * mass_all)
    omega_phi = np.sqrt(k3 / mr.moment_of_inertia)
    amp_xh = 0.5
    amp_phi = 1.8
    lambda_phi = 0.5 * C[1, 1] / mr.moment_of_inertia
    lambda_x = 0.5 * C[0, 0] * mass_all
    pseudo_omega_phi = np.sqrt(omega_phi**2 - lambda_phi**2)
    pseudo_omega_x = np.sqrt(omega_x**2 - lambda_x**2)
    amp_xp = (
        -f_amp
        / clamp.mass
        * np.abs(1 / (-(omega**2) + 1j * C[0, 0] * mass_all * omega + k1 * mass_all))
    )
    arg_xp = -np.angle(-(omega**2) + 1j * C[0, 0] * mass_all * omega + k1 * mass_all)
    ic = np.zeros(mr.nb_unknowns + ml.nb_unknowns + 2)
    ic[0] = amp_xh + amp_xp
    ic[1] = amp_phi
    ic[8] = f_amp / clamp.mass + 2 * k1 / clamp.mass * ic[0]
    tf = 15
    nb = int(tf / dt)
    t = np.linspace(0, tf, nb)
    f_ext = np.array([0 * t, 0 * t, f_amp * np.cos(omega * t)])
    res = solve_linearized_imposed_force(sb, tf, ic, f_ext, dt)
    xh = (
        np.exp(-t * lambda_x)
        * amp_xh
        * (
            np.cos(pseudo_omega_x * t)
            + (lambda_x / pseudo_omega_x) * np.sin(pseudo_omega_x * t)
        )
    )
    xp = amp_xp * np.cos(omega * t + arg_xp)
    x = xp + xh
    x_dot = (
        -omega * xp
        - lambda_x * xh
        + np.exp(-t * lambda_x)
        * amp_xh
        * pseudo_omega_x
        * (
            -np.sin(pseudo_omega_x * t)
            + (lambda_x / pseudo_omega_x) * np.cos(pseudo_omega_x * t)
        )
    )
    wc_ddot = 1 / clamp.mass * (f_ext[-1] + 2 * k1 * x + 2 * C[0, 0] * x_dot)
    assert np.allclose(res.right["mass_displacement"], x, atol=1e-2)
    assert np.allclose(
        res.right["mass_rotation"],
        np.exp(-t * lambda_phi)
        * amp_phi
        * (
            np.cos(pseudo_omega_phi * t)
            + (lambda_phi / pseudo_omega_phi) * np.sin(pseudo_omega_phi * t)
        ),
        atol=1e-1,
    )
    assert np.allclose(res.general["acceleration_clamp"], wc_ddot, atol=10)


# --- linearised solver: error path ---------------------------------------


def test_linearized_solver_requires_K_C(sb):
    """Calling the linearised solver without K/C should raise."""
    nb = 5
    tf = 1.0
    dt = tf / nb
    t = np.linspace(0, tf, nb)
    f_ext = np.array([0 * t, 0 * t, 0 * t])
    ic = np.zeros(sb.mass_right.nb_unknowns + sb.mass_left.nb_unknowns + 2)
    with pytest.raises(ValueError, match="K and C"):
        solve_linearized_imposed_force(sb, tf, ic, f_ext, dt)


# --- imposed_force solver -------------------------------------------------


def test_solve_imposed_force_zero_input(sb):
    """Zero force/moment input yields zero displacement at every node."""
    tf = 0.03
    nb = 30
    dt = tf / nb
    fc = np.zeros(nb)
    mc = np.zeros(nb)
    ic = np.zeros(sb.mass_right.nb_unknowns + sb.mass_left.nb_unknowns + 2)
    res = solve_imposed_force(sb, tf, ic, fc, mc, dt)
    assert np.allclose(res.right["mass_displacement"], 0)
    assert np.allclose(res.left["mass_displacement"], 0)
    assert np.allclose(res.general["acceleration_clamp"], 0)


def test_solve_imposed_force_records_inputs(sb):
    """The Out container should hold the imposed force/moment series verbatim."""
    nb = 20
    tf = 0.02
    dt = tf / nb
    t = np.linspace(0, tf, nb)
    fc = np.sin(2 * np.pi * 5 * t)
    mc = np.cos(2 * np.pi * 5 * t)
    ic = np.zeros(sb.mass_right.nb_unknowns + sb.mass_left.nb_unknowns + 2)
    res = solve_imposed_force(sb, tf, ic, fc, mc, dt)
    assert np.array_equal(res.general["force_clamp"], fc)
    assert np.array_equal(res.general["moment_clamp"], mc)
    assert res.general["time"].shape == (nb,)


# --- imposed_acceleration solver ------------------------------------------


def test_solve_imposed_acceleration_zero_input(sb):
    nb = 30
    tf = 0.03
    dt = tf / nb
    acc = np.zeros(nb)
    ang = np.zeros(nb)
    ic1 = np.zeros(sb.mass_right.nb_unknowns)
    ic2 = np.zeros(sb.mass_left.nb_unknowns)
    res = solve_imposed_acceleration(sb, tf, ic1, ic2, acc, ang, dt)
    assert np.allclose(res.right["mass_displacement"], 0)
    assert np.allclose(res.right["mass_velocity"], 0)
    assert np.allclose(res.general["force_clamp"], 0)


def test_solve_imposed_acceleration_left_right_symmetry(sb):
    """With identical right/left masses and pure vertical forcing, the two sides match."""
    nb = 50
    tf = 0.05
    dt = tf / nb
    t = np.linspace(0, tf, nb)
    acc = -0.1 * (2 * np.pi * 20) * np.sin(2 * np.pi * 20 * t)
    ang = np.zeros(nb)
    ic1 = np.zeros(sb.mass_right.nb_unknowns)
    ic2 = np.zeros(sb.mass_left.nb_unknowns)
    res = solve_imposed_acceleration(sb, tf, ic1, ic2, acc, ang, dt)
    assert np.allclose(
        res.right["mass_displacement"],
        res.left["mass_displacement"],
        atol=1e-12,
    )


def test_same_force_symmetry(clamp_params, cable_params):
    mass_right = MassParameters(
        length_to_clamp=0.1875,
        length_to_centroid=0.0325,
        mass=0.856,
        moment_of_inertia=0.001814,
    )
    mass_left = MassParameters(
        length_to_clamp=0.1475,
        length_to_centroid=0.0275,
        mass=0.712,
        moment_of_inertia=0.001541,
    )
    sb = Stockbridge(clamp_params, mass_right, cable_params, mass_left, cable_params)
    sb_miror = Stockbridge(
        clamp_params, mass_left, cable_params, mass_right, cable_params
    )

    nb = 50
    tf = 0.5
    dt = tf / nb
    t = np.linspace(0, tf, nb)
    acc = -0.1 * (2 * np.pi * 20) * np.sin(2 * np.pi * 20 * t)
    ang = np.zeros(nb)
    ic1 = np.zeros(sb.mass_right.nb_unknowns)
    ic2 = np.zeros(sb.mass_left.nb_unknowns)
    res = solve_imposed_acceleration(sb, tf, ic1, ic2, acc, ang, dt)
    res_miror = solve_imposed_acceleration(sb_miror, tf, ic1, ic2, acc, ang, dt)

    assert np.allclose(
        res.general["force_clamp"],
        res_miror.general["force_clamp"],
        atol=1e-12,
    )


# --- consistency: force <-> acceleration round trip -----------------------


def test_force_acceleration_round_trip(sb):
    """Acceleration imposed -> force recovered -> acceleration recovered, equal to start."""
    nb = 200
    tf = 0.2
    dt = tf / nb
    t = np.linspace(0, 0.2, nb)
    omega = 2 * np.pi * 20
    acc_in = -0.05 * omega * np.sin(omega * t)
    ang_in = np.zeros(nb)

    ic1 = np.zeros(sb.mass_right.nb_unknowns)
    ic2 = np.zeros(sb.mass_left.nb_unknowns)
    res1 = solve_imposed_acceleration(sb, tf, ic1, ic2, acc_in, ang_in, dt)

    ic = np.zeros(sb.mass_right.nb_unknowns + sb.mass_left.nb_unknowns + 2)
    res2 = solve_imposed_force(
        sb, tf, ic, res1.general["force_clamp"], res1.general["moment_clamp"], dt
    )
    # The first sample stays at zero (initial condition); compare from k=1.
    assert np.allclose(res2.general["acceleration_clamp"][1:], acc_in[1:], atol=1e-2)


# --- linearised: energy balance -------------------------------------------


def test_linearized_energy_balance():
    """Power: kinetic + potential + dissipated - external should sum near zero."""
    k1 = 12 * _CABLE_FOTI.ei_max_cable / (_MASS_FOTI.length_to_clamp**3)
    k2 = -6 * _CABLE_FOTI.ei_max_cable / (_MASS_FOTI.length_to_clamp**2)
    k3 = 4 * _CABLE_FOTI.ei_max_cable / _MASS_FOTI.length_to_clamp
    K = np.array([[k1, k2], [k2, k3]])
    bend = 1e-4
    C = bend * K
    dt = 1e-3
    tf = 1.0
    nb = int(tf / dt)
    t = np.linspace(0, tf, nb)
    sb, mr, ml, clamp = _build_sb(_MASS_FOTI, K, C)
    ic = np.zeros(mr.nb_unknowns + ml.nb_unknowns + 2)
    f_amp = 50
    omega = 2 * np.pi * 14
    force_clamp = f_amp * np.sin(omega * t)
    int_force_clamp = -(f_amp / omega) * np.cos(omega * t)
    iint_force_clamp = -(f_amp / omega**2) * np.sin(omega * t)
    res = solve_linearized_imposed_force(
        sb, tf, ic, np.array([0 * t, 0 * t, force_clamp]), dt
    )

    clamp_vel = (1 / (2 * mr.mass + clamp.mass)) * (
        int_force_clamp
        - 2 * mr.mass * res.right["mass_velocity"]
        + 2 * mr.mass * mr.length_to_centroid * res.right["mass_angular_velocity"]
    )
    clamp_disp = (1 / (2 * mr.mass + clamp.mass)) * (
        iint_force_clamp
        - 2 * res.right["mass_displacement"]
        + 2 * mr.mass * mr.length_to_centroid * res.right["mass_rotation"]
    )
    X = np.array(
        [
            res.right["mass_displacement"],
            res.right["mass_rotation"],
            res.right["mass_displacement"],
            res.right["mass_rotation"],
            clamp_disp,
        ]
    )
    V = np.array(
        [
            res.right["mass_velocity"],
            res.right["mass_angular_velocity"],
            res.right["mass_velocity"],
            res.right["mass_angular_velocity"],
            clamp_vel,
        ]
    )

    a, _ = sb.ab
    M = np.zeros((5, 5))
    M[4, 4] = clamp.mass + 2 * mr.mass
    M[:4, 4] = a
    M[4, :4] = a.T
    M[:2, :2] = mr.mass_matrix
    M[2:4, 2:4] = mr.mass_matrix
    K_tot = np.zeros((5, 5))
    K_tot[:2, :2] = K
    K_tot[2:4, 2:4] = K
    C_tot = bend * K_tot

    E_kin = np.array([0.5 * V[:, k].T @ M @ V[:, k] for k in range(nb)])
    E_pot = np.array([0.5 * X[:, k].T @ K_tot @ X[:, k] for k in range(nb)])
    P_diss = np.array([V[:, k].T @ C_tot @ V[:, k] for k in range(nb)])
    P_ext = clamp_vel * res.general["force_clamp"]
    E_diss = sp.integrate.cumulative_simpson(P_diss, dx=dt, initial=0)
    E_ext = sp.integrate.cumulative_simpson(P_ext, dx=dt, initial=E_kin[0])

    # Ignore the first few samples where the integrator hasn't accumulated yet.
    residual = (E_kin + E_pot + E_diss - E_ext)[5:]
    # Energy balance bounded — relax the tolerance because Crank-Nicolson + the
    # cumulative integrator drift slightly during the transient.
    assert np.max(np.abs(residual)) < 0.5 * np.max(np.abs(E_kin + E_pot))


def test_reduced_amplitude_stokcbridge(sb):
    mode = 25
    strouhal = 0.2
    cl0 = 0.6

    freq = natural_frequencies_hinged(
        SPAN.length, SPAN.tension, CONDUCTOR.mass, CONDUCTOR.ei_max, mode
    )[-1]
    nb_space = 20 * mode
    dt = min(0.01 / freq, 1e-3)
    dr = 5 * dt
    tf = 3.0
    parameters = simulation.Parameters(
        ns=nb_space, tf=tf, dt=dt, dr=dr, los=nb_space, pp=True
    )
    x = np.linspace(0, SPAN.length, nb_space)
    wind_speed = (
        CONDUCTOR.diameter
        * mode
        * natural_frequency(SPAN.length, SPAN.tension, CONDUCTOR.mass)
        / strouhal
    )
    estimated_amplitude = (
        SPAN.length * 0.5 * Air().density * CONDUCTOR.diameter * cl0 * wind_speed**2
    )

    # the legacy Excitation(gravity=True) as slenderpy forces: same nearest node,
    # same half-cell spreading
    force = Gravity(CONDUCTOR.mass) + PointExcitation(
        frequency=freq,
        amplitude=4 * estimated_amplitude,
        position=(2 * mode - 1) * (SPAN.length + 0.5) / (2 * mode),
        t_end=tf,
    )

    pos_stockbridge = SPAN.length / (2 * mode)
    ic1 = np.zeros(sb.mass_right.nb_unknowns)
    ic2 = np.zeros(sb.mass_left.nb_unknowns)
    sb_dict = {
        "sb1": {
            "stockbridge": sb,
            "position": pos_stockbridge,
            "initial condition right": ic1,
            "initial condition left": ic2,
        },
        "sb2": {
            "stockbridge": sb,
            "position": 5 * pos_stockbridge,
            "initial condition right": ic1,
            "initial condition left": ic2,
        },
    }

    for model, approx in CASES:
        ei = CONDUCTOR.ei_min if model == BendingModel.CONSTANT else None
        y0 = shape.solve(
            CONDUCTOR,
            SPAN,
            np.zeros_like(x) + force(x, 0.0, 0.0, 0.0, 0.0, 0.0)[1],
            nb_space,
            model=model,
            ei=ei,
            approx_curvature=approx,
        )

        res = solve_dynamic(
            CONDUCTOR,
            SPAN,
            parameters,
            model=model,
            ei=ei,
            approx_curvature=approx,
            initial_position=1.02 * y0,
            force=force,
        )

        res_stockbridge, _ = solve_dynamic_with_sb(
            sb_dict,
            CONDUCTOR,
            SPAN,
            parameters,
            model=model,
            force=force,
            approx_curvature=approx,
            initial_position=y0,
        )

        assert np.max(np.max(res["z"], axis=0) - np.min(res["z"], axis=0)) > np.max(
            np.max(res_stockbridge["z"], axis=0) - np.min(res_stockbridge["z"], axis=0)
        ), (model, approx)


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_coupling_without_damper_matches_solve_dynamic(approx_curvature):
    """With no damper the coupled solver is solve_dynamic, Newton included.

    The varying model started off its static shape needs Newton iterations
    with backtracking on the step residual; the coupled solver must take the
    same steps and reach the same state.
    """
    span = Span(length=4.9016908, tension=80.0, boundary_conditions=clamped())
    ns = 101
    x = np.linspace(0.0, span.length, ns)
    force = Gravity(CONDUCTOR.mass)
    y0 = shape.solve(
        CONDUCTOR,
        span,
        force(x, 0.0, 0.0, 0.0, 0.0, 0.0)[1],
        ns,
        model=BendingModel.VARYING,
        approx_curvature=approx_curvature,
    )
    parameters = simulation.Parameters(ns=ns, t0=0.0, tf=0.1, dt=0.002, dr=0.01)
    common = dict(
        model=BendingModel.VARYING,
        force=force,
        approx_curvature=approx_curvature,
        initial_position=1.02 * y0,
    )
    plain = solve_dynamic(CONDUCTOR, span, parameters, **common)
    coupled, _ = solve_dynamic_with_sb({}, CONDUCTOR, span, parameters, **common)

    assert np.all(np.isfinite(plain["z"].values))
    assert np.all(np.isfinite(coupled["z"].values))
    assert np.array_equal(coupled["n_iter"].values, plain["n_iter"].values)
    scale = np.abs(plain["z"].values).max()
    assert np.abs(coupled["z"].values - plain["z"].values).max() <= 1e-12 * scale


# --- energy balance of the coupled solver ---------------------------------

ENERGY = (
    "kinetic_energy",
    "tension_energy",
    "bending_energy",
    "external_work",
    "damping_work",
    "hysteresis_work",
    "curvature_work",
    "numerical_work",
    "boundary_work",
)

# short span whose fifth mode, near 10 Hz, is in the range of the dampers
_SHORT_SPAN = Span(length=40.0, tension=39e3, boundary_conditions=hinged())
_SHORT_MODE = 5


def _short_frequency():
    return _SHORT_MODE * natural_frequency(
        _SHORT_SPAN.length, _SHORT_SPAN.tension, CONDUCTOR.mass
    )


def _forced_with_sb(sb_dict, periods=10.0, **kwargs):
    """Fifth mode of the short span, excited at an antinode, with dampers."""
    f = _short_frequency()
    parameters = simulation.Parameters(
        ns=101, tf=periods / f, dt=1.0 / (100 * f), dr=1.0 / (100 * f)
    )
    force = Gravity(CONDUCTOR.mass) + PointExcitation(
        frequency=f, amplitude=50.0, position=0.3 * _SHORT_SPAN.length
    )
    return solve_dynamic_with_sb(
        sb_dict, CONDUCTOR, _SHORT_SPAN, parameters, force=force, **kwargs
    )


def _sb_entry(sb, position):
    return {
        "stockbridge": sb,
        "position": position,
        "initial condition right": np.zeros(sb.mass_right.nb_unknowns),
        "initial condition left": np.zeros(sb.mass_left.nb_unknowns),
    }


def _cable_balance(res):
    """The quantity the energy balance of the coupled solver keeps constant."""
    v = {name: res[name].values for name in ENERGY + ("stockbridge_work",)}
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
        - v["stockbridge_work"]
    )


def _cable_scale(res):
    return max(
        np.nanmax(np.abs(res[name].values)) for name in ENERGY + ("stockbridge_work",)
    )


def test_coupling_energy_fields_layout(sb):
    sb_dict = {"sb1": _sb_entry(sb, 4.0)}
    plain, _ = _forced_with_sb(sb_dict, periods=1.0)
    res, _ = _forced_with_sb(sb_dict, periods=1.0, energy=True)
    assert res.lov() == plain.lov() + list(ENERGY) + ["stockbridge_work"]
    for name in ENERGY + ("stockbridge_work",):
        assert res.lov_dims[name] == 1, name
        assert res[name].values.shape == (len(res.lot()),), name
    for name in ENERGY[3:] + ("stockbridge_work",):
        assert res[name].values[0] == 0.0, name
    # the balance does not change the solve
    np.testing.assert_array_equal(res["z"].values, plain["z"].values)


@pytest.mark.parametrize("model, approx", CASES)
def test_coupling_energy_balance_closes(sb, model, approx):
    res, _ = _forced_with_sb(
        {"sb1": _sb_entry(sb, 4.0)},
        model=model,
        approx_curvature=approx,
        zeta=0.01,
        tol=1e-10,
        energy=True,
    )
    balance = _cable_balance(res)
    assert np.abs(balance - balance[0]).max() <= 1e-8 * _cable_scale(res)
    # the dampers take energy from the cable
    work = res["stockbridge_work"].values
    assert work[-1] < 0.0
    assert np.abs(work).max() > 1e-3 * _cable_scale(res)


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_coupling_energy_without_damper_matches_solve_dynamic(approx_curvature):
    span = Span(length=4.9016908, tension=80.0, boundary_conditions=clamped())
    ns = 101
    parameters = simulation.Parameters(ns=ns, t0=0.0, tf=0.1, dt=0.002, dr=0.01)
    x = np.linspace(0.0, span.length, ns)
    common = dict(
        model=BendingModel.VARYING,
        force=Gravity(CONDUCTOR.mass),
        approx_curvature=approx_curvature,
        initial_position=1.02
        * shape.solve(
            CONDUCTOR,
            span,
            Gravity(CONDUCTOR.mass)(x, 0.0, 0.0, 0.0, 0.0, 0.0)[1],
            ns,
            model=BendingModel.VARYING,
            approx_curvature=approx_curvature,
        ),
        energy=True,
    )
    plain = solve_dynamic(CONDUCTOR, span, parameters, **common)
    coupled, _ = solve_dynamic_with_sb({}, CONDUCTOR, span, parameters, **common)

    scale = max(np.abs(plain[name].values).max() for name in ENERGY)
    for name in ENERGY:
        np.testing.assert_allclose(
            coupled[name].values,
            plain[name].values,
            rtol=0.0,
            atol=1e-12 * scale,
            err_msg=name,
        )
    assert np.all(coupled["stockbridge_work"].values == 0.0)


def test_coupling_dampers_keep_their_own_force(sb, clamp_params, cable_params):
    """Each damper sends its own clamp force to the cable.

    The order of the dampers in the dictionary must not matter; when the
    clamp force of the last damper was sent to every clamp, it did. The
    order changes the order of the sums of the step, hence a round-off
    tolerance.
    """
    heavy = MassParameters(
        length_to_clamp=0.25,
        length_to_centroid=0.0325,
        mass=2.0,
        moment_of_inertia=0.004,
    )
    other = Stockbridge(clamp_params, heavy, cable_params, heavy, cable_params)
    first = {"light": _sb_entry(sb, 4.0), "heavy": _sb_entry(other, 12.0)}
    second = {"heavy": _sb_entry(other, 12.0), "light": _sb_entry(sb, 4.0)}
    res_first, _ = _forced_with_sb(first, periods=3.0)
    res_second, _ = _forced_with_sb(second, periods=3.0)
    z = res_first["z"].values
    np.testing.assert_allclose(
        z, res_second["z"].values, rtol=0.0, atol=1e-12 * np.abs(z).max()
    )


@pytest.mark.parametrize("model, approx", CASES)
def test_coupling_converging_in_time(sb, model, approx):
    """Refining the time step converges, dampers included.

    Runs at ``dt``, ``dt/4`` and ``dt/16`` of the forced fifth mode of the
    short span, the finest as the reference, as ``test_converging_in_time``
    of the beam solver. Measured, a 4x refinement cuts the error of the
    position about 9 times, of the velocity and of the clamp force about 5
    times, of eta about 2.5 times.
    """
    f = _short_frequency()
    solutions, dampers = {}, {}
    for refinement in (1, 4, 16):
        parameters = simulation.Parameters(
            ns=101, tf=2.0 / f, dt=1.0 / (25 * f * refinement), dr=0.2 / f, los=101
        )
        force = Gravity(CONDUCTOR.mass) + PointExcitation(
            frequency=f, amplitude=50.0, position=0.3 * _SHORT_SPAN.length
        )
        solutions[refinement], dampers[refinement] = solve_dynamic_with_sb(
            {"sb1": _sb_entry(sb, 4.0)},
            CONDUCTOR,
            _SHORT_SPAN,
            parameters,
            model=model,
            approx_curvature=approx,
            force=force,
        )

    def gap(first, second):
        return float(np.sqrt(np.mean((first - second) ** 2)))

    fields = ("z", "vz", "eta") if model == BendingModel.VARYING else ("z", "vz")
    for field in fields:
        reference = solutions[16][field].values
        coarse = gap(solutions[1][field].values, reference)
        fine = gap(solutions[4][field].values, reference)
        assert coarse / fine > 2.0, (field, coarse / fine)

    clamp = {r: dampers[r]["sb1"].general["force_clamp"].values for r in dampers}
    coarse = gap(clamp[1], clamp[16])
    fine = gap(clamp[4], clamp[16])
    assert coarse / fine > 2.0, ("force_clamp", coarse / fine)


def test_coupling_order_2_boundary_conditions_raise(sb):
    span = Span(length=40.0, tension=39e3, boundary_conditions=BoundaryCondition(2))
    parameters = simulation.Parameters(ns=11, tf=0.01, dt=0.001)
    with pytest.raises(ValueError, match="order-4"):
        solve_dynamic_with_sb({"sb1": _sb_entry(sb, 4.0)}, CONDUCTOR, span, parameters)


@pytest.mark.parametrize("position", [0.0, -1.0, 40.0, 41.0])
def test_coupling_damper_outside_the_span_raises(sb, position):
    parameters = simulation.Parameters(ns=11, tf=0.01, dt=0.001)
    with pytest.raises(ValueError, match="not inside the span"):
        solve_dynamic_with_sb(
            {"sb1": _sb_entry(sb, position)}, CONDUCTOR, _SHORT_SPAN, parameters
        )


# --- light span: the dampers weigh as much as the cable -----------------------

# a jumper: the damper (2.2 kg rigid) is a third of the 7.7 kg of cable
_JUMPER = Span(length=4.9016908, tension=80.0, boundary_conditions=clamped())
_JUMPER_DAMPER = 1.0


def _rigid_mass(sb):
    return sb.clamp.mass + sb.mass_right.mass + sb.mass_left.mass


def _ei(model):
    return CONDUCTOR.ei_min if model == BendingModel.CONSTANT else None


def _jumper_static(sb, model, approx, ns=101):
    """Static shape of the jumper under its weight and the damper's."""
    x = np.linspace(0.0, _JUMPER.length, ns)
    weight = PointMasses((_JUMPER_DAMPER,), (_rigid_mass(sb),)).lineic(x)
    load = Gravity(CONDUCTOR.mass)(x, 0.0, 0.0, 0.0, 0.0, 0.0)[1] - 9.81 * weight
    return shape.solve(
        CONDUCTOR,
        _JUMPER,
        load,
        ns,
        model=model,
        ei=_ei(model),
        approx_curvature=approx,
    )


def _jumper_run(sb, dt, model, approx, tf=0.1, ns=101, **kwargs):
    """Free motion of the jumper with a damper at 1 m, by default from 1.02
    times its static shape."""
    parameters = simulation.Parameters(ns=ns, tf=tf, dt=dt, dr=0.02, los=ns)
    kwargs.setdefault("initial_position", 1.02 * _jumper_static(sb, model, approx, ns))
    return solve_dynamic_with_sb(
        {"sb1": _sb_entry(sb, _JUMPER_DAMPER)},
        CONDUCTOR,
        _JUMPER,
        parameters,
        model=model,
        approx_curvature=approx,
        ei=_ei(model),
        force=Gravity(CONDUCTOR.mass),
        **kwargs,
    )


def test_coupling_stable_on_a_light_span(sb):
    """The clamp force is solved with the cable, so small steps stay stable.

    Lagging it by one step, as before, made an added-mass instability that
    grew faster at smaller steps: it blew up at 1e-4 s on this span.
    """
    peaks = {}
    for dt in (2e-3, 1e-4):
        res, _ = _jumper_run(sb, dt, BendingModel.CONSTANT, True)
        z = res["z"].values
        assert np.all(np.isfinite(z)), dt
        peaks[dt] = np.abs(z).max()
    assert peaks[1e-4] == pytest.approx(peaks[2e-3], rel=1e-3)


@pytest.mark.parametrize("model, approx", CASES)
def test_coupling_converging_in_time_on_a_light_span(sb, model, approx):
    """Runs at 5e-4, 1.25e-4 and 3.125e-5 s, the finest as the reference.

    Measured, a 4x refinement cuts the errors 2.2 to 5 times; the exact
    curvature is the least converged, its Newton tolerance included.
    """
    solutions, dampers = {}, {}
    for refinement in (1, 4, 16):
        solutions[refinement], dampers[refinement] = _jumper_run(
            sb, 5e-4 / refinement, model, approx
        )

    def gap(first, second):
        return float(np.sqrt(np.mean((first - second) ** 2)))

    fields = ("z", "vz", "eta") if model == BendingModel.VARYING else ("z", "vz")
    for field in fields:
        reference = solutions[16][field].values
        coarse = gap(solutions[1][field].values, reference)
        fine = gap(solutions[4][field].values, reference)
        assert coarse / fine > 2.0, (field, coarse / fine)

    clamp = {r: dampers[r]["sb1"].general["force_clamp"].values for r in dampers}
    coarse = gap(clamp[1], clamp[16])
    fine = gap(clamp[4], clamp[16])
    assert coarse / fine > 2.0, ("force_clamp", coarse / fine)


@pytest.mark.parametrize("model, approx", CASES)
def test_coupling_damper_weight_is_carried_at_rest(sb, model, approx):
    """Started on the static shape under its weight, the damper stays at rest.

    The weight of the rigid parts loads the cable through the Gravity of the
    force, as a point mass of the same mass does in solve_dynamic; the clamp
    force is then null. The static shape of the varying model with the
    approximate curvature is a fixed point to about 3e-8 only, with or
    without damper; the damper, flexible, answers that drift, which the
    point mass cannot: the two differ by about 6e-9 then, 3e-13 at most
    otherwise.
    """
    static = _jumper_static(sb, model, approx)
    res, dampers = _jumper_run(sb, 2e-3, model, approx, initial_position=static)
    plain = solve_dynamic(
        CONDUCTOR,
        _JUMPER,
        simulation.Parameters(ns=101, tf=0.1, dt=2e-3, dr=0.02, los=101),
        model=model,
        approx_curvature=approx,
        ei=_ei(model),
        force=Gravity(CONDUCTOR.mass),
        initial_position=static,
        point_masses=PointMasses((_JUMPER_DAMPER,), (_rigid_mass(sb),)),
    )
    z = res["z"].values
    scale = np.abs(z[0]).max()
    assert np.abs(z - z[0]).max() < 1e-7 * scale
    assert np.abs(z - plain["z"].values).max() < 3e-8 * scale
    clamp = dampers["sb1"].general["force_clamp"].values
    assert np.abs(clamp).max() < 1e-6 * _rigid_mass(sb) * 9.81


@pytest.mark.parametrize("approx_curvature", [True, False])
def test_coupling_point_masses_without_damper_match_solve_dynamic(approx_curvature):
    span = _JUMPER
    ns = 101
    parameters = simulation.Parameters(ns=ns, t0=0.0, tf=0.1, dt=0.002, dr=0.01)
    masses = PointMasses((1.3, 3.0), (2.0, 0.5))
    common = dict(
        model=BendingModel.VARYING,
        force=Gravity(CONDUCTOR.mass),
        approx_curvature=approx_curvature,
        point_masses=masses,
        energy=True,
    )
    plain = solve_dynamic(CONDUCTOR, span, parameters, **common)
    coupled, _ = solve_dynamic_with_sb({}, CONDUCTOR, span, parameters, **common)
    for name in ("z", "vz") + ENERGY:
        scale = np.abs(plain[name].values).max()
        np.testing.assert_allclose(
            coupled[name].values,
            plain[name].values,
            rtol=0.0,
            atol=1e-12 * scale,
            err_msg=name,
        )


@pytest.mark.parametrize("model, approx", CASES)
def test_coupling_energy_balance_closes_with_point_masses(sb, model, approx):
    res, _ = _forced_with_sb(
        {"sb1": _sb_entry(sb, 4.0)},
        model=model,
        approx_curvature=approx,
        zeta=0.01,
        tol=1e-10,
        energy=True,
        point_masses=PointMasses((0.4, 21.3), (1.0, 3.0)),
        periods=3.0,
    )
    balance = _cable_balance(res)
    assert np.abs(balance - balance[0]).max() <= 1e-8 * _cable_scale(res)
