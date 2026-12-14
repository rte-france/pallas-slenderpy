"""Dynamic (time-domain) response of a beam under a custom force.

Companion of [](`slenderpy.beam.static.shape`): same ``Conductor`` and
``Span`` inputs, the same bending law from
[](`slenderpy.beam.bending`) and the same curvature model from
[](`slenderpy.beam.curvature`), with one solver covering the four
(model, curvature) combinations. The banded-storage helpers the Newton tangent
is assembled with live in [](`slenderpy.fd_utils`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy as sp
from scipy.linalg import lapack

import slenderpy.beam.bending as bending
import slenderpy.beam.curvature as curvature
import slenderpy.fd_utils as fdu
import slenderpy.simulation as simulation
from slenderpy import _progress_bar as spb
from slenderpy.beam import _energy
from slenderpy.beam.bending import BendingModel
from slenderpy.beam.static import shape
from slenderpy.components import Conductor, Span

# smallest newton relaxation factor tried before declaring the step useless
_MIN_RELAXATION = 1.0e-06


def generalized_alpha(rho_inf: float) -> tuple[float, float]:
    """Weights of the generalized-alpha scheme for a given spectral radius.

    The pair of Chung and Hulbert (1993), which damps the resolved modes the
    least for the spectral radius ``rho_inf`` at infinite frequency.

    Parameters
    ----------
    rho_inf : float
        Spectral radius at infinite frequency, in [0, 1]. 1 is the
        trapezoidal rule (no numerical damping), 0 annihilates the highest
        frequencies in one step.

    Returns
    -------
    tuple[float, float]
        ``(alpha_m, alpha_f)``, the weights of the inertia and of the forces at
        the start of the step.
    """
    if not 0.0 <= rho_inf <= 1.0:
        raise ValueError(f"rho_inf must be in [0, 1], got {rho_inf}")
    return (2.0 * rho_inf - 1.0) / (rho_inf + 1.0), rho_inf / (rho_inf + 1.0)


def newmark_parameters(alpha_m: float, alpha_f: float) -> tuple[float, float]:
    """Newmark ``gamma`` and ``beta`` of a generalized-alpha scheme.

    The values that make the scheme second order and, for
    ``alpha_m <= alpha_f <= 1/2``, unconditionally stable on linear problems.

    Parameters
    ----------
    alpha_m : float
        Weight of the inertia at the start of the step.
    alpha_f : float
        Weight of the forces at the start of the step.

    Returns
    -------
    tuple[float, float]
        ``(gamma, beta)``.
    """
    if not alpha_m <= alpha_f <= 0.5:
        raise ValueError(
            f"the scheme needs alpha_m <= alpha_f <= 0.5, got {alpha_m} and {alpha_f}"
        )
    gamma = 0.5 - alpha_m + alpha_f
    return gamma, 0.25 * (gamma + 0.5) ** 2


class _AddedMassBalance(_energy.EnergyBalance):
    """``EnergyBalance`` with the added masses in the inertia.

    ``added`` is the added mass per unit length on the extended grid (kg/m),
    on top of the conductor mass of the base class.
    """

    def __init__(self, added: np.ndarray, *args) -> None:
        super().__init__(*args)
        self.added = added

    def _kinetic_energy(self, v: np.ndarray) -> float:
        extra = 0.5 * self.ds * np.sum(self.added[2:-2] * v[2:-2] ** 2)
        return super()._kinetic_energy(v) + extra

    def step(self, y_old, y_new, v_old, v_new, a_old, a_new, *args) -> None:
        super().step(y_old, y_new, v_old, v_new, a_old, a_new, *args)
        # inertia work of the added masses, with the weights of the scheme;
        # their kinetic energy increment is already in the base step, through
        # _kinetic_energy
        dy = (y_new - y_old)[2:-2]
        inertia = (1.0 - self.alpha_m) * a_new + self.alpha_m * a_old
        self.works["numerical_work"] += self.ds * np.sum(
            self.added[2:-2] * inertia[2:-2] * dy
        )


def solve_dynamic(
    conductor: Conductor,
    span: Span,
    parameters: simulation.Parameters,
    model: BendingModel = BendingModel.CONSTANT,
    ei: float | None = None,
    force: callable | None = None,
    approx_curvature: bool = True,
    initial_position: np.ndarray[float] | None = None,
    initial_velocity: np.ndarray[float] | None = None,
    initial_bending_moment: Optional[np.ndarray[float]] = None,
    added_mass: dict[float, float] | None = None,
    zeta: float = 0.0,
    tol: float = 1.0e-06,
    max_iter: int = 64,
    energy: bool = False,
    alpha_m: float = 0.1,
    alpha_f: float = 0.37,
) -> simulation.Results:
    """Dynamic solver for beam equations (either 1-2-3 or 1-2-3bis-4) :
    (1) mass*(d^2/dt^2)*y + 2*mass*w0*zeta*(d/dt)*y + (d^2/dx^2)*M - tension*(d^2/dx^2)*y = force
    (2) chi = curvature(y) -- can be either approximate, (d^2/dx^2)*y or exact

    (3) M = ei*chi if the bending moment model is constant

    (3bis) M = ei_min*chi + (ei_max-ei_min)*chi0*eta
    (4) chi0 * (d/dt)*eta = (d/dt)*chi - 1/2 * ((d/dt)*chi * abs(eta) + abs((d/dt)*chi) * eta)

    Time integration is the generalized-alpha scheme (Chung-Hulbert), solved
    for the velocity. With ``p = C @ v + K @ y + G`` the forces of the
    equation, the step enforces

        mass*((1 - alpha_m)*a(n+1) + alpha_m*a(n)) + (1 - alpha_f)*p(n+1) + alpha_f*p(n)
            = (1 - alpha_f)*f(n+1) + alpha_f*f(n)

    with the Newmark updates, ``gamma = 1/2 - alpha_m + alpha_f`` and
    ``beta = (1 - alpha_m + alpha_f)**2/4``,

        v(n+1) = v(n) + dt*((1 - gamma)*a(n) + gamma*a(n+1))
        y(n+1) = y(n) + dt*v(n) + dt**2*((1/2 - beta)*a(n) + beta*a(n+1))

    where ``K = ei_linear*D4 - tension*D2`` is the linear part of the equation,
    ``C = damp*I`` the damping and ``G = D2 @ M - ei_linear*D4 @ y`` the
    nonlinear remainder (hysteresis and, for the exact curvature, geometry).
    The split between ``K`` and ``G`` is purely algebraic: the step residual is
    independent of ``ei_linear``. Eliminating ``a(n+1)`` and ``y(n+1)`` leaves
    ``A @ v(n+1)`` with ``A = (1 - alpha_m)*mass*I + w*C + w*h*K + BC``,
    ``w = gamma*dt*(1 - alpha_f)`` and ``h = beta*dt/gamma`` the derivative of
    ``y(n+1)`` in ``v(n+1)``.

    ``alpha_m = alpha_f = 0`` is Crank-Nicolson (the trapezoidal rule), second
    order but undamped: its unresolved high-frequency modes ring from one step
    to the next, and with the hysteresis active they switch the Bouc-Wen
    branches and the solution stops converging in time. The default
    ``alpha_m = 0.1``, ``alpha_f = 0.37``, close to
    [](`~slenderpy.beam.dynamic.generalized_alpha`) at a spectral radius of
    0.58 at infinite frequency, damps them and stays second order: on a
    resolved mode it adds a damping ratio of about 1.5e-4 at 25 steps per
    period and 1.9e-5 at 50, 40 % less than the HHT scheme with
    ``alpha = -0.2`` (``alpha_m = 0``, ``alpha_f = 0.2``) used before. It is
    about the least damping that keeps a saturated jumper from chattering
    between Bouc-Wen branches at its reversals: a spectral radius of 2/3
    (``alpha_m = 0.2``, ``alpha_f = 0.4``) damps the modes at 2 to 10 steps per
    period too little, and the jumper solution turns chaotic. ``alpha_m = 0``
    gives the HHT-alpha scheme, with ``alpha_f`` the opposite of its
    ``alpha``. The ``eta`` of (4) is advanced with the curvature increment of
    the step, ``chi(n+1) - chi(n)``.

    ``G`` vanishes identically for a constant model with the approximate
    curvature. That case is linear, and since ``A`` does not depend on the state
    it is factorised once and each step costs a single triangular solve. The
    three other cases are solved with a Newton iteration on the step residual,
    stopped on ``max|residual| <= tol * scale`` with ``scale`` the largest term of
    that residual, using the tangent

        d(residual)/dv = A + w*h * (D2 @ diag(dM/dchi) @ dchi/dy - ei_linear*D4)

    where ``dM/dchi`` is ``ei`` for the constant model and, for the varying one,
    the tangent of (3bis)-(4) over the step -- ``ei_max`` on the stiff branch,
    down to ``ei_min`` once the hysteresis saturates. Iterating instead on a
    fixed ``A`` (Picard, as slenderpy does) does not converge here: with
    ``ei_linear = ei_min`` in ``A`` and a true tangent of ``ei_max``, the fixed
    point has a gain of ``ei_max/ei_min``, about 76 for an ASTER 570.

    Three deliberate differences with the slenderpy solvers:

    - the iteration is Newton on the exact tangent rather than a fixed-point
      iteration, for the reason above;
    - the curvature increment driving (4) is ``chi(n+1) - chi(n)``, in both
      curvature options; the rate at the end of the step times ``dt`` would
      put ``eta`` half a step ahead of the curvature, a numerical damping
      proportional to ``dt``;
    - a step whose Newton iteration does not converge within ``max_iter`` is
      re-solved once with the Bouc-Wen branch of every node lagged from the
      previous step, a smooth problem, then ``eta`` is recomputed on the law's
      own branch so it stays bounded by 1. This only happens at a few reversal
      steps, where Newton straddling the kink of the law can stall depending on
      round-off; the error there is first order. If the fallback fails too, the
      run stops: the snapshots already computed are kept, the remaining ones are
      left at nan and no final state is recorded. A non-finite state counts as a
      failure, so nan never passes for a converged step.

    Parameters
    ----------
    conductor : Conductor
        Conductor properties. ``mass`` and the bending-stiffness fields required
        by ``model`` must be set.
    span : Span
        Span geometry and loading; ``boundary_conditions`` must be set, of
        order 4. For the varying model the critical curvature is
        ``beta_flexion * tension``. ``span.sld`` is ignored: the end heights
        are the boundary-condition values.
    parameters : simulation.Parameters
        Simulation parameters. ``ns`` sets the space discretisation, ``t0``,
        ``tf`` and the derived ``nt`` the time stepping, ``nr``/``rr`` the output
        rate, ``los`` the positions of interest and ``pp`` the progress bar. The
        solve itself always runs on the ``ns`` nodes; ``los`` only selects what
        is stored, by interpolation of the nodal fields, so a field read back
        from the result is a linear interpolation and no longer satisfies (2) to
        (4) exactly unless its position falls on a node. ``los`` may hold the
        supports 0 and 1, which are nodes.
    model : BendingModel, optional
        ``CONSTANT`` or ``VARYING``; accepts the enum member or its string value.
        Default ``CONSTANT``.
    ei : float or None, optional
        Constant model only: overrides the constant bending stiffness. When
        ``None`` (default), ``conductor.ei_max`` is used.
    force : callable, optional
        ``force(x, t, y, z, vy, vz) -> (fy, fz)``, the interface of
        [](`slenderpy.force.core`), e.g.
        ``Gravity(conductor.mass) + PointExcitation(...)``. The beam is
        planar: it is called with ``y = vy = 0`` and only ``fz`` (N/m, may be
        a scalar) is used. Default a null force. It is evaluated at the state
        of the previous step, so a state-dependent force is lagged by one
        step.
    approx_curvature : bool, optional
        ``True`` (default) uses the approximate curvature ``D2 @ y``; ``False``
        uses the exact geometric curvature.
    initial_position : np.ndarray, optional
        Initial position at the ``ns`` nodes. Default the static shape under
        ``force`` at ``t0``, from [](`~slenderpy.beam.static.shape.solve`) with
        the same model and curvature option. The solve runs on the extended
        grid of [](`slenderpy.boundary_condition`): the ghost nodes of the
        initial position are set by the boundary relations with their values
        ``d``, which therefore have to be the values at ``t0``.
    initial_velocity : np.ndarray, optional
        Initial velocity at the ``ns`` nodes. Default at rest. Its ghost nodes
        are set by the boundary relations with the values of
        ``dynamic_values`` at ``t0``, zero without them.
    initial_bending_moment : np.ndarray, optional
        Initial bending moment, used by the varying model to initialise the
        hysteresis variable. Default the static law at the initial curvature.
    added_mass : dict[float, float], optional
        Point masses on the beam: the keys are their positions (m, in
        ``[0, span.length]``), the values the masses (kg), spread on the two
        nearest nodes in proportion to the distance. Each node row stands for a
        length ``ds`` of beam, so a mass adds ``mass / ds`` to the mass per unit
        length of its nodes. They enter the inertia only, not the damping.
        Default None, no added mass.
    zeta : float, optional
        Damping ratio, by default 0. The damping coefficient is
        ``2*mass*(2*pi*f0)*zeta`` with ``f0`` the first taut-string frequency.
    tol : float, optional
        Convergence threshold on ``max|step residual|``, relative to the largest
        term of that residual. Default 1e-06.
    max_iter : int, optional
        Maximum number of Newton iterations per step, and per fallback
        solve. Default 64.
    energy : bool, optional
        If True, adds the energy balance of the solve to the results, see
        Returns. Default False.
    alpha_m : float, optional
        Weight of the inertia at the start of the step. Default 0.1.
    alpha_f : float, optional
        Weight of the forces at the start of the step. Default 0.37. The
        scheme needs ``alpha_m <= alpha_f <= 0.5``;
        [](`~slenderpy.beam.dynamic.generalized_alpha`) gives the pair for a
        spectral radius at infinite frequency.

    Returns
    -------
    simulation.Results
        Vertical position ``z``, vertical velocity ``vz``, ``curvature``,
        bending ``moment`` and hysteresis variable ``eta`` (zero for the
        constant model) at the positions of ``parameters.los``, and the
        per-step iteration count ``n_iter``; names follow the output contract
        of [](`slenderpy.simulation`). Snapshots after a failed step are
        left at nan. The final state, recorded with
        [](`~slenderpy.simulation.Results.set_state`), keeps the same five fields, under
        the same names, at full ``ns`` resolution.

        With ``energy=True``, nine scalars per output time are added (J):
        the state energies ``kinetic_energy``, ``tension_energy`` and
        ``bending_energy`` (of the linear part ``ei_linear * chi`` of the
        moment), and the works cumulated from ``t0``: ``external_work``
        (done by ``force``), ``damping_work`` (dissipated by ``zeta``),
        ``hysteresis_work`` (absorbed by the Bouc-Wen term, zero for the
        constant model), ``curvature_work`` (the part of the bending work
        the exact curvature does not store in ``bending_energy``, zero for
        the approximate curvature), ``numerical_work`` (dissipated by the
        time scheme, mostly in the unresolved modes) and ``boundary_work``
        (done on the beam by the supports). ``kinetic_energy +
        tension_energy + bending_energy + damping_work + hysteresis_work +
        curvature_work + numerical_work - external_work - boundary_work``
        is then constant up to the step
        residual, except on the fallback steps above, where the error is
        first order. They are computed on the nodes, whatever ``los``.
    """
    model = BendingModel(model)

    if span.boundary_conditions is None:
        raise ValueError("span.boundary_conditions is required for a beam solve")
    if span.boundary_conditions.order != 4:
        raise ValueError("a beam solve needs order-4 boundary conditions")

    law = bending.create(conductor, span, model, ei)

    # discretisation
    ns = parameters.ns
    ds = span.length / (ns - 1)
    dt = parameters.dt
    x = np.linspace(0.0, span.length, ns)
    # the scheme runs on the extended grid, a ghost node beyond each support
    # carrying the boundary conditions (see slenderpy.boundary_condition); the
    # span nodes are nodes 1 to ne - 2
    ne = ns + 2

    # scheme weights: y(n+1) = y_base + dy_dv * v(n+1), and the step equation,
    # multiplied by gamma*dt, weights the forces at n+1 by weight_new and the
    # forces at n by weight_old
    gamma, beta = newmark_parameters(alpha_m, alpha_f)
    dy_dv = beta * dt / gamma
    weight_new = gamma * dt * (1.0 - alpha_f)
    weight_old = gamma * dt * alpha_f
    bc = span.boundary_conditions
    order = bc.order

    # mass per unit length on the span nodes, with the added masses
    mass = np.full(ns, conductor.mass)
    if added_mass is not None:
        for position, value in added_mass.items():
            if value < 0.0:
                raise ValueError(f"added mass at {position} m is negative: {value} kg")
            if not 0.0 <= position <= span.length:
                raise ValueError(
                    f"added mass position {position} m is outside the span "
                    f"[0, {span.length}]"
                )
            id_real = position / ds
            id_low = min(int(np.floor(id_real)), ns - 2)
            dist = id_real - id_low
            mass[id_low] += (1 - dist) * value / ds
            mass[id_low + 1] += dist * value / ds
    # on the extended grid; the ghost rows carry the boundary conditions
    mass = np.pad(mass, 1, mode="edge")

    # operators; fourth_derivative already zeroes its border rows
    D2 = fdu.clean_matrix(order, fdu.second_derivative(ne, ds))
    D4 = fdu.fourth_derivative(ne, ds)
    BC, _ = bc.compute(ne, ds)
    identity = fdu.clean_matrix(order, sp.sparse.identity(ne))
    chi_operator = curvature.create(ne, ds, approx_curvature)

    # scheme matrices; A is state-independent, factorise it once
    f0 = 0.5 / span.length * np.sqrt(span.tension / conductor.mass)
    damp = 2.0 * conductor.mass * 2.0 * np.pi * f0 * zeta
    ei_D4 = law.ei_linear * D4
    stiffness = ei_D4 - span.tension * D2
    mass_matrix = fdu.clean_matrix(order, sp.sparse.diags(mass))
    damping_matrix = damp * identity
    damped_mass = (1.0 - alpha_m) * mass_matrix + weight_new * damping_matrix
    A = damped_mass + weight_new * dy_dv * stiffness + BC
    lu = sp.sparse.linalg.splu(sp.sparse.csc_matrix(A))

    # round-off floor of the step residual: A @ v and dt * K @ y cannot be
    # evaluated better than eps * ||operator|| * |state|, which grows like
    # EI / ds**4 on fine grids; the stiffest tangent of the law bounds K
    stiffest = max(law.ei_linear, float(np.max(law.tangent(np.zeros(1)))))
    stiff = stiffest * D4 - span.tension * D2
    step_norm = fdu.inf_norm(damped_mass + weight_new * dy_dv * stiff + BC)
    elastic_norm = dt * fdu.inf_norm(stiff)

    # newton tangent, assembled and solved in banded storage. Its constant part
    # and the left factor of its bending term never change; for the approximate
    # curvature the right factor is the constant D2 as well, so only the tangent
    # stiffness varies from one iteration to the next
    tangent_weight = weight_new * dy_dv
    jacobian_base = fdu.banded(A - tangent_weight * ei_D4)
    # lapack band storage, the BANDWIDTH first rows being the workspace of the
    # LU fill-in; the call solve_banded makes, without its allocations
    band = fdu.BANDWIDTH
    lapack_storage = np.zeros((band + jacobian_base.shape[0], ne))
    left_rows = fdu.tridiagonal(D2)
    if approx_curvature:
        constant_rows = fdu.tridiagonal(chi_operator.jacobian(np.zeros(ne)))

        def right_rows(y):
            return constant_rows

    else:

        def right_rows(y):
            return fdu.tridiagonal(chi_operator.jacobian(y))

    # the remainder G is identically zero for a law with no hysteresis
    # taken with the approximate curvature: that case is linear
    linear = not law.hysteretic and approx_curvature

    if force is None:

        def force(x, t, y, z, vy, vz):
            return 0.0, 0.0

    # the beam is planar: y and vy are zero, only fz is used. It is evaluated
    # on the span nodes, the ghost nodes carry none
    zeros = np.zeros(ns)

    def vertical_force(t, z, vz):
        return np.pad(zeros + force(x, t, zeros, z[1:-1], zeros, vz[1:-1])[1], 1)

    def boundary_rhs(t):
        """Right-hand side of the boundary rows, on the velocity."""
        return np.zeros(ne) if bc.dynamic_values is None else bc.update_rhs(ne, x, t)

    # initial state
    if initial_velocity is None:
        initial_velocity = np.zeros(ns)
    if initial_position is None:
        initial_position = shape.solve(
            conductor,
            span,
            vertical_force(parameters.t0, np.zeros(ne), np.zeros(ne))[1:-1],
            ns,
            model=model,
            ei=ei,
            approx_curvature=approx_curvature,
            tol=tol,
            max_iter=max_iter,
        )

    y_old = np.asarray(initial_position, dtype=float)
    v_old = np.asarray(initial_velocity, dtype=float)
    if y_old.shape != (ns,) or v_old.shape != (ns,):
        raise ValueError(f"initial position and velocity must have length {ns}")
    y_old = bc.extend(y_old, ds)
    v_old = bc.extend(v_old, ds, boundary_rhs(parameters.t0))

    chi_old = chi_operator.value(y_old)
    if initial_bending_moment is None:
        initial_bending_moment = law.moment(chi_old)
    else:
        # the ghost values only set an eta that nothing reads
        initial_bending_moment = np.pad(initial_bending_moment, 1, mode="edge")
    eta_old = law.initial_eta(initial_bending_moment, chi_old)

    # output
    lov = ["z", "vz", "curvature", "moment", "eta", "n_iter"]
    lov_dims = [2, 2, 2, 2, 2, 1]
    balance = None
    if energy:
        lov += list(_energy.NAMES)
        lov_dims += [1] * len(_energy.NAMES)
        balance = _AddedMassBalance(
            mass - conductor.mass,
            conductor.mass,
            span.tension,
            damp,
            law,
            ds,
            dt,
            alpha_m,
            alpha_f,
        )
        balance.start(y_old)
    res = simulation.Results(
        lot=parameters.time_vector_output().tolist(),
        lov=lov,
        lov_dims=lov_dims,
        los=parameters.los,
    )
    res.start_timer()
    moment_old = law.dynamic_moment(chi_old, eta_old)
    res.update(
        0,
        x / span.length,
        lov,
        [field[1:-1] for field in (y_old, v_old, chi_old, moment_old, eta_old)]
        + [0]
        + ([] if balance is None else balance.values(y_old, v_old, chi_old)),
    )

    # time loop
    pb = spb.generate(parameters.pp, parameters.nt, desc=__name__)
    t_old = parameters.t0
    converged = True
    # curvature increment of the previous step, for the lagged branch
    dchi_old = np.zeros(ne)
    # velocity of the step before, for the newton initial guess
    v_prev = v_old
    # initial acceleration, from the equation of motion on the solved rows; the
    # boundary rows prescribe the velocity, their acceleration starts at zero at
    # the supports. The ghosts take theirs from the relations, as the position
    # does: the newmark updates then keep the relations on the position, where a
    # ghost starting from zero would drift from the node it mirrors
    load_old = vertical_force(t_old, y_old, v_old)
    a_old = (
        fdu.clean_rhs(
            order,
            load_old
            - damping_matrix @ v_old
            - stiffness @ y_old
            - (D2 @ moment_old - ei_D4 @ y_old),
        )
        / mass
    )
    a_old = bc.extend(a_old[1:-1], ds, np.zeros(ne))

    for step in range(parameters.nt):
        t_new = t_old + dt
        # the force is evaluated at the state of the previous step
        load_old = vertical_force(t_old, y_old, v_old)
        load_new = vertical_force(t_new, y_old, v_old)
        rhs_bc = boundary_rhs(t_new)
        # newmark predictors: v(n+1) = v_star + gamma*dt*a(n+1) and
        # y(n+1) = y_base + dy_dv * v(n+1)
        v_star = v_old + dt * (1.0 - gamma) * a_old
        y_base = y_old + dt * v_old + dt**2 * (0.5 - beta) * a_old - dy_dv * v_star
        inertia = mass_matrix @ (
            (1.0 - alpha_m) * v_star - gamma * dt * alpha_m * a_old
        )
        elastic = stiffness @ (
            weight_new * y_base + weight_old * y_old
        ) + weight_old * (damping_matrix @ v_old)
        external = fdu.clean_rhs(order, weight_new * load_new + weight_old * load_old)
        rhs = inertia - elastic + external + rhs_bc
        threshold = max(
            tol * fdu.residual_scale((inertia, elastic, external, rhs_bc)),
            fdu.round_off_floor([(step_norm, v_old), (elastic_norm, y_old)]),
        )

        if linear:
            v_new = lu.solve(rhs)
            y_new = y_base + dy_dv * v_new
            chi_new = chi_operator.value(y_new)
            eta_new = eta_old
            n_iter = 1
        else:
            remainder_old = D2 @ moment_old - ei_D4 @ y_old

            def step_state(v, branch=None):
                """State and step residual reached by a candidate velocity.

                The law is evaluated on ``branch``, or on its own branch when
                ``branch`` is None.
                """
                y = y_base + dy_dv * v
                chi = chi_operator.value(y)
                # the hysteresis is driven by the curvature increment of the
                # step itself: driven by the curvature rate at the end of the
                # step instead, eta would run half a step ahead of the
                # curvature, a numerical damping proportional to dt
                dchi = chi - chi_old
                eta = law.update_eta(eta_old, dchi, branch)
                remainder = D2 @ law.dynamic_moment(chi, eta) - ei_D4 @ y
                residual = (
                    A @ v - rhs + weight_old * remainder_old + weight_new * remainder
                )
                return y, chi, dchi, eta, residual

            def newton(branch=None):
                """Newton on the step residual, on ``branch`` (default the law's own).

                It starts from the velocity extrapolated from the two previous
                steps, which halves the backtracking compared with ``v_old``.
                """
                v = 2.0 * v_old - v_prev
                state = step_state(v, branch)
                error = np.abs(state[-1]).max()
                n_iter = 0
                while n_iter < max_iter and error > threshold:
                    y, _, dchi, eta, step_residual = state
                    # tangent bending stiffness of the law over the step. The
                    # moment reaches the velocity through the curvature and
                    # through eta, whose increment is the curvature increment:
                    # both carry dy_dv, so dynamic_tangent applies as is
                    tangent = law.dynamic_tangent(eta, dchi, branch)

                    np.add(
                        jacobian_base,
                        tangent_weight
                        * fdu.product_band(left_rows, right_rows(y), tangent),
                        out=lapack_storage[band:],
                    )
                    *_, increment, info = lapack.dgbsv(
                        band, band, lapack_storage, -step_residual, overwrite_ab=True
                    )
                    if info != 0:
                        break

                    # backtrack while the increment increases the residual,
                    # because the full newton step can overshoot where the
                    # bouc-wen law is not differentiable, at a sign change of
                    # dchi or eta. Such a sign change also needs a step that
                    # momentarily increases the residual, so a failed backtrack
                    # takes the full step instead of giving up: only max_iter
                    # ends the iteration.
                    relaxation = 1.0
                    trial = step_state(v + increment, branch)
                    while (
                        np.abs(trial[-1]).max() >= error
                        and relaxation > _MIN_RELAXATION
                    ):
                        relaxation *= 0.5
                        trial = step_state(v + relaxation * increment, branch)

                    if np.abs(trial[-1]).max() >= error:
                        relaxation = 1.0
                        trial = step_state(v + increment, branch)

                    v = v + relaxation * increment
                    state = trial
                    error = np.abs(state[-1]).max()
                    n_iter += 1
                return v, state, error, n_iter

            v_new, state, error, n_iter = newton()
            if not (error <= threshold and np.all(np.isfinite(state[0]))):
                # fallback. The law is kinked where a node changes branch (a
                # reversal of dchi, a zero of eta), its tangent jumping by up
                # to ei_max/ei_min, and newton straddling such a kink can
                # stall: round-off decides whether it gets through. The step
                # is then re-solved with the branch lagged from the previous
                # step, a smooth problem, and eta is recomputed on the law's
                # own branch from the converged curvature increment, which
                # keeps it bounded by 1. The error is first order, on these
                # steps only
                v_lag, state_lag, error_lag, n_lag = newton(
                    law.branch(eta_old, dchi_old)
                )
                n_iter += n_lag
                if error_lag <= threshold and np.all(np.isfinite(state_lag[0])):
                    y, chi, dchi, _, step_residual = state_lag
                    state = (y, chi, dchi, law.update_eta(eta_old, dchi), step_residual)
                    v_new, error = v_lag, error_lag
            y_new, chi_new, dchi_new, eta_new, step_residual = state

            if not (error <= threshold and np.all(np.isfinite(y_new))):
                print(
                    f"dynamic solve did not converge at step {step + 1}"
                    f"/{parameters.nt} (t = {t_new:.6g} s): max|residual| = "
                    f"{error:.3e} for a target of {threshold:.3e}"
                )
                converged = False
                break

        moment_new = law.dynamic_moment(chi_new, eta_new)
        a_new = (v_new - v_star) / (gamma * dt)
        if balance is not None:
            balance.step(
                y_old,
                y_new,
                v_old,
                v_new,
                a_old,
                a_new,
                chi_old,
                chi_new,
                moment_old,
                moment_new,
                eta_old,
                eta_new,
                load_old,
                load_new,
            )

        if (step + 1) % parameters.rr == 0:
            res.update(
                (step + 1) // parameters.rr,
                x / span.length,
                lov,
                [field[1:-1] for field in (y_new, v_new, chi_new, moment_new, eta_new)]
                + [n_iter]
                + ([] if balance is None else balance.values(y_new, v_new, chi_new)),
            )
            pb.update(parameters.rr)

        t_old = t_new
        moment_old = moment_new
        v_prev = v_old
        y_old, v_old, a_old = y_new, v_new, a_new
        chi_old, eta_old = chi_new, eta_new
        if not linear:
            dchi_old = dchi_new

    pb.close()
    res.stop_timer()

    if converged:
        res.set_state(
            {
                "z": y_old[1:-1],
                "vz": v_old[1:-1],
                "curvature": chi_old[1:-1],
                "moment": law.dynamic_moment(chi_old, eta_old)[1:-1],
                "eta": eta_old[1:-1],
            }
        )

    return res
