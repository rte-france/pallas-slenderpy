from __future__ import annotations

from typing import Optional

import numpy as np
import scipy as sp
from scipy.linalg import lapack

import slenderpy.beam.bending as bending
import slenderpy.beam.curvature as curvature
import slenderpy.fd_utils as fdu
from slenderpy import _progress_bar as spb
from slenderpy import simulation
from slenderpy._constant import _GRAVITY
from slenderpy.beam import _energy
from slenderpy.beam.bending import BendingModel
from slenderpy.beam.dynamic import newmark_parameters
from slenderpy.beam.static import shape
from slenderpy.components import Conductor, PointMasses, Span
from slenderpy.force.core import gravity_factor
from slenderpy.stockbridge.core.stockbridge import Result

# smallest newton relaxation factor tried before declaring the step useless
_MIN_RELAXATION = 1.0e-06


def solve_dynamic_with_sb(
    stockbridges_dict: dict,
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
    point_masses: PointMasses | None = None,
    zeta: Optional[float] = 0,
    tol: float = 1.0e-06,
    max_iter: int = 64,
    energy: bool = False,
    alpha_m: float = 0.1,
    alpha_f: float = 0.37,
) -> tuple[simulation.Results, dict[str, Result]]:
    """Solver for the dynamic coupling of a beam with stockbridge dampers.

    Each damper is attached at its position, spread on the two nodes around
    it as [](`~slenderpy.components.PointMasses`) are, and is driven by the
    vertical acceleration of the cable read on the same two nodes. The
    damper step is affine in the clamp acceleration at the end of the step
    (the damper model lags its own nonlinearity), so its clamp force is
    ``c0 + c1 * acceleration``: the beam step carries the ``c1`` term on its
    left-hand side, and the beam and dampers are solved together, with no
    lag. The weight of the dampers loads the cable when ``force`` holds a
    [](`~slenderpy.force.core.Gravity`), as point masses do. The clamp
    rotation is not coupled: its acceleration is set to zero and the clamp
    moment is not applied to the cable.

    Parameters
    ----------
    stockbridges_dict : dict
        One entry per damper, keyed by its name. Each value is a dictionary
        with the keys ``"stockbridge"`` (the
        [](`~slenderpy.stockbridge.core.stockbridge.Stockbridge`)),
        ``"position"`` (its distance from support 1, m, strictly inside the
        span), ``"initial condition
        right"`` and ``"initial condition left"`` (the initial states of its two
        masses).
    conductor : Conductor
        Conductor properties, as for
        [](`~slenderpy.beam.dynamic.solve_dynamic`).
    span : Span
        Span geometry and loading; ``boundary_conditions`` must be set.
    parameters : simulation.Parameters
        Simulation parameters (space discretisation, time stepping, outputs).
    model : BendingModel, optional
        ``CONSTANT`` or ``VARYING``. Default ``CONSTANT``.
    ei : float or None, optional
        Constant model only: overrides ``conductor.ei_max``.
    force : callable, optional
        ``force(x, t, y, z, vy, vz) -> (fy, fz)``, the interface of
        [](`slenderpy.force.core`), as for
        [](`~slenderpy.beam.dynamic.solve_dynamic`): the beam is
        planar, it is called with ``y = vy = 0`` and only ``fz`` (N/m, may be
        a scalar) is used. Default a null force.
    approx_curvature : bool, optional
        ``True`` (default) for the approximate curvature, ``False`` for the
        exact one.
    initial_position : numpy.ndarray, optional
        Initial vertical position of the beam nodes. Default the static shape
        under ``force`` at ``t0``. Its ghost nodes are set by the boundary
        relations, as for [](`~slenderpy.beam.dynamic.solve_dynamic`).
    initial_velocity : numpy.ndarray, optional
        Initial vertical velocity of the beam nodes. Default at rest.
    initial_bending_moment : numpy.ndarray, optional
        Initial bending moment, for the varying model. Default the static law
        at the initial curvature.
    point_masses : PointMasses, optional
        Other masses attached to the beam, as for
        [](`~slenderpy.beam.dynamic.solve_dynamic`). Default None.
    zeta : float, optional
        Damping ratio. Default 0.
    tol : float, optional
        Newton convergence threshold, relative to the largest term of the step
        residual. Default 1e-06.
    max_iter : int, optional
        Maximum number of Newton iterations per step. Default 64.
    energy : bool, optional
        If True, adds the energy balance of the cable to the results, as for
        [](`~slenderpy.beam.dynamic.solve_dynamic`). Only the cable is
        accounted for: the energies stored in the stockbridge dampers are
        not computed. Their weight is in ``external_work``; the work of
        their clamp forces on the cable is kept apart, in
        ``stockbridge_work`` (J, negative when the dampers take energy from
        the cable), so that

            kinetic_energy + tension_energy + bending_energy + damping_work
                + hysteresis_work + curvature_work + numerical_work
                - external_work - boundary_work - stockbridge_work

        stays constant. Default False.
    alpha_m : float, optional
        Weight of the inertia at the start of the step in the generalized-alpha
        scheme, as for [](`~slenderpy.beam.dynamic.solve_dynamic`). Default 0.1.
    alpha_f : float, optional
        Weight of the forces at the start of the step. Default 0.37.

    Returns
    -------
    tuple[simulation.Results, dict[str, Result]]
        The beam results, with the variables of
        [](`~slenderpy.beam.dynamic.solve_dynamic`) (``z``, ``vz``,
        ``curvature``, ``moment``, ``eta``, ``n_iter``, plus the energy terms
        when ``energy`` is True), and a dictionary of Result objects for each
        stockbridge damper.
    """
    model = BendingModel(model)

    if span.boundary_conditions is None:
        raise ValueError("span.boundary_conditions is required for a beam solve")
    if span.boundary_conditions.order != 4:
        raise ValueError("a beam solve needs order-4 boundary conditions")
    for key, value in stockbridges_dict.items():
        if not 0.0 < value["position"] < span.length:
            raise ValueError(
                f"stockbridge {key} at {value['position']} m is not inside the "
                f"span ]0, {span.length}["
            )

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

    # each damper is spread on the two nodes around its position, as a point
    # mass: spread[k] is the load per unit length of a unit force of damper k
    # (1/m) and shares[k], its transpose, the weights reading its clamp
    # acceleration on the nodes
    positions = [value["position"] for value in stockbridges_dict.values()]
    spread = np.array(
        [PointMasses((position,), (1.0,)).lineic(x) for position in positions]
    ).reshape(len(positions), ns)
    cell = np.full(ns, ds)
    cell[[0, -1]] = 0.5 * ds
    shares = spread * cell
    # rigid mass of each damper (clamp and both masses): its weight loads the
    # beam with the point masses; its inertia is in the clamp force
    rigid = np.array(
        [
            value["stockbridge"].clamp.mass
            + value["stockbridge"].mass_right.mass
            + value["stockbridge"].mass_left.mass
            for value in stockbridges_dict.values()
        ]
    )
    weight_lineic = rigid @ spread
    mass = np.full(ns, conductor.mass)
    if point_masses is not None:
        point_lineic = point_masses.lineic(x)
        mass = mass + point_lineic
        weight_lineic = weight_lineic + point_lineic
    point_weight = -_GRAVITY * gravity_factor(force) * weight_lineic
    # mass per unit length on the extended grid; the ghost rows carry the
    # boundary conditions
    mass = np.pad(mass, 1, mode="edge")

    # generalized-alpha weights, as in beam.dynamic.solve_dynamic: y(n+1) =
    # y_base + dy_dv * v(n+1), and the step equation, multiplied by gamma*dt,
    # weights the forces at n+1 by weight_new and the forces at n by weight_old
    gamma, beta = newmark_parameters(alpha_m, alpha_f)
    dy_dv = beta * dt / gamma
    weight_new = gamma * dt * (1.0 - alpha_f)
    weight_old = gamma * dt * alpha_f
    bc = span.boundary_conditions
    order = bc.order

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
    # LU fill-in, as in beam.dynamic.solve_dynamic
    band = fdu.BANDWIDTH
    lapack_storage = np.zeros((band + jacobian_base.shape[0], ne))

    # the clamp force of damper k at the end of a step is c0 + c1 * its clamp
    # acceleration, and the acceleration is (v - v_star) / (gamma * dt): the
    # step carries (1 - alpha_f) * c1 * load_rows[k] * (read_rows[k] @ v) on
    # its left-hand side, a rank-one term per damper. load_rows[k] is the
    # load of a unit clamp force on the solved rows, read_rows[k] reads the
    # clamp acceleration on the extended grid
    n_sb = len(positions)
    load_rows = np.array(
        [fdu.clean_rhs(order, np.pad(row, 1)) for row in spread]
    ).reshape(n_sb, ne)
    read_rows = np.pad(shares, ((0, 0), (1, 1)))
    # the linear path updates the factorisation of A (Woodbury) with A^-1 of
    # the load rows, the newton path adds the band of each rank-one term
    solved_loads = lu.solve(np.asfortranarray(load_rows.T)).reshape(ne, n_sb)
    coupling_bands = [
        fdu.banded(
            sp.sparse.csr_matrix(load[:, None]) @ sp.sparse.csr_matrix(read[None, :])
        )
        for load, read in zip(load_rows, read_rows)
    ]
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
        fz = force(x, t, zeros, z[1:-1], zeros, vz[1:-1])[1]
        return np.pad(zeros + fz + point_weight, 1)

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
    lot = parameters.time_vector_output().tolist()
    lov_dims = [2, 2, 2, 2, 2, 1]
    balance = None
    # cumulated work of the stockbridge clamp forces on the cable (J)
    stockbridge_work = 0.0
    if energy:
        lov += list(_energy.NAMES) + ["stockbridge_work"]
        lov_dims += [1] * (len(_energy.NAMES) + 1)
        # energy balance of the cable only, on the extended grid as in
        # beam.dynamic.solve_dynamic; the stockbridges are not included
        balance = _energy.EnergyBalance(
            mass, span.tension, damp, law, ds, dt, alpha_m, alpha_f
        )
        balance.start(y_old)
    res_cable = simulation.Results(
        lot=lot,
        lov=lov,
        lov_dims=lov_dims,
        los=parameters.los,
    )
    res_cable.start_timer()
    moment_old = law.dynamic_moment(chi_old, eta_old)
    res_cable.update(
        0,
        x / span.length,
        lov,
        [
            y_old[1:-1],
            v_old[1:-1],
            chi_old[1:-1],
            moment_old[1:-1],
            eta_old[1:-1],
            0,
        ]
        + (
            []
            if balance is None
            else balance.values(y_old, v_old, chi_old) + [stockbridge_work]
        ),
    )

    acc_clamp_old = [0 for _ in stockbridges_dict.values()]
    acc_ang_clamp_old = [0 for _ in stockbridges_dict.values()]

    # Initialize stockbridge state and result containers for each damper.
    u1_old = [
        value.get("initial condition right") for value in stockbridges_dict.values()
    ]
    u1_new = u1_old.copy()
    u2_old = [
        value.get("initial condition left") for value in stockbridges_dict.values()
    ]
    u2_new = u2_old.copy()
    sb_results_dict = {}
    for idx, key in enumerate(stockbridges_dict.keys()):
        sb = stockbridges_dict[key]["stockbridge"]
        sb_results_dict[key] = Result(sb, lot)
        sb_results_dict[key].update(
            0, u1_old[idx], u2_old[idx], acc_clamp_old[idx], acc_ang_clamp_old[idx]
        )

    old_curvature_derivative1 = [
        np.zeros(value.get("stockbridge").mass_right.nb_space_points)
        for value in stockbridges_dict.values()
    ]
    old_curvature_derivative2 = [
        np.zeros(value.get("stockbridge").mass_left.nb_space_points)
        for value in stockbridges_dict.values()
    ]
    # time loop
    pb = spb.generate(parameters.pp, parameters.nt, desc=__name__)
    t_old = parameters.t0
    converged = True
    # curvature increment of the previous step, for the lagged branch
    dchi_old = np.zeros(ne)
    # velocity of the step before, for the newton initial guess
    v_prev = v_old

    force_sb_old = np.zeros(ne)
    # initial acceleration, from the equation of motion on the solved rows; the
    # boundary rows prescribe the velocity, their acceleration starts at zero at
    # the supports. The ghosts take theirs from the relations, as the position
    # does: the newmark updates then keep the relations on the position, where a
    # ghost starting from zero would drift from the node it mirrors
    a_old = (
        fdu.clean_rhs(
            order,
            vertical_force(t_old, y_old, v_old)
            + force_sb_old
            - damping_matrix @ v_old
            - stiffness @ y_old
            - (D2 @ moment_old - ei_D4 @ y_old),
        )
        / mass
    )
    a_old = bc.extend(a_old[1:-1], ds, np.zeros(ne))
    # time iteration
    for step in range(parameters.nt):
        t_new = t_old + dt

        # damper step, affine in the clamp acceleration at the end of the
        # step: the states and clamp forces for an acceleration of 0 and 1
        u1_base, u1_slope, u2_base, u2_slope = [], [], [], []
        c0, c1 = np.zeros(n_sb), np.zeros(n_sb)
        for idx, key in enumerate(stockbridges_dict.keys()):
            sb = stockbridges_dict[key]["stockbridge"]
            states = []
            for mass_k, u_old, derivative in (
                (sb.mass_right, u1_old[idx], old_curvature_derivative1[idx]),
                (sb.mass_left, u2_old[idx], old_curvature_derivative2[idx]),
            ):
                matrix = mass_k.build_matrix_acceleration_imposed(derivative, dt)
                rhs_k = np.column_stack(
                    [
                        mass_k.build_rhs_acceleration_imposed(
                            u_old,
                            sb.clamp.half_length,
                            0.5 * (acc_clamp_old[idx] + acc),
                            0.5 * (acc_ang_clamp_old[idx] + 0.0),
                            dt,
                        )
                        for acc in (0.0, 1.0)
                    ]
                )
                solution = sp.sparse.linalg.spsolve(matrix.tocsc(), rhs_k)
                states.append((solution[:, 0], solution[:, 1] - solution[:, 0]))
            (base1, slope1), (base2, slope2) = states
            u1_base.append(base1)
            u1_slope.append(slope1)
            u2_base.append(base2)
            u2_slope.append(slope2)
            forces = [
                sb.clamp.compute_forces_at_clamp(
                    base1[4] + acc * slope1[4],
                    base2[4] + acc * slope2[4],
                    base1[5] + acc * slope1[5],
                    base2[5] + acc * slope2[5],
                    sb.mass_right.length_to_clamp,
                    sb.mass_left.length_to_clamp,
                    acc,
                    0.0,
                )[0]
                for acc in (0.0, 1.0)
            ]
            c0[idx], c1[idx] = forces[0], forces[1] - forces[0]
        coupling = (1.0 - alpha_f) * c1

        # the force is evaluated at the state of the previous step; the
        # clamp forces at the end of the step hold the part of c1 not on the
        # left-hand side
        v_star = v_old + dt * (1.0 - gamma) * a_old
        clamp_known = c0 - c1 * (read_rows @ v_star) / (gamma * dt)
        load_old = vertical_force(t_old, y_old, v_old) + force_sb_old
        load_new = vertical_force(t_new, y_old, v_old) - np.pad(clamp_known @ spread, 1)
        rhs_bc = boundary_rhs(t_new)
        # newmark predictors: v(n+1) = v_star + gamma*dt*a(n+1) and
        # y(n+1) = y_base + dy_dv * v(n+1)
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
            if n_sb:
                # (A + load_rows.T @ diag(coupling) @ read_rows) v = rhs
                small = np.eye(n_sb) + (read_rows @ solved_loads) * coupling
                v_new = v_new - solved_loads @ (
                    coupling * np.linalg.solve(small, read_rows @ v_new)
                )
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
                # step itself, as in beam.dynamic.solve_dynamic
                dchi = chi - chi_old
                eta = law.update_eta(eta_old, dchi, branch)
                remainder = D2 @ law.dynamic_moment(chi, eta) - ei_D4 @ y
                residual = (
                    A @ v
                    + load_rows.T @ (coupling * (read_rows @ v))
                    - rhs
                    + weight_old * remainder_old
                    + weight_new * remainder
                )
                return y, chi, dchi, eta, residual

            jacobian_step = jacobian_base + sum(
                weight * band_k for weight, band_k in zip(coupling, coupling_bands)
            )

            def newton(branch=None):
                """Newton on the step residual, on ``branch`` (default the law's own).

                It starts from the velocity extrapolated from the two previous
                steps, as in ``beam.dynamic.solve_dynamic``.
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
                        jacobian_step,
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

        # acceleration of the beam at the end of the step, from the newmark
        # update; its value at the clamps is passed back to the stockbridges
        a_new = (v_new - v_star) / (gamma * dt)
        acc_clamp_new = shares @ a_new[1:-1]
        acc_ang_clamp_new = 0 * acc_clamp_new

        clamp_forces = c0 + c1 * acc_clamp_new
        force_sb_new = np.pad(-(clamp_forces @ spread), 1)
        for idx, key in enumerate(stockbridges_dict.keys()):
            sb = stockbridges_dict[key]["stockbridge"]
            u1_new[idx] = u1_base[idx] + acc_clamp_new[idx] * u1_slope[idx]
            u2_new[idx] = u2_base[idx] + acc_clamp_new[idx] * u2_slope[idx]
            old_curvature_derivative1[idx] = (
                u1_new[idx][6 : 6 + sb.mass_right.nb_space_points]
                - u1_old[idx][6 : 6 + sb.mass_right.nb_space_points]
            )
            old_curvature_derivative2[idx] = (
                u2_new[idx][6 : 6 + sb.mass_left.nb_space_points]
                - u2_old[idx][6 : 6 + sb.mass_left.nb_space_points]
            )
            u1_old[idx] = np.array(u1_new[idx])
            u2_old[idx] = np.array(u2_new[idx])

        acc_clamp_old = acc_clamp_new

        moment_new = law.dynamic_moment(chi_new, eta_new)
        if balance is not None:
            # the clamp forces of the stockbridges are taken out of the loads
            # of the balance, so that external_work holds the other forces
            # only. Their work is the one the scheme applies, the forces at
            # n+1 and n weighted by 1 - alpha_f and alpha_f, over the rows the
            # scheme solves: it is the external_work and the part of
            # numerical_work they would have carried, and the balance closes
            dy_solved = (y_new - y_old)[2:-2]
            sb_load = (1.0 - alpha_f) * force_sb_new + alpha_f * force_sb_old
            stockbridge_work += ds * np.sum(sb_load[2:-2] * dy_solved)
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
                load_old - force_sb_old,
                vertical_force(t_new, y_old, v_old),
            )
        force_sb_old = force_sb_new

        if (step + 1) % parameters.rr == 0:
            res_cable.update(
                (step + 1) // parameters.rr,
                x / span.length,
                lov,
                [
                    y_new[1:-1],
                    v_new[1:-1],
                    chi_new[1:-1],
                    moment_new[1:-1],
                    eta_new[1:-1],
                    n_iter,
                ]
                + (
                    []
                    if balance is None
                    else balance.values(y_new, v_new, chi_new) + [stockbridge_work]
                ),
            )
            pb.update(parameters.rr)

            for idx, key in enumerate(stockbridges_dict.keys()):
                sb = stockbridges_dict[key]["stockbridge"]
                sb_results_dict[key].update(
                    (step // parameters.rr) + 1,
                    u1_old[idx],
                    u2_old[idx],
                    acc_clamp_new[idx],
                    acc_ang_clamp_new[idx],
                )

        t_old = t_new
        moment_old = moment_new
        v_prev = v_old
        y_old, v_old, a_old = y_new, v_new, a_new
        chi_old, eta_old = chi_new, eta_new
        if not linear:
            dchi_old = dchi_new

    pb.close()
    res_cable.stop_timer()

    if converged:
        res_cable.set_state(
            {
                "z": y_old[1:-1],
                "vz": v_old[1:-1],
                "curvature": chi_old[1:-1],
                "moment": moment_old[1:-1],
                "eta": eta_old[1:-1],
            }
        )

    return res_cable, sb_results_dict
