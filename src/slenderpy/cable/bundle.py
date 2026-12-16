"""Static and dynamic response of a bundle: cables coupled by spacers.

Each sub-conductor follows the equations of [](`slenderpy.cable.dynamic`)
around its own catenary, here in dimensional form, per unit arc length ``s``::

    m u_tt + c u_t = (H + EA e) u_ss + EA e m g / H + f      (normal)
    m u_tt + c u_t = (H + EA e) u_ss + f                     (binormal)

with ``H`` the tension, ``m`` the mass per unit length, point masses included,
and ``e`` the uniform dynamic strain. The spacers of
[](`slenderpy.components`) add linear spring and dashpot forces between the
sub-conductors. Let ``P`` be the linear interpolation of the displacement at a
clamp from the two nodes around it. An edge between ``i`` and ``j`` holds one
relative displacement per direction, the mean over the two clamps of ``P u_i -
P u_j``, and one relative slope, its difference between the two clamps over the
width. Its forces are applied through the transpose of the same weights: the
clamps need not be on nodes, the actions on the two sub-conductors are opposite,
and the springs and the dashpots do exactly the work of their energy.

All the sub-conductors are solved together, with the energy-conserving scheme
of ``implicit_strain=True`` in [](`~slenderpy.cable.dynamic.solve`):
Crank-Nicolson, with the strain averaged over the step, solved by Newton. The
tangent is one tridiagonal matrix per sub-conductor plus a low-rank term, the
spacers and the dependence of the strains on the state, solved with the Woodbury
formula. The spacers are implicit, however stiff.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import lapack

import slenderpy.fd_utils as fdu
import slenderpy.simulation as simulation
from slenderpy import _progress_bar as spb
from slenderpy._constant import _GRAVITY
from slenderpy.cable._model import (
    _geometry,
    _operators,
    _project,
    _strain,
    _stretching,
    _to_global,
    _to_local,
)
from slenderpy.cable.dynamic import _END_TOLERANCE, _holds_gravity
from slenderpy.cable.static import shape
from slenderpy.components import Bundle, PointMasses


def equilibrium(bundle: Bundle, ns: int) -> np.ndarray:
    """Global position of the nodes of the sub-conductors hung without spacers.

    Parameters
    ----------
    bundle : Bundle
        The bundle; its spacers are not used.
    ns : int
        Number of nodes of each sub-conductor, evenly spaced along it.

    Returns
    -------
    numpy.ndarray
        Position (m), shape ``(n_conductors, 3, ns)``: the catenary of each
        span, shifted by its offset. Add a perturbation to it to build the
        ``initial_position`` of [](`~slenderpy.cable.bundle.solve`).
    """
    return np.stack(
        [
            _geometry(bundle.conductor, span, ns).equilibrium() + _shift(offset)
            for span, offset in zip(bundle.spans, bundle.offsets)
        ]
    )


def _shift(offset):
    """Offset ``(y, z)`` as a ``(3, 1)`` global translation."""
    return np.array([[0.0], [offset[0]], [offset[1]]])


def _clamp_weights(x, position):
    """Linear interpolation at ``position`` from the interior nodes of ``x``."""
    weights = np.zeros(x.size)
    low = int(np.searchsorted(x, position, side="right")) - 1
    share = (position - x[low]) / (x[low + 1] - x[low])
    weights[low], weights[low + 1] = 1.0 - share, share
    # the supports do not move
    return weights[1:-1]


class _Model:
    """Space-discrete equations of a bundle, in SI units.

    A state is an array of shape ``(2, n_conductors, ns - 2)``: normal and
    binormal components at the interior nodes. Forces are per unit arc length.
    """

    def __init__(self, bundle: Bundle, ns: int, zeta: float = 0.0) -> None:
        conductor, spans = bundle.conductor, bundle.spans
        self.bundle = bundle
        self.ns = ns
        self.geoms = [_geometry(conductor, span, ns) for span in spans]
        self.first, _ = _operators(ns)
        self.length = np.array([geom.length for geom in self.geoms])
        self.cell = (self.length / (ns - 1))[:, None]
        self.tension = np.array([span.tension for span in spans])
        self.axial = conductor.axial_stiffness
        self.vt2 = self.tension / (conductor.mass * _GRAVITY * self.length)
        # curvature of the catenary of each sub-conductor (1/m)
        self.kappa = (conductor.mass * _GRAVITY / self.tension)[:, None]
        # 2 zeta m w0, w0 being the first taut-string mode
        self.damping = (
            2.0 * zeta * np.pi / self.length * np.sqrt(self.tension * conductor.mass)
        )[:, None]

        point_mass = self._spacer_masses()
        self.mass = conductor.mass + point_mass[:, 1:-1]
        self.point_weight = -_GRAVITY * point_mass
        self._build_spacers()

    def _spacer_masses(self):
        """Mass per unit arc length of the spacers at all nodes (kg/m)."""
        total = np.zeros((len(self.geoms), self.ns))
        for spacer in self.bundle.spacers:
            half = 0.5 * spacer.width
            ends = (spacer.position - half, spacer.position + half)
            for edge in spacer.edges:
                points = PointMasses(ends, (0.25 * edge.mass,) * 2)
                for c in (edge.i, edge.j):
                    geom = self.geoms[c]
                    total[c] += points.lineic(geom.x, geom.s * geom.length)
        return total

    def _build_spacers(self):
        """Relative displacements and slopes the springs and dashpots act on.

        ``relative @ u.ravel()`` gives them, one per row, with their stiffness,
        damping and value at rest in ``stiffness``, ``dashpot`` and ``free``.
        """
        rows, stiffness, dashpot, free = [], [], [], []

        def add(component, edge, at_i, at_j, k, c, rest=0.0):
            if k == 0.0 and c == 0.0:
                return
            row = np.zeros((2, len(self.geoms), self.ns - 2))
            row[component, edge.i] = at_i
            row[component, edge.j] = -at_j
            rows.append(row.ravel())
            stiffness.append(k)
            dashpot.append(c)
            free.append(rest)

        for spacer in self.bundle.spacers:
            half = 0.5 * spacer.width
            left, right = (
                [_clamp_weights(geom.x, spacer.position + side) for geom in self.geoms]
                for side in (-half, half)
            )
            for edge in spacer.edges:
                i, j = edge.i, edge.j
                mean_i, mean_j = (0.5 * (left[c] + right[c]) for c in (i, j))
                rest_n, rest_b = self._rest(spacer, edge)
                add(0, edge, mean_i, mean_j, edge.k_n, edge.c_n, rest_n)
                add(1, edge, mean_i, mean_j, edge.k_b, edge.c_b, rest_b)
                if spacer.width > 0.0:
                    slope_i, slope_j = (
                        (right[c] - left[c]) / spacer.width for c in (i, j)
                    )
                    add(0, edge, slope_i, slope_j, edge.j_b, 0.0)
                    add(1, edge, slope_i, slope_j, edge.j_n, 0.0)

        size = 2 * len(self.geoms) * (self.ns - 2)
        self.relative = np.array(rows).reshape(len(rows), size)
        self.stiffness = np.array(stiffness)
        self.dashpot = np.array(dashpot)
        self.free = np.array(free)

    def _rest(self, spacer, edge):
        """Relative displacement ``u_i - u_j`` at which the springs are relaxed."""
        if edge.rest is None:
            return 0.0, 0.0
        ends = [(self.geoms[c], self.bundle.offsets[c]) for c in (edge.i, edge.j)]
        # positions hung without spacers, and normal of the mean triad
        (y_i, z_i), (y_j, z_j) = (
            (y, z + np.interp(spacer.position, geom.x, geom.z)) for geom, (y, z) in ends
        )
        normal_z = np.mean(
            [np.interp(spacer.position, geom.x, geom.en[2]) for geom, _ in ends]
        )
        gap_y = y_j - y_i - edge.rest[0]
        gap_z = z_j - z_i - edge.rest[1]
        # the binormal is -y
        return gap_z * normal_z, -gap_y

    # --- state -------------------------------------------------------------

    def pad(self, u):
        """State with its zero end values, shape ``(2, n_conductors, ns)``."""
        return np.pad(u, ((0, 0), (0, 0), (1, 1)))

    def strains(self, u):
        """Uniform dynamic strain of each sub-conductor."""
        scaled = self.pad(u) / self.length[:, None]
        return np.array(
            [
                _strain(scaled[0, c], scaled[1, c], geom, self.vt2[c])
                for c, geom in enumerate(self.geoms)
            ]
        )

    def to_local(self, position, velocity):
        """States of a global position and velocity, see ``_to_local``."""
        local = np.stack(
            [
                _to_local(
                    position[c] - _shift(self.bundle.offsets[c]),
                    None if velocity is None else velocity[c],
                    geom,
                )
                for c, geom in enumerate(self.geoms)
            ],
            axis=1,
        )[:, :, 1:-1]
        return local[:2], local[2:]

    def to_global(self, u, v):
        """Global position and velocity and dynamic tension of each conductor.

        Shapes ``(n_conductors, 3, ns)`` twice and ``(n_conductors, ns)``.
        """
        u, v = self.pad(u), self.pad(v)
        position, velocity, dtension = [], [], []
        for c, geom in enumerate(self.geoms):
            length = geom.length
            un, ub = u[:, c]
            ut, strain, _ = _stretching(
                un / length, ub / length, self.first, geom, self.vt2[c], half_node=True
            )
            shift = _shift(self.bundle.offsets[c])
            position.append(_to_global(ut * length, un, ub, geom) + shift)
            velocity.append(v[0, c] * geom.en + v[1, c] * geom.eb)
            dtension.append(self.axial * strain)
        return np.stack(position), np.stack(velocity), np.stack(dtension)

    def load(self, fy, fz):
        """Global force and weight of the spacers, projected on the triads."""
        shape_all = (len(self.geoms), self.ns)
        fy = np.broadcast_to(np.asarray(fy, dtype=float), shape_all)
        fz = np.broadcast_to(np.asarray(fz, dtype=float), shape_all)
        fz = fz + self.point_weight
        local = [_project(fy[c], fz[c], geom) for c, geom in enumerate(self.geoms)]
        return np.stack(local, axis=1)[:, :, 1:-1]

    # --- equations ---------------------------------------------------------

    def second(self, u):
        """Second derivative in arc length, the ends being pinned."""
        return np.diff(self.pad(u), n=2, axis=-1) / self.cell**2

    def wave(self, strains):
        """Total tension of each sub-conductor, ``H + EA e``."""
        return (self.tension + self.axial * strains)[:, None]

    def internal(self, u, v, strains):
        """Internal forces: transverse tension, axial stretch and spacers."""
        stretch = np.zeros_like(u)
        stretch[0] = self.axial * strains[:, None] * self.kappa
        pull = self.stiffness * (self.relative @ u.ravel() - self.free)
        pull += self.dashpot * (self.relative @ v.ravel())
        spacers = -(pull @ self.relative).reshape(u.shape) / self.cell
        return self.wave(strains) * self.second(u), stretch, spacers

    def increment(self, residual, u, strains, u_strain, diagonal, factor, springs):
        """Newton increment ``x`` of the unknown, ``tangent @ x = -residual``.

        The displacement in the internal forces moves by ``factor * x``, and
        the strain in them by ``factor * gradient(u_strain) . x``. ``diagonal``
        is the inertia and damping of the unknown, ``springs`` the stiffness
        of the spacer rows with respect to it.

        The tangent is ``T + left @ right.T``, ``T`` being tridiagonal for each
        component of each sub-conductor, solved with the Woodbury formula.
        """
        nc, n = len(self.geoms), self.ns - 2
        size = 2 * nc * n
        curvature = self.second(u)
        curvature[0] += self.kappa
        gradient = self.second(u_strain)
        gradient[0] += self.kappa
        gradient *= -1.0 / (self.ns - 1)

        # one column per sub-conductor for its strain, one per spacer row
        axial, strain = np.zeros((2, 2, nc, n, nc))
        for c in range(nc):
            axial[:, c, :, c] = -factor * self.axial * curvature[:, c]
            strain[:, c, :, c] = gradient[:, c]
        rows = self.relative.reshape(-1, 2, nc, n)
        spacers = np.moveaxis(rows * springs[:, None, None, None] / self.cell, 0, -1)
        left = np.concatenate((axial, spacers), axis=-1)
        right = np.hstack((strain.reshape(size, nc), self.relative.T))

        columns = np.concatenate((-residual[..., None], left), axis=-1)
        stiffness = factor * self.wave(strains) / self.cell**2
        for k in range(2):
            for c in range(nc):
                off = np.full(n - 1, -stiffness[c, 0])
                *_, columns[k, c], info = lapack.dgtsv(
                    off, diagonal[c] + 2.0 * stiffness[c], off, columns[k, c]
                )
                if info != 0:
                    raise np.linalg.LinAlgError("singular matrix")
        columns = columns.reshape(size, -1)
        x, inverse_left = columns[:, 0], columns[:, 1:]
        small = np.eye(right.shape[1]) + right.T @ inverse_left
        x = x - inverse_left @ np.linalg.solve(small, right.T @ x)
        return x.reshape(residual.shape)

    def threshold(self, tol, terms, u):
        """Convergence threshold: ``tol`` on the largest term, or round-off."""
        stiff = np.max(self.wave(self.strains(u)) / self.cell**2)
        pairs = [(4.0 * stiff, u)]
        if self.stiffness.size:
            pairs.append((np.max(self.stiffness) / np.min(self.cell), u))
        return max(tol * fdu.residual_scale(terms), fdu.round_off_floor(pairs))

    # --- solves ------------------------------------------------------------

    def static(self, load, u, tol, max_iter):
        """State at rest under a load, from the guess ``u``; None on failure."""
        zero = np.zeros_like(u)
        for n_iter in range(max_iter + 1):
            strains = self.strains(u)
            terms = (*self.internal(u, zero, strains), load)
            residual = -sum(terms)
            error = np.abs(residual).max()
            if not np.isfinite(error):
                return None
            if error <= self.threshold(tol, terms, u):
                return u if np.all(self.wave(strains) > 0.0) else None
            if n_iter < max_iter:
                u = u + self.increment(
                    residual, u, strains, u, zero[0], 1.0, self.stiffness
                )
        return None

    def step(self, u, v, load, dt, tol, max_iter):
        """One time step; returns the new state, the residual and its threshold.

        The equations are written at the middle of the step, the unknown being
        the new velocity.
        """
        strains = self.strains(u)
        speed = v
        for n_iter in range(max_iter + 1):
            v_mean = 0.5 * (v + speed)
            new = u + dt * v_mean
            u_mean = 0.5 * (u + new)
            e_mean = 0.5 * (strains + self.strains(new))
            terms = (
                self.mass * speed / dt,
                -self.mass * v / dt,
                self.damping * v_mean,
                *(-term for term in self.internal(u_mean, v_mean, e_mean)),
                -load,
            )
            residual = sum(terms)
            error = np.abs(residual).max()
            threshold = self.threshold(tol, terms, new)
            if not error > threshold or n_iter == max_iter:
                break
            speed = speed + self.increment(
                residual,
                u_mean,
                e_mean,
                new,
                self.mass / dt + 0.5 * self.damping,
                0.25 * dt,
                0.25 * dt * self.stiffness + 0.5 * self.dashpot,
            )
        return new, speed, error, threshold


def _check_stiffness(bundle: Bundle) -> None:
    if bundle.conductor.axial_stiffness is None:
        raise ValueError("conductor.axial_stiffness is required for a cable solve")


def _static_state(model: _Model, fy, fz, tol, max_iter):
    """Local state at rest under a global load, None when the solve fails."""
    shape_all = (len(model.geoms), model.ns)
    fy = np.broadcast_to(np.asarray(fy, dtype=float), shape_all)
    fz = np.broadcast_to(np.asarray(fz, dtype=float), shape_all)
    # guess: each sub-conductor alone under its load
    alone = [
        shape.solve(
            model.bundle.conductor, span, fy[c], fz[c] + model.point_weight[c], model.ns
        )
        + _shift(model.bundle.offsets[c])
        for c, span in enumerate(model.bundle.spans)
    ]
    if not np.all(np.isfinite(alone)):
        return None
    guess, _ = model.to_local(alone, None)
    return model.static(model.load(fy, fz), guess, tol, max_iter)


def solve_static(
    bundle: Bundle,
    rhs_y: np.ndarray | float,
    rhs_z: np.ndarray | float,
    ns: int,
    tol: float = 1.0e-10,
    max_iter: int = 64,
) -> np.ndarray:
    """Static position of a bundle under a load on top of its weight.

    Counterpart of [](`~slenderpy.cable.static.shape.solve`). The weight of the
    spacers and the preload of their springs are included.

    Parameters
    ----------
    bundle : Bundle
        The bundle; ``conductor.axial_stiffness`` is required.
    rhs_y, rhs_z : numpy.ndarray or float
        Load per unit length (N/m) along global ``y`` and ``z``, broadcast to
        ``(n_conductors, ns)``. The weight must not be included.
    ns : int
        Number of nodes of each sub-conductor, at least 3.
    tol : float, optional
        Convergence threshold on the residual of the equilibrium, relative to
        its largest term. Default 1e-10.
    max_iter : int, optional
        Maximum number of Newton iterations. Default 64.

    Returns
    -------
    numpy.ndarray
        Global position (m), shape ``(n_conductors, 3, ns)``; all nan when the
        solve fails.

    Raises
    ------
    ValueError
        If ``axial_stiffness`` is missing, ``ns < 3``, or a load does not
        broadcast to ``(n_conductors, ns)``.
    """
    _check_stiffness(bundle)
    if ns < 3:
        raise ValueError(f"ns must be at least 3, got {ns}")
    model = _Model(bundle, ns)
    state = _static_state(model, rhs_y, rhs_z, tol, max_iter)
    if state is None:
        return np.full((len(bundle.spans), 3, ns), np.nan)
    return model.to_global(state, np.zeros_like(state))[0]


def _check_state(array, bundle: Bundle, ns: int) -> np.ndarray:
    """Validate a ``(n_conductors, 3, ns)`` global array."""
    array = np.asarray(array, dtype=float)
    expected = (len(bundle.spans), 3, ns)
    if array.shape != expected:
        raise ValueError(
            f"initial position and velocity must have shape {expected}, "
            f"got {array.shape}"
        )
    return array


def solve(
    bundle: Bundle,
    parameters: simulation.Parameters,
    force: callable | None = None,
    zeta: float = 0.0,
    initial_position: np.ndarray | None = None,
    initial_velocity: np.ndarray | None = None,
    tol: float = 1.0e-10,
    max_iter: int = 64,
) -> list[simulation.Results]:
    """Dynamic solver for a bundle of cables coupled by spacers.

    Counterpart of [](`~slenderpy.cable.dynamic.solve`) with
    ``implicit_strain=True``, which it reproduces on each sub-conductor of a
    bundle without spacers. The equations and the scheme are in the docstring of
    [](`slenderpy.cable.bundle`).

    Parameters
    ----------
    bundle : Bundle
        The bundle; ``conductor.axial_stiffness`` is required and the
        ``boundary_conditions`` of the spans are ignored.
    parameters : simulation.Parameters
        Simulation parameters, as for a single cable; ``ns`` is the number of
        nodes of each sub-conductor and ``los`` applies to all of them.
    force : callable, optional
        ``force(x, t, y, z, vy, vz) -> (fy, fz)``, the interface of
        [](`slenderpy.force.core`) with arrays of shape ``(n_conductors,
        ns)``; see [](`slenderpy.force.bundle`) for a force per
        sub-conductor and for the wakes. The weight must not be included. It
        is evaluated at ``t`` and ``t + dt``, both at the state of the previous
        step. Default a null force.
    zeta : float, optional
        Damping ratio of each sub-conductor on its first taut-string mode.
        Default 0.
    initial_position : numpy.ndarray, optional
        Global position of the nodes at ``t0``, shape ``(n_conductors, 3,
        ns)``. Default the static shape of
        [](`~slenderpy.cable.bundle.solve_static`) under ``force`` at
        ``t0``, evaluated at rest. The ends must sit on the supports and the
        tangential displacement is discarded, as for a single cable.
    initial_velocity : numpy.ndarray, optional
        Global velocity of the nodes at ``t0``, shape ``(n_conductors, 3,
        ns)``. Default at rest.
    tol : float, optional
        Convergence threshold on the residual of a step, relative to its
        largest term. Default 1e-10.
    max_iter : int, optional
        Maximum number of Newton iterations per step. Default 64.

    Returns
    -------
    list of simulation.Results
        One per sub-conductor, with the variables of a single cable: global
        ``x``, ``y``, ``z`` (m) and ``dtension`` (N). The final ``state``
        holds ``position`` and ``velocity``, shape ``(3, ns)``. When a step does
        not converge the run stops: the remaining snapshots are left at nan and
        no final state is recorded. The spacers have no damping other than their
        dashpots, and the scheme adds none.
    """
    _check_stiffness(bundle)
    if force is not None and _holds_gravity(force):
        raise ValueError(
            "a cable force must not include Gravity: the weight is already in "
            "the catenary equilibrium the model is written around"
        )
    if force is None:

        def force(x, t, y, z, vy, vz):
            return 0.0, 0.0

    ns = parameters.ns
    model = _Model(bundle, ns, zeta)
    hung = equilibrium(bundle, ns)
    x = hung[:, 0]

    if initial_position is None:
        zeros = np.zeros_like(x)
        fy, fz = force(x, parameters.t0, hung[:, 1], hung[:, 2], zeros, zeros)
        u = _static_state(model, fy, fz, tol, max_iter)
        if u is None:
            raise ValueError(
                "no static shape under the force at t0 (non-finite load, or "
                "the static solve did not converge): pass initial_position"
            )
    else:
        initial_position = _check_state(initial_position, bundle, ns)
        gap = np.abs(initial_position - hung)[:, :, [0, -1]].max()
        if gap > _END_TOLERANCE * bundle.spans[0].length:
            raise ValueError(
                "initial position must leave both ends on their support "
                f"(largest offset {gap:.3e} m)"
            )
        u, _ = model.to_local(initial_position, None)
    v = np.zeros_like(u)
    if initial_velocity is not None:
        _, v = model.to_local(hung, _check_state(initial_velocity, bundle, ns))

    names = ["x", "y", "z", "dtension"]
    results = [
        simulation.Results(
            lot=parameters.time_vector_output().tolist(),
            lov=names,
            los=parameters.los,
        )
        for _ in bundle.spans
    ]

    def snapshot(index, position, dtension):
        for c, res in enumerate(results):
            fraction = x[c] / bundle.spans[c].length
            res.update(index, fraction, names, [*position[c], dtension[c]])

    for res in results:
        res.start_timer()
    position, velocity, dtension = model.to_global(u, v)
    snapshot(0, position, dtension)

    dt = parameters.dt
    converged = True
    pb = spb.generate(parameters.pp, parameters.nt, desc=__name__)
    for step in range(parameters.nt):
        t = parameters.t0 + step * dt
        # both evaluations at the state of the previous step
        state = (position[:, 1], position[:, 2], velocity[:, 1], velocity[:, 2])
        load = 0.5 * (model.load(*force(x, t, *state)))
        load += 0.5 * (model.load(*force(x, t + dt, *state)))

        u, v, error, threshold = model.step(u, v, load, dt, tol, max_iter)
        if not error <= threshold:
            print(
                f"bundle solve did not converge at step {step + 1}"
                f"/{parameters.nt} (t = {t + dt:.6g} s): "
                f"max|residual| = {error:.3e} for a target of {threshold:.3e}"
            )
            converged = False
            break
        position, velocity, dtension = model.to_global(u, v)

        if (step + 1) % parameters.rr == 0:
            snapshot((step + 1) // parameters.rr, position, dtension)
            pb.update(parameters.rr)

    pb.close()
    for c, res in enumerate(results):
        res.stop_timer()
        if converged:
            res.set_state({"position": position[c], "velocity": velocity[c]})

    return results
