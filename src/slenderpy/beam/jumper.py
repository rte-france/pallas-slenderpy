"""Static and dynamic solvers of two spans joined by a jumper at a dead-end tower.

A jumper is a short piece of conductor that connects, at a dead-end tower, the
conductor of the left span to the conductor of the right span. It is modelled
as a third beam ``b`` attached to the two spans ``l`` and ``r``:

- abscissas: tower at ``x = 0``, span ``l`` on ``[-L_l, 0]``, span ``r`` on
  ``[0, L_r]``; the jumper is centred at ``cable_center_offset``, its ends are
  at ``xc = offset - L_b/2`` (on ``l``) and ``xd = offset + L_b/2`` (on ``r``);
- kinematic coupling: the value and the centred slope of each end of ``b``
  equal those of ``l`` / ``r`` linearly interpolated at the attachment point;
- force coupling: the shear and the bending moment of ``b`` at its supports are
  transferred to ``l`` and ``r`` at the nodes the kinematic coupling reads, with
  the same weights, so that the junction neither creates nor dissipates energy.

The jumper is clamped on the spans: its boundary rows are replaced by the
kinematic coupling, so its own boundary-condition values are not used, but
``spans["b"].boundary_conditions`` must still be set, of order 4.

[](`~slenderpy.beam.jumper.solve_static_coupled`) and
[](`~slenderpy.beam.jumper.solve_dynamic_coupled`) are the coupled
counterparts of [](`~slenderpy.beam.static.shape.solve`) and
[](`~slenderpy.beam.dynamic.solve_dynamic`), which they follow step by step:
the three beams are solved as one system on their concatenated nodes, each one
on the extended grid of [](`slenderpy.boundary_condition`) (``ns + 2`` nodes,
one ghost node beyond each support). Inputs and outputs are given at the ``ns``
span nodes of each beam, as dicts keyed by ``"l"``, ``"r"`` and ``"b"``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy as sp

import slenderpy.beam.bending as bending
import slenderpy.beam.curvature as curvature
import slenderpy.fd_utils as fdu
import slenderpy.simulation as simulation
from slenderpy import _progress_bar as spb
from slenderpy.beam import _energy
from slenderpy.beam.bending import BendingModel
from slenderpy.beam.dynamic import newmark_parameters
from slenderpy.components import Conductor, Span

# the three beams, in the order of the concatenated system
_BEAMS = ("l", "r", "b")

# smallest newton relaxation factor tried before declaring the step useless
_MIN_RELAXATION = 1.0e-06


class ParametersCoupled(simulation.Parameters):
    """Simulation parameters of the coupled system, one space grid per beam.

    Same time stepping and output configuration as
    [](`~slenderpy.simulation.Parameters`), with ``ns`` and ``los`` given per
    beam: after construction both are dicts keyed by ``"l"``, ``"r"`` and
    ``"b"``.

    Parameters
    ----------
    ns_left, ns_right, ns_jumper : int, optional
        Number of space discretization points of the left span, the right span
        and the jumper. The default is 11.
    t0, tf, dt, dr, pp : optional
        As in [](`~slenderpy.simulation.Parameters`).
    los_left, los_right, los_jumper : list or int, optional
        Positions of interest of each beam, as span fractions of that beam; see
        ``los`` in [](`~slenderpy.simulation.Parameters`). The default is 11.
    """

    def __init__(
        self,
        ns_left: int = 11,
        ns_right: int = 11,
        ns_jumper: int = 11,
        t0: float = 0.0,
        tf: float = 1.0,
        dt: float = 0.01,
        dr: float = 0.01,
        los_left: list | int = 11,
        los_right: list | int = 11,
        los_jumper: list | int = 11,
        pp: bool | dict = False,
    ) -> None:
        super().__init__(t0=t0, tf=tf, dt=dt, dr=dr, pp=pp)
        self.ns = {}
        self.los = {}
        for key, ns, los in (
            ("l", ns_left, los_left),
            ("r", ns_right, los_right),
            ("b", ns_jumper, los_jumper),
        ):
            if isinstance(los, int):
                los = np.linspace(0.0, 1.0, los).tolist() if los >= 2 else [0.5]
            simulation.Parameters._check_input(ns, t0, tf, dt, dr, los, pp)
            self.ns[key] = ns
            self.los[key] = [float(s) for s in los]


@dataclass
class DynamicCoupledResult:
    """Results of [](`~slenderpy.beam.jumper.solve_dynamic_coupled`), one per beam."""

    l: simulation.Results  # noqa: E741
    r: simulation.Results
    b: simulation.Results


def _extended(ns: dict[str, int]) -> dict[str, int]:
    """Number of nodes of the extended grid of each beam."""
    return {k: ns[k] + 2 for k in _BEAMS}


def _get_slices(ne: dict[str, int]) -> dict[str, slice]:
    """Slice of each beam in the concatenated vector of the extended grids."""
    stops = np.cumsum([ne[k] for k in _BEAMS])
    return {k: slice(int(stop - ne[k]), int(stop)) for k, stop in zip(_BEAMS, stops)}


def _span_values(y: np.ndarray, slices: dict[str, slice]) -> dict[str, np.ndarray]:
    """Values at the span nodes of each beam of a field on the extended grids."""
    return {k: y[s][1:-1] for k, s in slices.items()}


def _padded(
    fields: dict[str, np.ndarray], ns: dict[str, int], name: str, mode: str
) -> np.ndarray:
    """Per-beam fields at the span nodes, on the concatenated extended grids.

    The ghost values are set by ``np.pad`` with ``mode``.
    """
    parts = []
    for k in _BEAMS:
        part = np.asarray(fields[k], dtype=float)
        if part.shape != (ns[k],):
            raise ValueError(
                f"{name}['{k}'] must have length {ns[k]}, got shape {part.shape}"
            )
        parts.append(np.pad(part, 1, mode=mode))
    return np.concatenate(parts)


def _check_spans(spans: dict[str, Span]) -> None:
    if sorted(spans) != sorted(_BEAMS):
        raise ValueError(f"spans must have the keys {_BEAMS}, got {tuple(spans)}")
    for k in _BEAMS:
        if spans[k].boundary_conditions is None:
            raise ValueError("span.boundary_conditions is required for a beam solve")
        if spans[k].boundary_conditions.order != 4:
            raise ValueError("a beam solve needs order-4 boundary conditions")


def _create_laws(
    conductor: Conductor,
    spans: dict[str, Span],
    models: dict[str, BendingModel | str],
    ei: dict[str, float | None] | None,
) -> dict[str, bending.Bending]:
    ei = {} if ei is None else ei
    return {
        k: bending.create(conductor, spans[k], models[k], ei.get(k)) for k in _BEAMS
    }


def _stiffest(laws: dict[str, bending.Bending]) -> dict[str, float]:
    """Stiffest tangent of each law, which bounds the operator norm."""
    return {
        k: max(law.ei_linear, float(np.max(law.tangent(np.zeros(1)))))
        for k, law in laws.items()
    }


def _build_coupling_matrices(
    spans: dict[str, Span],
    ns: dict[str, int],
    ds: dict[str, float],
    cable_center_offset: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coupling blocks ``L, R`` (kinematic), ``d1_l, d1_r`` (shear), ``m_l, m_r`` (moment)."""
    n_l = ns["l"]
    ds_l, ds_r, ds_b = ds["l"], ds["r"], ds["b"]

    xc = cable_center_offset - spans["b"].length / 2
    xd = cable_center_offset + spans["b"].length / 2

    if not (-spans["l"].length <= xc <= 0):
        raise ValueError(
            f"cable_center_offset={cable_center_offset} places the left end of "
            f"the jumper at x={xc:.3f}, outside span 'l' (length {spans['l'].length})"
        )

    if not (0 <= xd <= spans["r"].length):
        raise ValueError(
            f"cable_center_offset={cable_center_offset} places the right end of "
            f"the jumper at x={xd:.3f}, outside span 'r' (length {spans['r'].length})"
        )

    xc_id_real = (xc + spans["l"].length) / ds_l
    xc_id = int(np.ceil(xc_id_real))
    t_l = xc_id - xc_id_real

    if xc_id > n_l - 3:
        raise ValueError(
            "the left attachment point of the jumper cannot be on either of the "
            "last two nodes of the left span; increase ns['l']"
        )
    if xc_id < 3:
        raise ValueError(
            "the left attachment point of the jumper is too close to the far "
            "support of the left span; increase ns['l']"
        )

    xd_id_real = xd / ds_r
    xd_id = int(np.floor(xd_id_real))
    t_r = xd_id_real - xd_id

    if xd_id < 2:
        raise ValueError(
            "the right attachment point of the jumper cannot be on either of the "
            "first two nodes of the right span; increase ns['r']"
        )
    if xd_id > ns["r"] - 4:
        raise ValueError(
            "the right attachment point of the jumper is too close to the far "
            "support of the right span; increase ns['r']"
        )

    # on the extended grids: span node i is node i + 1, and the supports of
    # the jumper are its nodes 1 and n_b
    ne = _extended(ns)
    j = xc_id + 1
    k = xd_id + 1
    L = np.zeros((ne["b"], ne["l"]))
    R = np.zeros((ne["b"], ne["r"]))
    d1_l = np.zeros((ne["l"], ne["b"]))
    d1_r = np.zeros((ne["r"], ne["b"]))

    # rows of the clamped jumper: value (0, -1) and centered slope (1, -2) at
    # its supports, equal to the value and the centered slope of l and r
    # interpolated at the attachment points
    L[0, j] = -(1.0 - t_l)
    L[0, j - 1] = -t_l
    L[1, [j + 1, j - 1]] -= (1.0 - t_l) * np.array([1.0, -1.0]) / (2.0 * ds_l)
    L[1, [j, j - 2]] -= t_l * np.array([1.0, -1.0]) / (2.0 * ds_l)

    R[-1, k] = -(1.0 - t_r)
    R[-1, k + 1] = -t_r
    R[-2, [k + 1, k - 1]] -= (1.0 - t_r) * np.array([1.0, -1.0]) / (2.0 * ds_r)
    R[-2, [k + 2, k]] -= t_r * np.array([1.0, -1.0]) / (2.0 * ds_r)

    # shear of the jumper at its supports, from its support and first inner
    # node: the difference the summation by parts of its energy balance leaves
    V_l = np.array([(-1.0 / ds_b) / ds_l, (1.0 / ds_b) / ds_l])
    V_r = np.array([-(-1.0 / ds_b) / ds_r, -(1.0 / ds_b) / ds_r])

    d1_l[j, 1:3] = (1.0 - t_l) * V_l
    d1_l[j - 1, 1:3] = t_l * V_l
    d1_r[k, -3:-1] = (1.0 - t_r) * V_r
    d1_r[k + 1, -3:-1] = t_r * V_r

    # end moment of the jumper: the adjoint of the slope rows, so that its work
    # on the slope of l and r is the one b receives at its supports
    m_l = np.zeros_like(d1_l)
    m_r = np.zeros_like(d1_r)
    m_l[:, 1] = L[1] / ds_l
    m_r[:, -2] = -R[-2] / ds_r

    return L, R, d1_l, d1_r, m_l, m_r


@dataclass
class _CoupledOperators:
    """Finite-difference operators of the coupled system, on the concatenated extended grids.

    The equation of the three beams reads
    ``shear @ M + tension @ y + BC @ y = rhs``, with ``M`` the concatenated
    bending moment; for a constant law with the approximate curvature
    ``shear @ M`` reduces to ``bending(ei) @ y``. ``rhs_bc`` is the right-hand
    side of the boundary rows, zero for b, whose ends are positioned by the
    coupling rows rather than by its own condition values. ``D1_lbr`` transfers
    the shear of b to l and r, its tension part included, and ``moment_lbr`` its
    end moments.
    """

    D4: dict[str, sp.sparse.spmatrix]
    D1_lbr: sp.sparse.csr_matrix
    moment_lbr: sp.sparse.csr_matrix
    D2_span: sp.sparse.csr_matrix
    shear: sp.sparse.csr_matrix
    tension: sp.sparse.csr_matrix
    BC: sp.sparse.csr_matrix
    rhs_bc: np.ndarray

    def bending(self, ei: dict[str, float]) -> sp.sparse.csr_matrix:
        """Linear bending operator for a constant stiffness ``ei[k]`` per beam."""
        return (
            sp.sparse.block_diag([ei[k] * self.D4[k] for k in _BEAMS], format="csr")
            + ei["b"] * (self.D1_lbr + self.moment_lbr) @ self.D2_span
        ).tocsr()


def _build_operators(
    spans: dict[str, Span],
    ns: dict[str, int],
    ds: dict[str, float],
    cable_center_offset: float,
) -> _CoupledOperators:
    ne = _extended(ns)
    nl, nr, nb = ne["l"], ne["r"], ne["b"]
    orders = {k: spans[k].boundary_conditions.order for k in _BEAMS}

    D2 = {
        k: fdu.clean_matrix(orders[k], fdu.second_derivative(ne[k], ds[k]))
        for k in _BEAMS
    }
    D4 = {k: fdu.fourth_derivative(ne[k], ds[k]) for k in _BEAMS}
    BC, rhs_bc = {}, {}
    for k in _BEAMS:
        BC[k], rhs_bc[k] = spans[k].boundary_conditions.compute(ne[k], ds[k])
    rhs_bc["b"] = np.zeros(nb)

    D2_blocks = sp.sparse.block_diag([D2[k] for k in _BEAMS], format="csr")
    # second derivative at the span nodes, supports included, where D1_lbr and
    # moment_lbr read the moment of b
    D2_span_blocks = sp.sparse.block_diag(
        [fdu.second_derivative(ne[k], ds[k]) for k in _BEAMS], format="csr"
    )

    L, R, d1_l, d1_r, m_l, m_r = _build_coupling_matrices(
        spans, ns, ds, cable_center_offset
    )

    def transfer(on_l, on_r):
        """Operator from b to l and r on the concatenated nodes."""
        return sp.sparse.bmat(
            [
                [np.zeros((nl, nl)), None, on_l],
                [None, np.zeros((nr, nr)), on_r],
                [None, None, np.zeros((nb, nb))],
            ],
            format="csr",
        )

    D1_lbr = transfer(d1_l, d1_r)
    moment_lbr = transfer(m_l, m_r)
    BC_blocks = sp.sparse.bmat(
        [[BC["l"], None, None], [None, BC["r"], None], [L, R, BC["b"]]], format="csr"
    )
    tension_blocks = sp.sparse.block_diag(
        [-spans[k].tension * D2[k] for k in _BEAMS], format="csr"
    )

    return _CoupledOperators(
        D4=D4,
        D1_lbr=D1_lbr,
        moment_lbr=moment_lbr,
        D2_span=D2_span_blocks,
        shear=(D2_blocks + D1_lbr + moment_lbr).tocsr(),
        tension=(tension_blocks - spans["b"].tension * D1_lbr).tocsr(),
        BC=BC_blocks,
        rhs_bc=np.concatenate([rhs_bc[k] for k in _BEAMS]),
    )


def _extend(
    BC: sp.sparse.spmatrix,
    rhs: np.ndarray,
    y: np.ndarray,
    slices: dict[str, slice],
) -> np.ndarray:
    """Coupled counterpart of ``BoundaryCondition.extend``.

    Returns a copy of ``y``, a field on the concatenated extended grids, whose
    ghost and support values satisfy the boundary rows ``BC @ y = rhs``: at
    each end of each beam, its two rows are solved for its ghost and support
    values, the other nodes being kept. The ends of b are solved last, their
    rows reading the inner nodes of l and r. Unlike slenderpy, the support
    values are set too: those of b follow l and r.
    """
    res = np.array(y, dtype=float)
    BC = sp.sparse.csr_matrix(BC)
    for k in _BEAMS:
        s = slices[k]
        for ends in ([s.start, s.start + 1], [s.stop - 1, s.stop - 2]):
            res[ends] = 0.0
            block = BC[ends][:, ends].toarray()
            res[ends] = np.linalg.solve(block, rhs[ends] - BC[ends] @ res)
    return res


class _CoupledBending:
    """Bending laws of the l/r/b beams seen as one law on the concatenated nodes.

    Exposes the per-node interface of ``slenderpy.beam.bending.Bending`` used by
    the solvers, each method applying the law of a beam to its own slice.
    """

    def __init__(self, laws: dict[str, bending.Bending], slices: dict[str, slice]):
        self.laws = laws
        self.slices = slices
        self.hysteretic = any(law.hysteretic for law in laws.values())

    def _apply(self, method, *fields):
        return np.concatenate(
            [
                getattr(self.laws[k], method)(
                    *(f if f is None else f[s] for f in fields)
                )
                for k, s in self.slices.items()
            ]
        )

    def moment(self, chi, branch=None):
        return self._apply("moment", chi, branch)

    def tangent(self, chi, branch=None):
        return self._apply("tangent", chi, branch)

    def static_branch(self, moment):
        return self._apply("static_branch", moment)

    def dynamic_moment(self, chi, eta):
        return self._apply("dynamic_moment", chi, eta)

    def branch(self, eta_old, dchi):
        return self._apply("branch", eta_old, dchi)

    def update_eta(self, eta_old, dchi, branch=None):
        return self._apply("update_eta", eta_old, dchi, branch)

    def dynamic_tangent(self, eta, dchi, branch=None):
        return self._apply("dynamic_tangent", eta, dchi, branch)

    def initial_eta(self, moment, chi):
        return self._apply("initial_eta", moment, chi)


class _CoupledCurvature:
    """Curvature operators of the l/r/b beams seen as one, on the concatenated extended grids."""

    def __init__(self, ne, ds, slices, approx_curvature):
        self.slices = slices
        self.operators = {
            k: curvature.create(ne[k], ds[k], approx_curvature) for k in slices
        }

    def value(self, y):
        return np.concatenate(
            [self.operators[k].value(y[s]) for k, s in self.slices.items()]
        )

    def jacobian(self, y):
        """d(curvature)/dy; its rows cover the span nodes, the supports where
        the coupling reads the jumper moment included."""
        return sp.sparse.block_diag(
            [self.operators[k].jacobian(y[s]) for k, s in self.slices.items()],
            format="csr",
        )

    def rate(self, y, v):
        return np.concatenate(
            [self.operators[k].rate(y[s], v[s]) for k, s in self.slices.items()]
        )


class _CoupledEnergy:
    """Energy balance of each beam, slenderpy's ``EnergyBalance`` on its own slice.

    On l and r, the shear and the end moments transferred by the jumper,
    ``-D1_lbr @ (M - tension_b * y) - moment_lbr @ M``, enter the balance as a
    load; their work is kept apart in ``coupling_work`` and taken out of
    ``external_work``. On b, the exchange with l and r goes through its end
    rows, so it is in its ``boundary_work``. For each beam,

        kinetic_energy + tension_energy + bending_energy
            + damping_work + hysteresis_work + curvature_work + numerical_work
            - external_work - boundary_work - coupling_work

    is constant up to the step residual. The ``coupling_work`` of l and r and
    the ``boundary_work`` of b cancel: the transfer is the adjoint of the
    kinematic coupling.
    """

    NAMES = _energy.NAMES + ("coupling_work",)

    def __init__(
        self, conductor, spans, damp, laws, ds, dt, alpha_m, alpha_f, slices, op
    ):
        self.slices = slices
        self.ds = ds
        self.op = op
        self.tension_b = spans["b"].tension
        self.balances = {
            k: _energy.EnergyBalance(
                conductor.mass,
                spans[k].tension,
                damp[k],
                laws[k],
                ds[k],
                dt,
                alpha_m,
                alpha_f,
            )
            for k in slices
        }
        self.coupling_work = dict.fromkeys(slices, 0.0)

    def _coupling_force(self, y, moment):
        shear = self.op.D1_lbr @ (moment - self.tension_b * y)
        return -(shear + self.op.moment_lbr @ moment)

    def start(self, y):
        """Set the works to zero at the initial position ``y``."""
        for k, s in self.slices.items():
            self.balances[k].start(y[s])
        self.coupling_work = dict.fromkeys(self.slices, 0.0)

    def step(
        self,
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
    ):
        """Add the works of one time step, see ``EnergyBalance.step``."""
        coupling_old = self._coupling_force(y_old, moment_old)
        coupling_new = self._coupling_force(y_new, moment_new)
        for k, s in self.slices.items():
            self.balances[k].step(
                y_old[s],
                y_new[s],
                v_old[s],
                v_new[s],
                a_old[s],
                a_new[s],
                chi_old[s],
                chi_new[s],
                moment_old[s],
                moment_new[s],
                eta_old[s],
                eta_new[s],
                load_old[s] + coupling_old[s],
                load_new[s] + coupling_new[s],
            )
            # same quadrature as the external work, on the solved rows
            coupling = (coupling_old + coupling_new)[s][2:-2]
            dy = (y_new - y_old)[s][2:-2]
            self.coupling_work[k] += 0.5 * self.ds[k] * np.sum(coupling * dy)

    def values(self, k, y, v, chi):
        """Energies and works so far of beam ``k``, in the order of ``NAMES`` (J)."""
        s = self.slices[k]
        values = self.balances[k].values(y[s], v[s], chi[s])
        values[_energy.NAMES.index("external_work")] -= self.coupling_work[k]
        return values + [self.coupling_work[k]]


def solve_static_coupled(
    conductor: Conductor,
    spans: dict[str, Span],
    rhs: dict[str, np.ndarray],
    ns: dict[str, int],
    models: dict[str, BendingModel | str],
    approx_curvature: bool,
    *,
    ei: dict[str, float | None] | None = None,
    cable_center_offset: float = 0.0,
    tol: float = 1.0e-06,
    max_iter: int = 64,
) -> dict[str, np.ndarray]:
    """Static shape of two spans joined by a jumper.

    Coupled counterpart of [](`~slenderpy.beam.static.shape.solve`). Solves,
    for each beam k in {l, r, b}, the coupled system

        (d^2/dx^2) M_k - tension_k * (d^2/dx^2) y_k = rhs_k

    with ``M_k = law_k.moment(chi_k(y_k))``, plus the transfer of the shear and
    of the end moments of b to l/r and the continuity of the ends of b with l/r
    (see the module docstring). The first guess is the constant-stiffness solution, then a
    damped Newton iteration runs on the analytic Jacobian

        shear @ diag(law.tangent) @ chi.jacobian + linear part

    on the branch of the laws given by the moment of the previous iterate, each
    step being relaxed until it decreases the residual norm on that branch. The
    convergence threshold is ``tol`` relative to the load level, floored at the
    round-off level of the residual since the D4 term scales like EI / ds**4.

    Parameters
    ----------
    conductor : Conductor
        Conductor properties, shared by the three beams. The bending-stiffness
        fields required by ``models`` must be set.
    spans : dict[str, Span]
        Geometry and tension of each beam, keyed by ``"l"``, ``"r"`` and
        ``"b"``; ``boundary_conditions`` must be set on each, of order 4. Those
        of ``"b"`` are replaced by the coupling with l and r.
    rhs : dict[str, np.ndarray]
        Distributed load of each beam (N/m), at its ``ns[k]`` nodes.
    ns : dict[str, int]
        Number of nodes of each beam.
    models : dict[str, BendingModel or str]
        Bending model of each beam, see [](`~slenderpy.beam.bending.create`).
    approx_curvature : bool
        ``True`` uses the approximate curvature ``D2 @ y``, ``False`` the exact
        geometric curvature, on the three beams.
    ei : dict[str, float or None], optional
        Constant model only: bending stiffness of each beam, as ``ei`` of
        [](`~slenderpy.beam.bending.create`). A missing key or ``None`` uses
        ``conductor.ei_max``. Default None, ``conductor.ei_max`` on every beam
        with the constant model.
    cable_center_offset : float, optional
        Abscissa of the middle of the jumper (m), the tower being at 0. Default
        0.
    tol : float, optional
        Convergence threshold, relative to the load level. Default 1e-06.
    max_iter : int, optional
        Maximum number of Newton iterations. Default 64.

    Returns
    -------
    dict[str, np.ndarray]
        Displacement of each beam at its ``ns[k]`` nodes, keyed by ``"l"``,
        ``"r"`` and ``"b"``, or arrays of ``nan`` when the solve does not
        converge within ``max_iter`` iterations.

    Raises
    ------
    ValueError
        If a span or its boundary conditions are missing, if a load does not
        have the length of its beam, or if the jumper ends fall outside their
        span or within two cells of one of its supports.
    """
    _check_spans(spans)

    ne = _extended(ns)
    slices = _get_slices(ne)
    ds = {k: spans[k].length / (ns[k] - 1) for k in _BEAMS}
    orders = {k: spans[k].boundary_conditions.order for k in _BEAMS}

    laws = _create_laws(conductor, spans, models, ei)
    law = _CoupledBending(laws, slices)
    chi = _CoupledCurvature(ne, ds, slices, approx_curvature)
    op = _build_operators(spans, ns, ds, cable_center_offset)

    load = _padded(rhs, ns, "rhs", "constant")
    rhs_tot = (
        np.concatenate([fdu.clean_rhs(orders[k], load[slices[k]]) for k in _BEAMS])
        + op.rhs_bc
    )

    # linear part of the equation, and constant-stiffness solution as first guess
    linear = op.tension + op.BC
    ei_linear = {k: laws[k].ei_linear for k in _BEAMS}
    y = sp.sparse.linalg.spsolve(
        sp.sparse.csc_matrix(op.bending(ei_linear) + linear), rhs_tot
    )

    def residual(y, branch=None):
        return op.shear @ law.moment(chi.value(y), branch) + linear @ y - rhs_tot

    operator_norm = fdu.inf_norm(op.bending(_stiffest(laws)) + linear)

    def threshold(y):
        floor = fdu.round_off_floor([(operator_norm, y)])
        return max(tol * np.abs(rhs_tot).max(), floor)

    moment = law.moment(chi.value(y))

    for _ in range(max_iter):
        if np.abs(residual(y)).max() <= threshold(y):
            return _span_values(y, slices)

        # branch of the last moment, as in slenderpy.beam.static.shape
        branch = law.static_branch(moment)
        res = residual(y, branch)
        tangent = sp.sparse.diags(law.tangent(chi.value(y), branch))
        jacobian = sp.sparse.csc_matrix(op.shear @ tangent @ chi.jacobian(y) + linear)
        step = sp.sparse.linalg.spsolve(jacobian, -res)

        # backtrack until the step actually decreases the residual norm
        relaxation = 1.0
        res_new = residual(y + step, branch)
        while (
            np.linalg.norm(res_new) >= np.linalg.norm(res)
            and relaxation > _MIN_RELAXATION
        ):
            relaxation *= 0.5
            res_new = residual(y + relaxation * step, branch)

        if np.linalg.norm(res_new) >= np.linalg.norm(res):
            break

        y = y + relaxation * step
        moment = law.moment(chi.value(y), branch)

    print(
        f"static coupled solve did not converge: max|residual| = "
        f"{np.abs(residual(y)).max():.3e} for a target of {threshold(y):.3e}"
    )
    return {k: np.full(ns[k], np.nan) for k in _BEAMS}


def solve_dynamic_coupled(
    conductor: Conductor,
    spans: dict[str, Span],
    parameters: ParametersCoupled,
    models: dict[str, BendingModel | str],
    forces: dict[str, callable],
    approx_curvature: bool,
    initial_positions: dict[str, np.ndarray],
    initial_velocities: dict[str, np.ndarray],
    *,
    ei: dict[str, float | None] | None = None,
    cable_center_offset: float = 0.0,
    initial_bending_moment: dict[str, np.ndarray] | None = None,
    zeta: float = 0.0,
    tol: float = 1.0e-06,
    max_iter: int = 64,
    energy: bool = False,
    alpha_m: float = 0.1,
    alpha_f: float = 0.37,
) -> DynamicCoupledResult:
    """Dynamic response of two spans joined by a jumper.

    Coupled counterpart of [](`~slenderpy.beam.dynamic.solve_dynamic`), with
    the same scheme on the concatenated nodes: generalized-alpha
    (Chung-Hulbert), solved for the velocity. With ``p = C @ v + K @ y + G`` the
    forces of the equation, the step enforces

        mass*((1 - alpha_m)*a(n+1) + alpha_m*a(n)) + (1 - alpha_f)*p(n+1) + alpha_f*p(n)
            = (1 - alpha_f)*f(n+1) + alpha_f*f(n)

    with the Newmark updates, ``gamma = 1/2 - alpha_m + alpha_f`` and
    ``beta = (1 - alpha_m + alpha_f)**2/4``,

        v(n+1) = v(n) + dt*((1 - gamma)*a(n) + gamma*a(n+1))
        y(n+1) = y(n) + dt*v(n) + dt**2*((1/2 - beta)*a(n) + beta*a(n+1))

    where ``C`` is the damping of ``zeta``, ``K`` the linear operator of the
    coupled system for the ``ei_linear`` of each law and ``G = shear @ M - (bending part of K) @ y``
    the nonlinear remainder. Eliminating ``a(n+1)`` and ``y(n+1)`` leaves
    ``A @ v(n+1)`` with ``A = (1 - alpha_m)*mass*I + w*C + w*h*K + BC``,
    ``w = gamma*dt*(1 - alpha_f)`` and ``h = beta*dt/gamma``. The ``eta`` of
    the hysteresis is advanced with the curvature increment of the step,
    ``chi(n+1) - chi(n)``. The boundary conditions, the continuity of the
    jumper ends included, are enforced on the velocity: the initial positions
    must satisfy them, e.g. as returned by
    [](`~slenderpy.beam.jumper.solve_static_coupled`).

    A constant law on every beam with the approximate curvature is linear,
    ``A`` is factorised once. Otherwise each step is solved by a damped Newton
    iteration on the tangent

        A + w*h * (shear @ diag(dM/dchi) @ dchi/dy - bending part of K)

    stopped on ``max|residual| <= tol * scale`` with ``scale`` the largest term
    of the step residual, floored at its round-off level. A step that does not
    converge is re-solved once with the Bouc-Wen branch of every node lagged
    from the previous step; if that fails too, the run stops and the remaining
    snapshots are left at nan.

    Parameters
    ----------
    conductor : Conductor
        Conductor properties, shared by the three beams.
    spans : dict[str, Span]
        As in [](`~slenderpy.beam.jumper.solve_static_coupled`).
    parameters : ParametersCoupled
        Simulation parameters, with ``ns`` and ``los`` per beam.
    models : dict[str, BendingModel or str]
        Bending model of each beam, see [](`~slenderpy.beam.bending.create`).
    forces : dict[str, callable]
        Force of each beam, ``force(x, t, y, z, vy, vz) -> (fy, fz)`` as in
        [](`slenderpy.force.core`), with ``x`` the abscissas of that beam from
        its first support. Only ``fz`` is used, evaluated at the state of the
        previous step.
    approx_curvature : bool
        ``True`` uses the approximate curvature, ``False`` the exact one.
    initial_positions : dict[str, np.ndarray]
        Initial position of each beam at its ``ns[k]`` nodes. The ghost values,
        and the support values of b, are set from the boundary rows.
    initial_velocities : dict[str, np.ndarray]
        Initial velocity of each beam at its ``ns[k]`` nodes.
    ei : dict[str, float or None], optional
        As in [](`~slenderpy.beam.jumper.solve_static_coupled`).
    cable_center_offset : float, optional
        As in [](`~slenderpy.beam.jumper.solve_static_coupled`). Default 0.
    initial_bending_moment : dict[str, np.ndarray], optional
        Initial bending moment of each beam at its ``ns[k]`` nodes, which sets
        the initial hysteresis state, e.g. the ``moment`` of the final state of
        a previous run to continue it. Default the moment of the law at the
        initial curvature.
    zeta : float, optional
        Damping ratio, by default 0. As in
        [](`~slenderpy.beam.dynamic.solve_dynamic`), the damping coefficient of
        each beam is ``2*mass*(2*pi*f0)*zeta`` with ``f0`` its own first
        taut-string frequency.
    tol : float, optional
        Convergence threshold on ``max|step residual|``, relative to the
        largest term of that residual. Default 1e-06.
    max_iter : int, optional
        Maximum number of Newton iterations per step, and per fallback solve.
        Default 64.
    energy : bool, optional
        If True, adds the energy balance of each beam to its results, see
        Returns. Default False.
    alpha_m, alpha_f : float, optional
        Weights of the scheme, see [](`~slenderpy.beam.dynamic.solve_dynamic`).
        Default 0.1 and 0.37.

    Returns
    -------
    DynamicCoupledResult
        One [](`~slenderpy.simulation.Results`) per beam, with ``z``, ``vz``,
        ``curvature``, ``moment``, ``eta`` and ``n_iter`` at the positions of
        ``parameters.los[k]``, and the final state recorded with
        [](`~slenderpy.simulation.Results.set_state`) when the run completed.
        With ``energy=True``, each one also holds the energies and works of its
        beam (J): the names of [](`~slenderpy.beam.dynamic.solve_dynamic`)
        plus ``coupling_work``, the work of the shear and end moments
        transferred by the jumper (zero on b). For each beam,
        ``kinetic_energy + tension_energy + bending_energy + damping_work + hysteresis_work + curvature_work +
        numerical_work - external_work - boundary_work - coupling_work`` is
        constant up to the step residual. The ``coupling_work`` of l and r and
        the ``boundary_work`` of b sum to zero up to round-off.

    Raises
    ------
    ValueError
        As [](`~slenderpy.beam.jumper.solve_static_coupled`), and if an initial
        field does not have the length of its beam.
    """
    _check_spans(spans)

    laws = _create_laws(conductor, spans, models, ei)

    # discretisation
    ns = parameters.ns
    ne = _extended(ns)
    slices = _get_slices(ne)
    ntot = sum(ne.values())
    ds = {k: spans[k].length / (ns[k] - 1) for k in _BEAMS}
    dt = parameters.dt
    xs = {k: np.linspace(0.0, spans[k].length, ns[k]) for k in _BEAMS}
    orders = {k: spans[k].boundary_conditions.order for k in _BEAMS}

    # scheme weights, as in slenderpy.beam.dynamic.solve_dynamic: y(n+1) =
    # y_base + dy_dv * v(n+1), and the step equation, multiplied by gamma*dt,
    # weights the forces at n+1 by weight_new and the forces at n by weight_old
    gamma, beta = newmark_parameters(alpha_m, alpha_f)
    dy_dv = beta * dt / gamma
    weight_new = gamma * dt * (1.0 - alpha_f)
    weight_old = gamma * dt * alpha_f

    # operators
    law = _CoupledBending(laws, slices)
    chi_operator = _CoupledCurvature(ne, ds, slices, approx_curvature)
    op = _build_operators(spans, ns, ds, cable_center_offset)
    identity = sp.sparse.block_diag(
        [fdu.clean_matrix(orders[k], sp.sparse.identity(ne[k])) for k in _BEAMS],
        format="csr",
    )
    # 1 on the rows the scheme solves, 0 on the boundary-condition rows
    solved = identity.diagonal()

    # scheme matrices; A is state-independent, factorise it once
    ei_D4 = op.bending({k: laws[k].ei_linear for k in _BEAMS})
    stiffness = ei_D4 + op.tension
    mass = conductor.mass * identity
    # damping coefficient of each beam, from its first taut-string frequency
    f0 = {
        k: 0.5 / spans[k].length * np.sqrt(spans[k].tension / conductor.mass)
        for k in _BEAMS
    }
    damp = {k: 2.0 * conductor.mass * 2.0 * np.pi * f0[k] * zeta for k in _BEAMS}
    damping = (
        sp.sparse.diags(np.concatenate([np.full(ne[k], damp[k]) for k in _BEAMS]))
        @ identity
    )
    damped_mass = (1.0 - alpha_m) * mass + weight_new * damping
    tangent_weight = weight_new * dy_dv
    A = (damped_mass + tangent_weight * stiffness + op.BC).tocsc()
    lu = sp.sparse.linalg.splu(A)

    # round-off floor of the step residual: A @ v and dt * K @ y cannot be
    # evaluated better than eps * ||operator|| * |state|, which grows like
    # EI / ds**4 on fine grids; the stiffest tangent of each law bounds K
    stiff = op.bending(_stiffest(laws)) + op.tension
    step_norm = fdu.inf_norm(damped_mass + tangent_weight * stiff + op.BC)
    elastic_norm = dt * fdu.inf_norm(stiff)

    # constant part of the newton tangent; for the approximate curvature the
    # curvature jacobian is constant as well
    jacobian_base = A - tangent_weight * ei_D4
    if approx_curvature:
        constant_jacobian = chi_operator.jacobian(np.zeros(ntot))

        def chi_jacobian(y):
            return constant_jacobian

    else:
        chi_jacobian = chi_operator.jacobian

    # the remainder G is identically zero for laws with no hysteresis
    # taken with the approximate curvature: that case is linear
    linear = not law.hysteretic and approx_curvature

    # the beams are planar: y and vy are zero, only fz is used. It is evaluated
    # on the span nodes, the ghost nodes carry none
    def vertical_force(t, z, vz):
        return np.concatenate(
            [
                fdu.clean_rhs(
                    orders[k],
                    np.pad(
                        np.zeros(ns[k])
                        + forces[k](
                            xs[k],
                            t,
                            np.zeros(ns[k]),
                            z[s][1:-1],
                            np.zeros(ns[k]),
                            vz[s][1:-1],
                        )[1],
                        1,
                    ),
                )
                for k, s in slices.items()
            ]
        )

    def boundary_rhs(t):
        """Right-hand side of the boundary rows, on the velocity."""
        return np.concatenate(
            [
                np.zeros(ne[k])
                if spans[k].boundary_conditions.dynamic_values is None
                else spans[k].boundary_conditions.update_rhs(ne[k], xs[k], t)
                for k in _BEAMS
            ]
        )

    # initial state, from the span nodes
    y_old = _extend(
        op.BC,
        op.rhs_bc,
        _padded(initial_positions, ns, "initial_positions", "constant"),
        slices,
    )
    v_old = _extend(
        op.BC,
        boundary_rhs(parameters.t0),
        _padded(initial_velocities, ns, "initial_velocities", "constant"),
        slices,
    )

    chi_old = chi_operator.value(y_old)
    if initial_bending_moment is None:
        moment_init = law.moment(chi_old)
    else:
        # ghosts take the moment of their support, as in slenderpy
        moment_init = _padded(
            initial_bending_moment, ns, "initial_bending_moment", "edge"
        )
    eta_old = law.initial_eta(moment_init, chi_old)
    moment_old = law.dynamic_moment(chi_old, eta_old)

    # output
    lov = ["z", "vz", "curvature", "moment", "eta", "n_iter"]
    lov_dims = [2, 2, 2, 2, 2, 1]
    balance = None
    if energy:
        lov += list(_CoupledEnergy.NAMES)
        lov_dims += [1] * len(_CoupledEnergy.NAMES)
        balance = _CoupledEnergy(
            conductor, spans, damp, laws, ds, dt, alpha_m, alpha_f, slices, op
        )
        balance.start(y_old)
    res_dict = {}

    def record(index, y, v, chi, moment, eta, n_iter):
        for k, s in slices.items():
            res_dict[k].update(
                index,
                xs[k] / spans[k].length,
                lov,
                [field[s][1:-1] for field in (y, v, chi, moment, eta)]
                + [n_iter]
                + ([] if balance is None else balance.values(k, y, v, chi)),
            )

    for k in _BEAMS:
        res_dict[k] = simulation.Results(
            lot=parameters.time_vector_output().tolist(),
            lov=lov,
            lov_dims=lov_dims,
            los=parameters.los[k],
        )
        res_dict[k].start_timer()
    record(0, y_old, v_old, chi_old, moment_old, eta_old, 0)

    # time loop
    pb = spb.generate(parameters.pp, parameters.nt, desc=__name__)
    t_old = parameters.t0
    converged = True
    # curvature increment of the previous step, for the lagged branch
    dchi_old = np.zeros(ntot)
    # velocity of the step before, for the newton initial guess
    v_prev = v_old

    # initial acceleration, from the equation of motion on the solved rows. The
    # ghosts and the supports take theirs from the boundary rows, as the
    # position does, b's supports following l and r: the newmark updates then
    # keep the relations on the position
    a_old = (
        solved
        * (
            vertical_force(t_old, y_old, v_old)
            - damping @ v_old
            - stiffness @ y_old
            - (op.shear @ moment_old - ei_D4 @ y_old)
        )
        / conductor.mass
    )
    a_old = _extend(op.BC, np.zeros(ntot), a_old, slices)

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
        inertia = mass @ ((1.0 - alpha_m) * v_star - gamma * dt * alpha_m * a_old)
        elastic = stiffness @ (
            weight_new * y_base + weight_old * y_old
        ) + weight_old * (damping @ v_old)
        external = weight_new * load_new + weight_old * load_old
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
            remainder_old = op.shear @ moment_old - ei_D4 @ y_old

            def step_state(v, branch=None):
                """State and step residual reached by a candidate velocity.

                The laws are evaluated on ``branch``, or on their own branch
                when ``branch`` is None.
                """
                y = y_base + dy_dv * v
                chi = chi_operator.value(y)
                # the hysteresis is driven by the curvature increment of the
                # step itself, as in slenderpy.beam.dynamic.solve_dynamic
                dchi = chi - chi_old
                eta = law.update_eta(eta_old, dchi, branch)
                remainder = op.shear @ law.dynamic_moment(chi, eta) - ei_D4 @ y
                residual = (
                    A @ v - rhs + weight_old * remainder_old + weight_new * remainder
                )
                return y, chi, dchi, eta, residual

            def newton(branch=None):
                """Newton on the step residual, on ``branch`` (default the laws' own).

                It starts from the velocity extrapolated from the two previous
                steps.
                """
                v = 2.0 * v_old - v_prev
                state = step_state(v, branch)
                error = np.abs(state[-1]).max()
                n_iter = 0
                while n_iter < max_iter and error > threshold:
                    y, _, dchi, eta, step_residual = state
                    # the moment reaches the velocity through the curvature
                    # and through eta, whose increment is the curvature
                    # increment: both carry dy_dv, so dynamic_tangent applies as is
                    tangent = law.dynamic_tangent(eta, dchi, branch)
                    jacobian = jacobian_base + tangent_weight * (
                        op.shear @ sp.sparse.diags(tangent) @ chi_jacobian(y)
                    )
                    increment = sp.sparse.linalg.spsolve(
                        sp.sparse.csc_matrix(jacobian), -step_residual
                    )
                    if not np.all(np.isfinite(increment)):
                        break

                    # backtrack while the increment increases the residual,
                    # because the full newton step can overshoot where the
                    # bouc-wen law is not differentiable, at a sign change of
                    # dchi or eta. A failed backtrack takes the full step
                    # instead of giving up: only max_iter ends the iteration.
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
                # fallback: newton straddling a kink of the law can stall, the
                # step is re-solved with the branch lagged from the previous
                # step, then eta is recomputed on the law's own branch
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
                    f"dynamic coupled solve did not converge at step {step + 1}"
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
            record(
                (step + 1) // parameters.rr,
                y_new,
                v_new,
                chi_new,
                moment_new,
                eta_new,
                n_iter,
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

    for k, s in slices.items():
        res_dict[k].stop_timer()
        if converged:
            res_dict[k].set_state(
                {
                    "z": y_old[s][1:-1],
                    "vz": v_old[s][1:-1],
                    "curvature": chi_old[s][1:-1],
                    "moment": moment_old[s][1:-1],
                    "eta": eta_old[s][1:-1],
                }
            )

    return DynamicCoupledResult(l=res_dict["l"], r=res_dict["r"], b=res_dict["b"])
