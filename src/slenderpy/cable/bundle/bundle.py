"""
Bundle solver: nc sub-conductors coupled by 1D or 2D spacers.

The bundle is integrated in time with a Newmark beta = 1/4 scheme,
assembled monolithically across all sub-conductors. Linear spacer
reactions (translational and rotational/torsional in the normal and
binormal directions) enter the implicit block matrix, keeping the scheme
unconditionally stable even for stiff spacers.

External forces supplied by the user are treated explicitly in state
(evaluated at ``t`` and ``t + dt`` using the current state, then
averaged). Finite-difference operators are provided by
:mod:`slenderpy.fd_utils`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from slenderpy import _progress_bar as _spb
from slenderpy import fd_utils as _fdm
from slenderpy import simulation
from slenderpy.cable.bundle.cable import Cable
from slenderpy.cable.bundle.spacer import Spacer
from slenderpy.cable._model import _Geometry, _stretching
from slenderpy.force.core import Force, ForceSum








_VARS = ("ut", "un", "ub", "ef")


@dataclass
class InitialConditions:
    """Per-sub-conductor initial state for :`Bundle.solve`.

    Each field is a list of arrays, one per sub-conductor in the same
    order as the ``cables`` argument of :class:`Bundle`. A field set to
    ``None`` defaults the entire component to zero, an individual entry
    set to ``None`` inside a list defaults that sub-conductor to zero.
    Arrays are dimensional (m for displacements, m/s for velocities) and
    must have length ``ns`` (the spatial grid size passed to`Bundle.solve`)
    """

    un: Optional[List[Optional[np.ndarray]]] = None
    ub: Optional[List[Optional[np.ndarray]]] = None
    vn: Optional[List[Optional[np.ndarray]]] = None
    vb: Optional[List[Optional[np.ndarray]]] = None


class Bundle:
    """
    Nc sub-conductors integrated jointly under spacer coupling.

    Parameters
    ----------
    cables : list of Cable
        Sub-conductors (at least one). For the first
        iteration all sub-conductors are also required to share the same
        linear mass, so that Newton's third law on spacer reactions yields
        symmetric non-dimensional coefficients. Lifting this restriction
        is straightforward; see the assembly code.
    spacers : list of Spacer
        Spacer descriptors. May be empty (degenerate bundle = independent
        cables).
    geometry : list of (float, float), optional
        Rest position offsets (y, z) in meters for every sub-conductor
        Defaults is (0.0, 0.0) for every cable.

    Attributes
    ----------
    is_2d: boolean
        Inicates if the bundle spacers are 2D or not.
    length_bundle: mean length of cables composing the bundle.
    """

    def __init__(self, cables: List[Cable], spacers: List[Spacer], 
                geometry: List[Tuple[float, float]] | None = None,) -> None:
        if len(cables) < 1:
            raise ValueError("Bundle needs at least one cable")
        m0 = cables[0].mass
        for c in cables:
            if not np.isclose(c.mass, m0):
                raise ValueError(
                    "all cables in a bundle must share the same linear mass "
                    "(first iteration restriction; lift later if needed)"
                )
        for sp_ in spacers:
            for e in sp_.edges:
                if e.i >= len(cables) or e.j >= len(cables):
                    raise ValueError(
                        f"SpacerEdge references cable index out of range "
                        f"(have {len(cables)} cables, edge has i={e.i}, j={e.j})"
                    )
        length_bundle = 0.0
        for c in cables:
            length_bundle += c.length
        if len(cables) != 0:
            length_bundle = length_bundle/len(cables) 
        self.length_bundle = length_bundle 

        self.cables = list(cables)
        self.spacers = list(spacers)
        if geometry is None:
            self.geometry = [(0.0, 0.0) for _ in cables]
        else:
            if len(geometry) != len(cables) or any(len(pt) != 2 for pt in geometry):
                raise ValueError(f"geometry must be a list of {len(cables)} (y, z) pairs")
            self.geometry = [(float(y), float(z)) for y, z in geometry]
        self.is_2d = False

        if spacers:  
            spacer_2d_flags = [sp.is_2d for sp in spacers]
            if len(set(spacer_2d_flags)) > 1:
                raise ValueError("All Spacers within a Bundle must have the same dimension (= same is_2d value)")
            self.is_2d = spacer_2d_flags[0]

    @property
    def n_cables(self) -> int:
        return len(self.cables)


    def solve(
        self, spacer_data, ds, ns,
        parameters: simulation.Parameters,
        force: Optional[Callable] = None,
        zt: float = 0.0,
        initial_conditions: Optional[InitialConditions] = None) -> simulation.Results:
        """Run the dynamic simulation.

        Parameters
        ----------
        spacer_data : sequence
            Pre-processed spacer descriptors aligned on the spatial grid.
        ds : numpy.ndarray
            Normalized curvilinear grid spacings along the span (length ``ns - 1``).
        ns : int
            Number of spatial grid nodes.
        parameters : slenderpy.simulation.Parameters
            Simulation parameters.
        force : Force, callable, or sequence of callables, optional
            External force(s) following the ``slenderpy.force`` signature
            ``force(x, t, y, z, vy, vz) -> (fy, fz)``, where ``x`` has shape
            ``(ns,)`` (m), ``t`` is time (s), and ``y, z, vy, vz`` are 2D
            global state arrays of shape ``(n_cables, ns)`` (m and m/s).
            Returns force per unit length ``(fy, fz)`` (N/m), broadcastable
            to ``(n_cables, ns)``. Accepts a single force (including sums
            built with ``+``) or a tuple/list of forces. Default: zero force.
        zt : float, optional
            Modal viscous damping ratio, applied uniformly to all
            sub-conductors. Default 0.
        initial_conditions : InitialConditions, optional
            Per-sub-conductor initial state. Default: zero everywhere.

        Returns
        -------
        slenderpy.simulation.Results
            Results object containing per-sub-conductor traces named
            ``ut_i``, ``un_i``, ``ub_i`` (displacements, m) and ``ef_i``
            (axial force, N). Additional metadata are stored in
            ``res.data.attrs``:

            - ``ds`` : normalized curvilinear grid spacings,
              shape ``(ns - 1,)``.
            - ``FN`` : external normal force per unit length scaled by
              span length ``L`` (N/m) at output steps, shape
              ``(n_out, n_cables, ns)``.
            - ``FB`` : external binormal force per unit length scaled by
              span length ``L`` (N/m) at output steps, shape
              ``(n_out, n_cables, ns)``.
        """

        nc = self.n_cables
        L = self.length_bundle
        m = self.cables[0].mass
        g = self.cables[0].g
        tAd = float(np.sqrt(L / g))
        uAd = L / tAd
        vt2 = np.array([cb.vt2 for cb in self.cables])
        vl2 = np.array([cb.vl2 for cb in self.cables])

        # Vector with linear masses
        m_cables = np.array([c.mass for c in self.cables])
        m_tot = np.repeat(m_cables[:, None], ns, axis=1)
        for sp_d in spacer_data:
            idx_L = sp_d["interior_idx_left"]
            idx_R = sp_d.get("interior_idx_right")
            if idx_R is None:
                idx_R = idx_L

            full_idx_left = idx_L + 1
            full_idx_right = idx_R + 1

            for e in sp_d["edges"]:
                i = e["i"]
                j = e["j"]
                m_tot[i, full_idx_left] += e["m_lin_L"]
                m_tot[j, full_idx_left] += e["m_lin_L"]
                m_tot[i, full_idx_right] += e["m_lin_R"]
                m_tot[j, full_idx_right] += e["m_lin_R"]

        
        mass_ratio = m_tot / m_cables[:, None]  # (nc, ns)


        n = ns - 2
        # Finite-difference operators shared across all cables:
        # C : (ns, ns) first derivative; A : (n, n) second derivative
        # with homogeneous Dirichlet boundary conditions

        C = _fdm.d1M(ds)
        A = _fdm.d2M(ds)
        A_csr = A.tocsr()
        Adiag0 = A.diagonal(k=0)
        Adiag1 = A.diagonal(k=1)
        Adiagm1 = A.diagonal(k=-1)

        # Non-dimensional time stepping: ht = dt / 2 and
        # tau = -ht**2 (implicit operator coefficient)

        t = parameters.t0 / tAd
        tf = parameters.tf / tAd
        dt = (tf - t) / parameters.nt
        ht = 0.5 * dt
        tau = -(ht**2)

        # Per-cable damping coefficient (z_i depends on vt2_i, which varies
        # across cables when tensions differ)
        z = -2.0 * np.pi * np.sqrt(vt2) * zt * ht

        un = np.zeros((nc, ns))
        ub = np.zeros((nc, ns))
        vn = np.zeros((nc, ns))
        vb = np.zeros((nc, ns))
        if initial_conditions is not None:
            _fill_initial(un, initial_conditions.un, scale=1.0 / L)
            _fill_initial(ub, initial_conditions.ub, scale=1.0 / L)
            _fill_initial(vn, initial_conditions.vn, scale=1.0 / uAd)
            _fill_initial(vb, initial_conditions.vb, scale=1.0 / uAd)
        s = np.concatenate((np.array([0.0]), np.cumsum(ds)))

        

        
        lov: List[str] = []
        for v in (*_VARS, "fn", "fb"):
            for i in range(nc):
                lov.append(f"{v}_{i}")
        force_lov = [f"fn_{i}" for i in range(nc)] + [f"fb_{i}" for i in range(nc)]
        lov_dims = tuple([2] * len(lov))
        res = simulation.Results(
            lot=parameters.time_vector_output().tolist(),
            lov=lov,
            lov_dims=lov_dims,
            los=parameters.los,)

        res.data.attrs["ds"] = np.asarray(ds, dtype=float)
        self._record(res, 0, s, ds, C, vt2, un, ub, mass_ratio)

        if force is None:
            force_tuple: Tuple[Callable, ...] = ()

        
        pb = _spb.generate(parameters.pp, parameters.nt, desc=__name__)

        n_out = len(parameters.time_vector_output())
        FN = np.zeros((n_out, nc, ns))
        FB = np.zeros((n_out, nc, ns))

        sags = []
        for c in self.cables:
            sags.append(c.static_shape(s))

        res.start_timer()

        
        to_newtons = m_cables * g * L

    

        for k in range(parameters.nt):
            # Per-cable strain integral and effective wave-speed b_i
            e_vals = np.empty(nc)
            b = np.empty(nc)
            for i in range(nc):
                h_i = -mass_ratio[i, :] * un[i, :] / vt2[i] + 0.5 * (
                    (C @ un[i, :]) ** 2 + (C @ ub[i, :]) ** 2)
                e_vals[i] = 0.5 * np.sum((h_i[:-1] + h_i[1:]) * ds)
                b[i] = vt2[i] + vl2[i] * e_vals[i]

            wave = vt2 + vl2 * e_vals

            cfl = np.sqrt(wave) * dt / max(ds)
            cfl_max = np.max(cfl)
            if cfl_max > 1:
                raise ValueError(f"CFL number is {cfl_max:.3e} > 1 at step {k+1}: increase the number "
                      "of time steps or decrease parameters.ns")
            
            # External force evaluated at the current state at t and t + dt
            fn1, fn2, fb1, fb2 = _eval_force(force, s, t, dt, un, ub, 
                                 vn, vb, tAd, L, uAd, m, g, self.geometry, sags)

            Rvn = np.empty((nc, n))
            Rvb = np.empty((nc, n))
            for i in range(nc):
                alpha_i = 1./mass_ratio[i, 1:-1]
                Rvn[i, :] = (
                    (dt * b[i]) * alpha_i * (A_csr @ (un[i, 1:-1] + 0.5 * ht * vn[i, 1:-1]))
                    + (1.0 + alpha_i * z[i]) * vn[i, 1:-1]
                    + ht * alpha_i * (fn1[i, 1:-1] + fn2[i, 1:-1])
                    + dt * vl2[i] / vt2[i] * e_vals[i])
                Rvb[i, :] = (
                    (dt * b[i]) * alpha_i * (A_csr @ (ub[i, 1:-1] + 0.5 * ht * vb[i, 1:-1]))
                    + (1.0 + alpha_i * z[i]) * vb[i, 1:-1]
                    + ht * alpha_i * (fb1[i, 1:-1] + fb2[i, 1:-1]))


            # Inject explicit half of spacer reactions into the RHS and
            # assemble the implicit block matrix on the LHS
            M_block, Rvn, Rvb = _assemble_with_spacers(
                nc,
                n,
                z,
                b,
                tau,
                dt,
                ht,
                Adiag0,
                Adiag1,
                Adiagm1,
                A_csr,
                spacer_data,
                un,
                ub,
                vn,
                vb,
                Rvn,
                Rvb,
                1./mass_ratio,
            )

            # Solve jointly for v^{n+1} across all cables.
            # State layout: [vn_0, vb_0, vn_1, vb_1, ...] of length 2*nc*n
            rhs = np.empty(2 * nc * n)
            for i in range(nc):
                rhs[(2 * i) * n : (2 * i + 1) * n] = Rvn[i, :]
                rhs[(2 * i + 1) * n : (2 * i + 2) * n] = Rvb[i, :]
            sol = scipy.sparse.linalg.spsolve(M_block, rhs)

            # Newmark position update and state replacement
            for i in range(nc):
                vnb_i = sol[(2 * i) * n : (2 * i + 1) * n]
                vbb_i = sol[(2 * i + 1) * n : (2 * i + 2) * n]
                un[i, 1:-1] += ht * (vn[i, 1:-1] + vnb_i)
                ub[i, 1:-1] += ht * (vb[i, 1:-1] + vbb_i)
                vn[i, 1:-1] = vnb_i
                vb[i, 1:-1] = vbb_i

            t += dt
            if k == 0:
                FN[0, :, :] = fn1 * to_newtons[:, None]
                FB[0, :, :] = fb1 * to_newtons[:, None]

            if (k + 1) % parameters.rr == 0:
                k_out = (k // parameters.rr) + 1
                self._record(res, k_out, s, ds, C, vt2, un, ub, mass_ratio)
                FN[k_out, :, :] = fn2 * to_newtons[:, None]
                FB[k_out, :, :] = fb2 * to_newtons[:, None]
                pb.update(parameters.rr)

        pb.close()
        res.stop_timer()

    
        for i in range(nc):
            for v in ("ut", "un", "ub"):
                res.data[f"{v}_{i}"] *= L
            res.data[f"ef_{i}"] *= self.cables[i].EA
        
        res.data.attrs["ds"] = np.asarray(ds, dtype=float)
        res.data.attrs["FN"] = FN
        res.data.attrs["FB"] = FB

        return res

    def _prepare_spacers(
        self,
        ds: np.ndarray,
        L: float,
        m: float,
        g: float,
        tAd: float,
        is_uniform: bool,
    ) -> Tuple[List[dict], int]:
        """
        Map spacer locations to grid indices and compute non-dimensional
        coefficients per edge.

        For 2D spacers on non-uniform meshes, the curvilinear grid spacing
        array ``ds`` is adjusted locally so that spacer attachment points
        coincide with grid nodes.

        Parameters
        ----------
        ds : numpy.ndarray
            Normalized curvilinear grid spacings (length ``ns - 1``).
        L : float
            Span length (m).
        m : float
            Linear mass per sub-conductor (kg/m).
        g : float
            Gravitational acceleration (m/s^2).
        tAd : float
            Characteristic time scale ``sqrt(L / g)`` (s).
        is_uniform : bool
            Whether the input spatial mesh is uniform.

        Returns
        -------
        data : list of dict
            Pre-processed spacer descriptors mirroring ``self.spacers``,
            each holding interior node indices and non-dimensional edge
            coefficients.
        ns : int
            Updated number of spatial grid nodes.
        new_ds : numpy.ndarray
            Updated normalized curvilinear grid spacings.

        New mesh can be plotted with plot_mesh_adaptation (from slenderpy.smulation): 
        plot_mesh_adaptation(ds_old: np.ndarray, ds_new: np.ndarray, x_center: float, w_nd: float, case_name: str)
        
        """
        ns = len(ds) + 1
        data = []
        new_ds = ds
        for spacer in self.spacers:
            if not self.is_2d:
                # 1D spacer: nearest interior node
                full_idx_left = int(round(spacer.s * (ns - 1)))
                full_idx_right = full_idx_left
                ds_local = 0.5 * (ds[full_idx_left - 1] + ds[full_idx_left])
                w_dim = spacer.width
                w_nd = w_dim / L
                new_ds = ds

            elif is_uniform:
                # 2D spacer on uniform mesh
                w_nd = ds[0]
                w_dim = w_nd * L
                ds_local = w_nd
                full_idx_left = int(spacer.s * (ns - 1))
                full_idx_right = full_idx_left + 1
                new_ds = ds

            else:
                # 2D spacer on irregular mesh
                w_dim = spacer.width
                w_nd = w_dim / L
                ds_local = w_nd

                x_left = spacer.s - w_nd / 2.0
                x_right = spacer.s + w_nd / 2.0
                coord_nodes = np.cumsum(ds)
                idx_left = int(np.abs(coord_nodes - x_left).argmin())
                idx_right = int(np.abs(coord_nodes - x_right).argmin())

                if idx_left != idx_right:
                    ds[idx_left] += x_left - coord_nodes[idx_left]
                    ds[idx_left + 1] = w_nd
                    ds[idx_left + 2] = coord_nodes[idx_right + 1] - x_right
                    new_ds = ds

                    if (idx_left + 1) != idx_right:
                        n_spacer = idx_right - (idx_left + 1)
                        ns -= n_spacer
                        new_ds = ds[:ns-1]
                        ds = new_ds
                else:
                    new_ds = np.zeros(ns)
                    ns += 1
                    new_ds[:idx_left] = ds[:idx_left]
                    new_ds[idx_left] = ds[idx_left] + x_left - coord_nodes[idx_left]
                    new_ds[idx_left + 1] = w_nd
                    new_ds[idx_left + 2] = coord_nodes[idx_right + 1] - x_right
                    new_ds[idx_left + 3 :] = ds[idx_left + 2 :]
                    ds = new_ds

                full_idx_left = idx_left + 1
                full_idx_right = idx_left + 2

            interior_idx_left = full_idx_left - 1
            interior_idx_right = full_idx_right - 1
            if interior_idx_left < 0 or interior_idx_right >= ns - 2:
                raise ValueError(
                    f"Spacer at s={spacer.s} maps to or overlaps a boundary node"
                    f"choose s strictly inside ]0, 1[."
                )
            ds_L = 0.5 * (ds[full_idx_left - 1] + ds[full_idx_left])
            ds_R = 0.5 * (ds[full_idx_right - 1] + ds[full_idx_right])
            ds_local = 0.5 * (ds_L + ds_R)
            edges_nd = []
            for e in spacer.edges:
                k_scale = 4.0 * m * g *ds_local
                c_scale = k_scale * tAd
                j_scale = m * g * ds_local * (w_dim ** 2)
                edges_nd.append({
                        "i": e.i,
                        "j": e.j,
                        "K_nd_n": e.k_n / k_scale,
                        "C_nd_n": e.c_n / c_scale,
                        "K_nd_b": e.k_b / k_scale,
                        "C_nd_b": e.c_b / c_scale,
                        "delta_n": e.delta_n / L,
                        "delta_b": e.delta_b / L,
                        "J_b_nd": 0.0 if (not self.is_2d or e.j_b == 0.0) else e.j_b / j_scale,
                        "J_t_nd": 0.0 if (not self.is_2d or e.j_t == 0.0) else e.j_t / j_scale,
                        "width_nd": w_nd,
                        "m_lin_L": (e.m / 4.0) / (L * ds_L),
                        "m_lin_R": (e.m / 4.0) / (L * ds_R),
                    })

            data.append(
                {
                    "interior_idx_left": interior_idx_left,
                    "interior_idx_right": interior_idx_right,
                    "edges": edges_nd,
                })

        return data, ns, new_ds


    @staticmethod
    def _record(
        res: simulation.Results,
        k: int,
        s: np.ndarray,
        ds: np.ndarray,
        C: scipy.sparse.dia_matrix,
        vt2: np.ndarray,
        un: np.ndarray,
        ub: np.ndarray,
        mass_ratio: np.ndarray | None = None,
    ) -> None:
        nc = un.shape[0]
        names = []
        values = []
        for i in range(nc):
            mr_i = None if mass_ratio is None else mass_ratio[i, :]
            ut_i, ef_i = _utef(un[i, :], ub[i, :], C, s, ds, vt2[i], mass_ratio=mr_i)
            names.extend([f"ut_{i}", f"un_{i}", f"ub_{i}", f"ef_{i}"])
            values.extend([ut_i, un[i, :], ub[i, :], ef_i])
        res.update(k, s, names, values)


def _fill_initial(
    target: np.ndarray,
    component: Optional[List[Optional[np.ndarray]]],
    scale: float,
) -> None:
    """Copy non-None per-sub-conductor initial values into ``target``,
    multiplied by ``scale`` (the non-dimensionalisation factor). A None
    component, or a None entry within the component list, leaves the
    corresponding sub-conductor at its pre-filled value (zero).
    """
    if component is None:
        return
    for i, arr in enumerate(component):
        if arr is not None:
            target[i, :] = np.asarray(arr, dtype=float) * scale



def _eval_force(
    force_tuple: Tuple[Callable, ...],
    s: np.ndarray,
    t: float,
    dt: float,
    un: np.ndarray,
    ub: np.ndarray,
    vn: np.ndarray,
    vb: np.ndarray,
    tAd: float,
    L: float,
    uAd: float,
    m: float,
    g: float,
    geometry: List[Tuple[float, float]],
    sags: List[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate external forces at ``t`` and ``t + dt``.

    Both evaluations use the current state ``(un, ub, vn, vb)``, especially for the wind effect.

    Returns
    -------
    tuple of numpy.ndarray
        Non-dimensional force arrays ``(fn1, fn2, fb1, fb2)`` of shape
        ``(n_cables, ns)`` in the normal and binormal directions at
        ``t`` and ``t + dt``.
    """
    geom = np.asarray(geometry, dtype=float)
    y = ub * L + geom[:, 0:1]   
    z = un * L + geom[:, 1:2] + np.asarray(sags)
    vy = vb * uAd
    vz = vn * uAd
    t_dim = t * tAd
    tp_dim = (t + dt) * tAd

    if force_tuple is not None:
        total_forces = ForceSum(force_tuple)
        fb1, fn1 = total_forces(s*L, t_dim, y, z, vy, vz)
        fb2, fn2 = total_forces(s*L, tp_dim, y, z, vy, vz)

    else:
        fb1, fn1, fb2, fn2 = 0.0, 0.0, 0.0, 0.0

    scale = 1.0 / (m * g)
    shape = un.shape
    fn1_arr = np.broadcast_to(np.asarray(fn1, dtype=float) * scale, shape).copy()
    fn2_arr = np.broadcast_to(np.asarray(fn2, dtype=float) * scale, shape).copy()
    fb1_arr = np.broadcast_to(np.asarray(fb1, dtype=float) * scale, shape).copy()
    fb2_arr = np.broadcast_to(np.asarray(fb2, dtype=float) * scale, shape).copy()

    return fn1_arr, fn2_arr, fb1_arr, fb2_arr



def _utef(
    un: np.ndarray,
    ub: np.ndarray,
    C: scipy.sparse.dia_matrix,
    s: np.ndarray,
    ds: np.ndarray,
    vt2: float,
    mass_ratio: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tangential offset and axial force in Lee's formulation.

    Faithful reimplementation of _cable_utils.utef.
    """
    if mass_ratio is None:
        mr = 1.0  
    else:
        mr = mass_ratio
    h = -mr / vt2 * un + 0.5 * ((C @ un) ** 2 + (C @ ub) ** 2)
    H = 0.5 * (h[:-1] + h[1:]) * ds
    ut = np.sum(H) * s - np.cumsum(np.concatenate(([0.0], H)))
    e = (C @ ut) + 0.5 * ((C @ ut) ** 2 + (C @ un) ** 2 + (C @ ub) ** 2)
    ef = np.log(np.sqrt(1.0 + 2.0 * e))
    return ut, ef


def _assemble_with_spacers(
    nc: int,
    n: int,
    z: np.ndarray,
    b: np.ndarray,
    tau: float,
    dt: float,
    ht: float,
    Adiag0: np.ndarray,
    Adiag1: np.ndarray,
    Adiagm1: np.ndarray,
    A_csr: scipy.sparse.csr_matrix,
    spacer_data: List[dict],
    un: np.ndarray,
    ub: np.ndarray,
    vn: np.ndarray,
    vb: np.ndarray,
    Rvn: np.ndarray,
    Rvb: np.ndarray,
    alpha: np.ndarray,
) -> Tuple[scipy.sparse.csr_matrix, np.ndarray, np.ndarray]:
    """
    Assemble the global implicit operator with spacer coupling and
    inject the explicit part of spacer reactions into the RHS.

    For sub-conductor ``i``, the ``vn_i`` block occupies indices
    ``[2 * i * n, (2 * i + 1) * n)`` and the ``vb_i`` block occupies
    indices ``[(2 * i + 1) * n, (2 * i + 2) * n)``
    """
    # Per-cable diagonal blocks: banded (3 diagonals) for vn and for vb.
    blocks = []
    for i in range(nc):
        alpha_i = alpha[i, 1:-1]
        d0 = (1.0 - alpha_i * z[i]) + tau * b[i] * alpha_i * Adiag0
        d1 = tau * b[i] * alpha_i[:-1] * Adiag1
        dm1 = tau * b[i] * alpha_i[1:] * Adiagm1
        M_i = scipy.sparse.diags(
            [dm1, d0, d1], offsets=[-1, 0, 1], shape=(n, n), format="lil"
        )
        blocks.append(M_i)  # for vn_i
        blocks.append(M_i.copy())  # for vb_i

    # Spacer contributions: for each edge, add implicit velocity coupling
    # to the diagonal blocks at interior nodes idx_L and idx_R (which
    # coincide for 1D spacers), using distinct normal (K_n, Cd_n, Jb) and
    # binormal (K_b, Cd_b, Jt) translational and rotational/torsional
    # parameters, and inject the explicit part of the reactions into Rvn/Rvb.

    
    for sp_d in spacer_data:
        idx_L = sp_d["interior_idx_left"]
        idx_R = sp_d.get("interior_idx_right")
        if idx_R is None:
            idx_R = idx_L
  
        full_L = idx_L + 1
        full_R = idx_R + 1

        for e in sp_d["edges"]:
            i = e["i"]
            j = e["j"]
            K_n = e["K_nd_n"]
            Cd_n = e["C_nd_n"]
            K_b = e["K_nd_b"]
            Cd_b = e["C_nd_b"]
            Jb = e["J_b_nd"]
            Jt = e["J_t_nd"]
            dn = e["delta_n"]
            db = e["delta_b"]

            a_i_L = alpha[i, full_L]
            a_i_R = alpha[i, full_R]
            a_j_L = alpha[j, full_L]
            a_j_R = alpha[j, full_R]

            coup_K_n = dt * 0.5 * (K_n * ht + Cd_n)
            coup_K_b = dt * 0.5 * (K_b * ht + Cd_b)
            coup_J_n = dt * 0.5 * (Jb * ht)
            coup_J_b = dt * 0.5 * (Jt * ht)

            M_i_vn = blocks[2 * i]
            M_j_vn = blocks[2 * j]
            M_i_vb = blocks[2 * i + 1]
            M_j_vb = blocks[2 * j + 1]

            # Normal component (vn)
            M_i_vn[idx_L, idx_L] += a_i_L * (coup_K_n + coup_J_n)
            M_i_vn[idx_L, idx_R] += a_i_L * (coup_K_n - coup_J_n)
            M_i_vn[idx_R, idx_L] += a_i_R * (coup_K_n - coup_J_n)
            M_i_vn[idx_R, idx_R] += a_i_R * (coup_K_n + coup_J_n)

            M_j_vn[idx_L, idx_L] += a_j_L * (coup_K_n + coup_J_n)
            M_j_vn[idx_L, idx_R] += a_j_L * (coup_K_n - coup_J_n)
            M_j_vn[idx_R, idx_L] += a_j_R * (coup_K_n - coup_J_n)
            M_j_vn[idx_R, idx_R] += a_j_R * (coup_K_n + coup_J_n)

            # Binormal component (vb)
            M_i_vb[idx_L, idx_L] += a_i_L * (coup_K_b + coup_J_b)
            M_i_vb[idx_L, idx_R] += a_i_L * (coup_K_b - coup_J_b)
            M_i_vb[idx_R, idx_L] += a_i_R * (coup_K_b - coup_J_b)
            M_i_vb[idx_R, idx_R] += a_i_R * (coup_K_b + coup_J_b)

            M_j_vb[idx_L, idx_L] += a_j_L * (coup_K_b + coup_J_b)
            M_j_vb[idx_L, idx_R] += a_j_L * (coup_K_b - coup_J_b)
            M_j_vb[idx_R, idx_L] += a_j_R * (coup_K_b - coup_J_b)
            M_j_vb[idx_R, idx_R] += a_j_R * (coup_K_b + coup_J_b)

     
            dun_2d = (un[i, full_L] + un[i, full_R]) - (un[j, full_L] + un[j, full_R]) - 2.0 * dn
            dvn_2d = (vn[i, full_L] + vn[i, full_R]) - (vn[j, full_L] + vn[j, full_R])
            dub_2d = (ub[i, full_L] + ub[i, full_R]) - (ub[j, full_L] + ub[j, full_R]) - 2.0 * db
            dvb_2d = (vb[i, full_L] + vb[i, full_R]) - (vb[j, full_L] + vb[j, full_R])

            f_i_n_trans = -K_n * dun_2d - 0.5 * (Cd_n + K_n * ht) * dvn_2d
            f_i_b_trans = -K_b * dub_2d - 0.5 * (Cd_b + K_b * ht) * dvb_2d

            dun_tors = (un[i, full_L] - un[i, full_R]) - (un[j, full_L] - un[j, full_R])
            dvn_tors = (vn[i, full_L] - vn[i, full_R]) - (vn[j, full_L] - vn[j, full_R])
            dub_tors = (ub[i, full_L] - ub[i, full_R]) - (ub[j, full_L] - ub[j, full_R])
            dvb_tors = (vb[i, full_L] - vb[i, full_R]) - (vb[j, full_L] - vb[j, full_R])

            f_i_n_tors_L = -Jb * dun_tors - 0.5 * Jb * ht * dvn_tors
            f_i_b_tors_L = -Jt * dub_tors - 0.5 * Jt * ht * dvb_tors

            Rvn[i, idx_L] += a_i_L * dt * (f_i_n_trans + f_i_n_tors_L)
            Rvn[j, idx_L] -= a_j_L * dt * (f_i_n_trans + f_i_n_tors_L)
            Rvb[i, idx_L] += a_i_L * dt * (f_i_b_trans + f_i_b_tors_L)
            Rvb[j, idx_L] -= a_j_L * dt * (f_i_b_trans + f_i_b_tors_L)

            Rvn[i, idx_R] += a_i_R * dt * (f_i_n_trans - f_i_n_tors_L)
            Rvn[j, idx_R] -= a_j_R * dt * (f_i_n_trans - f_i_n_tors_L)
            Rvb[i, idx_R] += a_i_R * dt * (f_i_b_trans - f_i_b_tors_L)
            Rvb[j, idx_R] -= a_j_R * dt * (f_i_b_trans - f_i_b_tors_L)

    # Assemble block-diagonal matrix, then inject off-diagonal spacer
    # couplings. Block ordering: [vn_0, vb_0, vn_1, vb_1, ...]
    M_block = scipy.sparse.block_diag(blocks, format="lil")

    for sp_d in spacer_data:
        idx_L = sp_d["interior_idx_left"]
        idx_R = sp_d.get("interior_idx_right")
        if idx_R is None:
            idx_R = idx_L

        for e in sp_d["edges"]:
            i = e["i"]
            j = e["j"]
            K_n = e["K_nd_n"]
            Cd_n = e["C_nd_n"]
            K_b = e["K_nd_b"]
            Cd_b = e["C_nd_b"]
            Jb = e["J_b_nd"]
            Jt = e["J_t_nd"]
            dn = e["delta_n"]
            db = e["delta_b"]

            a_i_L = alpha[i, full_L]
            a_i_R = alpha[i, full_R]
            a_j_L = alpha[j, full_L]
            a_j_R = alpha[j, full_R]

            coup_K_n = dt * 0.5 * (K_n * ht + Cd_n)
            coup_K_b = dt * 0.5 * (K_b * ht + Cd_b)
            coup_J_n = dt * 0.5 * (Jb * ht)
            coup_J_b = dt * 0.5 * (Jt * ht)


            base_i_vn =  (2 * i) * n
            base_j_vn = (2 * j) * n
            base_i_vb = (2 * i + 1) * n
            base_j_vb = (2 * j + 1) * n

            # Normal component (vn)
            M_block[base_i_vn + idx_L, base_j_vn + idx_L] -= a_i_L * (coup_K_n + coup_J_n)
            M_block[base_i_vn + idx_L, base_j_vn + idx_R] -= a_i_L * (coup_K_n - coup_J_n)
            M_block[base_i_vn + idx_R, base_j_vn + idx_L] -= a_i_R * (coup_K_n - coup_J_n)
            M_block[base_i_vn + idx_R, base_j_vn + idx_R] -= a_i_R * (coup_K_n + coup_J_n)

            M_block[base_j_vn + idx_L, base_i_vn + idx_L] -= a_j_L * (coup_K_n + coup_J_n)
            M_block[base_j_vn + idx_L, base_i_vn + idx_R] -= a_j_L * (coup_K_n - coup_J_n)
            M_block[base_j_vn + idx_R, base_i_vn + idx_L] -= a_j_R * (coup_K_n - coup_J_n)
            M_block[base_j_vn + idx_R, base_i_vn + idx_R] -= a_j_R * (coup_K_n + coup_J_n)

            # Binormal component (vb) 
            M_block[base_i_vb + idx_L, base_j_vb + idx_L] -= a_i_L * (coup_K_b + coup_J_b)
            M_block[base_i_vb + idx_L, base_j_vb + idx_R] -= a_i_L * (coup_K_b - coup_J_b)
            M_block[base_i_vb + idx_R, base_j_vb + idx_L] -= a_i_R * (coup_K_b - coup_J_b)
            M_block[base_i_vb + idx_R, base_j_vb + idx_R] -= a_i_R * (coup_K_b + coup_J_b)

            M_block[base_j_vb + idx_L, base_i_vb + idx_L] -= a_j_L * (coup_K_b + coup_J_b)
            M_block[base_j_vb + idx_L, base_i_vb + idx_R] -= a_j_L * (coup_K_b - coup_J_b)
            M_block[base_j_vb + idx_R, base_i_vb + idx_L] -= a_j_R * (coup_K_b - coup_J_b)
            M_block[base_j_vb + idx_R, base_i_vb + idx_R] -= a_j_R * (coup_K_b + coup_J_b)

    return M_block.tocsr(), Rvn, Rvb
