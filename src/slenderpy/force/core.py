"""Force models shared by the beam and cable solvers.

A force is any callable ``force(x, t, y, z, vy, vz) -> (fy, fz)``:

- ``x``: horizontal distance of each node from support 1 (m);
- ``t``: time (s);
- ``y``, ``z``: global position of each node (m), ``vy``, ``vz`` its global
  velocity (m/s);
- ``fy``, ``fz``: force per unit length (N/m) along global ``y`` and ``z``,
  as arrays of the nodes' shape or anything broadcastable to it.

The frame is the one of [](`slenderpy.simulation`): origin at support
1, ``x`` along the span, ``z`` upwards, ``y`` completing a right-handed triad.
The beam solver uses ``fz`` only; the cable solver projects both components on
its local normal and binormal.

The classes below are provided models; they can be summed with ``+``, and
summed with or multiplied by a float (applied to both components) or a tuple
``(cy, cz)`` (applied per component). A plain function with the same
signature is a valid force too, but cannot take part in ``+`` or ``*``.
"""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from slenderpy import _constant as _cst
from slenderpy.components import _check_positive

_GRAVITY = _cst._GRAVITY

def _check_finite(name: str, value: float) -> None:
    """Raise ValueError if value is not finite."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")

def _check_bundle(nc: int | None, c: int | None = None) -> None:
    """Validate optional bundle parameters nc and c."""
    if nc is None:
        if c not in (None, 0):
            raise ValueError("c can only be set when nc is specified")
        return
    if not isinstance(nc, int) or nc < 1:
        raise ValueError(f"nc must be an integer >= 1")
    if c is not None and (not isinstance(c, int) or not (0 <= c < nc)):
        raise ValueError(f"c must be an integer in [0, {nc - 1}]")

def _as_pair(value) -> tuple[float, float] | None:
    """``(y, z)`` pair from a real or a 2-tuple of reals, None otherwise."""
    if isinstance(value, numbers.Real):
        return float(value), float(value)
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(v, numbers.Real) for v in value)
    ):
        return float(value[0]), float(value[1])
    return None



class Force(ABC):
    """Base of the provided force models."""

    @abstractmethod
    def __call__(self, x, t, y, z, vy, vz):
        """Force per unit length ``(fy, fz)`` (N/m) at the nodes."""

    def __add__(self, other):
        pair = _as_pair(other)
        if pair is not None:
            other = Constant(*pair)
        if not isinstance(other, Force):
            return NotImplemented
        left = self.terms if isinstance(self, ForceSum) else (self,)
        right = other.terms if isinstance(other, ForceSum) else (other,)
        return ForceSum(left + right)

    __radd__ = __add__

    def __mul__(self, other):
        pair = _as_pair(other)
        if pair is None:
            return NotImplemented
        return Scaled(self, *pair)

    __rmul__ = __mul__


@dataclass(frozen=True)
class ForceSum(Force):
    """Sum of forces, built with ``+``.

    Attributes
    ----------
    terms
        The summed forces, flattened: ``a + b + c`` holds three terms.
    """

    terms: tuple[Force, ...]

    def __call__(self, x, t, y, z, vy, vz):
        fy, fz = 0.0, 0.0
        for term in self.terms:
            term_y, term_z = term(x, t, y, z, vy, vz)
            fy = fy + term_y
            fz = fz + term_z
        return fy, fz


@dataclass(frozen=True)
class Constant(Force):
    """Uniform force ``(fy, fz)``, built by adding a force and a constant.

    ``force + c`` adds ``c`` to both components, ``force + (cy, cz)`` adds
    ``cy`` to ``fy`` and ``cz`` to ``fz``.

    Attributes
    ----------
    fy
        Force per unit length along ``y`` (N/m).
    fz
        Force per unit length along ``z`` (N/m).
    nc
        Optional: number of cables in the Bundle. Default is None (no Bundle).
    c
        Optional: cable number on which the force is applied, if on a Bundle. 
        Default is None, the force is applied on every cable of the Bundle.
    """

    fy: float
    fz: float
    nc: int | None = None
    c: int | None = None

    def __post_init__(self) -> None:
        _check_finite("fy", self.fy)
        _check_finite("fz", self.fz)

    def __call__(self, x, t, y, z, vy, vz):
        x = np.asarray(x, dtype=float)

        if self.nc is None:
            return np.full_like(x, self.fy), np.full_like(x, self.fz)

        if self.c is None:
            return np.full((self.nc, x.size), self.fy, dtype=float), np.full((self.nc, x.size), self.fz, dtype=float)

        res_fz = np.zeros((self.nc, x.size), dtype=float)
        res_fz[self.c, :] = self.fz

        res_fy = np.zeros((self.nc, x.size), dtype=float)
        res_fy[self.c, :] = self.fy

        return res_fy, res_fz


@dataclass(frozen=True)
class Scaled(Force):
    """Force multiplied by constant factors, built with ``*``.

    ``c * force`` multiplies both components by ``c``, ``(cy, cz) * force``
    multiplies ``fy`` by ``cy`` and ``fz`` by ``cz``.

    Attributes
    ----------
    force
        The scaled force.
    factor_y
        Factor on ``fy``.
    factor_z
        Factor on ``fz``.
    """

    force: Force
    factor_y: float
    factor_z: float

    def __post_init__(self) -> None:
        _check_finite("factor_y", self.factor_y)
        _check_finite("factor_z", self.factor_z)

    def __call__(self, x, t, y, z, vy, vz):
        fy, fz = self.force(x, t, y, z, vy, vz)
        return self.factor_y * fy, self.factor_z * fz


@dataclass(frozen=True)
class Gravity(Force):
    """Weight of the structure, ``(0, -g * mass)``.

    For the beam only: the cable equilibrium already holds the weight, so the
    cable solver refuses this force.

    Attributes
    ----------
    mass
        Mass per unit length (kg/m).
    nc
        Optional: number of cables in the Bundle. Default is None (no Bundle).
        Gravity applied to every cable.
    """

    mass: float
    nc: int | None = None


    def __post_init__(self) -> None:
        _check_positive("mass", self.mass)

    def __call__(self, x, t, y, z, vy, vz):
        x = np.asarray(x, dtype=float)

        if self.nc is None:
            return np.zeros_like(x), np.full_like(x, -_GRAVITY * self.mass)

        res = np.full((self.nc, x.size), -_GRAVITY * self.mass, dtype=float)
        return np.zeros_like(res), res


def gravity_factor(force) -> float:
    """How many times a force applies the conductor weight.

    1 for a [](`~slenderpy.force.core.Gravity`), the sum over the terms of a
    sum, the vertical factor times the factor of the scaled force for a
    scaled one, 0 for any other force or a plain function. The solvers apply
    the weight of their point masses with this factor, so that they weigh
    whenever the conductor does.

    Parameters
    ----------
    force : callable or None
        A force of this module, a plain function or None.

    Returns
    -------
    float
        The factor; 0 when the force holds no ``Gravity``.
    """
    if isinstance(force, Gravity):
        return 1.0
    if isinstance(force, ForceSum):
        return sum(gravity_factor(term) for term in force.terms)
    if isinstance(force, Scaled):
        return force.factor_z * gravity_factor(force.force)
    return 0.0


@dataclass(frozen=True)
class PointExcitation(Force):
    """Sinusoidal vertical force applied at one node.

    The force ``amplitude * sin(2 pi frequency (t - t_start))`` (N) is applied,
    while ``t_start <= t <= t_end``, at the node nearest ``position``, never on
    a support node. It is spread over the half-cell
    ``w = (x[i+1] - x[i-1]) / 2`` of that node, so ``fz[i] * w`` is the
    applied force.

    ``w`` is measured in horizontal ``x``. The cable model integrates per unit
    arc length, longer by the local factor ``sqrt(1 + slope**2)``, so on a
    cable the applied force is larger by that factor (about 1% at typical
    slopes).

    Attributes
    ----------
    frequency
        Frequency (Hz).
    amplitude
        Amplitude (N); positive goes up first.
    position
        Horizontal distance from support 1 (m), at most the span length;
        checked when the force is evaluated, since the span is not known here.
    t_start
        Start of the excitation (s).
    t_end
        End of the excitation (s).
    axe:
        Optional: 0 = binormal, 1 = normal. Default is 1.
    nc
        Optional: number of cables in the Bundle. Default is None (no Bundle).
    c
        Optional: cable number on which the excitation is applied, if on a Bundle. Default is 0.
    L
        Optionnal: cable length. If precised, the amplitude is adimensionned by L.
    
    """

    frequency: float
    amplitude: float
    position: float
    t_start: float = 0.0
    t_end: float = math.inf
    axe: int = 1
    nc: int | None = None
    c: int = 0
    L: float | None = None


    def __post_init__(self) -> None:
        _check_positive("frequency", self.frequency)
        _check_finite("amplitude", self.amplitude)
        _check_finite("position", self.position)
        if self.position < 0.0:
            raise ValueError(f"position must be >= 0, got {self.position}")
        _check_finite("t_start", self.t_start)
        # written so that nan fails too
        if not self.t_end > self.t_start:
            raise ValueError(
                f"t_end ({self.t_end}) must be larger than t_start ({self.t_start})"
            )

    def __call__(self, x, t, y, z, vy, vz):
        x = np.asarray(x, dtype=float)
        # relative margin for the round-off of the last node position
        if self.position > x[-1] * (1.0 + 1.0e-12):
            raise ValueError(
                f"position ({self.position}) is past the span end ({x[-1]})"
            )
        fz = np.zeros_like(x)
        fy = np.zeros_like(x)
        if self.t_start <= t <= self.t_end:
            node = int(np.argmin(np.abs(x - self.position)))
            node = min(max(node, 1), x.size - 2)
            phase = 2.0 * np.pi * self.frequency * (t - self.t_start)
            if self.L is None:
                width = 0.5 * (x[node + 1] - x[node - 1])
                if self.axe == 1:
                    fz[node] = self.amplitude * np.sin(phase) / width
                else:
                    fy[node] = self.amplitude * np.sin(phase) / width
            else:
                if self.axe == 1:
                    fz[node] = self.amplitude * np.sin(phase) / self.L
                else:
                    fy[node] = self.amplitude * np.sin(phase) / self.L
        
        if self.nc is None:
            return fy, fz

        res_z = np.zeros((self.nc, x.size), dtype=fz.dtype)
        res_z[self.c, :] = fz
        res_y = np.zeros((self.nc, x.size), dtype=fy.dtype)
        res_y[self.c, :] = fy
        return res_y, res_z




@dataclass(frozen=True)
class AeroForceBundle(Force):
    """Wake-coupled aerodynamic force for a cable bundle.

    At each evaluation, determines per sub-conductor and per spatial node
    whether a sub-conductor lies in the wake of an upstream one using the
    instantaneous relative positions ``(y[i] - y[j], z[i] - z[j])`` in the
    freestream wind frame. Wake drag/lift coefficients are computed with
    the selected empirical model (``"wu"``, ``"price"``, or ``"diana"``);
    outside the wake, ``cd_windward`` and ``cl_windward`` are used.

    Intended for bundle configurations only: ``y``, ``z``, ``vy``, ``vz``
    must be 2D arrays of shape ``(nc, ns)``.

    Attributes
    ----------
    diameter
        Cable diameter (m), shared by all sub-conductors.
    wind
        Wind model providing ``velocity(x, t) -> (wy, wz)`` in m/s.
    aero_model
        Wake aerodynamic coefficient model: ``"wu"``, ``"price"``, or
        ``"diana"`` (case-insensitive). Default is ``"Price"``.
    air_density
        Air mass density (kg/m^3). Default is ``1.225``.
    cd_windward
        Drag coefficient for an exposed (windward) sub-conductor.
    cl_windward
        Lift coefficient for an exposed (windward) sub-conductor.
    """

    diameter: float
    wind: object
    aero_model: str = "Price"
    air_density: float = 1.225
    cd_windward: float = 1.0
    cl_windward: float = 0.0

    def __post_init__(self) -> None:
        _check_positive("diameter", self.diameter)
        _check_positive("air_density", self.air_density)
        _check_finite("cd_windward", self.cd_windward)
        _check_finite("cl_windward", self.cl_windward)

        model = self.aero_model.lower()
        if model not in ("wu", "price", "diana"):
            raise ValueError(
                f"Unknown aero_model: {self.aero_model!r}. "
                "Choose 'Wu', 'Price', or 'Diana'."
            )
        object.__setattr__(self, "aero_model", model)

    @staticmethod
    def wu2018_coefs(
        y_over_d: Union[float, np.ndarray],
        z_over_d: Union[float, np.ndarray],
        ) -> Tuple[np.ndarray, np.ndarray]:
        """Drag and lift coefficients of a leeward cylinder behind a windward one.

        Parameters
        ----------
        y_over_d : float or numpy.ndarray
            Streamwise distance from the windward cable, divided by the cable
            diameter. Must be positive (cable is downstream).
        z_over_d : float or numpy.ndarray
            Cross-stream distance from the windward cable axis, divided by the
            cable diameter.

        Returns
        -------
        cd, cl : numpy.ndarray
            Drag and lift coefficients of the leeward cable. Both arrays have
            the broadcasted shape of the inputs. The reference orientation is
            the freestream wind frame (drag along +y, lift along +z).

        Notes
        -----
        Implements equations A.1-A.2 of the note (Wu et al. 2018 fit)::

            cd = A  * (1 - exp(-a  * z^2 - b  * (y - c)))
            cl = A' * z * exp(-a' * (z - b') * (z + b') - c' * y)

        with A = 1.2, a = 0.27, b = 0.0272, c = -8.6745 for drag and
        A' = -0.75, a' = 0.4, b' = 0.6, c' = 0.1 for lift. The fit is valid for
        y/d in [4, 20] and |z/d| <= 5; values are still returned outside that
        envelope but their physical relevance is limited.
        """
        y = np.asarray(y_over_d, dtype=float)
        z = np.asarray(z_over_d, dtype=float)
        cd = _cst._WU_CD_A * (
            1.0 - np.exp(-_cst._WU_CD_a * z * z - _cst._WU_CD_b * (y - _cst._WU_CD_c))
        )
        cl = _cst._WU_CL_A * z * np.exp(
            -_cst._WU_CL_a * (z - _cst._WU_CL_b) * (z + _cst._WU_CL_b) - _cst._WU_CL_c * y
        )
        return cd, cl

    @staticmethod
    def price_coefs(
        y_over_d: np.ndarray, z_over_d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Drag and lift coefficients based on Price (1975)."""
        y, z = y_over_d, z_over_d

        # Drag
        a0 = _cst._b01 + _cst._b02 * y + _cst._b03 * (y**2)
        a2 = _cst._b21 + _cst._b22 * y + _cst._b23 * (y**2)
        a4 = _cst._b41 + _cst._b42 * y + _cst._b43 * (y**2)
        a6 = _cst._b61 + _cst._b62 * y + _cst._b63 * (y**2)
        a8 = _cst._b81 + _cst._b82 * y + _cst._b83 * (y**2)
        a10 = _cst._b101 + _cst._b102 * y + _cst._b103 * (y**2)
        cd = a10 * (z**10) + a8 * (z**8) + a6 * (z**6) + a4 * (z**4) + a2 * (z**2) + a0
        cd = np.where(np.abs(z) > 4, 1.2, cd)

        # Lift
        a1 = _cst._q11 + _cst._q12 * y + _cst._q13 * (y**2)
        a3 = _cst._q31 + _cst._q32 * y + _cst._q33 * (y**2)
        a5 = _cst._q51 + _cst._q52 * y + _cst._q53 * (y**2)
        a7 = _cst._q71 + _cst._q72 * y + _cst._q73 * (y**2)
        a9 = _cst._q91 + _cst._q92 * y + _cst._q93 * (y**2)
        cl = a1 * z + a3 * (z**3) + a5 * (z**5) + a7 * (z**7) + a9 * (z**9)
        cl = np.where(np.abs(z) > 4, 0.0, cl)

        return cd, cl

    @staticmethod
    def diana_coefs(
        y_over_d: Union[float, np.ndarray],
        z_over_d: Union[float, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Drag and lift coefficients based on Diana (1972)."""
        xi = np.asarray(y_over_d, dtype=float)
        z = np.asarray(z_over_d, dtype=float)
        eta = np.abs(z)

        # Drag
        poly_xi_d = _cst._DIANA_CD_XI0 + _cst._DIANA_CD_XI1 * xi + _cst._DIANA_CD_XI2 * xi**2
        poly_eta_d = (
            _cst._DIANA_CD_ETA0
            + _cst._DIANA_CD_ETA2 * eta**2
            + _cst._DIANA_CD_ETA3 * eta**3
            + _cst._DIANA_CD_ETA4 * eta**4
        )
        case1_d = _cst._DIANA_CD_0 - _cst._DIANA_CD_K1 * poly_xi_d * poly_eta_d
        case2_d = _cst._DIANA_CD_0 - _cst._DIANA_CD_K2 * poly_eta_d
        cd = np.where(
            (eta < _cst._DIANA_CD_ETA_MAX) & (np.abs(xi) < _cst._DIANA_CD_XI_SPLIT),
            case1_d,
            np.where(
                (eta < _cst._DIANA_CD_ETA_MAX) & (np.abs(xi) >= _cst._DIANA_CD_XI_SPLIT),
                case2_d,
                _cst._DIANA_CD_0,
            ),
        )

        # Lift
        poly_xi_l = _cst._DIANA_CL_XI0 + _cst._DIANA_CL_XI1 * xi + _cst._DIANA_CL_XI2 * xi**2
        poly_eta_l = (
            _cst._DIANA_CL_ETA2 * eta**2
            + _cst._DIANA_CL_ETA3 * eta**3
            + _cst._DIANA_CL_ETA4 * eta**4
            + _cst._DIANA_CL_ETA5 * eta**5
        )
        sign_z = np.sign(z)
        case1_l = poly_xi_l * poly_eta_l * sign_z
        case2_l = _cst._DIANA_CL_K2 * poly_eta_l * sign_z
        cl = np.where(
            (eta < _cst._DIANA_CL_ETA_MAX) & (xi < _cst._DIANA_CL_XI_SPLIT),
            case1_l,
            np.where(
                (eta < _cst._DIANA_CL_ETA_MAX) & (xi >= _cst._DIANA_CL_XI_SPLIT),
                case2_l,
                0.0,
            ),
        )

        return cd, cl


    def _wake_coefs(
        self,
        y_over_d: np.ndarray,
        z_over_d: np.ndarray,) -> Tuple[np.ndarray, np.ndarray]:
        if self.aero_model == "wu":
            return self.wu2018_coefs(y_over_d, z_over_d)
        if self.aero_model == "price":
            return self.price_coefs(y_over_d, z_over_d)
        return self.diana_coefs(y_over_d, z_over_d)

    def __call__(self, x, t, y, z, vy, vz):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        z = np.asarray(z, dtype=float)
        vy = np.asarray(vy, dtype=float)
        vz = np.asarray(vz, dtype=float)

        if y.ndim != 2 or y.shape[1] != x.size:
            raise ValueError(
                f"AeroForceBundle expects 2D bundle state arrays of shape "
                f"(nc, {x.size}), got {y.shape}")
        if not (z.shape == vy.shape == vz.shape == y.shape):
            raise ValueError("y, z, vy, vz must all have the same shape (nc, ns)")

        nc = y.shape[0]
        fy = np.zeros((nc, x.size), dtype=float)
        fz = np.zeros((nc, x.size), dtype=float)

        wy, wz = self.wind.velocity(x, t)
        wB = np.broadcast_to(np.asarray(wy, dtype=float), x.shape)
        wN = np.broadcast_to(np.asarray(wz, dtype=float), x.shape)

        w_norm = np.hypot(wN, wB)
        valid_w = w_norm > 1e-12
        if not np.any(valid_w):
            return fy, fz

        w_norm_safe = np.where(valid_w, w_norm, 1.0)

        # Determine, per cable i and per node, the closest upstream cable.
        upstream_idx = -np.ones((nc, x.size), dtype=int)
        y_rel_min = np.full((nc, x.size), np.inf)
        z_rel_eff = np.zeros((nc, x.size))

        for i in range(nc):
            for j in range(nc):
                if i == j:
                    continue
                dB = y[i] - y[j]
                dN = z[i] - z[j]
                y_rel = (dN * wN + dB * wB) / w_norm_safe
                z_rel = (-dN * wB + dB * wN) / w_norm_safe
                yd = y_rel / self.diameter
                zd = z_rel / self.diameter

                in_wake = (
                    valid_w
                    & (yd > 0.0)
                    & (yd <= 30.0)
                    & (np.abs(zd) <= 6.0)
                )
                closer = in_wake & (y_rel < y_rel_min[i])
                upstream_idx[i, closer] = j
                y_rel_min[i, closer] = y_rel[closer]
                z_rel_eff[i, closer] = z_rel[closer]

        for i in range(nc):
            w_rel_B = wB - vy[i]
            w_rel_N = wN - vz[i]
            w_rel = np.hypot(w_rel_N, w_rel_B)

            cd = np.full_like(x, float(self.cd_windward))
            cl = np.full_like(x, float(self.cl_windward))
            mask = upstream_idx[i] >= 0
            if np.any(mask):
                yd_wake = y_rel_min[i, mask] / self.diameter
                zd_wake = z_rel_eff[i, mask] / self.diameter
                cd[mask], cl[mask] = self._wake_coefs(yd_wake, zd_wake)

            q = 0.5 * self.air_density * self.diameter * w_rel
            fy[i] = q * (w_rel_B * cd + w_rel_N * cl)
            fz[i] = q * (w_rel_N * cd - w_rel_B * cl)

        return fy, fz