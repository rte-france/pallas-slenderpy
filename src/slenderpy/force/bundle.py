"""Forces on a bundle of conductors.

The bundle solver [](`slenderpy.cable.bundle`) calls its force once for all the
sub-conductors, with the interface of [](`slenderpy.force.core`) and arrays of
shape ``(n_conductors, ns)``: ``x``, ``y``, ``z``, ``vy``, ``vz`` as well as the
returned ``(fy, fz)``. A force computed node by node, such as
[](`~slenderpy.force.wind.WindDrag`), applies to every sub-conductor as is;
[](`~slenderpy.force.bundle.PerConductor`) gives each one its own force, and
[](`~slenderpy.force.bundle.WakeDrag`) is the drag with the wake of the upstream
sub-conductors.

The wake coefficients are fits of the mean drag and lift of a leeward cylinder,
as functions of its position from the windward one, in diameters: ``y`` along
the wind and ``z`` across it. All three tend to the isolated
cylinder, ``cd = 1.2`` and ``cl = 0``, away from the wake axis. They hold ``y``
to the range where they behave (from 4, up to 20 for ``wu2018`` and ``price``):
further, the polynomials of ``price`` give a lift that grows with the distance.

[Snegovskiy2010] Snegovskiy, thesis on wake-induced vibrations of bundles, 2010.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from slenderpy.components import _check_positive
from slenderpy.force.air import Air
from slenderpy.force.core import Force, gravity_factor

# drag coefficient of an isolated cylinder in the three fits
_CD_ISOLATED = 1.2

# a conductor is in the wake of another one when it is at most this far from
# it along and across the wind, in diameters
_WAKE_LENGTH = 30.0
_WAKE_HALF_WIDTH = 6.0

# coefficients of z^0, z^2 ... z^10 in the drag and of z, z^3 ... z^9 in the
# lift of price, one row each, as polynomials in y of increasing degree;
# [Snegovskiy2010], annex A, p. 150 and 151
_PRICE_DRAG = np.array(
    [
        [2.323294982163092e-1, 2.844681316572165e-2, -3.831362667418982e-4],
        [7.264297381642306e-1, -7.129965014332403e-2, 2.002378704380350e-3],
        [-1.628227576498350e-1, 1.950084905957192e-2, -5.952414931982878e-4],
        [1.536080273957189e-2, -1.930079534172798e-3, 5.979023476687854e-5],
        [-6.428424055644690e-4, 7.929895962013830e-5, -2.403369109975760e-6],
        [9.761759132226317e-6, -1.116095087816932e-6, 3.173009934540457e-8],
    ]
)
_PRICE_LIFT = np.array(
    [
        [-9.366116523539152e-1, 9.453571110216909e-2, -2.571093910023341e-3],
        [3.622073725080496e-1, -4.049373525837849e-2, 1.147815561818735e-3],
        [-4.904551885931337e-2, 5.781434477530589e-3, -1.684462803797870e-4],
        [2.815451239687794e-3, -3.411751082960935e-4, 1.009254549253525e-5],
        [-5.853126807000320e-5, 7.187070581552582e-6, -2.140673043868416e-7],
    ]
)


def wu2018(y, z):
    """Wake coefficients fitted on the results of Wu et al. (2018).

    ``cd = 1.2 (1 - exp(-0.27 z^2 - 0.0272 (y + 8.6745)))`` and
    ``cl = -0.75 z exp(-0.4 (z^2 - 0.36) - 0.1 y)``, fitted for ``y`` in
    [4, 20] and ``|z| <= 5``. The [paper](https://doi.org/10.1098/rsos.180011)
    gives curves, computed by CFD, and no closed form: this fit is not from it.

    Parameters
    ----------
    y, z : numpy.ndarray
        Position from the windward cylinder along and across the wind, in
        diameters; ``y`` is held to [4, 20].

    Returns
    -------
    tuple of numpy.ndarray
        Drag coefficient, along the wind, and lift coefficient, along ``z``.
    """
    y = np.clip(y, 4.0, 20.0)
    cd = _CD_ISOLATED * (1.0 - np.exp(-0.27 * z**2 - 0.0272 * (y + 8.6745)))
    cl = -0.75 * z * np.exp(-0.4 * (z**2 - 0.36) - 0.1 * y)
    return cd, cl


def price(y, z):
    """Wake coefficients of Price (1975), polynomials of [Snegovskiy2010].

    Parameters
    ----------
    y, z : numpy.ndarray
        Position from the windward cylinder along and across the wind, in
        diameters; ``y`` is held to [4, 20]. Isolated cylinder for
        ``|z| > 4``.

    Returns
    -------
    tuple of numpy.ndarray
        Drag coefficient, along the wind, and lift coefficient, along ``z``.
    """
    y = np.clip(y, 4.0, 20.0)
    polyval = np.polynomial.polynomial.polyval
    cd = polyval(z**2, polyval(y, _PRICE_DRAG.T), tensor=False)
    cl = z * polyval(z**2, polyval(y, _PRICE_LIFT.T), tensor=False)
    far = np.abs(z) > 4.0
    return np.where(far, _CD_ISOLATED, cd), np.where(far, 0.0, cl)


def diana(y, z):
    """Wake coefficients of Diana (1972).

    Parameters
    ----------
    y, z : numpy.ndarray
        Position from the windward cylinder along and across the wind, in
        diameters; ``y`` is held to at least 4. Isolated cylinder for
        ``|z| >= 3`` (drag) and ``|z| >= 3.66`` (lift).

    Returns
    -------
    tuple of numpy.ndarray
        Drag coefficient, along the wind, and lift coefficient, along ``z``.
    """
    y = np.maximum(y, 4.0)
    h = np.abs(z)
    along = np.where(
        y < 25.0, 1.605e-2 * (1.215 - 7.2e-2 * y + 1.44e-3 * y**2), 0.5056e-2
    )
    across = 74.0 - 0.712 * h**2 - 10.5 * h**3 + 2.66 * h**4
    cd = _CD_ISOLATED - np.where(h < 3.0, along * across, 0.0)

    along = np.where(y < 26.6, -1.78 + 0.127 * y - 2.38e-3 * y**2, -0.08)
    across = 0.928 * h**2 - 0.827 * h**3 + 0.244 * h**4 - 0.0239 * h**5
    cl = np.where(h < 3.66, along * across, 0.0) * np.sign(z)
    return cd, cl


WAKE_MODELS = {"wu2018": wu2018, "price": price, "diana": diana}


@dataclass(frozen=True)
class PerConductor(Force):
    """One force per sub-conductor of a bundle.

    Each force is called with the nodes of its own sub-conductor, arrays of
    shape ``(ns,)``, so any force of a single cable can be used.

    Attributes
    ----------
    forces
        One force, or None for no force, per sub-conductor, in the order of
        the bundle.
    """

    forces: tuple

    def __post_init__(self) -> None:
        object.__setattr__(self, "forces", tuple(self.forces))
        if any(gravity_factor(force) != 0.0 for force in self.forces):
            raise ValueError(
                "the forces of a bundle must not include Gravity: the weight is "
                "already in the catenary equilibrium the model is written around"
            )

    def __call__(self, x, t, y, z, vy, vz):
        if len(self.forces) != len(x):
            raise ValueError(f"{len(self.forces)} forces for {len(x)} conductors")
        fy, fz = np.zeros_like(x), np.zeros_like(x)
        for i, force in enumerate(self.forces):
            if force is not None:
                fy[i], fz[i] = force(x[i], t, y[i], z[i], vy[i], vz[i])
        return fy, fz


@dataclass(frozen=True)
class WakeDrag(Force):
    """Wind drag on a bundle, with the wake of the upstream sub-conductors.

    At each node, a sub-conductor is in the wake of another one when it lies
    downstream of it, at most 30 diameters along the wind and 6 across; the
    closest one upstream counts. Its position in the wake, in the directions
    of the wind, gives its drag and lift coefficients (``cd``, ``cl``); they
    are ``drag_coefficient`` and 0 out of any wake. With ``r`` the wind
    relative to the moving conductor and ``r'`` the same vector turned by +90
    degrees from ``y`` to ``z``, the force per unit length is ``0.5 * rho *
    diameter * |r| * (cd * r + cl * r')``.

    The wake is quasi-steady: it follows the positions without delay.

    Attributes
    ----------
    diameter
        Diameter of the sub-conductors (m).
    wind
        Any object with ``velocity(x, t) -> (wy, wz)``.
    model
        Wake coefficients: ``"wu2018"``, ``"price"`` or ``"diana"``.
    drag_coefficient
        Drag coefficient out of the wakes. Default 1.2, the value the three
        models reach at the edge of the wake.
    air
        Air state, for the density.
    """

    diameter: float
    wind: object
    model: str = "price"
    drag_coefficient: float = _CD_ISOLATED
    air: Air = field(default_factory=Air)

    def __post_init__(self) -> None:
        _check_positive("diameter", self.diameter)
        _check_positive("drag_coefficient", self.drag_coefficient)
        if self.model not in WAKE_MODELS:
            raise ValueError(
                f"unknown wake model {self.model!r}, expected one of "
                f"{', '.join(WAKE_MODELS)}"
            )

    def _coefficients(self, y, z, wy, wz):
        """Drag and lift coefficients of every conductor at every node."""
        speed = np.hypot(wy, wz)
        blown = speed > 0.0
        # wind direction; any one will do without wind, where nothing is in a wake
        ey = np.divide(wy, speed, out=np.ones_like(speed), where=blown)
        ez = np.divide(wz, speed, out=np.zeros_like(speed), where=blown)

        # position of each conductor (first axis) from each other one (second)
        dy = (y[:, None] - y[None, :]) / self.diameter
        dz = (z[:, None] - z[None, :]) / self.diameter
        along = dy * ey[:, None] + dz * ez[:, None]
        across = dz * ey[:, None] - dy * ez[:, None]
        in_wake = (
            blown[:, None]
            & (along > 0.0)
            & (along <= _WAKE_LENGTH)
            & (np.abs(across) <= _WAKE_HALF_WIDTH)
        )
        along = np.where(in_wake, along, np.inf)
        closest = np.argmin(along, axis=1)[:, None]
        along = np.take_along_axis(along, closest, axis=1)[:, 0]
        across = np.take_along_axis(across, closest, axis=1)[:, 0]

        cd = np.full_like(speed, self.drag_coefficient)
        cl = np.zeros_like(speed)
        shielded = np.isfinite(along)
        cd[shielded], cl[shielded] = WAKE_MODELS[self.model](
            along[shielded], across[shielded]
        )
        return cd, cl

    def __call__(self, x, t, y, z, vy, vz):
        if np.ndim(y) != 2:
            raise ValueError(
                "WakeDrag applies to a bundle: y, z, vy and vz must have shape "
                f"(n_conductors, ns), got {np.shape(y)}"
            )
        wy, wz = (
            np.broadcast_to(np.asarray(w, dtype=float), y.shape)
            for w in self.wind.velocity(x, t)
        )
        cd, cl = self._coefficients(y, z, wy, wz)
        ry, rz = wy - vy, wz - vz
        gamma = 0.5 * self.air.density * self.diameter * np.hypot(ry, rz)
        return gamma * (cd * ry - cl * rz), gamma * (cd * rz + cl * ry)
