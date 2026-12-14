"""Frozen dataclasses describing a conductor and a span.

These value objects group the physical parameters shared by the cable and beam
models of ``slenderpy``. Most parameters are common to both models; a
few are model-specific and default to ``None``:

    - ``axial_stiffness`` is used by the cable model only.
    - ``ei_min``, ``ei_max`` and ``beta_flexion`` describe the beam bending behavior;
      the choice between a constant-``EI`` and a Bouc-Wen sub-model is made by
      the solvers, not by the data.
    - ``boundary_conditions`` is used by the beam model only.

``PointMasses`` describes masses attached along a span; the dynamic solvers
take it as their ``point_masses`` argument.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from slenderpy.boundary_condition import BoundaryCondition


def _check_positive(name: str, value: float) -> None:
    """Raise ValueError if value is not a finite value strictly greater than 0."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite value > 0, got {value}")


def _check_optional_positive(name: str, value: float | None) -> None:
    """Raise ValueError if value is provided and not strictly positive."""
    if value is not None:
        _check_positive(name, value)


@dataclass(frozen=True)
class Conductor:
    """Physical properties of a conductor, expressed per unit length.

    Attributes
    ----------
    mass
        Linear mass, i.e. mass per unit length (kg/m).
    diameter
        Conductor diameter (m). Used by dynamic-force computations.
    axial_stiffness
        Axial stiffness EA (N). Cable model only.
    ei_min
        Minimum bending stiffness (N.m^2). Beam model.
    ei_max
        Maximum bending stiffness (N.m^2). Beam model.
    beta_flexion
        Flexion compliance (J^-1). Beam model (Bouc-Wen); the
        critical curvature is derived as chi0 = beta_flexion * tension.
    thermal_expansion
        Linear thermal-expansion coefficient alpha (1/K).
        Cable thermal computations only.
    """

    mass: float
    diameter: float | None = None
    axial_stiffness: float | None = None
    ei_min: float | None = None
    ei_max: float | None = None
    beta_flexion: float | None = None
    thermal_expansion: float | None = None

    def __post_init__(self) -> None:
        _check_positive("mass", self.mass)
        _check_optional_positive("diameter", self.diameter)
        _check_optional_positive("axial_stiffness", self.axial_stiffness)
        _check_optional_positive("ei_min", self.ei_min)
        _check_optional_positive("ei_max", self.ei_max)
        _check_optional_positive("beta_flexion", self.beta_flexion)
        if (
            self.ei_min is not None
            and self.ei_max is not None
            and self.ei_max < self.ei_min
        ):
            raise ValueError(
                f"ei_max ({self.ei_max}) must be >= ei_min ({self.ei_min})"
            )


@dataclass(frozen=True)
class Span:
    """Geometry and loading of a span.

    Attributes
    ----------
    length
        Span length (m).
    tension
        Mechanical tension (N).
    sld
        Support level difference between the two supports (m). May be
        negative; the sign encodes which support is higher.
    boundary_conditions
        Boundary conditions for the beam model. ``None``
        for the cable model.
    """

    length: float
    tension: float
    sld: float = 0.0
    boundary_conditions: BoundaryCondition | None = None

    def __post_init__(self) -> None:
        _check_positive("length", self.length)
        _check_positive("tension", self.tension)
        if not math.isfinite(self.sld):
            raise ValueError(f"sld must be finite, got {self.sld}")


@dataclass(frozen=True)
class PointMasses:
    """Masses attached at points of a span, e.g. dampers or markers.

    They add to the inertia of the conductor and, when the conductor weight
    is taken into account, to its weight. Each mass is spread on the two
    nodes around its position, in proportion to the distance, then divided
    by the half-cell length of the node to give a mass per unit length (see
    ``lineic``).

    Attributes
    ----------
    positions
        Horizontal distance of each mass from support 1 (m), at most the span
        length; checked by ``lineic``, since the span is not known here.
    masses
        The masses (kg), in the order of ``positions``.
    """

    positions: tuple[float, ...]
    masses: tuple[float, ...]

    def __post_init__(self) -> None:
        positions = tuple(float(p) for p in self.positions)
        masses = tuple(float(m) for m in self.masses)
        if len(positions) != len(masses):
            raise ValueError(
                f"{len(positions)} positions for {len(masses)} masses: "
                "one position per mass is needed"
            )
        for position, mass in zip(positions, masses):
            # written so that nan fails too
            if not 0.0 <= position < math.inf:
                raise ValueError(f"position must be finite and >= 0, got {position}")
            if not 0.0 <= mass < math.inf:
                raise ValueError(f"mass must be finite and >= 0, got {mass}")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "masses", masses)

    def lineic(self, x: np.ndarray, s: np.ndarray | None = None) -> np.ndarray:
        """Mass per unit length of the point masses at the nodes (kg/m).

        Parameters
        ----------
        x : np.ndarray
            Horizontal distance of the nodes from support 1 (m), increasing,
            the last node being support 2.
        s : np.ndarray, optional
            Coordinate in which the mass per unit length is measured, e.g.
            the arc length for a cable. Default ``x``.

        Returns
        -------
        np.ndarray
            ``lineic[i] * w[i]`` is the mass carried by node ``i``, ``w`` being
            the half-cell ``(s[i+1] - s[i-1]) / 2`` (half of it at the ends).
            The sum over the nodes of ``lineic * w`` is the total mass.
        """
        x = np.asarray(x, dtype=float)
        s = x if s is None else np.asarray(s, dtype=float)
        carried = np.zeros_like(x)
        for position, mass in zip(self.positions, self.masses):
            # relative margin for the round-off of the last node position
            if position > x[-1] * (1.0 + 1.0e-12):
                raise ValueError(
                    f"position ({position}) is past the span end ({x[-1]})"
                )
            low = min(int(np.searchsorted(x, position, side="right")) - 1, x.size - 2)
            share = (position - x[low]) / (x[low + 1] - x[low])
            carried[low] += (1.0 - share) * mass
            carried[low + 1] += share * mass
        cell = np.empty_like(s)
        cell[1:-1] = 0.5 * (s[2:] - s[:-2])
        cell[0] = 0.5 * (s[1] - s[0])
        cell[-1] = 0.5 * (s[-1] - s[-2])
        return carried / cell
