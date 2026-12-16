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
take it as their ``point_masses`` argument. ``Bundle`` groups the
sub-conductors of a phase with the ``Spacer`` objects, made of ``SpacerEdge``
links, that couple them; it is solved by [](`slenderpy.cable.bundle`).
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


def _check_non_negative(name: str, value: float) -> None:
    """Raise ValueError if value is not a finite value >= 0."""
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite value >= 0, got {value}")


def _as_offset(name: str, value) -> tuple[float, float]:
    """``(y, z)`` pair of finite floats, ValueError otherwise."""
    pair = tuple(float(v) for v in value)
    if len(pair) != 2 or not all(math.isfinite(v) for v in pair):
        raise ValueError(f"{name} must be a pair (y, z) of finite values, got {value}")
    return pair


@dataclass(frozen=True)
class SpacerEdge:
    """Link of a spacer between two sub-conductors of a bundle.

    A linear spring and dashpot on the relative displacement of the two
    sub-conductors, in their local triad: ``n`` is the in-plane normal (close
    to vertical) and ``b`` the binormal (horizontal, across the span).

    Attributes
    ----------
    i, j
        Indices of the two sub-conductors, from 0.
    k_n, k_b
        Translational stiffness along the normal and the binormal (N/m).
    c_n, c_b
        Translational damping along the normal and the binormal (N.s/m).
    j_b, j_n
        Rotational stiffness about the binormal (relative slope in the plane
        of the span) and about the normal (relative slope out of plane)
        (N.m/rad). They act between the two clamps of a spacer, which must
        have a ``width``.
    mass
        Mass of the link (kg), half of it carried by each sub-conductor.
    rest
        Position ``(y, z)`` (m) of ``j`` relative to ``i`` at which the
        translational springs are relaxed. Default None, their relative
        position when hung without spacers: the spacer then only resists
        motions from that configuration.
    """

    i: int
    j: int
    k_n: float
    k_b: float
    c_n: float = 0.0
    c_b: float = 0.0
    j_b: float = 0.0
    j_n: float = 0.0
    mass: float = 0.0
    rest: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("i", "j"):
            value = getattr(self, name)
            if int(value) != value or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value}")
        if self.i == self.j:
            raise ValueError(f"i and j must differ, got {self.i} twice")
        for name in ("k_n", "k_b", "c_n", "c_b", "j_b", "j_n", "mass"):
            _check_non_negative(name, getattr(self, name))
        if self.rest is not None:
            object.__setattr__(self, "rest", _as_offset("rest", self.rest))


@dataclass(frozen=True)
class Spacer:
    """Spacer linking the sub-conductors of a bundle at one position.

    Attributes
    ----------
    position
        Horizontal distance of its centre from support 1 (m).
    edges
        The linked pairs: one for a twin bundle, a cycle for a ring, all the
        pairs of the hub for a star.
    width
        Distance between its two clamps along the span (m), at ``position -
        width / 2`` and ``position + width / 2``. Default 0, a single
        attachment point.
    """

    position: float
    edges: tuple[SpacerEdge, ...]
    width: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "edges", tuple(self.edges))
        _check_positive("position", self.position)
        _check_non_negative("width", self.width)
        if self.position <= 0.5 * self.width:
            raise ValueError(
                f"position ({self.position}) must be more than half the width "
                f"({self.width}) from support 1"
            )
        if not self.edges:
            raise ValueError("a spacer needs at least one edge")
        if self.width == 0.0 and any(e.j_b > 0.0 or e.j_n > 0.0 for e in self.edges):
            raise ValueError("a rotational stiffness needs a spacer width > 0")


@dataclass(frozen=True)
class Bundle:
    """Sub-conductors of one phase, coupled by spacers.

    Attributes
    ----------
    conductor
        Properties shared by all the sub-conductors.
    spans
        Span of each sub-conductor: same length, the tensions and support
        level differences may differ.
    offsets
        Position ``(y, z)`` (m) of support 1 of each sub-conductor in the
        global frame.
    spacers
        The spacers; default none, independent cables.
    """

    conductor: Conductor
    spans: tuple[Span, ...]
    offsets: tuple[tuple[float, float], ...]
    spacers: tuple[Spacer, ...] = ()

    def __post_init__(self) -> None:
        offsets = tuple(_as_offset("offset", offset) for offset in self.offsets)
        object.__setattr__(self, "spans", tuple(self.spans))
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "spacers", tuple(self.spacers))
        if not self.spans:
            raise ValueError("a bundle needs at least one span")
        if len(self.offsets) != len(self.spans):
            raise ValueError(
                f"{len(self.offsets)} offsets for {len(self.spans)} spans: "
                "one offset per sub-conductor is needed"
            )
        length = self.spans[0].length
        if any(span.length != length for span in self.spans):
            raise ValueError("the spans of a bundle must have the same length")
        for spacer in self.spacers:
            if spacer.position + 0.5 * spacer.width >= length:
                raise ValueError(
                    f"spacer at {spacer.position} m is not inside the span ({length} m)"
                )
            for edge in spacer.edges:
                if max(edge.i, edge.j) >= len(self.spans):
                    raise ValueError(
                        f"edge ({edge.i}, {edge.j}) for {len(self.spans)} sub-conductors"
                    )
