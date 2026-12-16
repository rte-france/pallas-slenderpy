"""Single-conductor dynamic cable model.

This module provides ``Cable``, a self-contained data container for the
parameters of a single suspended conductor under tension. It exposes the
non-dimensional wave-speed parameters used by the bundle solver and a
single-cable convenience entry point ``Cable.solve`` that delegates to a
degenerate :class:`~slenderpy.cable.bundle.bundle.Bundle` with one
sub-conductor and no spacers.

The physics and the Newmark beta=1/4 integration scheme match the legacy
solver in :mod:`slenderpy.cable`, but the implementation is independent:
this module does not import any private helpers from :mod:`slenderpy.cable`
or :mod:`slenderpy._cable_utils`. The public ``fdm_utils`` finite-difference
operators are shared because they are stable.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, TYPE_CHECKING

import numpy as np

from slenderpy import floatArray
from slenderpy._constant import _GRAVITY
from slenderpy.cable.static import catenary

if TYPE_CHECKING:
    from slenderpy import simulation


class Cable:
    """Suspended conductor under axial tension.

    Parameters
    ----------
    mass : float
        Linear mass (kg/m).
    diameter : float
        Conductor diameter (m). Kept for completeness; aerodynamic models
        provided by the user may depend on it.
    EA : float
        Axial stiffness (N).
    spanlength : float
        Span length (m).
    tension : float
        Mechanical tension at the support (N).
    h : float, optional
        Height difference between supports (m). Default 0.
    g : float, optional
        Gravitational acceleration (m/s**2). Default 9.81.
    """

    def __init__(
        self,
        mass: float,
        diameter: float,
        EA: float,
        spanlength: float,
        tension: float,
        h: float = 0.0,
        g: float = _GRAVITY,
    ) -> None:
        if mass <= 0.0:
            raise ValueError("mass must be positive")
        if diameter <= 0.0:
            raise ValueError("diameter must be positive")
        if EA <= 0.0:
            raise ValueError("EA must be positive")
        if spanlength <= 0.0:
            raise ValueError("length must be positive")
        if tension <= 0.0:
            raise ValueError("tension must be positive")
        if g <= 0.0:
            raise ValueError("g must be positive")

        self.mass = mass
        self.diameter = diameter
        self.EA = EA
        self.spanlength = spanlength
        self.tension = tension
        self.h = h
        self.g = g

        self.length = catenary.length(
                        lspan = spanlength,
                        tension = tension,
                        sld = h,
                        linm = mass,
                        g = g,)

    @property
    def tAd(self) -> float:
        """Characteristic time scale used for non-dimensionalisation."""
        return float(np.sqrt(self.length / self.g))

    @property
    def uAd(self) -> float:
        """Characteristic velocity scale used for non-dimensionalisation."""
        return self.length / self.tAd

    @property
    def vt2(self) -> float:
        """Non-dimensional transverse wave-speed squared (vt2 = H/(m*g*L))."""
        return self.tension / (self.mass * self.g * self.length)

    @property
    def vl2(self) -> float:
        """Non-dimensional longitudinal wave-speed squared (vl2 = EA/(m*g*L))."""
        return self.EA / (self.mass * self.g * self.length)





    def static_shape(self, s: floatArray) -> floatArray:
        """Catenary rest shape at curvilinear span abscissae ``s`` in [0, 1].

        Convenience wrapper over :func:`slenderpy.cable.static.catenary.shape`.

        Parameters
        ----------
        s : numpy.ndarray
            Normalized curvilinear positions in [0, 1].

        Returns
        -------
        numpy.ndarray
            Static vertical displacement (m) at each ``s``, relative to the
            straight chord between supports.
        """
        x = s * self.length
        return catenary.shape(x, self.length, self.tension, self.h, self.mass, g=self.g)

