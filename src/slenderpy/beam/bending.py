"""Bending-moment law of a beam, as an operator on the curvature.

Three models share the same interface: a constant bending stiffness, the
Bouc-Wen envelope whose tangent stiffness falls from ``ei_max`` at rest to
``ei_min`` once the curvature exceeds a critical value, and its bilinear limit,
whose tangent drops from ``ei_max`` to ``ei_min`` at that value. All expose
[](`~slenderpy.beam.bending.Bending.moment`) and [](`~slenderpy.beam.bending.Bending.tangent`), the latter being the
``dM/dcurvature`` the Newton iterations of the static solver need, plus the
``Bending.ei_linear`` the linear part of the scheme is assembled with. Use
[](`~slenderpy.beam.bending.create`) to resolve one from a ``(conductor, span, model)`` triplet.

[](`~slenderpy.beam.bending.Bending.moment`) and [](`~slenderpy.beam.bending.Bending.tangent`) are envelopes in the
curvature alone, which is what a static solve needs. A time-domain solve uses
the second group -- [](`~slenderpy.beam.bending.Bending.dynamic_moment`),
[](`~slenderpy.beam.bending.Bending.update_eta`), [](`~slenderpy.beam.bending.Bending.dynamic_tangent`) and
[](`~slenderpy.beam.bending.Bending.initial_eta`) -- where the Bouc-Wen hysteresis is carried by a
state variable ``eta`` bounded by 1 rather than by the curvature history (the
bilinear law shares that state variable). The constant law implements that group trivially, with no state, so a solver can
drive either model through the same calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

import numpy as np

from slenderpy.components import Conductor, Span


class BendingModel(str, Enum):
    """Bending-stiffness model used by the solvers."""

    CONSTANT = "constant"
    VARYING = "varying"
    BILINEAR = "bilinear"


class Bending(ABC):
    """Bending-moment law, as a function of the curvature.

    Subclasses implement [](`~slenderpy.beam.bending.Bending.moment`) and [](`~slenderpy.beam.bending.Bending.tangent`) for one model, and
    pass the stiffness of the linear part of the law to this constructor.

    Parameters
    ----------
    ei_linear : float
        Stiffness of the linear part of the law, i.e. the bending stiffness the
        ``D4`` term of the scheme is assembled with. The remainder of the law is
        carried by the nonlinear residual.

    Attributes
    ----------
    ei_linear : float
        The stiffness passed at construction.
    """

    # laws carrying an internal state override this; a solver uses it to tell
    # whether a step needs an iteration at all
    hysteretic = False

    def __init__(self, ei_linear: float) -> None:
        self.ei_linear = ei_linear

    @abstractmethod
    def moment(
        self, curvature: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Bending moment at the given curvature.

        Parameters
        ----------
        curvature : np.ndarray
            Curvature, of any shape.
        branch : np.ndarray or None, optional
            Branch to evaluate the law on, from
            [](`~slenderpy.beam.bending.Bending.static_branch`). Default the
            branch of ``curvature`` itself.

        Returns
        -------
        np.ndarray
            Bending moment, with the shape of ``curvature``.
        """

    @abstractmethod
    def tangent(
        self, curvature: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Tangent stiffness ``dM/dcurvature`` at the given curvature.

        Parameters
        ----------
        curvature : np.ndarray
            Curvature, of any shape.
        branch : np.ndarray or None, optional
            Branch to evaluate the law on, from
            [](`~slenderpy.beam.bending.Bending.static_branch`). Default the
            branch of ``curvature`` itself.

        Returns
        -------
        np.ndarray
            Tangent stiffness, with the shape of ``curvature``.
        """

    def static_branch(self, moment: np.ndarray) -> np.ndarray:
        """Branch of the static law that carries the given moment, at each node.

        A static solver freezes the branch over a Newton step. A single branch
        by default, for a law smooth in the curvature.

        Parameters
        ----------
        moment : np.ndarray
            Bending moment, of any shape.

        Returns
        -------
        np.ndarray
            Branch index of each node, for
            [](`~slenderpy.beam.bending.Bending.moment`) and
            [](`~slenderpy.beam.bending.Bending.tangent`).
        """
        return np.zeros_like(moment)

    @abstractmethod
    def dynamic_moment(self, curvature: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """Bending moment of the time-domain law.

        Parameters
        ----------
        curvature : np.ndarray
            Curvature at the end of the step.
        eta : np.ndarray
            Hysteresis variable at the end of the step, from [](`~slenderpy.beam.bending.Bending.update_eta`).

        Returns
        -------
        np.ndarray
            Bending moment, with the shape of ``curvature``.
        """

    @abstractmethod
    def branch(self, eta_old: np.ndarray, dchi: np.ndarray) -> np.ndarray:
        """Branch of the law the step lies on, at each node.

        The time-domain law is smooth on each branch and has a kink where the
        branch changes; a solver can freeze the branch to iterate on a smooth
        problem, then update it from the solution.

        Parameters
        ----------
        eta_old : np.ndarray
            Hysteresis variable at the start of the step.
        dchi : np.ndarray
            Curvature increment over the step.

        Returns
        -------
        np.ndarray
            Branch index of each node, for [](`~slenderpy.beam.bending.Bending.update_eta`) and
            [](`~slenderpy.beam.bending.Bending.dynamic_tangent`).
        """

    @abstractmethod
    def update_eta(
        self, eta_old: np.ndarray, dchi: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Advance the hysteresis variable over one time step.

        Parameters
        ----------
        eta_old : np.ndarray
            Hysteresis variable at the start of the step.
        dchi : np.ndarray
            Curvature increment over the step.
        branch : np.ndarray or None, optional
            Branch to evaluate the law on, from [](`~slenderpy.beam.bending.Bending.branch`). Default the
            branch of ``(eta_old, dchi)`` itself.

        Returns
        -------
        np.ndarray
            Hysteresis variable at the end of the step.
        """

    @abstractmethod
    def dynamic_tangent(
        self, eta: np.ndarray, dchi: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Tangent stiffness of [](`~slenderpy.beam.bending.Bending.dynamic_moment`) over the step.

        Parameters
        ----------
        eta : np.ndarray
            Hysteresis variable at the end of the step.
        dchi : np.ndarray
            Curvature increment over the step.
        branch : np.ndarray or None, optional
            Branch the step was evaluated on, from [](`~slenderpy.beam.bending.Bending.branch`). Default the
            branch of ``(eta, dchi)``.

        Returns
        -------
        np.ndarray
            ``dM/dcurvature`` over the step, with the shape of ``dchi``.
        """

    @abstractmethod
    def initial_eta(self, moment: np.ndarray, curvature: np.ndarray) -> np.ndarray:
        """Hysteresis variable matching an initial moment and curvature.

        Inverse of [](`~slenderpy.beam.bending.Bending.dynamic_moment`) in ``eta``, used to start a run from a
        known bending moment.

        Parameters
        ----------
        moment : np.ndarray
            Initial bending moment.
        curvature : np.ndarray
            Initial curvature.

        Returns
        -------
        np.ndarray
            Initial hysteresis variable.
        """


class ConstantBending(Bending):
    """Constant-stiffness law ``M = ei * curvature``, linear in the curvature.

    Parameters
    ----------
    ei : float
        Bending stiffness (N.m^2), strictly positive.

    Raises
    ------
    ValueError
        If ``ei`` is not strictly positive.
    """

    def __init__(self, ei: float) -> None:
        if not ei > 0.0:
            raise ValueError(f"ei must be > 0, got {ei}")

        super().__init__(ei)

    def moment(
        self, curvature: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Bending moment at the given curvature."""
        return self.ei_linear * curvature

    def tangent(
        self, curvature: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Tangent stiffness, ``ei`` everywhere."""
        return self.ei_linear * np.ones_like(curvature)

    def dynamic_moment(self, curvature: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """Bending moment of the time-domain law, ignoring ``eta``."""
        return self.ei_linear * curvature

    def branch(self, eta_old: np.ndarray, dchi: np.ndarray) -> np.ndarray:
        """A single branch: this law is linear."""
        return np.zeros_like(dchi)

    def update_eta(
        self, eta_old: np.ndarray, dchi: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Hysteresis variable, left unchanged: this law has no internal state."""
        return eta_old

    def dynamic_tangent(
        self, eta: np.ndarray, dchi: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Tangent stiffness over the step, ``ei`` everywhere."""
        return self.ei_linear * np.ones_like(dchi)

    def initial_eta(self, moment: np.ndarray, curvature: np.ndarray) -> np.ndarray:
        """Hysteresis variable at rest, null for a law with no state."""
        return np.zeros_like(curvature)


class VaryingBending(Bending):
    """Bouc-Wen envelope, stiff at rest and softening with the curvature.

    The moment is ``(ei_max * chi_bar + ei_min * |c|) * (1 - exp(-|c| / chi_bar))``
    signed like the curvature, with the critical curvature
    ``chi_bar = (1 - ei_min / ei_max) * chi0``. Its tangent equals ``ei_max`` at
    zero curvature and tends to ``ei_min`` well beyond ``chi_bar``.

    Parameters
    ----------
    ei_min : float
        Bending stiffness of the fully softened conductor (N.m^2).
    ei_max : float
        Bending stiffness at rest (N.m^2), strictly greater than ``ei_min``.
    chi0 : float
        Reference curvature (1/m), strictly positive. Derived from the span as
        ``beta_flexion * tension``.

    Attributes
    ----------
    chi_bar : float
        Critical curvature separating the two stiffness regimes.
    plateau : float
        ``(ei_max - ei_min) * chi0``, the saturated hysteretic moment, i.e. the
        largest value the ``eta`` term of [](`~slenderpy.beam.bending.VaryingBending.dynamic_moment`) can reach.

    Raises
    ------
    ValueError
        If the stiffnesses are not ordered ``0 < ei_min < ei_max``, or if
        ``chi0`` is not strictly positive. Equal stiffnesses would collapse
        ``chi_bar`` to zero and the law to ``0/0`` at zero curvature.
    """

    hysteretic = True

    def __init__(self, ei_min: float, ei_max: float, chi0: float) -> None:
        if not 0.0 < ei_min < ei_max:
            raise ValueError(
                f"varying model requires 0 < ei_min < ei_max, got "
                f"ei_min={ei_min} and ei_max={ei_max}"
            )
        if not chi0 > 0.0:
            raise ValueError(f"chi0 must be > 0, got {chi0}")

        super().__init__(ei_min)
        self.ei_min = ei_min
        self.ei_max = ei_max
        self.chi0 = chi0
        self.chi_bar = (1.0 - ei_min / ei_max) * chi0
        self.plateau = (ei_max - ei_min) * chi0

    def moment(
        self, curvature: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Bending moment at the given curvature."""
        c = np.abs(curvature)
        return (
            (self.ei_max * self.chi_bar + self.ei_min * c)
            * (1.0 - np.exp(-c / self.chi_bar))
            * np.sign(curvature)
        )

    def tangent(
        self, curvature: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Tangent stiffness ``dM/dcurvature``, an even function of the curvature."""
        c = np.abs(curvature)
        return self.ei_min + (
            self.ei_max - self.ei_min * (1.0 - c / self.chi_bar)
        ) * np.exp(-c / self.chi_bar)

    def dynamic_moment(self, curvature: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """Bending moment of the time-domain law.

        Unlike [](`~slenderpy.beam.bending.VaryingBending.moment`), which is an envelope in the curvature alone, this
        is linear in the curvature and carries the whole hysteresis in ``eta``.
        """
        return self.ei_min * curvature + self.plateau * eta

    def branch(self, eta_old: np.ndarray, dchi: np.ndarray) -> np.ndarray:
        """``sign(dchi) + sign(eta)``, in {-2, 0, 2}, the signs that close the law.

        The sign of the new ``eta`` is the sign of ``chi0*eta_old + dchi``. A
        change of branch, at a reversal of ``dchi`` or a zero of ``eta``, is a
        kink of [](`~slenderpy.beam.bending.VaryingBending.update_eta`), where its tangent jumps by up to
        ``ei_max / ei_min``.
        """
        return np.sign(dchi) + np.sign(self.chi0 * eta_old + dchi)

    def update_eta(
        self, eta_old: np.ndarray, dchi: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Advance the Bouc-Wen hysteresis variable over one time step.

        Fully implicit discretisation of ``chi0 * d(eta)/dt = d(chi)/dt - 1/2 *
        (d(chi)/dt * abs(eta) + abs(d(chi)/dt) * eta)``, with ``d(chi)/dt``
        replaced by ``dchi/dt`` over the step::

            chi0*(eta - eta_old) = dchi - 1/2*(dchi*abs(eta) + abs(dchi)*eta)

        Both absolute values are known once the sign of ``eta`` is, and that sign
        is the sign of ``chi0*eta_old + dchi``, so the equation is solved in
        closed form -- no sub-iteration and no lagged ``abs(eta)``. The
        denominator is never below ``chi0``, so ``eta`` stays bounded by 1
        whatever the step size, and a reversal of ``dchi`` correctly leaves the
        hysteresis on the stiff branch. With a given ``branch`` (frozen by a
        solver) the same expression is evaluated on that branch; it equals the
        law wherever the branch is the one of [](`~slenderpy.beam.bending.VaryingBending.branch`).
        """
        if branch is None:
            branch = self.branch(eta_old, dchi)
        return (self.chi0 * eta_old + dchi) / (self.chi0 + 0.5 * dchi * branch)

    def dynamic_tangent(
        self, eta: np.ndarray, dchi: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Tangent stiffness of [](`~slenderpy.beam.bending.VaryingBending.dynamic_moment`) over the step.

        Built from the derivative of [](`~slenderpy.beam.bending.VaryingBending.update_eta`) with respect to ``dchi``,
        which equals ``1/chi0`` at rest -- making the tangent stiffness
        ``ei_max`` -- and decays as the hysteresis saturates, down to ``ei_min``.
        """
        if branch is None:
            branch = np.sign(dchi) + np.sign(eta)
        eta_tangent = (1.0 - 0.5 * branch * eta) / (self.chi0 + 0.5 * dchi * branch)
        return self.ei_min + self.plateau * eta_tangent

    def initial_eta(self, moment: np.ndarray, curvature: np.ndarray) -> np.ndarray:
        """Hysteresis variable matching an initial moment and curvature."""
        return (np.asarray(moment) - self.ei_min * curvature) / self.plateau


class BilinearBending(Bending):
    """Two-slope law, stiff within ``chi0`` of a reversal and soft beyond.

    The ``n -> inf`` limit of the Bouc-Wen law of
    [](`~slenderpy.beam.bending.VaryingBending`), i.e. an elastic-perfectly
    plastic law with kinematic hardening: the same state variable ``eta``
    bounded by 1 and the same moment ``M = ei_min*chi + plateau*eta``, with the
    smooth envelope replaced by two straight segments. The static envelope,
    i.e. virgin loading away from zero curvature, is ``M = ei_max * chi`` up to
    ``chi0`` and continues with the slope ``ei_min`` past it, so the moment is
    continuous at ``chi0`` and the tangent jumps from ``ei_max`` down to
    ``ei_min`` there. The time-domain law carries the same two slopes on a
    hysteresis loop whose stiff branch spans ``2 * chi0``: on a reversal the
    tangent returns to ``ei_max`` and stays there until ``eta`` saturates
    again. The whole hysteresis reduces to clipping ``eta`` to ``[-1, 1]``.

    Parameters
    ----------
    ei_min : float
        Bending stiffness of the fully softened conductor (N.m^2).
    ei_max : float
        Bending stiffness at rest (N.m^2), strictly greater than ``ei_min``.
    chi0 : float
        Critical curvature (1/m), strictly positive. Half-width of the stiff
        branch, and the elastic limit of the static envelope.

    Attributes
    ----------
    plateau : float
        ``(ei_max - ei_min) * chi0``, the saturated hysteretic moment, i.e. the
        largest value the ``eta`` term of
        [](`~slenderpy.beam.bending.BilinearBending.dynamic_moment`) can reach.

    Raises
    ------
    ValueError
        If the stiffnesses are not ordered ``0 < ei_min < ei_max``, or if
        ``chi0`` is not strictly positive.
    """

    hysteretic = True

    def __init__(self, ei_min: float, ei_max: float, chi0: float) -> None:
        if not 0.0 < ei_min < ei_max:
            raise ValueError(
                f"bilinear model requires 0 < ei_min < ei_max, got "
                f"ei_min={ei_min} and ei_max={ei_max}"
            )
        if not chi0 > 0.0:
            raise ValueError(f"chi0 must be > 0, got {chi0}")

        super().__init__(ei_min)
        self.ei_min = ei_min
        self.ei_max = ei_max
        self.chi0 = chi0
        self.plateau = (ei_max - ei_min) * chi0

    def moment(
        self, curvature: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Bending moment at the given curvature.

        This is [](`~slenderpy.beam.bending.BilinearBending.dynamic_moment`)
        evaluated on the virgin-loading state
        ``eta = clip(curvature / chi0, -1, 1)``, so envelope and time-domain
        path agree by construction as long as the loading stays monotonic. With
        a given ``branch``, the straight line of that segment is evaluated, also
        beyond its ends.
        """
        eta = curvature / self.chi0
        if branch is None:
            eta = np.clip(eta, -1.0, 1.0)
        else:
            eta = np.where(branch == 0.0, eta, branch)
        return self.ei_min * curvature + self.plateau * eta

    def tangent(
        self, curvature: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Tangent stiffness ``dM/dcurvature``, ``ei_max`` or ``ei_min``.

        Discontinuous at ``+/- chi0``, where the soft branch is taken.
        """
        if branch is None:
            stiff = np.abs(curvature) < self.chi0
        else:
            stiff = branch == 0.0
        return np.where(stiff, self.ei_max, self.ei_min)

    def static_branch(self, moment: np.ndarray) -> np.ndarray:
        """``0`` on the stiff segment, ``+/- 1`` on the soft ones.

        The segments meet at ``|moment| = ei_max * chi0``. Near the kink the
        moment tells them apart better than the curvature, which varies
        ``ei_max / ei_min`` times faster on the soft side.
        """
        return np.where(np.abs(moment) < self.ei_max * self.chi0, 0.0, np.sign(moment))

    def dynamic_moment(self, curvature: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """Bending moment of the time-domain law.

        Linear in the curvature, with the whole hysteresis carried by ``eta``,
        exactly as in the Bouc-Wen model.
        """
        return self.ei_min * curvature + self.plateau * eta

    def branch(self, eta_old: np.ndarray, dchi: np.ndarray) -> np.ndarray:
        """``0`` on the stiff branch, ``+/- 1`` where the step ends saturated.

        The step is saturated where the unclipped ``eta_old + dchi / chi0``
        reaches ``+/- 1``; the branch index is then the value ``eta`` sticks to.
        """
        eta_trial = eta_old + dchi / self.chi0
        return np.where(np.abs(eta_trial) >= 1.0, np.sign(eta_trial), 0.0)

    def update_eta(
        self, eta_old: np.ndarray, dchi: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Advance the hysteresis variable over one time step.

        The stiff branch integrates ``chi0 * d(eta) = d(chi)`` until ``eta``
        reaches ``+/- 1``, where it sticks: the return mapping is a plain clip.
        ``eta`` therefore stays bounded by 1 whatever the step size, and a
        reversal of ``dchi`` immediately puts the state back on the stiff
        branch, for a range of ``2 * chi0``. With a given ``branch`` (frozen by a
        solver) the expression of that branch is evaluated, unclipped on the
        stiff one; it equals the law wherever the branch is the one of
        [](`~slenderpy.beam.bending.BilinearBending.branch`).
        """
        if branch is None:
            branch = self.branch(eta_old, dchi)
        return np.where(branch == 0.0, eta_old + dchi / self.chi0, branch)

    def dynamic_tangent(
        self, eta: np.ndarray, dchi: np.ndarray, branch: np.ndarray | None = None
    ) -> np.ndarray:
        """Tangent stiffness of the time-domain law over the step.

        ``ei_min`` on a saturated branch, ``ei_max`` on the stiff one. Without a
        given ``branch``, the step is saturated where it ends at ``|eta| = 1``
        and still loads in the sign of ``eta``. This is the tangent consistent
        with the state at the end of the step, which is what the Newton
        iterations need; over a step that saturates part-way it differs from the
        secant stiffness of the step.
        """
        if branch is None:
            saturated = (np.abs(eta) >= 1.0) & (dchi * eta > 0.0)
        else:
            saturated = branch != 0.0
        return np.where(saturated, self.ei_min, self.ei_max)

    def initial_eta(self, moment: np.ndarray, curvature: np.ndarray) -> np.ndarray:
        """Hysteresis variable matching an initial moment and curvature.

        Inverse of [](`~slenderpy.beam.bending.BilinearBending.dynamic_moment`)
        in ``eta``, clipped so that a moment beyond the envelope starts from the
        saturated branch rather than from an unreachable state.
        """
        return np.clip(
            (np.asarray(moment) - self.ei_min * curvature) / self.plateau, -1.0, 1.0
        )


def create(
    conductor: Conductor,
    span: Span,
    model: BendingModel = BendingModel.CONSTANT,
    ei: float | None = None,
) -> Bending:
    """Resolve the bending law of a ``(conductor, span, model)`` triplet.

    Parameters
    ----------
    conductor : Conductor
        Conductor properties. The bending-stiffness fields are read according to
        ``model``.
    span : Span
        Span geometry; ``tension`` sets the reference curvature of the varying
        and bilinear models, ``chi0 = beta_flexion * tension``.
    model : BendingModel, optional
        ``CONSTANT``, ``VARYING`` or ``BILINEAR``; accepts the enum member or its
        string value. Default ``CONSTANT``.
    ei : float or None, optional
        Constant model only: overrides the bending stiffness. When ``None``
        (default), ``conductor.ei_max`` is used.

    Returns
    -------
    Bending
        The selected law.

    Raises
    ------
    ValueError
        If the stiffness parameters required by ``model`` are not set, or if
        ``ei`` is given for a model other than the constant one, where it has
        no meaning.
    """
    model = BendingModel(model)

    if model is BendingModel.CONSTANT:
        ei_used = ei if ei is not None else conductor.ei_max
        if ei_used is None:
            raise ValueError(
                "constant model requires `ei` or `conductor.ei_max` to be set"
            )
        return ConstantBending(ei_used)

    if ei is not None:
        raise ValueError(
            f"`ei` only applies to the constant model; the {model.value} model "
            "reads ei_min and ei_max from the conductor"
        )
    if (
        conductor.ei_min is None
        or conductor.ei_max is None
        or conductor.beta_flexion is None
    ):
        raise ValueError(
            f"{model.value} model requires conductor.ei_min, ei_max and "
            "beta_flexion to be set"
        )

    # the reference curvature depends on the span tension
    chi0 = conductor.beta_flexion * span.tension

    if model is BendingModel.BILINEAR:
        return BilinearBending(conductor.ei_min, conductor.ei_max, chi0)

    return VaryingBending(conductor.ei_min, conductor.ei_max, chi0)
