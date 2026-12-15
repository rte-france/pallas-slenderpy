"""Self-excited forces that hold the vibration amplitude of a span at a target.

They mimic a laboratory shaker driven in closed loop: the force intensity is
adjusted at each time step so that the vibration amplitude (m) of mode ``n``
settles on a target, whatever the damping of the structure.

- [](`~slenderpy.force.shaker.TargetExcitation`): force distributed along the
  span, with the shape of mode ``n``;
- [](`~slenderpy.force.shaker.ShakerExcitation`): the same control, applied at
  one node, with the amplitude measured at one node (the bench sensor) or
  held far from the shaker by a cascade control.

Both are stateful: the control state is kept in the object and advanced each
time the solver evaluates the force at a later time. Use a new object, or call
``reset``, for each solve.

The force is proportional to the modal velocity: it is zero on a span at
rest, so the solve must start from a vibration of mode ``n`` (an initial
velocity with the mode shape is enough).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from slenderpy.components import _check_positive
from slenderpy.force.core import Force, _check_finite

# floor on the measured amplitude, relative to the reference, so that the gain
# stays finite on a span at rest
_FLOOR = 1.0e-3


def _check_non_negative(name: str, value: float) -> None:
    """Raise ValueError if value is not a finite value >= 0."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite value >= 0, got {value}")


@dataclass(eq=False)
class TargetExcitation(Force):
    """Distributed force that holds the vibration amplitude of mode n at a target.

    The force is vertical, ``fz(x, t) = c(t) * qdot(t) * phi(x)``, with
    ``phi(x) = sin(n pi x / L)`` and ``qdot = 2 / L * integral(vz * phi dx)``
    the modal velocity. Being in phase with the modal velocity, it acts as a
    negative (``c > 0``) or positive (``c < 0``) damping of mode ``n``: the
    span vibrates at the frequency of mode ``n`` of the solved model, not at
    ``frequency``, which only sets the time scales below.

    **Amplitude.** Y is the largest amplitude over the span nodes, the
    amplitude of a node being half the peak-to-peak range of ``z - rest`` over
    the last period ``1 / frequency``, as a displacement sensor would give
    it. It is blind to a slow drift of the mean position, such as the rise of
    a cable stretched by its vibration. Until a whole period has been
    recorded, the amplitude of a node is ``hypot(z - rest, vz / wn)``, with
    ``wn = 2 pi frequency``. On the sampled history the peaks are missed by at
    most ``1 - cos(pi / steps)`` (0.5% at 30 steps per period).

    **Control.** On a vibration of mode ``n``, ``ln(Y)`` grows at the rate
    ``(c - cd) / (2 m)``, with ``cd`` the damping of the structure (unknown,
    it may depend on Y). The gain c is a proportional-integral control of
    ``e = ln(target / Y)``::

        c / (2 m) = (2 e + integral(e dt) / tr) / tr,   tr = relaxation / frequency

    so that, ``cd`` being constant, ``e`` decays as a critically damped
    oscillator of time constant ``tr``, and Y equals the target in steady
    state. ``gain`` holds the current c.

    Two options smooth the control:

    - ``ramp``: the target moves from the first measured Y to ``target`` over
      ``ramp`` periods, along ``s = (1 - cos(pi u)) / 2`` on ``ln(target)``,
      ``u`` the elapsed fraction of the ramp;
    - ``smoothing``: Y is low-pass filtered, with an exponential of time
      constant ``smoothing`` periods, before entering the control.

    The solvers evaluate the force at the state of the previous step: Y is
    updated once per step, at the first evaluation at a later time.

    Attributes
    ----------
    mass
        Mass per unit length (kg/m).
    mode
        Mode number n, at least 1.
    frequency
        Natural frequency of mode n (Hz).
    target
        Target of Y (m).
    rest
        Static position on the solver nodes (m), removed from ``z``; None if
        ``z`` is measured from rest. The cable solver gives absolute
        positions: pass its static shape ``z``.
    relaxation
        Time constant of the control, in periods of mode n. Keep it above
        about 5: the amplitude is measured over the last period, and a faster
        control overshoots more during the transient.
    ramp
        Duration of the target ramp, in periods of mode n; 0 for no ramp.
    smoothing
        Time constant of the filter on Y, in periods of mode n; 0 for none.
    """

    mass: float
    mode: int
    frequency: float
    target: float
    rest: np.ndarray | None = None
    relaxation: float = 100.0
    ramp: float = 0.0
    smoothing: float = 0.0

    def __post_init__(self) -> None:
        _check_positive("mass", self.mass)
        if int(self.mode) != self.mode or self.mode < 1:
            raise ValueError(f"mode must be an integer >= 1, got {self.mode}")
        _check_positive("frequency", self.frequency)
        _check_positive("target", self.target)
        _check_positive("relaxation", self.relaxation)
        _check_non_negative("ramp", self.ramp)
        _check_non_negative("smoothing", self.smoothing)
        self.reset()

    def reset(self) -> None:
        """Bring the control back to its initial state, before a new solve."""
        self.gain = 0.0
        self._integral = 0.0
        self._time = None
        self._start = None
        self._smooth = None
        self._history = deque()

    def __call__(self, x, t, y, z, vy, vz):
        x = np.asarray(x, dtype=float)
        phi, qdot = self._control(x, t, z, vz)
        return np.zeros_like(x), self.gain * qdot * phi

    def _control(self, x, t, z, vz):
        """Update ``gain`` from the state; return phi on the nodes and qdot."""
        length = x[-1] - x[0]
        phi = np.sin(self.mode * np.pi * (x - x[0]) / length)
        # copy: z may be a view of an array the solver updates in place
        dz = np.array(z, dtype=float)
        if self.rest is not None:
            dz = dz - self.rest
        vz = np.broadcast_to(np.asarray(vz, dtype=float), dz.shape)
        qdot = 2.0 / length * np.trapezoid(vz * phi, x)

        first = self._time is None
        if first or t > self._time:
            self._record(t, dz)
            measured = self._amplitude(dz, vz)
            if first:
                self._start = (t, max(measured, _FLOOR * self.target))
                self._smooth = measured
            elif self.smoothing > 0.0:
                decay = np.exp(-(t - self._time) * self.frequency / self.smoothing)
                self._smooth = measured + (self._smooth - measured) * decay
            else:
                self._smooth = measured
        reference = self._reference(dz, vz, t)
        error = np.log(reference / max(self._smooth, _FLOOR * reference))
        tr = self.relaxation / self.frequency
        if not first and t > self._time:
            self._integral += error * (t - self._time) / tr
        if first or t > self._time:
            self._time = t
        self.gain = 2.0 * self.mass * (2.0 * error + self._integral) / tr
        return phi, qdot

    def _record(self, t, dz):
        """Add the state at t to the history, keeping one period behind t."""
        self._history.append((t, dz))
        limit = t - (1.0 - 1.0e-9) / self.frequency
        while len(self._history) > 1 and self._history[1][0] <= limit:
            self._history.popleft()

    def _node_amplitude(self, dz, vz, node=slice(None)):
        """Amplitude (m) of the given nodes, see the class docstring."""
        t_old, t_new = self._history[0][0], self._history[-1][0]
        if t_new - t_old >= (1.0 - 1.0e-9) / self.frequency:
            values = np.array([state[node] for _, state in self._history])
            return 0.5 * (values.max(axis=0) - values.min(axis=0))
        return np.hypot(dz[node], vz[node] / (2.0 * np.pi * self.frequency))

    def _amplitude(self, dz, vz):
        """Controlled amplitude Y (m): the largest node amplitude."""
        return float(np.max(self._node_amplitude(dz, vz)))

    def _goal(self, t):
        """Target along the ramp at time t (m)."""
        if self.ramp <= 0.0:
            return self.target
        t0, start = self._start
        u = min(max((t - t0) * self.frequency / self.ramp, 0.0), 1.0)
        return start * (self.target / start) ** (0.5 * (1.0 - np.cos(np.pi * u)))

    def _reference(self, dz, vz, t):
        """Value Y is driven to (m), called before ``_time`` moves to t."""
        return self._goal(t)


@dataclass(eq=False)
class ShakerExcitation(TargetExcitation):
    """[](`~slenderpy.force.shaker.TargetExcitation`) applied at one node, as a shaker.

    The force ``F(t) = c(t) * L / (2 phi(xs)) * qdot(t)`` (N) is applied at the
    node xs nearest ``position``, never on a support node, and spread over its
    half-cell as in [](`~slenderpy.force.core.PointExcitation`) (with the same
    arc length factor on a cable). It injects ``F phi(xs) qdot`` in mode n,
    the power of the distributed force of gain c, so the control and ``gain``
    are those of the distributed force. The feedback is the modal velocity,
    not the velocity at xs: a local velocity feedback would also pump the
    other modes, the less damped low ones first.

    The point force also excites the other modes, off resonance, so the span
    shape is not a pure mode n sine: when the damping is high, the vibration is
    larger near the shaker than far from it. Y is the largest node amplitude
    over the span, as for the distributed force, or, with ``sensor``, the
    amplitude of the node nearest ``sensor``, as measured on a test bench.
    ``sensor`` should be at an antinode of mode n, and ``position`` away from
    its nodes, where the force grows as ``1 / phi(xs)``; a shaker exactly on a
    node raises a ValueError.

    With ``monitor``, the target is held at the node nearest ``monitor``
    instead, far from the shaker, by a cascade: the control above holds Y at
    ``sensor`` to a ``setpoint`` that a slow outer integral adjusts::

        setpoint = goal * exp(I),   dI / dt = ln(goal / Ym) / to,   to = outer_relaxation / frequency

    with goal the target along the ramp and Ym the amplitude at ``monitor``.
    Driving the far amplitude directly fails: it responds weakly to the gain,
    and only after the wave has crossed the span, so the control overshoots
    or diverges. ``to`` must exceed both the inner time constant and that
    transit time.

    Attributes
    ----------
    position
        Horizontal distance of the shaker from support 1 (m).
    sensor
        Horizontal distance of the amplitude measurement from support 1 (m);
        None for the largest amplitude over the span.
    monitor
        Horizontal distance from support 1 (m) of the amplitude held at the
        target by the outer control; None to hold it at ``sensor``.
    outer_relaxation
        Time constant of the outer control, in periods of mode n; required
        with ``monitor``.
    """

    position: float = field(kw_only=True)
    sensor: float | None = field(default=None, kw_only=True)
    monitor: float | None = field(default=None, kw_only=True)
    outer_relaxation: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for name in ("position", "sensor", "monitor"):
            value = getattr(self, name)
            if value is not None:
                _check_finite(name, value)
                if value < 0.0:
                    raise ValueError(f"{name} must be >= 0, got {value}")
        if self.monitor is not None:
            if self.sensor is None:
                raise ValueError("a sensor is required with a monitor")
            if self.outer_relaxation is None:
                raise ValueError("outer_relaxation is required with a monitor")
            _check_positive("outer_relaxation", self.outer_relaxation)
        super().__post_init__()

    def reset(self) -> None:
        super().reset()
        self.setpoint = self.target
        self._outer = 0.0
        self._nodes = None

    def _locate(self, x):
        """Nodes of the shaker, sensor and monitor, on the first evaluation."""
        # relative margin for the round-off of the last node position
        for name in ("position", "sensor", "monitor"):
            value = getattr(self, name)
            if value is not None and value > x[-1] * (1.0 + 1.0e-12):
                raise ValueError(f"{name} ({value}) is past the span end ({x[-1]})")
        nearest = {
            name: int(np.argmin(np.abs(x - getattr(self, name))))
            for name in ("position", "sensor", "monitor")
            if getattr(self, name) is not None
        }
        nearest["position"] = min(max(nearest["position"], 1), x.size - 2)
        self._nodes = nearest

    def _amplitude(self, dz, vz):
        if self.sensor is None:
            return super()._amplitude(dz, vz)
        return float(self._node_amplitude(dz, vz, self._nodes["sensor"]))

    def _reference(self, dz, vz, t):
        goal = self._goal(t)
        if self.monitor is None:
            return goal
        if self._time is not None and t > self._time:
            measured = float(self._node_amplitude(dz, vz, self._nodes["monitor"]))
            to = self.outer_relaxation / self.frequency
            amplitude = max(measured, _FLOOR * goal)
            self._outer += np.log(goal / amplitude) * (t - self._time) / to
        self.setpoint = goal * np.exp(self._outer)
        return self.setpoint

    def __call__(self, x, t, y, z, vy, vz):
        x = np.asarray(x, dtype=float)
        if self._nodes is None:
            self._locate(x)
        phi, qdot = self._control(x, t, z, vz)
        node = self._nodes["position"]
        if abs(phi[node]) < 1.0e-6:
            raise ValueError(
                f"the shaker node (x = {x[node]}) is on a node of mode {self.mode}"
            )
        width = 0.5 * (x[node + 1] - x[node - 1])
        length = x[-1] - x[0]
        fz = np.zeros_like(x)
        fz[node] = self.gain * length / (2.0 * phi[node]) * qdot / width
        return np.zeros_like(x), fz
