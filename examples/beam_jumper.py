"""Two spans joined by a jumper at a dead-end tower, at rest then excited.

The jumper hangs on the two spans a few metres from the tower: its ends follow
the spans, in value and slope, and its weight loads them. Starting from the
static equilibrium, a point excitation on the left span near the tower sets
the jumper in motion.
"""

import matplotlib.pyplot as plt
import numpy as np

from slenderpy.beam.jumper import (
    ParametersCoupled,
    solve_dynamic_coupled,
    solve_static_coupled,
)
from slenderpy.boundary_condition import clamped, hinged
from slenderpy.components import Conductor, Span
from slenderpy.force.core import Gravity, PointExcitation

conductor = Conductor(
    mass=1.57, diameter=31.1e-3, ei_min=28.28, ei_max=2155.07, beta_flexion=6.438e-07
)
tension = 39e3
spans = {
    "l": Span(length=100.0, tension=tension, boundary_conditions=hinged()),
    "r": Span(length=110.0, tension=tension, boundary_conditions=hinged()),
    # the jumper is clamped on the spans; its own condition values are unused
    "b": Span(length=4.9, tension=80.0, boundary_conditions=clamped()),
}
ns = {"l": 201, "r": 221, "b": 50}  # half-metre cells on the spans
models = {"l": "varying", "r": "varying", "b": "varying"}
offset = 0.4  # abscissa of the middle of the jumper, the tower being at 0

# static equilibrium under the weight
weight = {k: np.full(ns[k], -9.81 * conductor.mass) for k in spans}
rest = solve_static_coupled(
    conductor, spans, weight, ns, models, False, cable_center_offset=offset
)

# excitation of the left span, 10 m from the tower
gravity = Gravity(conductor.mass)
excitation = PointExcitation(frequency=2.0, amplitude=200.0, position=90.0)
forces = {"l": gravity + excitation, "r": gravity, "b": gravity}
parameters = ParametersCoupled(
    ns_left=ns["l"],
    ns_right=ns["r"],
    ns_jumper=ns["b"],
    tf=1.5,
    dt=2e-3,
    dr=1e-2,
    los_left=[0.9],
    los_right=[0.1],
    los_jumper=[0.5],
)
res = solve_dynamic_coupled(
    conductor,
    spans,
    parameters,
    models,
    forces,
    False,
    rest,
    {k: np.zeros(ns[k]) for k in spans},
    cable_center_offset=offset,
)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
xb = offset - spans["b"].length / 2 + np.linspace(0.0, spans["b"].length, ns["b"])
for k, x in (
    ("l", np.linspace(-spans["l"].length, 0.0, ns["l"])),
    ("r", np.linspace(0.0, spans["r"].length, ns["r"])),
    ("b", xb),
):
    near = np.abs(x) <= 10.0
    left.plot(x[near], rest[k][near], label=k)
left.axvline(0.0, c="k", ls=":", label="tower")
left.set(title="static shape near the tower", xlabel="x (m)", ylabel="z (m)")
time = res.b["z"].time.values
for k, label in (("l", "l, 10 m from the tower"), ("r", "r, 11 m from the tower")):
    z = getattr(res, k)["z"].values[:, 0]
    right.plot(time, z - z[0], label=label)
zb = res.b["z"].values[:, 0]
right.plot(time, zb - zb[0], label="middle of the jumper")
right.set(title="motion from the rest", xlabel="t (s)", ylabel="z - z(0) (m)")
for ax in (left, right):
    ax.grid(True)
    ax.legend()
fig.suptitle("Jumper between a 100 m and a 110 m span, tension 39 kN")
fig.tight_layout()
plt.show()
