"""Twin bundle in a steady cross wind, with and without spacers.

The leeward conductor sits in the wake of the windward one, 13 diameters behind
it and slightly lower: it is shielded, so without spacers the wind pushes the
windward conductor towards it. The spacers hold the distance at their positions.
Both runs start from rest in the configuration without wind.
"""

import matplotlib.pyplot as plt
import numpy as np

from slenderpy import simulation
from slenderpy.cable import bundle
from slenderpy.components import Bundle, Conductor, Spacer, SpacerEdge, Span
from slenderpy.force.bundle import WakeDrag
from slenderpy.force.wind import ConstantWind

conductor = Conductor(mass=1.571, diameter=0.0313, axial_stiffness=3.76e07)
spans = (Span(length=400.0, tension=3.7e04),) * 2
offsets = ((0.0, 0.0), (0.4, -0.02))  # windward, leeward
edge = SpacerEdge(i=0, j=1, k_n=1.0e04, k_b=1.0e05, c_n=50.0, c_b=50.0, mass=5.0)
spacers = tuple(Spacer(p, (edge,)) for p in (45.0, 105.0, 170.0, 230.0, 295.0, 355.0))
bundles = {
    "without spacers": Bundle(conductor, spans, offsets),
    "with spacers": Bundle(conductor, spans, offsets, spacers),
}

drag = WakeDrag(conductor.diameter, ConstantWind(4.0), model="price")
parameters = simulation.Parameters(ns=201, tf=40.0, dt=1.0e-02, dr=5.0e-02, los=201)
runs = {
    name: bundle.solve(
        case,
        parameters,
        force=drag,
        zeta=5.0e-03,
        initial_position=bundle.equilibrium(case, parameters.ns),
    )
    for name, case in bundles.items()
}

fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7))
for name, (windward, leeward) in runs.items():
    distance = leeward["y"].values - windward["y"].values
    top.plot(windward.lot(), distance[:, 100], label=name)
    x = np.array(windward.los()) * spans[0].length
    bottom.plot(x, distance.min(axis=0), label=name)
for spacer in spacers:
    bottom.axvline(spacer.position, c="k", ls=":", lw=1)
top.set(title="horizontal distance at mid-span", xlabel="time (s)", ylabel="m")
bottom.set(
    title="smallest distance over the run (dotted: spacers)",
    xlabel="x (m)",
    ylabel="m",
)
for ax in (top, bottom):
    ax.grid(True)
    ax.legend()
fig.suptitle("Twin bundle, 400 m span, wind 4 m/s")
fig.tight_layout()
plt.show()
