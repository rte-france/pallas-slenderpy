"""
Snacking mode visualisation : twin-conductor bundle with 2 spacers and 3 subspans.

This case study is adapted from Dmitry Snegovskiy's thesis (2010).

"""

"""

NOT FINISHED YET

"""

import matplotlib.pyplot as plt
import numpy as np

from slenderpy import simulation
from slenderpy.force.wind import ConstantWind
from slenderpy.wake import aero_force_bundle
from slenderpy.cable.bundle.bundle import Bundle, InitialConditions
from slenderpy.cable.bundle.cable import Cable
from slenderpy.cable.bundle.spacer import twin_spacer, Spacer, SpacerEdge
from slenderpy.force.core import AeroForceBundle

def _cable_0():
    return Cable(
        mass=1.25,
        diameter=2.54e-2,
        EA=2.9e07,
        spanlength=240.0,
        tension=1.9e04,
        h=0.0,
    )

def _cable_1():
    return Cable(
        mass=1.25,
        diameter=2.54e-2,
        EA=2.9e07,
        spanlength=240.0,
        tension=1.91e04,
        h=0.0,
    )



#########
# EXEMPLE P62 SNEGOVSKIY 3 SUB-SPANS
#########

def run() -> None:
    cable0 = _cable_0()
    cable1 = _cable_1()

    k_n = 0.0
    c_n = 0.0
    k_b = 5.e4
    c_b = 106.0
    is_2d = True
    delta_n = 0.0
    delta_b = 0.0
    j_b = 200.0
    j_t = 200.0
    width = 0.035
    l0 = 15*2.54e-2

    d = 2.54e-2

    geometry = [(0.0, 0.0), (l0, -2.5*2.54e-2)]

    spacer0 = Spacer(
        s=1./3,
        edges=(SpacerEdge(i=0, j=1, k_n=k_n, c_n=c_n, k_b=k_b, c_b=c_b, 
                  is_2d = is_2d, delta_n = delta_n, delta_b = delta_b, j_b = j_b, j_t = j_t, 
                  width = width, l0 = l0), ), 
                  is_2d = is_2d, width = width)

    spacer1 = Spacer(
        s=2./3,
        edges=(SpacerEdge(i=0, j=1, k_n=k_n, c_n=c_n, k_b=k_b, c_b=c_b, 
                  is_2d = is_2d, delta_n = delta_n, delta_b = delta_b, j_b = j_b, j_t = j_t, 
                  width = width, l0 = l0), ), 
                  is_2d = is_2d, width = width)

    bundle = Bundle(
        cables=[cable0, cable1],
        spacers=[spacer0, spacer1],
        geometry = geometry,
    )


    ns = 91
    is_uniform = False
    s = np.linspace(0.0, 1.0, ns)
    ds = np.diff(s)

    # Per-cable non-dimensionalisation
    L = bundle.cables[0].length
    m = bundle.cables[0].mass
    g = bundle.cables[0].g
    tAd = float(np.sqrt(L / g))
    uAd = L / tAd

    spacer_data, ns, ds = bundle._prepare_spacers(ds, L, m, g, tAd, is_uniform)
    
    my_wind = ConstantWind(speed=10.0)

    force_callback = AeroForceBundle(
    diameter=d, 
    wind=my_wind,         
    aero_model="price",     
    air_density=1.204)

    s_adapted = np.concatenate(([0.0], np.cumsum(ds)))



    params_wio = simulation.Parameters(
        ns=ns, t0=20.0, tf=200.0, 
        dt=0.002, 
        dr=0.02, 
        los=s_adapted[1:-1].tolist(), 
        pp=True
    )

    params_relax = simulation.Parameters(
        ns=ns, t0=0.0, tf=20.0,
        dt=0.01, dr=1.0,
        los=s_adapted.tolist(),
        pp=True,
    )
    res_relax = bundle.solve(
        spacer_data, ds, ns, params_relax,
        force=(force_callback,), zt=2.0, initial_conditions=None,
    )

    un_eq = [res_relax.data[f"un_{i}"].values[-1, :] for i in range(2)]
    ub_eq = [res_relax.data[f"ub_{i}"].values[-1, :] for i in range(2)]

    mode2 = np.sin(2.0 * np.pi * s_adapted)
    mode2[0] = mode2[-1] = 0.0
    ic_eq = InitialConditions(
        un=un_eq,
        ub=ub_eq,
        vb=[0.05 * mode2, 0.05 * mode2],    # balancement d'ensemble (en phase)
        vn=[-0.02 * mode2, 0.02 * mode2],   # roulis du faisceau (en opposition)
    )

    res = bundle.solve(
        spacer_data, ds, ns, params_wio,
        force=(force_callback,), zt=0.0, initial_conditions=ic_eq,
    )

    t_axis = np.asarray(res.lot())

    y_leeward = res.data["ub_1"].values  

 
    los_arr = np.array(s_adapted[1:-1].tolist())
    subspan_targets = [1/6.0, 3/6.0, 5/6.0]  
    subspans = [np.abs(los_arr - target).argmin() for target in subspan_targets]


    fig1 = plt.figure(figsize=[14, 8])
    ax = fig1.add_subplot(111)
    fig1.suptitle("Y-component motions in the leeward subconductors, middle of subspans 1 and 3", fontsize=12)
    
    colors = ['r', 'b', 'k']
    for i in range(len(subspans)):
        label = f"subspan {i+1}"
        node_idx = subspans[i]
        y_signal = y_leeward[:, node_idx]
        ax.plot(t_axis, y_signal, "-", linewidth=1.5, color=colors[i], label=label)
        
    ax.set_xlabel("t [s]")
    ax.set_ylabel("Y displacement [m]")
    ax.grid(True)
    ax.legend()
    fig1.tight_layout()
    
    fig1.savefig("mouvements_sous_portees_asym.png", dpi=300, bbox_inches='tight')
    
    plt.show()

if __name__ == "__main__":
    run()



