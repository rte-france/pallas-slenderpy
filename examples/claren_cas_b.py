
"""
Twin-conductor bundle with a twin spacer.

Two bundled sub-conductors divided into two sub-spans by a single vertical twin spacer.
This is a reproduction of a study case from Caren's paper "THE VIBRATIONS OF TRANSMISSION
LINE CONDUCTOR BUNDLES".
"""


import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import os
from slenderpy import simulation
from slenderpy.force.wind import ConstantWind
from slenderpy.wake import aero_force_bundle
from slenderpy.cable.bundle.bundle import Bundle, InitialConditions
from slenderpy.cable.bundle.cable import Cable
from slenderpy.cable.bundle.spacer import twin_spacer, Spacer, SpacerEdge
from slenderpy.cable.frequency import _ip_frequencies, _op_frequencies
from slenderpy.force.core import AeroForceBundle, PointExcitation, Gravity


def _claren():
    return Cable(
        mass=1.981,
        diameter=0.0315,
        EA=4.69278e07,
        spanlength=46.52,
        tension=4.6582e04,
        h=0,)


def run() -> None:
    cable = _claren()
    geometry = [(0.0, 0.0), (0.0, 0.4)]
    bundle = Bundle(
        cables=[cable, cable],
        spacers=[
        twin_spacer(s=15.0/46.52, k_n=5*9.81*1000, c_n=106.0, k_b=0.0, c_b=0.0, m=0.0,
                    is_2d=True, delta_n=0.0, delta_b=0.0, j_b=362.8, j_t=0.0, width=0.0325, l0=0.4),
        twin_spacer(s=31.0/46.52, k_n=5*9.81*1000, c_n=106.0, k_b=0.0, c_b=0.0, m=0.0,
                    is_2d=True, delta_n=0.0, delta_b=0.0, j_b=362.8, j_t=0.0, width=0.0325, l0=0.4),],
        geometry=geometry,)

    ns = 81
    is_uniform = False
    s = np.linspace(0.0, 1.0, ns)
    ds = np.diff(s)

    L = bundle.cables[0].length
    m = bundle.cables[0].mass
    g = bundle.cables[0].g
    tAd = float(np.sqrt(L / g))
    uAd = L / tAd

    spacer_data, ns, ds = bundle._prepare_spacers(ds, L, m, g, tAd, is_uniform)
    
    los = np.cumsum(ds)[:-1].tolist()

    params = simulation.Parameters(
        ns=ns,
        t0=0.0,
        tf=25.0,
        dt=2.0e-4,
        dr=5.0e-3,
        los=los,
        pp=False,)

    ic = InitialConditions(un=[np.zeros(ns), np.zeros(ns)])

    freq_exc = 8.93  

    force_motor = PointExcitation(
        frequency=freq_exc,
        amplitude=9.81,
        position=4.5,
        t_start=0.0,
        t_end=50.0,
        axe = 1,
        nc=2,
        c=0,)
    
    res = bundle.solve(spacer_data, ds, ns, params, force=(force_motor,), zt=0.02, initial_conditions=ic)

    # Extraction des données 
    t_axis = np.asarray(res.lot())
    los_arr = np.asarray(res.los())
    s_grid = np.concatenate(([0.0], np.cumsum(ds)))
    x_int = los_arr * L
    x_full = np.concatenate(([0.0], x_int, [L]))

    un0 = res.data["un_0"].values
    un1 = res.data["un_1"].values
    FN = res.data.attrs["FN"]

    peak_f_per_cable = np.max(np.abs(FN), axis=(0, 2))
    idx_b = int(np.argmax(peak_f_per_cable))
    idx_a = 1 - idx_b
    un_a = un0 if idx_a == 0 else un1
    un_b = un0 if idx_b == 0 else un1

    i_motor = int(np.argmax(np.max(np.abs(FN[:, idx_b, :]), axis=0)))
    x_motor = s_grid[i_motor] * L
    f_motor_t = FN[:, idx_b, i_motor]

    # Amplitudes et phases
    omega = 2.0 * np.pi * freq_exc
    T_exc = 2.0 * np.pi / omega
    dt_out = t_axis[1] - t_axis[0]
    n_periods = min(20, max(1, int((t_axis[-1] - t_axis[0]) / T_exc / 3)))
    n_win = max(10, int(round(n_periods * T_exc / dt_out)))

    def _extract_phasor(sig, t_sub, w):
        M = np.column_stack([np.cos(w * t_sub), np.sin(w * t_sub), np.ones_like(t_sub)])
        coef, *_ = np.linalg.lstsq(M, sig, rcond=None)
        return coef[0] - 1j * coef[1]

    sl = slice(-n_win, None)
    t_win = t_axis[sl]
    F_cplx = _extract_phasor(f_motor_t[sl], t_win, omega)
    Ua = _extract_phasor(un_a[sl, :], t_win, omega)
    Ub = _extract_phasor(un_b[sl, :], t_win, omega)

    if len(t_axis) >= 2 * n_win:
        sl_prev = slice(-2 * n_win, -n_win)
        Ub_prev = _extract_phasor(un_b[sl_prev, :], t_axis[sl_prev], omega)
        rel_diff = abs(np.max(np.abs(Ub)) - np.max(np.abs(Ub_prev))) / max(np.max(np.abs(Ub)), 1e-12)
        print(f"Convergence régime permanent (écart sur {n_periods} périodes) : {100 * rel_diff:.2f} %")

    amp_a_mm = np.abs(Ua) * 1e3
    amp_b_mm = np.abs(Ub) * 1e3
    amp_a_full = np.concatenate(([0.0], amp_a_mm, [0.0]))
    amp_b_full = np.concatenate(([0.0], amp_b_mm, [0.0]))

    phi_a_deg = np.degrees(np.angle(Ua / F_cplx))
    phi_b_deg = np.degrees(np.angle(Ub / F_cplx))

    # Comparaison tableau Claren
    ref_a = [
        ("2'a",    9.0,  0.06, -24.0),
        ("2''a",  10.0,  0.20, -33.0),
        ("2'''a", 11.0,  0.30, -33.0),
        ("3a",    15.0,  0.40, -28.0),
        ("6a",    18.8,  1.00, -90.0),
        ("6a(2)", 27.2,  1.00,  None),
        ("7a",    31.0,  0.20, +41.0),
        ("8a",    34.0,  0.33,  None),
    ]
    ref_b = [
        ("F",     x_motor, None, -60.0),
        ("2'b",    9.0,  0.50, +171.0),
        ("2''b",  10.0,  0.60, +168.0),
        ("2'''b", 11.0,  0.50, +168.0),
        ("3b",    15.0,  0.22,  +44.0),
        ("6b",    18.8,  1.00,  +85.0),
        ("6b(2)", 27.2,  1.00,  None),
        ("7b",    31.0,  0.18,  -50.0),
        ("8b",    34.0,  0.33,  None),
    ]

    print("\n=== Comparaison tableau Claren ===")
    print(f"{'Point':<7} {'x [m]':>6} | {'Amp sim [mm]':>12} {'Amp Claren C':>12} | {'Phi sim [°]':>11} {'Phi Claren C':>12}")
    print("-" * 72)
    i_mot_int = int(np.argmin(np.abs(x_int - x_motor)))
    print(f"{'F':<7} {x_motor:6.2f} | {'—':>12} {'—':>12} | {-phi_b_deg[i_mot_int]:11.1f} {50.0:12.1f}  (phi_F)")
    for (name, x_pt, amp_c, phi_c), amp_arr, phi_arr in (
        *[(r, amp_a_mm, phi_a_deg) for r in ref_a],
        *[(r, amp_b_mm, phi_b_deg) for r in ref_b],
    ):
        if name == "F":
            continue
        idx_x = int(np.argmin(np.abs(x_int - x_pt)))
        amp_c_str = f"{amp_c:12.3f}" if amp_c is not None else f"{'—':>12}"
        phi_c_str = f"{phi_c:+12.1f}" if phi_c is not None else f"{'—':>12}"
        print(f"{name:<7} {x_int[idx_x]:6.2f} | {amp_arr[idx_x]:12.3f} {amp_c_str} | {phi_arr[idx_x]:+11.1f} {phi_c_str}")

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    # Figure 5 : amplitudes
    fig5, (ax5a, ax5b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    for ax, amp_full, ref, title, show_F in (
        (ax5a, amp_a_full, ref_a, "a) Upper cable (passive)", False),
        (ax5b, amp_b_full, ref_b, "b) Bottom cable (excited)", True),
    ):
        ax.plot(x_full, amp_full, "k-", lw=1.8, label="Simulation")
        ref_amp = [r for r in ref if r[2] is not None]
        ax.plot([r[1] for r in ref_amp], [r[2] for r in ref_amp], "r+", ms=9, mew=1.8, label="Claren")
        for xs in (15.0, 31.0):
            ax.axvline(xs, color="tab:gray", ls="--", lw=1.0)
            ax.text(xs, 0.03, " S", color="tab:gray", fontsize=9)
        if show_F:
            ax.axvline(x_motor, color="tab:blue", ls=":", lw=1.2)
            ax.text(x_motor, 0.03, " F", color="tab:blue", fontsize=9)
        ax.set_ylabel("Max displacement [mm]")
        ax.set_ylim(0.0, 1.25)
        ax.set_xlim(0.0, L)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    ax5b.set_xlabel("Distance along span [m]")
    fig5.suptitle("Max cable displacement vs distance")
    fig5.tight_layout()
    fig5.savefig(os.path.join(results_dir, "claren_fig5_amplitudes_avec_j.png"), dpi=300)

    # Figure 6 : phases
    fig6, (ax6a, ax6b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    for ax, phi_deg, ref, title, show_F in (
        (ax6a, phi_a_deg, ref_a, "a) Upper cable (passive)", False),
        (ax6b, phi_b_deg, ref_b, "b) Bottom cable (excited)", True),
    ):
        ax.plot(x_int, phi_deg, "k-", lw=1.6, label="Simulation")
        ref_phi = [r for r in ref if r[3] is not None]
        ax.plot([r[1] for r in ref_phi], [r[3] for r in ref_phi], "r+", ms=9, mew=1.8, label="Claren")
        for xs in (15.0, 31.0):
            ax.axvline(xs, color="tab:gray", ls="--", lw=1.0)
            ax.text(xs, -172, " S", color="tab:gray", fontsize=9)
        if show_F:
            ax.axvline(x_motor, color="tab:blue", ls=":", lw=1.2)
            ax.text(x_motor, -172, " F", color="tab:blue", fontsize=9)
        ax.set_ylabel(r"Phase $\varphi$ [deg]")
        ax.set_ylim(-180, 180)
        ax.set_yticks(np.arange(-180, 181, 60))
        ax.set_xlim(0.0, L)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    ax6b.set_xlabel("Distance along span [m]")
    fig6.suptitle("Phase vs distance along span")
    fig6.tight_layout()
    fig6.savefig(os.path.join(results_dir, "claren_fig6_phases_avec_j.png"), dpi=300)

    plt.show()

if __name__ == "__main__":
    run()