"""
Stability map (N_pch, N_sub) of the 3-ODE drift-flux ROM (Note 38), in the style of
Ruspini (2013), Chapter 6, Fig. 6.4.

    delta = decay rate of the inlet-velocity oscillation  (delta > 0 stable, delta < 0 unstable)
    v_in(t) ~ A exp(-delta t) sin(omega t + phi) + B            (Ruspini eq. 6.6, his alpha, beta, gamma)

Two independent estimates of delta are computed:
    * linear   : delta = -max Re(lambda), eigenvalues of the Jacobian at the fixed point (dense grid)
    * numerical: nonlinear time integration + Ruspini fit (scattered "simulation" points)

Usage:  python scripts/stability_map.py            (results written to results/)
        python scripts/stability_map.py --quick    (coarser grid, fewer simulations)
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from scipy.interpolate import griddata  # noqa: E402

from heatedchannelrom.rom import HeatedChannelROM, OutOfDomain, RomParameters, simulate_and_fit  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"

# Dokhane et al. (2005) Fig. 4(a), HEM stability boundary -- digitised by eye (approximate)
DOKHANE_HEM_SB = np.array(
    [
        (12.94, 8.0), (10.63, 6.0), (8.69, 4.0), (7.76, 3.0), (6.95, 2.2), (6.77, 1.9),
        (6.85, 1.5), (7.45, 1.10), (9.0, 0.76), (12.1, 0.50), (16.0, 0.40),
    ]
)  # fmt: skip
# Points A-F of Dokhane Fig. 4(a) (approximate positions read from the figure)
DOKHANE_POINTS = {
    "A": (10.7, 6.0), "B": (11.1, 6.0), "C": (11.5, 6.0),
    "D": (6.7, 2.05), "E": (7.3, 2.05), "F": (7.7, 2.05),
}  # fmt: skip

CASES = {
    # Dokhane (2005) Appendix B, HEM, incompressible liquid (N1=1, N2=0)
    "dokhane_hem": dict(),
    # Same losses, Note-38 single-phase density fit rho = N1 - N2 h (water 70 bar)
    "note38_rho_fit": dict(water=True),
}


def make_params(case: str, npch: float, nsub: float) -> RomParameters:
    if CASES[case].get("water"):
        return RomParameters.water_70bar(N_pch=npch, N_sub=nsub)
    return RomParameters(N_pch=npch, N_sub=nsub)


def linear_point(arg):
    case, npch, nsub = arg
    try:
        p = make_params(case, npch, nsub)
        if p.exit_quality >= 1.0:
            return np.nan, np.nan, 0
        lam = HeatedChannelROM(p).eigenvalues()
    except (OutOfDomain, ValueError, np.linalg.LinAlgError):
        return np.nan, np.nan, 0
    lead = lam[0]
    # kind: 1 oscillatory leading mode (DWO), 2 real leading mode (Ledinegg-like excursion)
    return -lead.real, abs(lead.imag), 1 if abs(lead.imag) > 1e-8 else 2


def simulation_point(arg):
    case, npch, nsub = arg
    rom = HeatedChannelROM(make_params(case, npch, nsub))
    r = simulate_and_fit(rom)
    return dict(
        N_pch=npch, N_sub=nsub, alpha_fit=float(r["alpha_fit"]), beta_fit=float(r["beta_fit"]),
        alpha_lin=float(r["alpha_lin"]), beta_lin=float(r["beta_lin"]), left_domain=bool(r["left_domain"]),
    )  # fmt: skip


def ishii_line(p: RomParameters, npch):
    """Ishii's simplified DWO criterion (Ruspini eq. 6.2), Nf = two-phase friction number."""
    nf = p.N_f_2phi
    return npch - 2 * (p.K_in + nf + p.K_ex) / (1 + 0.5 * (nf + 2 * p.K_ex))


def compute(case: str, quick: bool, pool: Pool):
    npch = np.linspace(4.0, 16.0, 61 if quick else 121)
    nsub = np.linspace(0.2, 8.0, 40 if quick else 79)
    NP, NS = np.meshgrid(npch, nsub)
    res = pool.map(linear_point, [(case, a, b) for a, b in zip(NP.ravel(), NS.ravel())], chunksize=50)
    alpha, beta, kind = (np.array(x).reshape(NP.shape) for x in zip(*res))

    # Scattered simulations (like Ruspini's 355 points), jittered grid inside the boiling region
    rng = np.random.default_rng(0)
    sim_np, sim_ns = np.meshgrid(np.linspace(5.0, 15.5, 8 if quick else 15), np.linspace(0.5, 7.5, 6 if quick else 11))
    sim_pts = np.c_[sim_np.ravel(), sim_ns.ravel()] + rng.uniform(-0.25, 0.25, (sim_np.size, 2))
    sim_pts = [tuple(x) for x in sim_pts if x[0] > x[1] + 0.5]
    sim_pts += list(DOKHANE_POINTS.values())
    sims = pool.map(simulation_point, [(case, a, b) for a, b in sim_pts], chunksize=1)
    return dict(npch=npch, nsub=nsub, alpha=alpha, beta=beta, kind=kind, sims=sims)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
CMAP = plt.get_cmap("RdBu")  # diverging: red = unstable (alpha<0), blue = stable, neutral at 0
INK, MUTED = "#1f1f1f", "#6b6b6b"


def style(ax):
    ax.set_xlabel(r"$N_{pch}$")
    ax.set_ylabel(r"$N_{sub}$")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)


def overlay_references(ax, p, npch):
    ax.plot(npch, ishii_line(p, npch), color=MUTED, lw=1.5, ls="--", label="Ishii (simplified)")
    ax.plot(*DOKHANE_HEM_SB.T, color=INK, lw=1.5, ls=":", label="Dokhane 2005, HEM (5 ODEs, digitised)")
    ax.fill_between(npch, npch, 8.5, color="#d9d9d9", zorder=0.5, lw=0)
    ax.text(5.0, 7.0, "no boiling\n" r"($N_{pch} < N_{sub}$)", color=MUTED, fontsize=8, ha="center")


def plot_map(data, other, case, path):
    p = make_params(case, 10, 4)
    npch, nsub, alpha = data["npch"], data["nsub"], data["alpha"]
    lim = 3.0
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    fig, ax = plt.subplots(figsize=(9, 6.8), constrained_layout=True)
    levels = np.linspace(-lim, lim, 25)
    cf = ax.contourf(npch, nsub, np.clip(alpha, -lim, lim), levels=levels, cmap=CMAP, norm=norm, extend="both")
    ax.contour(npch, nsub, alpha, levels=levels[::2], colors="white", linewidths=0.4, alpha=0.6)
    ax.contour(npch, nsub, alpha, levels=[0.0], colors=INK, linewidths=2.5)
    ax.plot([], [], color=INK, lw=2.5, label=r"3-ODE ROM: $\delta=0$ (this work)")
    if other is not None:
        ax.contour(other["npch"], other["nsub"], other["alpha"], levels=[0.0], colors="#7a3e9d", linewidths=1.8)
        ax.plot([], [], color="#7a3e9d", lw=1.8, label=r"3-ODE ROM, $\rho=N_1-N_2h$ (Note 38): $\delta=0$")
    static = (data["kind"] == 2) & (alpha < 0)  # unstable, non-oscillatory leading mode (Ledinegg-like)
    ledinegg = np.where(static, 1.0, np.nan)
    if np.any(static):
        ax.contourf(npch, nsub, ledinegg, levels=[0.5, 1.5], hatches=["///"], colors="none")
    overlay_references(ax, p, npch)

    sims = data["sims"]
    for sgn, marker, lab in ((1, "o", "stable simulation"), (-1, "^", "unstable simulation")):
        sel = [s for s in sims if np.sign(s["alpha_fit"]) == sgn]
        if sel:
            ax.scatter(
                [s["N_pch"] for s in sel], [s["N_sub"] for s in sel], c=[s["alpha_fit"] for s in sel],
                cmap=CMAP, norm=norm, marker=marker, s=55, edgecolors=INK, linewidths=1.0, zorder=5, label=lab,
            )  # fmt: skip
    for name, (a, b) in DOKHANE_POINTS.items():
        ax.annotate(name, (a, b), xytext=(4, 6), textcoords="offset points", fontsize=10, color=INK, weight="bold")

    cb = fig.colorbar(cf, ax=ax, ticks=np.arange(-lim, lim + 0.1, 1.0))
    cb.set_label(r"$\delta$  (damping rate, units of $v_0/L$)")
    ax.set_xlim(npch[0], npch[-1])
    ax.set_ylim(0, 8.0)
    box = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85)
    ax.text(15.6, 3.0, "Unstable – type-II DWO", ha="right", color="#8b1a1a", fontsize=11, weight="bold", bbox=box)
    ax.text(5.2, 2.6, "Stable", color="#1a3d6b", fontsize=11, weight="bold", bbox=box)
    ax.annotate("Ledinegg (real eigenvalue > 0,\nthin strip as $\\mu \\to 1$)", xy=(7.6, 7.45), xytext=(4.3, 5.6),
                fontsize=8, color=INK, bbox=box, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    style(ax)
    ax.set_title(
        "Stability map — drift-flux ROM (Note 38), HEM, parameters of Dokhane (2005) App. B", fontsize=11
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_ruspini_style(data, case, path):
    """Exactly Ruspini's construction: contours interpolated from the simulation points only."""
    p = make_params(case, 10, 4)
    sims = [s for s in data["sims"] if np.isfinite(s["alpha_fit"])]
    pts = np.array([(s["N_pch"], s["N_sub"]) for s in sims])
    a = np.array([s["alpha_fit"] for s in sims])
    gx, gy = np.meshgrid(np.linspace(4, 16, 200), np.linspace(0.2, 8, 150))
    lim = 3.0
    ga = griddata(pts, np.clip(a, -1.05 * lim, 1.05 * lim), (gx, gy), method="linear")
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, ax = plt.subplots(figsize=(9, 6.8), constrained_layout=True)
    levels = np.linspace(-lim, lim, 31)
    ax.contour(gx, gy, np.clip(ga, -lim, lim), levels=levels, cmap=CMAP, norm=norm, linewidths=1)
    ax.contour(gx, gy, ga, levels=[0], colors=INK, linewidths=2.5)
    ax.plot([], [], color=INK, lw=2.5, label=r"$\delta=0$ (interpolated from the simulations)")
    overlay_references(ax, p, np.linspace(4, 16, 200))
    ax.scatter(pts[:, 0], pts[:, 1], s=14, color="#2b5fa8", zorder=5, label=f"{len(pts)} simulations")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=ax)
    cb.set_label(r"fitted $\delta$: $v(t)\approx Ae^{-\delta t}\sin(\omega t+\varphi)+B$")
    ax.set_xlim(4, 16)
    ax.set_ylim(0, 8)
    style(ax)
    ax.set_title("Ruspini-style construction (Fig. 6.4): nonlinear simulations + fit only", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_traces(case, path):
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, constrained_layout=True)
    for ax, (name, (a, b)) in zip(axes.T.ravel(), DOKHANE_POINTS.items()):
        rom = HeatedChannelROM(make_params(case, a, b))
        lam = rom.eigenvalues()[0]
        sol = rom.simulate(80.0, n_out=8000)
        ax.plot(sol.t, sol.y[1], color="#2b5fa8", lw=1.2)
        ax.axhline(rom.steady[1], color=MUTED, lw=0.6)
        state = "stable" if lam.real < 0 else "unstable"
        end = " (leaves the domain)" if sol.status == 1 else ""
        ax.set_title(
            rf"{name}: $N_{{pch}}$={a}, $N_{{sub}}$={b}  —  $\delta_{{lin}}$={-lam.real:.3f} ({state}){end}",
            fontsize=9,
        )
        ax.set_ylabel(r"$v_{in}$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"$t$  [$L/v_0$]")
    fig.suptitle(r"Evolution of $v_{in}(t)$ at Dokhane's points A–F (initial perturbation of 1 % in $v_{in}$)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fit_check(data, path):
    sims = [s for s in data["sims"] if np.isfinite(s["alpha_fit"])]
    al = np.array([s["alpha_lin"] for s in sims])
    af = np.array([s["alpha_fit"] for s in sims])
    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    m = max(np.abs(al).max(), 1)
    ax.plot([-m, m], [-m, m], color=MUTED, lw=1)
    ax.scatter(al, af, s=22, color="#2b5fa8")
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.axvline(0, color=MUTED, lw=0.5)
    ax.set_xlabel(r"linear $\delta$ ($-\max\,\mathrm{Re}\,\lambda$)")
    ax.set_ylabel(r"fitted $\delta$ (nonlinear simulation)")
    ax.set_title("Validation: Ruspini fit vs. eigenvalues", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    with Pool() as pool:
        main_data = compute("dokhane_hem", args.quick, pool)
        npch = np.linspace(4.0, 16.0, 61)
        nsub = np.linspace(0.2, 8.0, 40)
        NP, NS = np.meshgrid(npch, nsub)
        res = pool.map(linear_point, [("note38_rho_fit", a, b) for a, b in zip(NP.ravel(), NS.ravel())], chunksize=50)
        fit_data = dict(npch=npch, nsub=nsub, alpha=np.array([r[0] for r in res]).reshape(NP.shape))

    np.savez(
        OUT / "stability_map_dokhane_hem.npz",
        **{k: v for k, v in main_data.items() if k != "sims"},
    )
    (OUT / "simulations_dokhane_hem.json").write_text(json.dumps(main_data["sims"], indent=1))
    plot_map(main_data, fit_data, "dokhane_hem", OUT / "stability_map.png")
    plot_ruspini_style(main_data, "dokhane_hem", OUT / "stability_map_ruspini_style.png")
    plot_traces("dokhane_hem", OUT / "time_traces_A-F.png")
    plot_fit_check(main_data, OUT / "fit_vs_linear.png")
    n_unst = sum(s["alpha_fit"] < 0 for s in main_data["sims"])
    print(f"{len(main_data['sims'])} simulations ({n_unst} unstable). Figures in {OUT}")


if __name__ == "__main__":
    main()
