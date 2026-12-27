"""Phase 3.2: build the advection--diffusion testbeds and document their properties.

For each kappa: build Ft on the resolution-study grid N x dt (config study_N, study_dt;
all cached for later steps), and report the spectrum of H(1) = Ft^T Ft, rho_0 and the
numerical rank. The base discretization (config N, dt; D-018) is the finest of the grid;
'check' is the coarse discretization on which Phase 3 conclusions are repeated. Also
records: prior variance range (Robin vs Neumann), the adjoint consistency error of the
assembled base operator, and the effect of the Rannacher start-up (plain CN controls).

Outputs: results/p32_testbed.{npz,json}, figures/p32_spectra.pdf.
Run:  .venv/bin/python experiments/p32_testbed.py [--figure-only]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import p3_common as C  # noqa: E402
from dtoed import operators as op  # noqa: E402
from dtoed import repro  # noqa: E402

IDX = [0, 9, 29, 49, 99, 199, 399]


def build(args):
    kappa, N, dt, ran = args
    t0 = time.time()
    if ran == C.CONFIG["rannacher"]:
        tb = C.load(kappa, N=N, dt=dt)
    else:  # plain CN, not cached
        c = C.CONFIG
        tb = op.build_testbed(N=N, kappa=kappa, n_sensors_side=c["n_sensors_side"],
                              obs_times=tuple(c["obs_times"]), dt=dt, sigma=c["sigma"],
                              ell=c["ell"], speed=c["speed"], rannacher=ran, robin=c["robin"])
    sv = np.linalg.svd(tb.Ft, compute_uv=False)
    return args, sv**2, float(np.einsum("ij,ij->i", tb.Ft, tb.Ft).max()), time.time() - t0


def checks(kappa: float) -> dict:
    """Adjoint consistency of the cached base operator, via independent forward solves."""
    c = C.CONFIG
    tb = C.load(kappa)
    grid = tb.grid
    model = op.AdvectionDiffusion(grid, kappa=kappa, dt=tb.dt, speed=c["speed"],
                                  rannacher=c["rannacher"])
    prior = op.BilaplacianPrior(grid, ell=c["ell"], robin=c["robin"])
    X = repro.make_rng(32).standard_normal((grid.n, 4))
    states = model.forward(prior.sqrt_apply(X), tb.obs_steps)
    Y = np.vstack([st[tb.sensors] for st in states]) / tb.sigma
    return {"adjoint_relerr": float(np.linalg.norm(tb.Ft @ X - Y) / np.linalg.norm(Y))}


def prior_variance(robin: bool) -> tuple[float, float]:
    c = C.CONFIG
    grid = op.Grid(c["N"])
    pr = op.BilaplacianPrior(grid, ell=c["ell"], robin=robin)
    # Gpr^{1/2} = c A^{-1} / h is symmetric, so the pointwise variance is the squared
    # column norm; computed in blocks of columns (the dense n x n matrix is too large)
    var = np.empty(grid.n)
    for j0 in range(0, grid.n, 1000):
        j1 = min(grid.n, j0 + 1000)
        E = np.zeros((grid.n, j1 - j0))
        E[np.arange(j0, j1), np.arange(j1 - j0)] = 1.0
        S = pr.sqrt_apply(E)
        var[j0:j1] = np.einsum("ij,ij->j", S, S)
    return float(var.min()), float(var.max())


def main():
    c = C.CONFIG
    jobs = [(k, N, dt, c["rannacher"]) for k in c["kappas"]
            for N in c["study_N"] for dt in c["study_dt"]]
    ck = c["check"]
    jobs += [(k, ck["N"], ck["dt"], 0) for k in c["kappas"]]          # plain CN controls
    jobs += [(c["kappas"][0], max(c["study_N"]), max(c["study_dt"]), 0)]
    with Pool(4) as pool:
        res = pool.map(build, jobs)
        chk = pool.map(checks, c["kappas"])
    rows, arrays = [], {}
    for (k, N, dt, ran), ev, rho0, t in res:
        key = f"ev_k{k:g}_N{N}_dt{dt:g}_ran{ran}"
        arrays[key] = ev
        rows.append({"kappa": k, "N": N, "dt": dt, "rannacher": ran, "n": N * N,
                     # max |v| dt / h, with |v| <= pi * speed (stream function
                     # speed sin(pi x) sin(pi y)) and h = 1/N
                     "courant": math.pi * c["speed"] * dt * N,
                     "base": bool(N == c["N"] and dt == c["dt"] and ran == c["rannacher"]),
                     "p": len(ev), "rho0": rho0, "seconds": round(t, 1),
                     "ev_at": {str(i + 1): float(ev[i]) for i in IDX},
                     "rank_ev_gt_1": int(np.sum(ev > 1.0)),
                     "rank_ev_gt_1e-2": int(np.sum(ev > 1e-2))})
        print(rows[-1], flush=True)
    vmin_n, vmax_n = prior_variance(False)
    vmin_r, vmax_r = prior_variance(True)
    # relative deviation of the spectrum from the base discretization, by index
    conv = {}
    for k in c["kappas"]:
        base = arrays[f"ev_k{k:g}_N{c['N']}_dt{c['dt']:g}_ran{c['rannacher']}"]
        for N in c["study_N"]:
            for dt in c["study_dt"]:
                ev = arrays[f"ev_k{k:g}_N{N}_dt{dt:g}_ran{c['rannacher']}"]
                conv[f"k{k:g}_N{N}_dt{dt:g}"] = {
                    str(i + 1): float(ev[i] / base[i] - 1) for i in IDX if base[i] > 1e-6}
    summary = {"rows": rows, "deviation_from_base": conv,
               "checks": dict(zip(map(str, c["kappas"]), chk)),
               "prior_variance": {"neumann": [vmin_n, vmax_n], "robin": [vmin_r, vmax_r]},
               "config": c}
    repro.save_run(C.HERE / "results" / "p32_testbed", arrays, seed=32, summary=summary)
    figure(arrays)


def figure(arrays):
    import matplotlib.pyplot as plt

    from dtoed.plotting import SERIES, use_style

    use_style()
    c = C.CONFIG
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    ck = c["check"]
    ran = c["rannacher"]
    for ax, k in zip(axes, c["kappas"]):
        curves = [(ck["N"], ck["dt"], f"$N={ck['N']}$, $\\Delta t={ck['dt']:g}$ (check)", "-", 1.0),
                  (c["study_N"][1], c["dt"], f"$N={c['study_N'][1]}$, $\\Delta t={c['dt']:g}$",
                   "--", 1.0),
                  (c["N"], ck["dt"], f"$N={c['N']}$, $\\Delta t={ck['dt']:g}$", "-.", 1.0),
                  (c["N"], c["dt"], f"$N={c['N']}$, $\\Delta t={c['dt']:g}$ (base)", "-", 1.7)]
        for j, (N, dt, lab, ls, lw) in enumerate(curves):
            ev = arrays[f"ev_k{k:g}_N{N}_dt{dt:g}_ran{ran}"]
            ax.semilogy(np.arange(1, len(ev) + 1), ev, color=SERIES[j], lw=lw, ls=ls,
                        marker="", label=lab)
        if k == c["kappas"][0]:
            ev = arrays[f"ev_k{k:g}_N{max(c['study_N'])}_dt{max(c['study_dt']):g}_ran0"]
            ax.semilogy(np.arange(1, len(ev) + 1), ev, color="0.5", lw=1.0, ls=":", marker="",
                        label=f"plain CN, $N={max(c['study_N'])}$, $\\Delta t={max(c['study_dt']):g}$")
        ax.axhline(1.0, color="0.6", lw=0.6)
        ax.set_title(f"$\\kappa={k:g}$")
        ax.set_xlabel("index $j$")
        ax.set_xlim(0, 400)
        ax.set_ylim(1e-12, 1e6)
    axes[0].set_ylabel("$\\lambda_j(\\tilde F^{\\top}\\tilde F)$")
    axes[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    out = C.HERE / "figures" / "p32_spectra.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    print("wrote", out)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3.2 testbeds. Without options: the full run.")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure from results/ only")
    if ap.parse_args().figure_only:
        figure(dict(np.load(C.HERE / "results" / "p32_testbed.npz")))
    else:
        main()
