"""Matched-cost factors of P3.5 with a preconditioned solver for the correction.

The certified costs of p35_strategies.py charge every solve with I + H(w) at the CG count of
unpreconditioned CG at the A-optimal design w*. The block preconditioner
P = Q (I + Q^T H(w) Q) Q^T + P_perp needs only Ft Q and k x k algebra, so it is free in the cost
model of def:cost; with X = W^{1/2} Ft Q, Y = W^{1/2} Ft Q_perp and ||Y||^2 <= T(w),
kappa(P^{-1}(I + H(w))) <= max{2, 1 + 2 T(w)}^2. Here the correction at rank k is charged
2 n_k + 1 solves per solve with I + H(w), where n_k is the preconditioned CG count (relative
residual 1e-6, the worst of 3 right-hand sides, plus one, as in p35_strategies.cg_iters) for the
truncated-SVD basis of rank k. n_k is measured on a grid of ranks; for k >= 1 the smallest
count at any grid rank >= k is used (capped at the unpreconditioned count), so the correction is
charged no more than it would be with the measured counts and every factor is a lower bound on
compression's advantage.

Reads results/p34_designs.*, results/p35_strategies.*; writes results/p35_precond.{json,npz}
and theory/generated/p35_precond.tex.
Usage: python p35_precond.py [--macros-only]   (the latter rewrites the macros from results/)
"""
from __future__ import annotations

import argparse
import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

import p35_strategies as S  # noqa: E402
import p3_common as C  # noqa: E402
from dtoed import repro  # noqa: E402

K_GRID = [0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 450, 600]
ELL = 50
OUT = C.HERE.parent / "theory" / "generated" / "p35_precond.tex"


def pcg_iters(A: np.ndarray, k: int, rng, tol=S.CG_TOL, reps=3) -> int:
    """PCG on A x = b with the block preconditioner of the first k coordinates (SVD basis)."""
    Hinv = np.linalg.inv(A[:k, :k]) if k else None
    worst = 0
    for _ in range(reps):
        b = rng.standard_normal(A.shape[0])
        x, r = np.zeros_like(b), b.copy()
        z = r.copy()
        if k:
            z[:k] = Hinv @ r[:k]
        pd, rz, nb, it = z.copy(), r @ z, np.linalg.norm(b), 0
        while np.linalg.norm(r) > tol * nb and it < 10 * A.shape[0]:
            Ap = A @ pd
            al = rz / (pd @ Ap)
            x += al * pd
            r -= al * Ap
            z = r.copy()
            if k:
                z[:k] = Hinv @ r[:k]
            rzn = r @ z
            pd = z + (rzn / rz) * pd
            rz, it = rzn, it + 1
        worst = max(worst, it)
    return worst + 1


def main():
    summ = json.loads((C.HERE / "results" / "p35_strategies.json").read_text())["summary"]
    R = np.load(C.HERE / "results" / "p35_strategies.npz")
    _, W = S.designs()
    cfg = C.CONFIG
    disc = {"base": (cfg["N"], cfg["dt"]), "check": (cfg["check"]["N"], cfg["check"]["dt"])}
    rows, arrays = [], {}
    worst = {}
    for c in summ["certified"]:
        kappa, s, tag = c["kappa"], c["s"], c["tag"]
        key = f"k{kappa:g}_s{s}_{tag}"
        red = C.reduced(kappa, N=disc[tag][0], dt=disc[tag][1])
        w = W[f"w_A_k{kappa:g}_s{s}_{tag}"]
        A = (red.L.T * w) @ red.L
        A[np.diag_indices_from(A)] += 1.0
        r = red.r
        grid = [k for k in K_GRID if k < r]
        rng = repro.make_rng(int(1e6 * kappa) + s)
        n_grid = np.array([pcg_iters(A, k, rng) for k in grid])
        # n_k for k >= 1: the smallest count at the grid ranks >= k (the last one beyond the
        # grid), and never more than the unpreconditioned count n_grid[0]
        tail_min = np.minimum.accumulate(n_grid[::-1])[::-1]
        idx = np.searchsorted(np.array(grid), np.arange(r + 1), side="left")
        n_k = np.minimum(tail_min[np.minimum(idx, len(grid) - 1)], n_grid[0])
        n_k[0] = n_grid[0]                     # k = 0: no deflation, nothing to precondition
        eps, rho = R[f"eps_{key}"], R[f"rho_svd_{key}"]
        t, m = c["t"], c["m"]
        qc = S.q_cost(np.arange(r + 1), True)
        comp = np.array([qc[rho * s <= e].min() if np.any(rho * s <= e) else np.inf for e in eps])
        fac = float(S_probe_factor(c["p"], len(rho)))
        compP = np.array([qc[fac * s * rho <= e].min() if np.any(fac * s * rho <= e) else np.inf
                          for e in eps]) + ELL
        out = {"kappa": kappa, "s": s, "tag": tag, "n_cg_plain": c["n_cg"],
               "k_grid": grid, "n_cg_grid": n_grid.tolist()}
        for T in (3, 10):
            best = np.full(eps.shape, np.inf)
            for k in range(r):
                if rho[k] <= 0:
                    continue
                Nk = np.ceil(S.N_star(eps / (2 * s * rho[k] * (1 + m)), t))
                best = np.minimum(best, qc[k] + T * (k + Nk) * (2 * n_k[k] + 1))
            arrays[f"corr_pc_T{T}_{key}"] = best
            for name, cmp_, cor in (("plain", comp, best), ("probe", compP, best + ELL)):
                ok = np.isfinite(cmp_) & np.isfinite(cor)
                ratio = float((cmp_[ok] / cor[ok]).max())
                out[f"max_ratio_{name}_T{T}"] = ratio
                grp = ("small" if kappa <= 1e-2 else "large") + f"_{name}_T{T}"
                worst[grp] = max(worst.get(grp, 0.0), ratio)
        rows.append(out)
        print(json.dumps({k: v for k, v in out.items() if k != "k_grid"}), flush=True)
    summary = {"rows": rows, "worst_ratio": worst,
               "factor_floor": {g: (math.floor(1 / v) if v < 1 else f"{1 / v:.3g}")
                                for g, v in worst.items()}}
    repro.save_run(C.HERE / "results" / "p35_precond", arrays, seed=35, summary=summary)
    write_macros(summary)


def write_macros(summary):
    f, rows = summary["factor_floor"], summary["rows"]
    assert all(isinstance(v, int) for v in f.values()), "correction cheaper somewhere"
    big = [(r["n_cg_plain"], r["n_cg_grid"][r["k_grid"].index(100)]) for r in rows
           if r["tag"] == "base" and 100 in r["k_grid"]]
    mac = {"FactorSmall": min(f["small_plain_T3"], f["large_plain_T3"]),
           "FactorTTen": min(f["small_plain_T10"], f["large_plain_T10"]),
           "ProbeFactor": min(f["small_probe_T3"], f["large_probe_T3"]),
           "ProbeFactorTTen": min(f["small_probe_T10"], f["large_probe_T10"]),
           "NcgPlainMax": max(a for a, _ in big), "NcgHundredMax": max(b for _, b in big),
           "NcgHundredMaxMild": max(r["n_cg_grid"][r["k_grid"].index(100)] for r in rows
                                    if r["tag"] == "base" and r["kappa"] >= 1e-2)}
    # R_min of thm:D (T = 1, c_Q = 4) with the smallest preconditioned count of each cell, and
    # its floor over all solvers (gamma = 0)
    cert = json.loads((C.HERE / "results" / "p35_strategies.json").read_text())["summary"]
    cert = {(c["kappa"], c["s"], c["tag"]): c for c in cert["certified"]}
    rmin_pc, rmin_floor = math.inf, math.inf
    for r in rows:
        c = cert[(r["kappa"], r["s"], r["tag"])]
        base = 16 * c["t"] * (1 + c["m"]) ** 2 / 4
        rmin_pc = min(rmin_pc, base * (2 * min(r["n_cg_grid"]) + 1))
        rmin_floor = min(rmin_floor, base)
    # actual (uncertified) excess, as in p35_strategies.gate2, with each SAA rank charged at its
    # measured preconditioned count (K_SAA is part of K_GRID)
    full = json.loads((C.HERE / "results" / "p35_strategies.json").read_text())["summary"]
    pc = {(r["kappa"], r["s"]): dict(zip(r["k_grid"], r["n_cg_grid"])) for r in rows
          if r["tag"] == "base"}
    worst_act = {}
    for a in full["actual"]:
        ncg = pc[(a["kappa"], a["s"])]
        comp = [(float(S.q_cost(r["k"])), r["excess"]) for r in a["rows"] if r["kind"] == "comp"]
        for k in S.K_SAA:
            for N in S.N_SAA:
                e = float(np.median([r["excess"] for r in a["rows"]
                                     if r["kind"] == "saa" and r["k"] == k and r["N"] == N]))
                ok = [c for c, ec in comp if ec <= e]
                for T in (S.T_WARM,) + S.T_SAA:
                    c_saa = float(S.q_cost(k)) + T * (k + N) * (2 * ncg[k] + 1)
                    ratio = (min(ok) if ok else math.inf) / c_saa
                    grp = "small" if a["kappa"] <= 1e-2 else "large"
                    worst_act[grp] = max(worst_act.get(grp, 0.0), ratio)
    print("actual, preconditioned: worst comp/SAA cost ratio", worst_act)
    for grp, v in worst_act.items():
        tag = "ActualFactorSmall" if grp == "small" else "ActualFactorLarge"
        mac[tag] = math.floor(1 / v) if v < 1 else f"{1 / v:.2f}"
    # prop:Dcrit(b): the Lanczos steps its bound asks for at eta = 1e-2 (D-068)
    R = np.load(C.HERE / "results" / "p35_strategies.npz")
    ells, srho, over = [], [], 0
    for c in cert.values():
        rho = R[f"rho_svd_k{c['kappa']:g}_s{c['s']}_{c['tag']}"]
        b = 1 + c["s"] * rho[0]
        q, Mb = math.sqrt(2 * b - 1), math.log(2 * b + 1) + math.pi / 2
        ell = math.ceil(0.5 + q / 4 * math.log(2 * q * Mb / 1e-2))
        ells.append(ell)
        srho.append(c["s"] * rho[0])
        over += ell > len(rho)  # len(rho) = r + 1; Lanczos is exact after r + 1 steps
    mac["DquadEllMin"], mac["DquadSrhoMin"] = min(ells), sci(min(srho))
    mac["DquadOver"], mac["DquadCells"] = over, len(ells)
    # table of testbed constants per cell (Table 1, Appendix E). D-089: the two
    # discretizations side by side (base | check), one row per (kappa, s).
    trows = []
    for kappa in (0.1, 0.01, 0.001):
        for s_ in (10, 40, 160):
            kap = f"$10^{{{round(math.log10(kappa))}}}$" if s_ == 10 else ""
            cells = []
            for tag in ("base", "check"):
                c = cert[(kappa, s_, tag)]
                r = [x for x in rows if (x["kappa"], x["s"], x["tag"]) == (kappa, s_, tag)][0]
                rho0 = float(R[f"rho_svd_k{kappa:g}_s{s_}_{tag}"][0])
                n100 = r["n_cg_grid"][r["k_grid"].index(100)] if 100 in r["k_grid"] else "--"
                assert c["r"] == c["p"], "the table states r = p"
                cells.append(f"${sci(s_ * rho0)}$ & {c['m']:.1f} & {2 * c['n_cg']} & {n100}")
            trows.append(f"{kap} & {s_} & " + " && ".join(cells) + " \\\\")
        if kappa != 0.001:
            trows.append("\\addlinespace")
    head = ["% Generated by experiments/p35_precond.py.", "\\begin{tabular}{ll rrrr c rrrr}",
            "\\toprule",
            "& & \\multicolumn{4}{c}{base} && \\multicolumn{4}{c}{check} \\\\",
            "\\cmidrule{3-6}\\cmidrule{8-11}",
            "$\\kappa$ & $s$ & $s\\rho_0$ & $m(\\Dstar)$ & $\\gamma$ & $n_{\\rm pc}$ && "
            "$s\\rho_0$ & $m(\\Dstar)$ & $\\gamma$ & $n_{\\rm pc}$ \\\\", "\\midrule"]
    tail = ["\\bottomrule", "\\end{tabular}"]
    (OUT.parent / "p35_constants_table.tex").write_text("\n".join(head + trows + tail) + "\n")
    mac["RminMin"] = sci(rmin_pc)
    mac["RminFloor"] = sci(rmin_floor)
    lines = ["% Generated by experiments/p35_precond.py from results/p35_*.{json,npz}."]
    lines += [f"\\newcommand{{\\pThreeFivePrecond{k}}}{{{v}}}" for k, v in mac.items()]
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


def sci(x):
    e = int(math.floor(math.log10(x)))
    return f"{x / 10**e:.1f}\\cdot10^{{{e}}}"


def S_probe_factor(p, K):
    from scipy.stats import chi2
    return chi2.isf(S.DELTA / (p * K), ELL) / chi2.ppf(S.DELTA / K, ELL)


def figure():
    """Cost ratio (cheapest certified correction)/(certified compression) against eps (D-073)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from dtoed.plotting import SERIES, use_style

    use_style()
    R = np.load(C.HERE / "results" / "p35_strategies.npz")
    P = np.load(C.HERE / "results" / "p35_precond.npz")
    cfg = C.CONFIG
    styles = ["-", "--", ":"]
    markers = ["o", "s", "^"]
    # D* per cell: certified excesses eps >= D* are vacuous, so each curve stops there
    dstar = {(x["kappa"], x["s"]): x["Dstar_upper"] for x in json.loads(
        (C.HERE / "results" / "p35_strategies.json").read_text())["summary"]["certified"]
        if x["tag"] == "base"}
    fig, axes = plt.subplots(1, 2, figsize=(5.125, 2.15), sharey=True)
    titles = ["unpreconditioned CG", "block preconditioner"]
    for ax, title, pc in zip(axes, titles, (False, True)):
        for i, kap in enumerate(cfg["kappas"]):
            for j, s_ in enumerate(cfg["budgets"]):
                key = f"k{kap:g}_s{s_}_base"
                eps, comp = R[f"eps_{key}"], R[f"comp_real_{key}"]
                cor = P[f"corr_pc_T3_{key}"] if pc else R[f"corr_T3_real_{key}"]
                ok = np.isfinite(comp) & np.isfinite(cor) & (comp > 0)  # k = 0 is free
                ok &= eps < dstar[(kap, s_)]
                ax.loglog(eps[ok], cor[ok] / comp[ok], color=SERIES[i], ls=styles[j], lw=1.2,
                          marker=markers[i], ms=3, markevery=24)
        ax.axhline(1.0, color="0.3", lw=0.8)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("certified excess $\\varepsilon$")
    axes[0].set_ylabel("cost ratio")
    h = [Line2D([], [], color=SERIES[i], lw=1.2, marker=markers[i], ms=3,
                label=f"$\\kappa={kap:g}$") for i, kap in enumerate(cfg["kappas"])]
    h += [Line2D([], [], color="0.3", ls=styles[j], lw=1.2, label=f"$s={s_}$")
          for j, s_ in enumerate(cfg["budgets"])]
    axes[1].legend(handles=h, fontsize=7, loc="upper right", ncol=2, handlelength=1.8,
                   columnspacing=0.8, borderaxespad=0.3)
    fig.tight_layout()
    fig.savefig(C.HERE / "figures" / "p35_ratio.pdf", metadata={"CreationDate": None,
                                                                "ModDate": None})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--macros-only", action="store_true")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    if a.macros_only or a.figure_only:
        if a.macros_only:
            write_macros(json.loads((C.HERE / "results" / "p35_precond.json").read_text())
                         ["summary"])
        if a.figure_only:
            figure()
    else:
        main()
        figure()
