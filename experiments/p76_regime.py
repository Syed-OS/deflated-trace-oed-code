"""Synthetic regime map: where can stochastic correction win? (configs/p76_plan.md, D-069)

Controlled synthetic family (p = n = 600, singular values sigma_j^2 ~ j^-alpha, incoherent
rows, rho_0 = 1), alpha in {0.5, 1, 2, 4}, s in {1e2, 1e4}. For each configuration: the exact
A-optimal design, truncated-SVD compression on a grid of ranks, deflated shared-probe SAA on a
(k, N, seed) grid, and three solver-cost variants for the correction (U: unpreconditioned CG,
P: CG with the block preconditioner of rem:precond, I: ideal, gamma + 1 = 2). Comparisons:
actual excess at matched cost, and a priori certified cost. Predictions P1-P4 of the plan are
evaluated and reported as holding or failing.

Outputs: results/p76_regime.{json,npz}, figures/p76_regime.pdf, theory/generated/p76_regime.tex.
Usage: python p76_regime.py [--smoke] [--figure-only] [--jobs J]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import p35_strategies as S  # noqa: E402
import p3_common as C  # noqa: E402
from dtoed import benchmarks as B  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import repro  # noqa: E402
from p35_precond import pcg_iters  # noqa: E402

PLAN = {"p": 600, "alphas": [0.5, 1.0, 2.0, 4.0], "budgets": [1e2, 1e4], "mus": [0.0, 0.9],
        "k_comp": [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500],
        "k_saa": [0, 10, 30, 100, 300], "N_saa": [10, 30, 100, 300, 1000], "seeds": [0, 1, 2],
        "T": [3, 10], "k_cg": [0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500]}
SMOKE = {"p": 80, "alphas": [0.5, 4.0], "budgets": [1e2], "mus": [0.9],
         "k_comp": [5, 10, 20, 40],
         "k_saa": [0, 10], "N_saa": [10, 100], "seeds": [0, 1], "T": [3, 10],
         "k_cg": [0, 5, 10, 20, 40]}
DELTA = 0.05
CACHE = C.HERE / "cache" / "p76"
OUT_TEX = C.HERE.parent / "theory" / "generated" / "p76_regime.tex"
OUT_TAB = C.HERE.parent / "theory" / "generated" / "p76_table.tex"
VARIANTS = ("U", "P", "I")


def instance(cfg, im, ia, i_s):
    p = cfg["p"]
    rng = np.random.default_rng([7600, im, ia, i_s])
    F = B.controlled_family(p, p, rng, "poly", cfg["alphas"][ia], mu=cfg["mus"][im], rho0=1.0)
    _, _, Vt = np.linalg.svd(F, full_matrices=False)
    return F @ Vt.T, Vt            # rows in the SVD basis (head = first coordinates), and V^T


def run_config(args):
    cfg, im, ia, i_s, tag = args
    path = CACHE / f"{tag}_m{im}_a{ia}_s{i_s}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    alpha, s, mu = cfg["alphas"][ia], cfg["budgets"][i_s], cfg["mus"][im]
    L, Vt = instance(cfg, im, ia, i_s)
    p, n = L.shape
    exact = opt.TraceInv(L, const=0.0)
    ref = opt.minimize_simplex(exact, p, float(s), tol=1e-10, maxit=200)
    wstar, phi = ref.w, float(exact.value(ref.w))
    Hs = (L.T * wstar) @ L
    Dstar = float(np.trace(np.linalg.solve(np.eye(n) + Hs, Hs)))
    rho = np.array([np.max(np.einsum("ij,ij->i", L[:, k:], L[:, k:])) for k in range(n)] + [0.0])
    uniform = float(exact.value(np.full(p, s / p)) - phi)    # zero-cost baseline (A1)
    comp = []
    for k in cfg["k_comp"]:
        obj = opt.TraceInv(L[:, :k], const=float(n - k))
        w = opt.minimize_simplex(obj, p, float(s), tol=1e-10, maxit=200).w
        comp.append({"k": k, "excess": float(exact.value(w) - phi)})
    saa = []
    for k in cfg["k_saa"]:
        for N in cfg["N_saa"]:
            for seed in cfg["seeds"]:
                rng = np.random.default_rng([7600, im, ia, i_s, k, N, seed])
                Zt = Vt @ rng.choice([-1.0, 1.0], size=(n, N))
                Zt[:k] = 0.0                                  # P_perp in the SVD basis
                Vfac = np.hstack([np.eye(n)[:, :k], Zt / math.sqrt(N)])
                obj = opt.TraceInv(L, Vfac=Vfac, const=float(n - np.sum(Vfac * Vfac)))
                res = opt.minimize_simplex(obj, p, float(s), tol=1e-8, maxit=500)
                saa.append({"k": k, "N": N, "seed": seed, "excess": float(exact.value(res.w) - phi),
                            "conv": bool(res.converged)})
    A = Hs + np.eye(n)
    rng = repro.make_rng(7600 + 100 * im + 10 * ia + i_s)
    n_plain = S.cg_iters(L, wstar, rng)
    kg = [k for k in cfg["k_cg"] if k < n]
    n_grid = [pcg_iters(A, k, rng) for k in kg]
    out = {"alpha": alpha, "s": s, "mu": mu, "p": p, "n": n, "phi": phi, "Dstar": Dstar,
           "uniform_excess": uniform,
           "ref_conv": bool(ref.converged), "rho": rho.tolist(), "comp": comp, "saa": saa,
           "n_cg_plain": n_plain, "k_cg": kg, "n_cg_grid": n_grid}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    print(f"mu={mu:g} alpha={alpha:g} s={s:g}: n_cg {n_plain} -> {min(n_grid)}, "
          f"D*={Dstar:.1f}", flush=True)
    return out


def counts(r, variant, K):
    """Cost per solve with I + H(w) (gamma_k + 1) for k = 0..K-1, per variant."""
    if variant == "I":
        return np.full(K, 2.0)
    if variant == "U":
        return np.full(K, 2.0 * r["n_cg_plain"] + 1)
    # (P): the plan charges rank k the count measured for the rank-k basis (D-076). Every SAA
    # rank is on the measured grid. Between grid ranks (certified comparison only) rank k gets
    # the count at the smallest grid rank >= k, which is no larger when counts fall with the
    # rank (optimistic for the correction); above the grid, the count at its largest rank. The
    # first version charged the smallest count at ANY grid rank >= k, i.e. the rank-500 count,
    # which is not the plan's rule.
    grid, n_grid = np.array(r["k_cg"]), np.array(r["n_cg_grid"])
    idx = np.searchsorted(grid, np.arange(K), side="left")
    n_k = np.minimum(n_grid[np.minimum(idx, len(grid) - 1)], r["n_cg_plain"])
    n_k[0] = r["n_cg_plain"]
    return 2.0 * n_k + 1


def analyse(r, cfg):
    s, n, p = r["s"], r["n"], r["p"]
    comp = [(float(S.q_cost(c["k"])), c["excess"]) for c in r["comp"]]
    rho = np.array(r["rho"])
    t = math.log(p * (p + 1) / DELTA)
    m = S.m_fac(r["Dstar"])
    out = {}
    for v in VARIANTS:
        B_k = counts(r, v, n + 1)
        for T in cfg["T"]:
            ratios = []
            for k in cfg["k_saa"]:
                for N in cfg["N_saa"]:
                    e = float(np.median([x["excess"] for x in r["saa"]
                                         if x["k"] == k and x["N"] == N]))
                    c_saa = float(S.q_cost(k)) + T * (k + N) * B_k[k]
                    ok = [c for c, ec in comp if ec <= max(e, 0.0)]
                    ratios.append({"k": k, "N": N, "excess": e, "cost_saa": c_saa,
                                   "R": (min(ok) if ok else math.inf) / c_saa})
            fin = [x["R"] for x in ratios]
            out[f"{v}_T{T}"] = {"best": max(ratios, key=lambda x: x["R"]),
                                "win_frac": float(np.mean([x > 1 for x in fin])),
                                "rows": ratios}
        # a priori certified comparison (T = 3, the cheapest correction)
        eps = np.logspace(math.log10(s * rho[0]), math.log10(s * rho[0]) - 10, 241)
        qc = S.q_cost(np.arange(n + 1))
        cc = np.array([qc[rho * s <= e].min() if np.any(rho * s <= e) else np.inf for e in eps])
        best = np.full(eps.shape, np.inf)
        for k in range(n):
            if rho[k] <= 0:
                continue
            Nk = np.ceil(S.N_star(eps / (2 * s * rho[k] * (1 + m)), t))
            best = np.minimum(best, qc[k] + 3 * (k + Nk) * B_k[k])
        ok = np.isfinite(cc) & np.isfinite(best)
        rmin = 16 * 3 * float(B_k.min()) * t * (1 + m) ** 2 / 4
        out[f"{v}_cert"] = {"corr_cheaper": bool(np.any(best[ok] < cc[ok])),
                            "max_ratio": float((cc[ok] / best[ok]).max()), "Rmin": rmin}
    return out


def _get(rows, mu, alpha, s):
    return [x for x in rows if x["mu"] == mu and x["alpha"] == alpha and x["s"] == s][0]["an"]


def predictions(rows, cfg):
    """P1-P4 of the plan, for each coherence level mu (amendment A1)."""
    out = {}
    a_hi, a_lo, s_hi = max(cfg["alphas"]), min(cfg["alphas"]), max(cfg["budgets"])
    for mu in cfg["mus"]:
        sub = [x for x in rows if x["mu"] == mu]
        p1 = all(not x["an"][f"{v}_cert"]["corr_cheaper"] or x["n"] > x["an"][f"{v}_cert"]["Rmin"]
                 for x in sub for v in VARIANTS)
        p2 = all(_get(rows, mu, a_hi, s)["P_T3"]["win_frac"] == 0 for s in cfg["budgets"])
        p3 = _get(rows, mu, a_lo, s_hi)["P_T3"]["win_frac"] > 0
        p4 = all(_get(rows, mu, a, s)[f"{v}_T3"]["win_frac"]
                 >= _get(rows, mu, b, s)[f"{v}_T3"]["win_frac"]
                 for a, b in zip(cfg["alphas"], cfg["alphas"][1:])
                 for s in cfg["budgets"] for v in VARIANTS)
        out[f"mu{mu:g}"] = {"P1": p1, "P2": p2, "P3": p3, "P4": p4}
    return out


def figure(rows, cfg, smoke):
    import matplotlib.pyplot as plt

    from dtoed.plotting import SERIES, use_style

    use_style()
    nr, nc = len(cfg["mus"]), len(cfg["budgets"])
    fig, axes = plt.subplots(nr, nc, figsize=(6.6, 2.4 * nr), sharey=True, squeeze=False)
    styles = {"U": ("o", "-", SERIES[0], "unpreconditioned CG"),
              "P": ("s", "--", SERIES[1], "block-preconditioned CG"),
              "I": ("^", ":", SERIES[2], r"ideal solver ($\gamma+1=2$)")}
    for i, mu in enumerate(cfg["mus"]):
        for j, s in enumerate(cfg["budgets"]):
            ax = axes[i, j]
            for v, (mk, ls, col, lab) in styles.items():
                # best R with compression at the full rank r added (post hoc, D-074); an open
                # marker on top flags a registered R = inf (excess below rank 500's)
                y, inf_a = [], []
                for a in cfg["alphas"]:
                    x = [z for z in rows if z["mu"] == mu and z["alpha"] == a and z["s"] == s][0]
                    c_full = float(S.q_cost(x["n"]))
                    rr = x["an"][f"{v}_T3"]["rows"]
                    y.append(max(min(z["R"], c_full / z["cost_saa"]) for z in rr))
                    if math.isinf(x["an"][f"{v}_T3"]["best"]["R"]):
                        inf_a.append(a)
                ax.semilogy(cfg["alphas"], y, marker=mk, ls=ls, color=col, lw=1.2, ms=5,
                            label=lab)
                if inf_a:
                    ax.plot(inf_a, [30.0] * len(inf_a), ls="", marker=mk, mfc="none", ms=6,
                            color=col)
            ax.axhline(1.0, color="0.4", lw=0.8)
            ax.set_ylim(0.03, 60.0)
            rows_lab = "incoherent" if mu == 0 else "coherent"   # mu is taken in the paper
            ax.set_title(f"{rows_lab} rows, $s\\rho_0={s:g}$", fontsize=8)
            ax.set_xticks(cfg["alphas"])
            if i == nr - 1:
                ax.set_xlabel(r"tail decay $\alpha$")
            if j == 0:
                ax.set_ylabel("best cost ratio\n(compression / correction)")
    axes[0, 0].legend(fontsize=6, loc="best")
    fig.tight_layout()
    name = "p76_regime_smoke.pdf" if smoke else "p76_regime.pdf"
    fig.savefig(C.HERE / "figures" / name, metadata={"CreationDate": None, "ModDate": None})


def posthoc(rows, cfg):
    """Post hoc check (D-074), NOT part of the registered analysis.

    The registered compression grid stops at k = 500 < r = 600, so an SAA configuration whose
    excess is below that of rank 500 gets R = inf. Compression at the full rank r is exact at
    cost q(r); with it added, R becomes min(R, q(r) / C_SAA). Also counts the wins whose excess
    is below that of the uniform design (the zero-cost baseline of amendment A1).
    """
    out = {}
    for mu in cfg["mus"]:
        for v in VARIANTS:
            n_cfg = n_reg = n_full = n_unif = 0
            best = 0.0
            for x in rows:
                if x["mu"] != mu:
                    continue
                c_full = float(S.q_cost(x["n"]))
                for y in x["an"][f"{v}_T3"]["rows"]:
                    r_full = min(y["R"], c_full / y["cost_saa"])
                    n_cfg += 1
                    n_reg += y["R"] > 1
                    n_full += r_full > 1
                    n_unif += r_full > 1 and y["excess"] < x["uniform_excess"]
                    best = max(best, r_full)
            out[(mu, v)] = {"n_cfg": n_cfg, "wins_reg": n_reg, "wins_full": n_full,
                            "wins_full_below_uniform": n_unif, "best_R_full": best}
    return out


def table(rows, cfg):
    """Registered outcomes per instance (comparison 1, T = 3): the largest R over the SAA
    configurations and the percentage won, per solver, as a full tabular for the supplement."""
    def fmt(r):
        return "$\\infty$" if math.isinf(r) else f"{r:.3g}"
    lines = ["\\begin{tabular}{llr r" + " rr" * len(VARIANTS) + "}", "\\toprule",
             "rows & $\\alpha$ & $s\\rho_0$ & uniform"
             + "".join(f" & $R$ ({v}) & won ({v})" for v in VARIANTS) + " \\\\", "\\midrule"]
    for mu in cfg["mus"]:
        fam = "incoherent" if mu == 0 else "coherent"
        for a in cfg["alphas"]:
            for s in cfg["budgets"]:
                x = [y for y in rows if y["mu"] == mu and y["alpha"] == a
                     and y["s"] == s][0]
                cells = "".join(f" & {fmt(x['an'][f'{v}_T3']['best']['R'])}"
                                f" & {100 * x['an'][f'{v}_T3']['win_frac']:.0f}\\%"
                                for v in VARIANTS)
                lines.append(f"{fam} & {a:g} & $10^{{{round(math.log10(s))}}}$ & "
                             f"{x['uniform_excess']:.3g}{cells} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    OUT_TAB.write_text("% Generated by experiments/p76_regime.py (configs/p76_plan.md).\n"
                       + "\n".join(lines) + "\n")


def macros(rows, cfg, pred):
    names = {0.5: "Half", 1.0: "One", 2.0: "Two", 4.0: "Four"}
    mnames = {0.0: "Inc", 0.9: "Coh"}
    PN = {1: "One", 2: "Two", 3: "Three", 4: "Four"}   # no digits in TeX macro names
    mac = {}
    for mu in cfg["mus"]:
        for i in range(1, 5):
            ok = pred[f"mu{mu:g}"][f"P{i}"]
            mac[f"pSevenSix{mnames[mu]}P{PN[i]}"] = "holds" if ok else "fails"
        for a in cfg["alphas"]:
            for s, sn in zip(cfg["budgets"], ("Small", "Large")):
                for v in VARIANTS:
                    an = _get(rows, mu, a, s)[f"{v}_T3"]
                    key = f"{mnames[mu]}{names[a]}{sn}{v}"
                    mac[f"pSevenSixR{key}"] = f"{an['best']['R']:.3g}"
                    mac[f"pSevenSixWin{key}"] = f"{100 * an['win_frac']:.0f}"
    for (mu, v), d in posthoc(rows, cfg).items():   # post hoc (D-074), not registered
        key = f"{mnames[mu]}{v}"
        mac[f"pSevenSixNcfg{key}"] = d["n_cfg"]
        mac[f"pSevenSixWinsReg{key}"] = d["wins_reg"]
        mac[f"pSevenSixWinsFull{key}"] = d["wins_full"]
        mac[f"pSevenSixWinsFullUnif{key}"] = d["wins_full_below_uniform"]
        mac[f"pSevenSixBestFull{key}"] = f"{d['best_R_full']:.3g}"
    cert = [x["an"][f"{v}_cert"] for x in rows for v in VARIANTS]   # comparison 2, all cells
    mac["pSevenSixCertCheaper"] = sum(c["corr_cheaper"] for c in cert)
    mac["pSevenSixCertMaxRatio"] = f"{max(c['max_ratio'] for c in cert):.2f}"
    mac["pSevenSixRminMin"] = f"{min(c['Rmin'] for c in cert):.0f}"
    mac["pSevenSixNcells"] = len(cert)
    OUT_TEX.write_text("% Generated by experiments/p76_regime.py (configs/p76_plan.md).\n"
                       + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--figure-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    cfg, tag = (SMOKE, "smoke") if a.smoke else (PLAN, "run")
    res_path = C.HERE / "results" / "p76_regime"
    if a.figure_only:
        summ = json.loads(res_path.with_suffix(".json").read_text())["summary"]
        figure(summ["rows"], cfg, False)
        macros(summ["rows"], cfg, summ["predictions"])
        table(summ["rows"], cfg)
        return
    jobs = [(cfg, im, ia, i_s, tag) for im in range(len(cfg["mus"]))
            for ia in range(len(cfg["alphas"])) for i_s in range(len(cfg["budgets"]))]
    with Pool(a.jobs) as pool:
        raw = pool.map(run_config, jobs, chunksize=1)
    keep = ("alpha", "s", "mu", "p", "n", "phi", "Dstar", "uniform_excess", "ref_conv",
            "n_cg_plain", "k_cg", "n_cg_grid")
    rows = []
    for r in raw:
        rows.append({k: r[k] for k in keep} | {"an": analyse(r, cfg),
                                                "saa_not_conv": sum(not x["conv"]
                                                                    for x in r["saa"])})
    pred = predictions(rows, cfg)
    print(json.dumps(pred), flush=True)
    for x in rows:
        print(x["mu"], x["alpha"], x["s"], f"uniform {x['uniform_excess']:.3g}",
              {k: (round(v["best"]["R"], 3), v["win_frac"]) for k, v in x["an"].items()
               if "best" in v}, flush=True)
    if a.smoke:
        figure(rows, cfg, True)
        return
    arrays = {f"rho_m{x['mu']:g}_a{x['alpha']:g}_s{x['s']:g}": np.array(r["rho"])
              for x, r in zip(rows, raw)}
    repro.save_run(res_path, arrays, seed=7600, summary={"rows": rows, "predictions": pred,
                                                         "plan": "configs/p76_plan.md"})
    figure(rows, cfg, False)
    macros(rows, cfg, pred)
    table(rows, cfg)


if __name__ == "__main__":
    main()
