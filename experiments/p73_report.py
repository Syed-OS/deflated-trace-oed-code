"""Step 7.3, stage 5: the report. Reads the cached results of stages 1--4 (it computes nothing
heavy and fails if a stage is missing), checks the four pre-registered predictions of
configs/p73_plan.md, and writes results/p73_report.{json,npz}, theory/generated/p73.tex and the
figures p73_regime.pdf, p73_winner.pdf, p73_svd_tail.pdf and p73_matched.pdf.

Conventions (the plan's, restated where the report applies them):

* Certified costs are total forward + adjoint applications of Ft (solves), as in P3.5 and the
  trade-off note: compression 4(k + 10) per basis (realistic, c_Q = 4) or the counted rsvd
  solves; exact data-space computation p (assembly).
* Prediction 1 compares, at every (kappa, s, eps), the cheapest certified correction (A: every
  T in {10, 50, 3}, realistic and ideal solver; D: Lanczos at ell_req) with the cheapest
  certified compression (rho known) and with p.
* Matched cost (prediction 2). A shared-probe SAA configuration (k, N) charged at T iterations
  costs C = (basis solves) + T (k + N)(gamma + 1), gamma = 2 n_CG at the reference A-optimal
  design (stage 2); a fresh-probe run of T iterations costs (basis solves) + T N (gamma + 1),
  without its certificate. CHOICE (the plan is silent): the D-criterion SAA runs are charged
  at the same per-probe cost gamma + 1 instead of 2 ell - 1 Lanczos solves; this is optimistic
  for SAA whenever ell > n_CG. Each configuration is compared with compression (rsvd basis,
  the realizable one) at the largest k in the grid with cost <= C, or with the exact optimum
  (excess 0) when C >= p; if no k is affordable the configuration is reported as having no
  comparator. Ties (both excesses 0) are counted separately. ADDED by Amendment A1 of the plan
  (registered before any result): at n ~ 1e5 every configuration can cost more than assembly
  (C >= p), and then the pre-registered comparison is against excess 0 and decides nothing; so
  the report also compares with the best compression *in the grid* (largest k with cost <= C,
  never the exact optimum), labelled "grid-only". The verdict of prediction 2 uses the original
  comparison; the grid-only one is reported beside it, as A1 registers.

Run:  .venv/bin/python experiments/p73_report.py [--smoke] [--figure-only] [--macros-only]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))

import p73_assemble as S1  # noqa: E402
import p73_study as S2  # noqa: E402
from dtoed import repro  # noqa: E402

OUT = {"results": HERE / "results", "figures": HERE / "figures",
       "macros": HERE.parent / "theory" / "generated"}
CRIT_KEYS_A = [f"corr_T{T}_{tag}{v}" for T in (10, 50, 3) for tag in ("real",)
               for v in ("", "_idealsolver")]


def load(kappa: float, name: str):
    f = S1.CACHE / name.format(k=f"{kappa:g}")
    if not f.exists():
        raise FileNotFoundError(f"missing stage output {f}")
    return pickle.loads(f.read_bytes())


def load_opt(kappa: float, name: str):
    try:
        return load(kappa, name)
    except FileNotFoundError:
        return None


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# ---------------------------------------------------------------------------------------
# prediction 1 and 4: certified costs
# ---------------------------------------------------------------------------------------
def certified(kappa: float) -> tuple[dict, dict]:
    with np.errstate(divide="ignore", invalid="ignore"):
        return _certified(kappa)


def _certified(kappa: float) -> tuple[dict, dict]:
    C = S2.part_certified(kappa)
    p = C["p"]
    out = {"kappa": kappa, "p": p, "per_s": []}
    for row in C["rows"]:
        s = row["s"]
        c = C["curves"][f"s{s}"]
        comp = np.minimum.reduce([c["comp_real"], c["comp_rsvd"], c["comp_mf"]])
        corrA = np.minimum.reduce([c[k] for k in CRIT_KEYS_A])
        corrD = np.minimum.reduce([c[k] for k in c if k.startswith("corrD_")])
        cA_over = corrA / c["comp_real"]
        cD_over = corrD / c["comp_real"]
        fin = np.isfinite(cA_over)
        finD = np.isfinite(cD_over)
        best_any = np.minimum.reduce([comp, corrA, corrD, c["exact"]])
        rec = {"s": s, "m": row["m"], "n_cg": row["n_cg"],
               # prediction 1 (A): smallest cost ratio correction / compression
               # (< 1: correction wins)
               "min_ratio_corrA_over_comp": float(np.min(cA_over[fin])) if fin.any() else None,
               "min_ratio_corrD_over_comp": float(np.min(cD_over[finD])) if finD.any() else None,
               "eps_correction_wins_A": c["eps"][fin & (cA_over < 1)].tolist(),
               "eps_correction_wins_D": c["eps"][finD & (cD_over < 1)].tolist(),
               "min_corrA": float(np.min(corrA)), "min_corrD": float(np.min(corrD)),
               # the same minimum over non-vacuous accuracies eps < D* = m(D*)^2 only (every
               # design has A-excess at most D*); added after the run for reporting, the verdict
               # of prediction 1 is unchanged
               "min_corrA_nonvacuous": (float(np.min(corrA[c["eps"] < row["m"] ** 2]))
                                        if np.any(c["eps"] < row["m"] ** 2) else None),
               "corr_below_p": bool(np.min(corrA) < p or np.min(corrD) < p),
               "per_variant_min_ratio": {k: (float(np.min((c[k] / c["comp_real"])[np.isfinite(
                   c[k] / c["comp_real"])])) if np.any(np.isfinite(c[k] / c["comp_real"]))
                   else None) for k in CRIT_KEYS_A},
               # prediction 4: at the smallest eps, is p the cheapest certified cost?
               "exact_cheapest_at_smallest_eps": bool(p <= best_any[-1]),
               "eps_exact_cheapest_from": (float(c["eps"][np.argmax(c["exact"] <= best_any)])
                                           if np.any(c["exact"] <= best_any) else None)}
        out["per_s"].append(rec)
    return out, C


# ---------------------------------------------------------------------------------------
# prediction 3: svd against the tail-optimal lower bound
# ---------------------------------------------------------------------------------------
def svd_tail(kappa: float) -> dict:
    B = load(kappa, "study_bases_k{k}.pkl")
    rows = []
    for x in B["rows"]:
        if x["skipped"]:
            rows.append({"k": x["k"], "skipped": True})
            continue
        lb = x["lb"]
        r = {"k": x["k"], "skipped": False, "lb": lb}
        for key in ("rho_svd", "rho_rsvd", "rho_greedy", "rho_sketch", "rho_probe", "rho_best",
                    "rho_wsvd", "rho_cluster"):
            if key in x:
                r[key] = x[key]
                r[key.replace("rho_", "over_lb_")] = x[key] / lb if lb > 0 else None
        rows.append(r)
    ok = [r for r in rows if not r["skipped"] and r.get("over_lb_svd") is not None]
    rat = [r["over_lb_svd"] for r in ok]
    return {"kappa": kappa, "rho0": B["rho0"], "r_kept": B["r_kept"], "rows": rows,
            "svd_over_lb_min": min(rat) if rat else None,
            "svd_over_lb_max": max(rat) if rat else None,
            "svd_over_lb_argmax_k": ok[int(np.argmax(rat))]["k"] if rat else None}


# ---------------------------------------------------------------------------------------
# prediction 2: actual excess at matched cost
# ---------------------------------------------------------------------------------------
def matched(kappa: float) -> dict:
    Dz = load(kappa, "study_designs_k{k}.pkl")
    comp = load(kappa, "actual_comp_k{k}.pkl")["rows"]
    saa = load_opt(kappa, "actual_saa_k{k}.pkl")
    fresh = load_opt(kappa, "actual_fresh_k{k}.pkl")
    B = load(kappa, "study_bases_k{k}.pkl")
    p = B["p"]
    s = (saa or fresh)["s"]
    ncg = next(x["n_cg"] for x in Dz["rows"] if x["crit"] == "A" and x["s"] == s)
    g1 = 2 * ncg + 1

    def comparator(crit, C, allow_exact=True):
        if allow_exact and C >= p:
            return 0.0, "exact", p
        cand = [x for x in comp if x["basis"] == "rsvd" and x["crit"] == crit and x["s"] == s
                and x["cost"] <= C]
        if not cand:
            return None, None, None
        best = max(cand, key=lambda x: x["k"])
        return best["excess"], f"rsvd k={best['k']}", best["cost"]

    rows = []
    for r in (saa["rows"] if saa else []):
        for T in S2.T_SAA:
            C = r["basis_solves"] + T * (r["k"] + r["N"]) * g1
            ce, cname, ccost = comparator(r["crit"], C)
            ge, gname, gcost = comparator(r["crit"], C, allow_exact=False)
            rows.append({"method": "saa", "crit": r["crit"], "k": r["k"], "N": r["N"],
                         "seed": r["seed"], "T": T, "cost": C, "excess": r["excess"],
                         "comp_excess": ce, "comp": cname, "comp_cost": ccost,
                         "grid_excess": ge, "grid_comp": gname, "grid_cost": gcost})
    for r in (fresh["rows"] if fresh else []):
        # The k deflation solves per iteration (Lemma 6.3 charges (k + N)(gamma + 1)) are not
        # counted here. This favors correction. With the measured counts of this analysis every
        # fresh-probe case already costs more than p solves, and counting them would move some
        # rank-grid ratios only inside the printed min-max range, so no reported number changes.
        # (With the preconditioned counts of p73_precond.py, three cases cost 1060 < p solves:
        # kappa = 0.1, k = 30, N = T = 10; 3760 with these solves. Compression has the lower
        # excess in them under either charge.)
        C = r["basis_solves"] + r["T"] * r["N"] * g1
        ce, cname, ccost = comparator("A", C)
        ge, gname, gcost = comparator("A", C, allow_exact=False)
        rows.append({"method": "fresh", "crit": "A", "k": r["k"], "N": r["N"], "seed": r["seed"],
                     "T": r["T"], "cost": C, "excess": r["excess"], "comp_excess": ce,
                     "comp": cname, "comp_cost": ccost, "grid_excess": ge, "grid_comp": gname,
                     "grid_cost": gcost})
    return {"kappa": kappa, "s": s, "n_cg": ncg, "gamma_plus_1": g1, "rows": rows}


def matched_summary(rows: list[dict], key: str = "comp_excess") -> dict:
    tol = 1e-12
    have = [r for r in rows if r[key] is not None]
    tie = [r for r in have if abs(r["excess"]) <= tol and abs(r[key]) <= tol]
    comp_lower = [r for r in have if r not in tie and r[key] < r["excess"]]
    ratios = [r["excess"] / r[key] for r in have
              if r not in tie and r[key] > tol and r["excess"] > 0]
    n = len(have) - len(tie)
    return {"configs": len(rows), "with_comparator": len(have), "ties": len(tie),
            "no_comparator": len(rows) - len(have),
            "comp_lower": len(comp_lower),
            "frac_comp_lower": len(comp_lower) / n if n else None,
            "comp_exact_used": sum(1 for r in have if r.get("comp") == "exact"
                                   and key == "comp_excess"),
            "all_cost_at_least_p": all(r["comp"] == "exact" for r in have) if have else None,
            "median_ratio_corr_over_comp": float(np.median(ratios)) if ratios else None,
            "ratio_count": len(ratios)}


# ---------------------------------------------------------------------------------------
# the rest: fresh certificates, ERS, matrix-free sample, discretization
# ---------------------------------------------------------------------------------------
def certs(kappa: float) -> dict | None:
    d = load_opt(kappa, "actual_cert_k{k}.pkl")
    if d is None:
        return None
    rows = d["rows"]
    return {"kappa": kappa, "rows": rows, "covered": sum(r["covered"] for r in rows),
            "n": len(rows),
            "bound_over_gap_median": float(np.median([r["bound"] / r["gap"] for r in rows
                                                      if r["gap"] > 0])),
            "gap_over_excess_median": float(np.median([r["gap"] / r["excess"] for r in rows
                                                       if r["excess"] > 0])),
            "radius": rows[0]["radius"] if rows else None}


def ers(kappa: float) -> dict | None:
    d = load_opt(kappa, "actual_ers_k{k}.pkl")
    return None if d is None else {"kappa": kappa, "rows": d["rows"]}


def mf(kappa: float) -> dict:
    return {k: load_opt(kappa, f"mf_{k}_k{{k}}.pkl") for k in ("basis", "A", "D")}


def disc(kappa: float) -> dict | None:
    d = load_opt(kappa, "disc_k{k}.pkl")
    return None if d is None else {"kappa": kappa, "summary": d["summary"]}


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
STYLE = {  # (label, color, dash) -- grayscale-safe: every series also differs in dash
    "comp_real": ("compression, $\\rho_k$ known", "C0", "-"),
    "comp_mf": ("compression, probe certificate", "C0", (0, (4, 1.5))),
    "corr_T10_real": ("correction, $T=10$", "C1", (0, (1, 1.2))),
    "corr_T3_real_idealsolver": ("correction, $T=3$, ideal solver", "C1", (0, (5, 2, 1, 2))),
    "corrD_T10_real": ("correction (D), $T=10$", "0.4", (0, (2, 2))),
    "exact": ("exact (assembly), $p$", "0.15", "-"),
}


def fig_regime(certC: dict, path: Path):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    kappas = sorted(certC, reverse=True)
    budgets = [r["s"] for r in certC[kappas[0]]["rows"]]
    fig, axes = plt.subplots(len(kappas), len(budgets), figsize=(6.6, 1.9 * len(kappas) + 0.5),
                             sharex=True, sharey=True, squeeze=False)
    for i, kap in enumerate(kappas):
        C = certC[kap]
        for j, s in enumerate(budgets):
            ax = axes[i, j]
            c = C["curves"][f"s{s}"]
            x = c["eps"] / c["eps"][0]
            for key, (lab, col, ls) in STYLE.items():
                if key in c:
                    y = np.where(np.isfinite(c[key]), c[key], np.nan)
                    ax.loglog(x, y, color=col, ls=ls, lw=1.0, marker="", label=lab)
            if i == 0:
                ax.set_title(f"$s={s}$", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"$\\kappa={kap:g}$\nsolves", fontsize=8)
            if i == len(kappas) - 1:
                ax.set_xlabel("certified $\\varepsilon/(s\\rho_0)$", fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, path)


def fig_winner(certC: dict, path: Path):
    """log10 (cheapest certified correction / cheapest certified compression) over (kappa, eps);
    hatched where correction is cheaper. Rows: criterion; columns: budget."""
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    kappas = sorted(certC, reverse=True)
    budgets = [r["s"] for r in certC[kappas[0]]["rows"]]
    fig, axes = plt.subplots(2, len(budgets), figsize=(6.6, 3.2), sharex=True, squeeze=False,
                             layout="constrained")
    vals = []
    grids = {}
    for crit in ("A", "D"):
        for s in budgets:
            G = []
            for kap in kappas:
                c = certC[kap]["curves"][f"s{s}"]
                corr = (np.minimum.reduce([c[k] for k in CRIT_KEYS_A]) if crit == "A" else
                        np.minimum.reduce([c[k] for k in c if k.startswith("corrD_")]))
                comp = np.minimum.reduce([c["comp_real"], c["comp_rsvd"], c["comp_mf"]])
                with np.errstate(divide="ignore", invalid="ignore"):
                    G.append(np.log10(corr / comp))
            G = np.array(G)
            grids[(crit, s)] = G
            vals.append(G[np.isfinite(G)])
    allv = np.concatenate([v for v in vals if v.size]) if vals else np.array([0.0, 1.0])
    vmax = float(np.nanmax(np.abs(allv))) if allv.size else 1.0
    import matplotlib.colors as mcolors
    from matplotlib.patches import Rectangle
    cmap = plt.get_cmap("Blues")
    norm = mcolors.Normalize(vmin=min(0.0, float(allv.min()) if allv.size else 0.0), vmax=vmax)
    for a, crit in enumerate(("A", "D")):
        for j, s in enumerate(budgets):
            ax = axes[a, j]
            G = grids[(crit, s)]
            eps0 = certC[kappas[0]]["curves"][f"s{s}"]["eps"]
            x = np.log10(eps0 / eps0[0])
            dx = (x[1] - x[0]) if len(x) > 1 else 1.0
            ext = (x[0] - dx / 2, x[-1] + dx / 2, len(kappas) - 0.5, -0.5)
            im = ax.imshow(np.ma.masked_invalid(G), cmap=cmap, norm=norm, aspect="auto",
                           extent=ext, interpolation="nearest")
            for i in range(len(kappas)):           # hatch the runs where correction is cheaper
                win = np.isfinite(G[i]) & (G[i] < 0)
                j0 = None
                for j in range(len(x) + 1):
                    if j < len(x) and win[j]:
                        j0 = j if j0 is None else j0
                    elif j0 is not None:
                        ax.add_patch(Rectangle((x[j0] - dx / 2, i - 0.5), (j - j0) * dx, 1.0,
                                               fill=False, hatch="////", lw=0.0,
                                               edgecolor="0.1"))
                        j0 = None
            ax.set_xlim(min(ext[:2]), max(ext[:2]))  # eps increasing, as in p73_regime
            ax.set_yticks(range(len(kappas)))
            ax.set_yticklabels([f"{k:g}" for k in kappas], fontsize=7)
            if a == 0:
                ax.set_title(f"$s={s}$", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{crit}: $\\kappa$", fontsize=8)
            if a == 1:
                ax.set_xlabel("$\\log_{10}\\,\\varepsilon/(s\\rho_0)$", fontsize=8)
            ax.grid(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("$\\log_{10}$ (correction / compression)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    _save(fig, path)


def fig_svd_tail(svdt: dict, path: Path):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    kappas = sorted(svdt, reverse=True)
    fig, axes = plt.subplots(1, len(kappas), figsize=(6.6, 2.4), sharey=True, squeeze=False)
    series = [("over_lb_svd", "svd", "-"), ("over_lb_rsvd", "rsvd", (0, (4, 1.5))),
              ("over_lb_best", "best feasible", (0, (1, 1.2))),
              ("over_lb_greedy", "greedy", (0, (5, 2, 1, 2))),
              ("over_lb_probe", "rsvd, probe cert.", (0, (2, 2)))]
    for j, kap in enumerate(kappas):
        ax = axes[0, j]
        rows = [r for r in svdt[kap]["rows"] if not r["skipped"]]
        ks = [r["k"] for r in rows]
        for key, lab, ls in series:
            y = [r.get(key) for r in rows]
            if any(v is not None for v in y):
                ax.semilogx(ks, [np.nan if v is None else v for v in y], ls=ls, ms=3, label=lab)
        ax.axhline(1.0, color="0.3", lw=0.6, marker="")
        ax.set_yscale("log")
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks], fontsize=7)
        ax.minorticks_off()
        ax.set_title(f"$\\kappa={kap:g}$", fontsize=8)
        ax.set_xlabel("rank $k$", fontsize=8)
        if j == 0:
            ax.set_ylabel("$\\rho_k(Q)$ / lower bound", fontsize=8)
    axes[0, -1].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    _save(fig, path)


def fig_matched(match: dict, path: Path):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    marks = {("saa", "A"): ("o", "SAA, A"), ("saa", "D"): ("s", "SAA, D"),
             ("fresh", "A"): ("^", "fresh probes, A")}
    lo, hi = np.inf, 0.0
    for (meth, crit), (mk, lab) in marks.items():
        pts = [(r["grid_excess"], r["excess"]) for m in match.values() for r in m["rows"]
               if r["method"] == meth and r["crit"] == crit and r["grid_excess"] is not None
               and r["grid_excess"] > 0 and r["excess"] > 0]
        if not pts:
            continue
        x, y = np.array(pts).T
        ax.loglog(x, y, ls="", marker=mk, ms=3, mfc="none", mew=0.7, label=lab)
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
    if np.isfinite(lo):
        ax.loglog([lo, hi], [lo, hi], color="0.3", lw=0.7, marker="")
        ax.text(hi, hi, " equal", fontsize=6, va="bottom", ha="right")
    ax.set_xlabel("compression excess at matched cost (grid only)", fontsize=8)
    ax.set_ylabel("correction excess", fontsize=8)
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    _save(fig, path)


ERS_NAMES = {"gks": "RandGKS", "raf": "RAF-OED", "greedy": "greedy", "ours_round": "ours (rounded)",
             "ours_round_box": "ours (box, rounded)"}


def ers_table(per: dict, path: Path, key: str = "rel"):
    """LaTeX table: Phi_D of each binary design relative to an upper bound, and solves.
    key="rel": the continuous optimum over W_s (registered); key="rel_bin": the smallest of
    the binary-design bounds (continuous, Hadamard, spectral; D-038)."""
    meths = None
    lines = []
    for kap in sorted(per, reverse=True):
        e = per[kap].get("ers")
        if not e:
            continue
        rows = e["rows"]
        if meths is None:
            meths = list(dict.fromkeys(r["method"] for r in rows))
        for s in sorted({r["s"] for r in rows}):
            cells = []
            for m in meths:
                r = next((x for x in rows if x["s"] == s and x["method"] == m), None)
                cells.append("--" if r is None or r.get(key) is None
                             else f"{r[key]:.3f} ({r['solves']})")
            lines.append(f"{kap:g} & {s} & " + " & ".join(cells) + r" \\")
    if meths is None:
        return
    head = ("\\begin{tabular}{rr" + "c" * len(meths) + "}\n\\toprule\n$\\kappa$ & $s$ & "
            + " & ".join(ERS_NAMES.get(m, m) for m in meths) + r" \\" + "\n\\midrule\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("wrote", path)


def _save(fig, path: Path):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------------------------------
# macros
# ---------------------------------------------------------------------------------------
KAP_NAME = {0.1: "One", 0.01: "Two", 0.001: "Three"}


def floor_fmt(v: float, digits: int) -> str:
    """v rounded down to the given number of decimals, for lower bounds stated in the text."""
    q = 10 ** digits
    return f"{math.floor(v * q + 1e-9) / q:.{digits}f}"


def macros(summ: dict, path: Path):
    def f2(v):
        return "--" if v is None else f"{v:.2f}"

    def sci(v):
        if v is None:
            return "--"
        m_, e_ = f"{v:.1e}".split("e")
        return f"{m_}\\cdot10^{{{int(e_)}}}"

    mac = {}
    P = summ["predictions"]
    for i in range(1, 5):
        mac[f"pSevenThreePred{['', 'One', 'Two', 'Three', 'Four'][i]}"] = P[str(i)]["verdict"]
    mac["pSevenThreeMinRatioCorrA"] = f2(P["1"]["min_ratio_corrA_over_comp"])
    mac["pSevenThreeMinRatioCorrD"] = f2(P["1"]["min_ratio_corrD_over_comp"])
    mac["pSevenThreeMinCorrOverP"] = f2(P["1"]["min_corr_over_p"])
    mac["pSevenThreeMatchedFrac"] = f2(P["2"]["frac_comp_lower"])
    mac["pSevenThreeMatchedMedianRatio"] = sci(P["2"]["median_ratio_corr_over_comp"])
    mac["pSevenThreeMatchedConfigs"] = str(P["2"]["with_comparator"])
    g = P["2"]["grid_only"]
    mac["pSevenThreeMatchedGridFrac"] = f2(g["frac_comp_lower"])
    mac["pSevenThreeMatchedGridMedianRatio"] = sci(g["median_ratio_corr_over_comp"])
    mac["pSevenThreeMatchedGridConfigs"] = str(g["with_comparator"])
    mac["pSevenThreeMatchedAllAboveP"] = "yes" if P["2"]["all_cost_at_least_p"] else "no"
    # Floors for "at least" statements in the paper (D-087): rounding up would overstate them.
    allS = [r for d in summ["per_kappa"].values() for r in d["certified"]["per_s"]]
    meas = [v for r in allS for k, v in r["per_variant_min_ratio"].items()
            if v is not None and not k.endswith("_idealsolver")]
    mac["pSevenThreeAtLeastCorrAMeas"] = floor_fmt(min(meas), 0)
    mac["pSevenThreeAtLeastCorrA"] = floor_fmt(P["1"]["min_ratio_corrA_over_comp"], 1)
    mac["pSevenThreeAtLeastCorrD"] = floor_fmt(P["1"]["min_ratio_corrD_over_comp"], 0)
    mac["pSevenThreeMinCorrSolves"] = f"{min(min(r['min_corrA'], r['min_corrD']) for r in allS):.0f}"
    nv = [r["min_corrA_nonvacuous"] for r in allS if r["min_corrA_nonvacuous"] is not None]
    mac["pSevenThreeMinCorrSolvesNonvac"] = f"{min(nv):.0f}"
    mac["pSevenThreeMatchedCompLower"] = str(P["2"]["comp_lower"])
    mac["pSevenThreeMatchedTies"] = str(P["2"]["ties"])
    rows = [r for rr in summ["matched_rows"].values() for r in rr]
    p = summ["per_kappa"][next(iter(summ["per_kappa"]))]["certified"]["p"]
    mac["pSevenThreeAtLeastStochCostOverP"] = floor_fmt(min(r["cost"] for r in rows) / p, 1)
    # Grid-only comparison (plan Amendment A1; D-089): counts and the cost of correction's wins.
    gr = [r for r in rows if r["grid_excess"] is not None]
    mac["pSevenThreeMatchedGridCompLower"] = str(sum(r["grid_excess"] < r["excess"] for r in gr))
    gw = [r["cost"] / r["grid_cost"] for r in gr if r["excess"] < r["grid_excess"]]
    if gw:
        mac["pSevenThreeGridWinCostAtLeast"] = floor_fmt(min(gw), 0)
        mac["pSevenThreeGridWinCostMax"] = sci(max(gw))
    # randomized range finder against the truncated SVD (ratio of tails rho_k, grid of k)
    rr = [row["rho_rsvd"] / row["rho_svd"] for d in summ["per_kappa"].values()
          for row in d["svd_tail"]["rows"] if not row.get("skipped") and row.get("rho_svd")]
    mac["pSevenThreeRsvdOverSvdMax"] = f2(max(rr))
    # Theorem D with the ideal solver (gamma + 1 = 2), T = 1, c_Q = 4, delta = 0.05: R_min / p
    tq = math.log(p * (p + 1) / 0.05)
    mac["pSevenThreeIdealRminOverP"] = f2(min(16 * 2 * tq * (1 + r["m"]) ** 2 / 4 for r in allS) / p)
    mac["pSevenThreeSvdLbMin"] = f2(P["3"]["svd_over_lb_min"])
    mac["pSevenThreeSvdLbMax"] = f2(P["3"]["svd_over_lb_max"])
    for kap, d in summ["per_kappa"].items():
        nm = KAP_NAME.get(float(kap), "X")
        if d.get("certs"):
            mac[f"pSevenThreeCertCovered{nm}"] = f"{d['certs']['covered']}/{d['certs']['n']}"
            mac[f"pSevenThreeCertBoundGap{nm}"] = f2(d["certs"]["bound_over_gap_median"])
        m = d.get("mf") or {}
        if m.get("basis"):
            mac[f"pSevenThreeMfProbeRatio{nm}"] = f2(m["basis"]["ratio"])
        if m.get("A"):
            mac[f"pSevenThreeMfAValueErr{nm}"] = sci(m["A"]["value_err"])
            mac[f"pSevenThreeMfAGradErr{nm}"] = sci(m["A"]["grad_err"])
            mac[f"pSevenThreeMfASecPerSolve{nm}"] = f"{m['A']['seconds_per_solve']:.3f}"
            mem = m["A"].get("memory")
            if mem:   # matrix-free storage against the assembled Ft (D-037)
                mac[f"pSevenThreeMfAFactorsMB{nm}"] = f"{mem['factors_MB']:.0f}"
                mac[f"pSevenThreeMfAWorkMB{nm}"] = f"{mem['arrays_MB'] + mem['sweep_MB']:.0f}"
                mac[f"pSevenThreeDenseFtMB{nm}"] = f"{mem['dense_Ft_MB']:.0f}"
        if m.get("D"):
            mac[f"pSevenThreeMfDEllReq{nm}"] = str(m["D"]["ell_req"])
            ok = [r["ell"] for r in m["D"]["rows"] if r.get("err") is not None and r["err"] < 1e-6]
            mac[f"pSevenThreeMfDEllNeeded{nm}"] = str(min(ok)) if ok else "--"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote", path)


# ---------------------------------------------------------------------------------------
def main(smoke: bool = False):
    stem = "p73_report"
    kappas = list(S1.CFG["kappas"])
    if smoke:
        S2.smoke_setup()
        kappas = kappas[:1]
        for k in OUT:
            OUT[k] = S1.CACHE
    per, certC, svdt, match = {}, {}, {}, {}
    for kap in kappas:
        cert_sum, certC[kap] = certified(kap)
        svdt[kap] = svd_tail(kap)
        match[kap] = matched(kap)
        per[kap] = {"certified": cert_sum, "svd_tail": svdt[kap],
                    "matched": {"summary": matched_summary(match[kap]["rows"]),
                                "summary_grid_only": matched_summary(match[kap]["rows"],
                                                                     "grid_excess"),
                                "n_cg": match[kap]["n_cg"],
                                "gamma_plus_1": match[kap]["gamma_plus_1"]},
                    "certs": certs(kap), "ers": ers(kap), "mf": mf(kap), "disc": disc(kap)}
    p = per[kappas[0]]["certified"]["p"]
    allS = [r for d in per.values() for r in d["certified"]["per_s"]]
    rA = [r["min_ratio_corrA_over_comp"] for r in allS if r["min_ratio_corrA_over_comp"]]
    rD = [r["min_ratio_corrD_over_comp"] for r in allS if r["min_ratio_corrD_over_comp"]]
    min_corr = min(min(r["min_corrA"], r["min_corrD"]) for r in allS)
    p1_holds = (min(rA + rD) >= 1.0) and min_corr >= p
    allm = [r for m in match.values() for r in m["rows"]]
    msum = matched_summary(allm)
    gsum = matched_summary(allm, "grid_excess")
    svd_min = min(d["svd_over_lb_min"] for d in svdt.values() if d["svd_over_lb_min"])
    svd_max = max(d["svd_over_lb_max"] for d in svdt.values() if d["svd_over_lb_max"])
    p4 = all(r["exact_cheapest_at_smallest_eps"] for r in allS)
    preds = {
        "1": {"statement": "certified correction never cheaper than certified compression, "
                           "nor than p", "verdict": "holds" if p1_holds else "fails",
              "min_ratio_corrA_over_comp": min(rA) if rA else None,
              "min_ratio_corrD_over_comp": min(rD) if rD else None,
              "min_corr_over_p": min_corr / p},
        "2": {"statement": "compression has the lower actual excess in most configurations",
              "verdict": ("holds" if (msum["frac_comp_lower"] or 0) > 0.5 else "fails"), **msum,
              "grid_only": gsum},
        "3": {"statement": "svd within 1.03-4.3 of the tail lower bound, within 10 everywhere",
              "verdict": ("holds" if svd_max <= 10 and svd_min >= 1.0 else "fails"),
              "within_phase6_range": bool(svd_min >= 1.03 - 1e-9 and svd_max <= 4.3 + 1e-9),
              "svd_over_lb_min": svd_min, "svd_over_lb_max": svd_max},
        "4": {"statement": "assembly cheapest certified strategy at small eps, every kappa",
              "verdict": "holds" if p4 else "fails"},
    }
    summ = {"predictions": preds, "per_kappa": per, "smoke": smoke, "plan": "configs/p73_plan.md",
            "matched_rows": {kap: match[kap]["rows"] for kap in kappas}}   # for --figure-only
    arrays = {}
    for kap in kappas:
        for s_key, c in certC[kap]["curves"].items():
            for k, v in c.items():
                arrays[f"k{kap:g}_{s_key}_{k}"] = np.asarray(v)
    repro.save_run(OUT["results"] / stem, arrays, seed=S1.CFG["seed"],
                   summary=to_jsonable(summ))
    macros(to_jsonable(summ), OUT["macros"] / "p73.tex")
    ers_table(per, OUT["macros"] / "p73_ers_table.tex")
    ers_table(per, OUT["macros"] / "p73_ers_table_bin.tex", key="rel_bin")
    fig_regime(certC, OUT["figures"] / "p73_regime.pdf")
    fig_winner(certC, OUT["figures"] / "p73_winner.pdf")
    fig_svd_tail(svdt, OUT["figures"] / "p73_svd_tail.pdf")
    fig_matched(match, OUT["figures"] / "p73_matched.pdf")
    print(json.dumps(to_jsonable(preds), indent=1))
    return summ


def load_summary() -> dict:
    """The summary of results/p73_report.json. Results written before the field
    min_corrA_nonvacuous existed get it from the cost curves in results/p73_report.npz, exactly as
    certified() computes it."""
    d = json.loads((OUT["results"] / "p73_report.json").read_text())["summary"]
    rows = [r for v in d["per_kappa"].values() for r in v["certified"]["per_s"]]
    if all("min_corrA_nonvacuous" in r for r in rows):
        return d
    with np.load(OUT["results"] / "p73_report.npz") as A:
        for kap, v in d["per_kappa"].items():
            for r in v["certified"]["per_s"]:
                if "min_corrA_nonvacuous" in r:
                    continue
                pre = f"k{float(kap):g}_s{r['s']}_"
                corrA = np.minimum.reduce([A[pre + k] for k in CRIT_KEYS_A])
                nv = A[pre + "eps"] < r["m"] ** 2
                r["min_corrA_nonvacuous"] = float(np.min(corrA[nv])) if nv.any() else None
    return d


def write_macros_from(d: dict):
    """theory/generated/p73.tex and the two ERS tables from the saved summary."""
    macros(d, OUT["macros"] / "p73.tex")
    per = {float(k): v for k, v in d["per_kappa"].items()}      # JSON keys are strings
    ers_table(per, OUT["macros"] / "p73_ers_table.tex")
    ers_table(per, OUT["macros"] / "p73_ers_table_bin.tex", key="rel_bin")


def figure_only(smoke: bool = False):
    """Redraw the four figures, and rewrite p73.tex and the two ERS tables, from
    results/p73_report.{json,npz} alone (Step 7.5)."""
    if smoke:
        S2.smoke_setup()
        for k in OUT:
            OUT[k] = S1.CACHE
    d = load_summary()
    certC: dict = {}
    with np.load(OUT["results"] / "p73_report.npz") as A:
        for key in A.files:
            kk, sk, name = key.split("_", 2)
            cur = certC.setdefault(float(kk[1:]), {"curves": {}})["curves"]
            cur.setdefault(sk, {})[name] = A[key]
    for C in certC.values():
        C["rows"] = [{"s": int(sk[1:])} for sk in sorted(C["curves"], key=lambda x: int(x[1:]))]
    svdt = {float(k): v["svd_tail"] for k, v in d["per_kappa"].items()}
    match = {float(k): {"rows": v} for k, v in d["matched_rows"].items()}
    fig_regime(certC, OUT["figures"] / "p73_regime.pdf")
    fig_winner(certC, OUT["figures"] / "p73_winner.pdf")
    fig_svd_tail(svdt, OUT["figures"] / "p73_svd_tail.pdf")
    fig_matched(match, OUT["figures"] / "p73_matched.pdf")
    write_macros_from(d)


def macros_only(smoke: bool = False):
    """Rewrite theory/generated/p73.tex and the two ERS tables from results/ alone."""
    if smoke:
        S2.smoke_setup()
        for k in OUT:
            OUT[k] = S1.CACHE
    write_macros_from(load_summary())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 5 of configs/p73_plan.md: the report.")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figures and rewrite the macros and tables from results/ only")
    ap.add_argument("--macros-only", action="store_true",
                    help="rewrite p73.tex and the two ERS tables from results/ only")
    a = ap.parse_args()
    if a.macros_only:
        macros_only(a.smoke)
    elif a.figure_only:
        figure_only(a.smoke)
    else:
        main(smoke=a.smoke)
