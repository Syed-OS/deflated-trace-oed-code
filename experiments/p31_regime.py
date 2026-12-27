"""Phase 3.1: analytical regime estimate (numbers for the paper).

Model: rho(k) = rho_0 k^{-alpha}; costs in PDE solves c_F; a solve with I + H(w) costs
gamma c_F; T optimizer iterations; a rank-k deflation basis costs c_Q k.

* compression to certified eps:      C_comp = c_Q k_c,  k_c = (L s rho_0 / eps)^{1/alpha};
* deflated SAA (rank k, N probes):   C_corr = c_Q k + T (k + N)(gamma + 1),
  certified eps = 2 s rho(k) (1 + m) r_N,  r_N = 2 sqrt(t'/N) + 2 t'/N.

Outputs theory/generated/p31_*.tex:
* R_min = 16 T (gamma+1) t' (1+m)^2 / c_Q: below this numerical rank correction can never
  certify a smaller excess than compression at equal cost (exact statement in the note);
* the crossover rank k_x (leading order in eps -> 0) as a function of alpha;
* a brute-force check of the leading-order k_x formula against the exact minimum over
  integer k and real N.
Run:  .venv/bin/python experiments/p31_regime.py [--macros-only]
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from dtoed import repro  # noqa: E402
GEN = ROOT / "theory" / "generated"
RES = ROOT / "experiments" / "results"

DELTA = 0.05
P = 900
TPRIME = math.log(P * (P + 1) / DELTA)


def r_N(N, t=TPRIME):
    return 2 * np.sqrt(t / N) + 2 * t / N


def N_star(a, t=TPRIME):
    return t * (1 + np.sqrt(1 + 2 * a)) ** 2 / a**2


def R_min(T, gamma, m, cQ, t=TPRIME):
    return 16 * T * (gamma + 1) * t * (1 + m) ** 2 / cQ


def k_cross(alpha, T, gamma, m, cQ, t=TPRIME):
    """Leading-order crossover rank (compression rank at the eps where both costs agree)."""
    B = cQ + T * (gamma + 1)
    K = (1 + 1 / (2 * alpha)) * B ** (2 * alpha / (2 * alpha + 1)) * \
        (32 * alpha * T * (gamma + 1) * t * (1 + m) ** 2) ** (1 / (2 * alpha + 1))
    return (K / cQ) ** (2 * alpha + 1)


def exact_costs(alpha, x, T, gamma, m, cQ, t=TPRIME, kmax=10**15):
    """Exact (integer k, ceil N) certified costs at s rho_0 / eps = x (rho_0 s = 1)."""
    eps = 1.0 / x
    kc = math.ceil(x ** (1 / alpha))
    comp = cQ * kc
    ks = np.unique(np.round(np.logspace(0, math.log10(min(kmax, kc)), 4000)).astype(np.int64))
    rho = ks.astype(float) ** (-alpha)
    a = eps / (2 * rho * (1 + m))
    N = np.ceil(N_star(a, t))
    corr = cQ * ks + T * (ks + N) * (gamma + 1)
    return comp, float(corr.min())


def main():
    alphas = [0.1, 0.25, 0.5, 1.0, 2.0]
    settings = [  # (label, T, gamma, m, cQ)
        ("optimistic", 10, 20, 3.0, 4.0),
        ("typical", 50, 40, 10.0, 4.0),
        ("no $\\sqrt{D^*}$ factor", 10, 20, 0.0, 4.0),
    ]
    out = {"tprime": TPRIME, "p": P, "delta": DELTA, "rows": []}
    for lab, T, g, m, cQ in settings:
        row = {"label": lab, "T": T, "gamma": g, "m": m, "cQ": cQ,
               "R_min": R_min(T, g, m, cQ),
               "k_cross": {str(a): k_cross(a, T, g, m, cQ) for a in alphas}}
        out["rows"].append(row)
    # brute-force check of the leading-order crossover for the optimistic setting
    chk = []
    lab, T, g, m, cQ = settings[0]
    for a in (0.25, 0.5, 1.0):
        kx = k_cross(a, T, g, m, cQ)
        # find the exact crossover x by bisection on log x
        lo, hi = 1.0, 1e30
        f = lambda x: exact_costs(a, x, T, g, m, cQ)  # noqa: E731
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            c1, c2 = f(mid)
            if c1 < c2:
                lo = mid
            else:
                hi = mid
            if hi / lo < 1 + 1e-6:
                break
        kx_exact = lo ** (1 / a)
        chk.append({"alpha": a, "k_cross_leading": kx, "k_cross_exact": kx_exact,
                    "ratio": kx_exact / kx})
    out["check"] = chk
    RES.mkdir(exist_ok=True)
    (RES / "p31_regime.json").write_text(
        json.dumps(repro.run_metadata(seed=None, summary=out), indent=2, default=str))
    for c in chk:
        print(c)
    write_tables(out, alphas)
    write_macros(out)
    print(json.dumps(out["rows"], indent=1))


def write_tables(out: dict, alphas: list) -> None:
    """theory/generated/p31_table.tex and p31_check.tex, from the summary."""
    chk = out["check"]

    def sci(x):
        e = int(math.floor(math.log10(x)))
        mnt = x / 10**e
        return f"{mnt:.1f}\\cdot10^{{{e}}}" if e >= 4 else f"{x:,.0f}".replace(",", "\\,")

    L = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r"setting & $T$ & $\gamma$ & $m$ & $R_{\min}$ & " +
         " & ".join(f"$k_\\times(\\alpha={a:g})$" for a in alphas[:3]) + r"\\",
         r"\midrule"]
    for row in out["rows"]:
        L.append(f"{row['label']} & {row['T']} & {row['gamma']} & {row['m']:g} & "
                 f"${sci(row['R_min'])}$ & " +
                 " & ".join(f"${sci(row['k_cross'][str(a)])}$" for a in alphas[:3]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    GEN.mkdir(exist_ok=True)
    (GEN / "p31_table.tex").write_text("\n".join(L) + "\n")
    L2 = [r"\begin{tabular}{lrrr}", r"\toprule",
          r"$\alpha$ & leading order & exact & ratio\\", r"\midrule"]
    for c in chk:
        L2.append(f"${c['alpha']:g}$ & ${sci(c['k_cross_leading'])}$ & "
                  f"${sci(c['k_cross_exact'])}$ & ${c['ratio']:.2f}$\\\\")
    L2 += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "p31_check.tex").write_text("\n".join(L2) + "\n")


def write_macros(out: dict) -> None:
    """theory/generated/p31_numbers.tex. D-089 adds the typical and no-(1+m)^2 thresholds and
    the heuristic 8 c_T log p / c_Q (a tight certificate s rho_k sqrt(2 log p / N), doubled for
    the excess), all quoted with "about" and rounded to two significant digits."""
    def sci2(x):
        e = int(math.floor(math.log10(x)))
        return f"{x / 10**e:.1f}\\cdot10^{{{e}}}"

    rows = out["rows"]
    heur = [8 * r["T"] * (r["gamma"] + 1) * math.log(out["p"]) / r["cQ"] for r in rows[:2]]
    macros = {"pThreeOneTprime": f"{TPRIME:.1f}",
              "pThreeOneRminOpt": sci2(rows[0]["R_min"]),
              "pThreeOneRminTyp": sci2(rows[1]["R_min"]),
              "pThreeOneRminNoM": sci2(rows[2]["R_min"]),
              "pThreeOneHeurOpt": sci2(heur[0]),
              "pThreeOneHeurTyp": sci2(heur[1])}
    (GEN / "p31_numbers.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print(macros)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3.1 regime estimate. Without options: the "
                                 "full run.")
    ap.add_argument("--macros-only", action="store_true",
                    help="rewrite the macros and tables from results/ only, without recomputing")
    if ap.parse_args().macros_only:
        d = json.loads((RES / "p31_regime.json").read_text())
        d = d.get("summary", d)
        write_tables(d, [float(a) for a in d["rows"][0]["k_cross"]])
        write_macros(d)
    else:
        main()
