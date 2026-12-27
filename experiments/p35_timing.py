"""Phase 3.5 (cost model check): wall time of one PDE solve versus compressed optimization.

The cost model of p35_strategies.py counts PDE solves (c_F) and charges nothing for the
compressed optimization, whose cost is flops only, of order T(pk + k^3). This script
measures both on the base testbed (single thread), so that the omission can be quantified:
* c_F: one application of Ft to a vector, i.e. a prior square-root solve, the
  Crank--Nicolson sweep over the observation window and the observation, measured for a
  single right-hand side and per column of a block of 16;
* the SQP solve of the compressed A-optimal design problem at rank k (tolerance 1e-10 as in
  P3.4/P3.5), from the uniform design, for several k.

Finally the Gate 2 ratios of P3.5 are recomputed with compression charged the largest
measured optimization time (in solves, block rate) and correction charged nothing for its
own optimization, which can only favour correction.

Outputs: results/p35_timing.json, theory/generated/p35_timing.tex.
Run:  .venv/bin/python experiments/p35_timing.py   (on an otherwise idle machine)
      .venv/bin/python experiments/p35_timing.py --macros-only   (macros from the results)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import p3_common as C  # noqa: E402
from dtoed import operators as op  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import repro  # noqa: E402

KAPPA = 0.01
S = 40
KS = [50, 150, 300, 600]
REPS = 5


def median_time(fn, reps=REPS):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    c = C.CONFIG
    grid = op.Grid(c["N"])
    model = op.AdvectionDiffusion(grid, kappa=KAPPA, dt=c["dt"], speed=c["speed"],
                                  rannacher=c["rannacher"])
    prior = op.BilaplacianPrior(grid, ell=c["ell"], robin=c["robin"])
    sensors = op.sensors_grid(grid, c["n_sensors_side"])
    steps = [int(round(t / c["dt"])) for t in c["obs_times"]]
    rng = repro.make_rng(351)

    def apply_Ft(M):
        U = model.forward(prior.sqrt_apply(M), steps)
        return np.concatenate([u[sensors] for u in U], axis=0) / c["sigma"]

    # consistency with the assembled operator (guards against timing the wrong thing)
    tb = C.load(KAPPA)
    x = rng.standard_normal(grid.n)
    err = float(np.linalg.norm(apply_Ft(x) - tb.Ft @ x) / np.linalg.norm(tb.Ft @ x))
    x1 = rng.standard_normal((grid.n, 1))
    X16 = rng.standard_normal((grid.n, 16))
    t1 = median_time(lambda: apply_Ft(x1))
    t16 = median_time(lambda: apply_Ft(X16)) / 16

    red = C.reduced(KAPPA)
    rows = []
    for k in KS:
        if k >= red.r:
            continue
        Qt = red.Qt_svd(k)
        obj = opt.TraceInv(red.L @ Qt, const=float(red.n - k))
        res = {}

        def solve():
            res["r"] = opt.minimize_simplex(obj, red.p, float(S), tol=1e-10, maxit=200)

        tk = median_time(solve, reps=3)
        rows.append({"k": k, "seconds": tk, "iters": int(res["r"].iters),
                     "converged": bool(res["r"].converged),
                     "in_solves_single": tk / t1, "in_solves_block": tk / t16})
        print(rows[-1], flush=True)
    out = {"kappa": KAPPA, "s": S, "n": grid.n, "n_steps": steps[-1], "check_rel_err": err,
           "c_F_seconds_single": t1, "c_F_seconds_block16_per_col": t16, "compressed": rows}
    out["gate2_with_overhead"] = robustness(max(r["in_solves_block"] for r in rows))
    print(json.dumps(out, indent=1))
    (C.HERE / "results" / "p35_timing.json").write_text(
        json.dumps(repro.run_metadata(seed=351, summary=out), indent=2, default=str))
    write_macros(out)


def write_macros(out: dict) -> None:
    """Write theory/generated/p35_timing.tex from the summary ``out``. The factors are quoted
    as lower bounds ("at least"), so they are rounded down."""
    big = max(out["compressed"], key=lambda r: r["k"])
    g = out["gate2_with_overhead"]
    mac = {"pThreeFiveCFms": f"{1e3 * out['c_F_seconds_single']:.0f}",
           "pThreeFiveCFblockms": f"{1e3 * out['c_F_seconds_block16_per_col']:.0f}",
           "pThreeFiveOptK": str(big["k"]),
           "pThreeFiveOptSolves": f"{big['in_solves_block']:.0f}",
           "pThreeFiveOvCertKappaSmall": f"{math.floor(1 / g['cert_max_small_kappa'])}",
           "pThreeFiveOvCertKappaBig": f"{math.floor(1 / g['cert_max_all'])}",
           "pThreeFiveOvActKappaSmall": f"{math.floor(1 / g['actual_max_small_kappa'])}",
           # all kappa, one decimal rounded down (D-089: replaces a literal 9.9 in the paper)
           "pThreeFiveOvActKappaBig":
               f"{math.floor(10 / max(a['ratio'] for a in g['actual'])) / 10:.1f}"}
    (C.HERE.parent / "theory" / "generated" / "p35_timing.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print(mac)


def robustness(ov: float) -> dict:
    """Largest compression/correction cost ratios of P3.5 with ``ov`` solves added to every
    compression cost (certified: over all eps, T in {3, 10, 50}; actual: best tested SAA)."""
    d = json.loads((C.HERE / "results" / "p35_strategies.json").read_text())["summary"]
    A = np.load(C.HERE / "results" / "p35_strategies.npz")
    cert = []
    for x in d["certified"]:
        key = f"k{x['kappa']:g}_s{x['s']}_{x['tag']}"
        comp = A[f"comp_real_{key}"] + ov
        best = 0.0
        for T in (3, 10, 50):
            corr = A[f"corr_T{T}_real_{key}"]
            m = np.isfinite(comp) & np.isfinite(corr)
            best = max(best, float((comp[m] / corr[m]).max()))
        cert.append({"kappa": x["kappa"], "s": x["s"], "tag": x["tag"], "max_ratio": best})
    act = [{"kappa": a["kappa"], "s": a["s"],
            "ratio": (a["best"]["cost_comp"] + ov) / a["best"]["cost_saa"]}
           for a in d["gate2"]["actual"]]
    return {"overhead_solves": ov, "certified": cert, "actual": act,
            "cert_max_all": max(c["max_ratio"] for c in cert),
            "cert_max_small_kappa": max(c["max_ratio"] for c in cert if c["kappa"] <= 1e-2),
            "actual_max_small_kappa": max(a["ratio"] for a in act if a["kappa"] <= 1e-2)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3.5 solve timings. Without options: the full "
                                 "run (on an otherwise idle machine).")
    ap.add_argument("--macros-only", action="store_true",
                    help="rewrite the macros from results/ only, without re-timing")
    if ap.parse_args().macros_only:
        d = json.loads((C.HERE / "results" / "p35_timing.json").read_text())
        write_macros(d.get("summary", d))
    else:
        main()
