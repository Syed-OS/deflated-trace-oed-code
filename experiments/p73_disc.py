"""Step 7.3: discretization check (reported, not a gate).

Pre-registered in configs/p73_plan.md ("Testbed", discretization check): the leading K_CHECK
squared singular values of Ft at the study discretization (N = 316, dt = 0.005) against

* N = 224 (n = 50 176), same sensor grid and dt, for every kappa;
* dt = 0.0025 at N = 316, for kappa = 1e-3 (the least converged case in P3.2),

computed matrix-free by the randomized SVD (k = 100, oversampling 20, two power iterations;
``deflation.Q_rsvd_mf`` on ``operators.PDEForward``). The same randomized SVD applied to the
assembled study operator (stage 1) is a control: its difference from the exact spectrum is
the method error, below which a discretization difference is not resolved.

Outputs: cache/p73/disc_k{kappa}.pkl per kappa; summary printed (relative differences of the
leading squared singular values: max over j <= 10, j <= 50 and j <= 100).
Run:  .venv/bin/python experiments/p73_disc.py [--smoke]
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from dtoed.repro import write_atomic  # noqa: E402

import p73_assemble as S1  # noqa: E402
import p73_study as S2  # noqa: E402
from dtoed import deflation as df  # noqa: E402
from dtoed.linop import DenseForward  # noqa: E402


def leading_sig2(Fop, k, oversample, power, rng) -> tuple[np.ndarray, int, float]:
    t0 = time.time()
    _, FQ = df.Q_rsvd_mf(Fop, k, oversample=oversample, power=power, rng=rng)
    sv = np.linalg.svd(FQ, compute_uv=False)
    return sv**2, Fop.counter.total, time.time() - t0


def rel(a, b, j):
    return float(np.max(np.abs(a[:j] - b[:j]) / b[:j]))


def run(kappa: float) -> dict:
    f = S1.CACHE / f"disc_k{kappa:g}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    ch = S1.CFG["check"]
    k, o, q = ch["k"], ch["oversample"], ch["power"]
    e = np.load(S1.paths(kappa)["eig"])
    exact = np.maximum(e["sig2"], 0.0)[:k]
    D = S2.load(kappa)
    out = {"kappa": kappa, "exact": exact}
    rng = S2.rng_for(kappa, 8)
    # Stage checkpoint: the three randomized SVDs draw from one generator in turn, so the
    # checkpoint keeps the generator state after each stage and a resumed run is identical.
    ckf = S1.CACHE / f"disc_k{kappa:g}.partial.pkl"
    if ckf.exists():
        st = pickle.loads(ckf.read_bytes())
        out, rng.bit_generator.state = st["out"], st["rng"]
        print(f"  kappa={kappa:g} disc: resuming after {sorted(set(out) - {'kappa', 'exact'})}",
              flush=True)

    def stage(key, solves, secs, make_op):
        if key in out:
            return
        out[key], out[solves], out[secs] = leading_sig2(make_op(), k, o, q, rng)
        tmp = ckf.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({"out": out, "rng": rng.bit_generator.state}))
        os.replace(tmp, ckf)

    stage("control", "control_solves", "control_s", lambda: DenseForward(D["F"]))
    stage("coarse", "coarse_solves", "coarse_s",
          lambda: S1.forward_operator(kappa, N=ch["N"]))
    if kappa == min(S1.CFG["kappas"]):
        stage("fine_dt", "fine_solves", "fine_s",
              lambda: S1.forward_operator(kappa, dt=ch["dt_fine"]))
    out["summary"] = {}
    for key in ("control", "coarse", "fine_dt"):
        if key in out:
            out["summary"][key] = {f"max_rel_{j}": rel(out[key], exact, j)
                                   for j in (10, 50, k) if j <= k}
    write_atomic(f, pickle.dumps(out))
    ckf.unlink(missing_ok=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        S2.smoke_setup()
        S1.CFG["check"] = {"N": 30, "dt_fine": 0.0025, "k": 20, "oversample": 10, "power": 2}
        S1.CFG["kappas"] = S1.CFG["kappas"][:1]
    for kappa in (S1.CFG["kappas"] if a.kappa is None else [a.kappa]):
        out = run(kappa)
        print(f"kappa={kappa:g}: {out['summary']}", flush=True)


if __name__ == "__main__":
    main()
