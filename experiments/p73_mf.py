"""Step 7.3, stage 4: matrix-free validation at scale (sample).

Pre-registered in configs/p73_plan.md, section "Matrix-free validation at scale". These runs
apply ``operators.PDEForward`` at n = 99 856 and never touch the assembled Ft except to compare.
Needs stages 1 and 2 (reference designs).

1. ``basis``: for kappa in {1e-1, 1e-2}, s = 10: the rsvd basis at k = K_MF by PDE solves
   (``deflation.Q_rsvd_mf``, oversampling 10, one power iteration) and the probe certificate of
   prop:probe(a) with ELL_RHO forward solves; compared with the exact tail rho_k(Q) (data space).
2. ``A``: ``estimators.DeflatedSAA_A.value_grad`` at the A-optimal w* (s = 10), k = K_MF,
   N = N_MF, CG tolerance 1e-6: CG iterations per column, solves (forward, adjoint), wall clock
   per solve in block mode; value and gradient against ``dataspace.SAA_A_DS`` with the same
   probes. Runs at kappa = 1e-1; at kappa = 1e-2 only if the measured kappa = 1e-1 time,
   scaled by the ratio of the stage-2 CG counts, projects to under 4 hours.
3. ``D``: ``estimators.DeflatedSAA_D.value`` at kappa = 1e-1, the D-optimal w* (s = 10), same
   probes, ell = 10, 20, 40, 80 until the value changes by less than 1e-6 relative; against
   ``dataspace.NegSAA_D_DS``; the a priori ell_req(1 + s rho_0, eta) for comparison, with eta
   chosen so that the a priori error bound eta (n + k) equals 1e-6 |value|, the tolerance of
   the adaptive ell.

Run:  .venv/bin/python experiments/p73_mf.py [--part basis|A|D|all] [--smoke]
"""
from __future__ import annotations

import argparse
import math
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
from dtoed import dataspace as ds  # noqa: E402
from dtoed import deflation as df  # noqa: E402
from dtoed.estimators import DeflatedSAA_A, DeflatedSAA_D  # noqa: E402
from dtoed.krylov import ell_required  # noqa: E402

K_MF = 10
N_MF = 10
S_MF = 10
ELL_RHO = 50
CG_TOL = 1e-6
ELLS = [10, 20, 40, 80]
D_RTOL = 1e-6
BUDGET_H = 4.0


def cache_file(part: str, kappa: float) -> Path:
    return S1.CACHE / f"mf_{part}_k{kappa:g}.pkl"


def _cached(part, kappa, fn):
    f = cache_file(part, kappa)
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = fn(kappa)
    write_atomic(f, pickle.dumps(out))
    return out


def _lu_bytes(lu) -> int:
    """Storage of a SuperLU factorization, counted as its L and U factors in CSC form
    (values, row indices, column pointers) plus the two permutations."""
    total = lu.perm_r.nbytes + lu.perm_c.nbytes
    for M in (lu.L, lu.U):
        total += M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
    return int(total)


def sweep_heap_MB(Fop, B) -> float:
    """Peak numpy heap (MB, ``tracemalloc``) of one forward and one adjoint sweep on the
    block B, beyond B itself. SuperLU's internal storage is invisible to tracemalloc; it is
    ``factors_MB``. Called after the timed work, so it does not perturb the reported times;
    its solves are not part of the reported solve counts."""
    import tracemalloc
    tracemalloc.start()
    try:
        Fop.rmatvec(Fop.matvec(B))
        return tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()


def memory(Fop, arrays, block=None) -> dict:
    """Memory of the matrix-free method against the assembled Ft (the timeline's reporting
    standard lists memory; added before the stage ran, D-037).

    ``factors_MB``: the sparse LU factors the solves use (Crank-Nicolson step and its
    transpose, prior square root). ``arrays_MB``: the dense arrays the method holds (listed
    at each call). ``sweep_MB``: the transient heap of one forward and one adjoint sweep on
    ``block`` (``sweep_heap_MB``). ``dense_Ft_MB``: the p n doubles of the assembled Ft.
    ``process_peak_MB``: peak resident set of this process so far; it includes the
    data-space reference used for the comparisons (memory-mapped Ft pages count once read),
    so it is an upper bound on the matrix-free footprint, not a measurement of it."""
    import resource
    lus = [Fop.model._lu, Fop.model._luT, Fop.prior._lu]
    c0 = Fop.counter.snapshot()
    out = {"factors_MB": sum(_lu_bytes(lu) for lu in lus) / 1e6,
           "arrays_MB": sum(int(np.asarray(a).nbytes) for a in arrays) / 1e6,
           "sweep_MB": None if block is None else sweep_heap_MB(Fop, block),
           "dense_Ft_MB": Fop.p * Fop.n * 8 / 1e6,
           "process_peak_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3}
    c1 = Fop.counter.snapshot()
    out["solves_memory_check"] = [c1[0] - c0[0], c1[1] - c0[1]]
    return out


def _basis_and_probes(kappa, Fop):
    rng = S2.rng_for(kappa, 7, K_MF)
    Q, FQ = df.Q_rsvd_mf(Fop, K_MF, oversample=10, power=1, rng=rng)
    Z = rng.choice([-1.0, 1.0], size=(Fop.n, N_MF))
    return rng, Q, FQ, Z


def part_basis(kappa):
    D = S2.load(kappa)
    Fop = S1.forward_operator(kappa)
    t0 = time.time()
    rng, Q, FQ, _ = _basis_and_probes(kappa, Fop)
    t_basis, sol_basis = time.time() - t0, Fop.counter.snapshot()
    t0 = time.time()
    xi = rng.standard_normal((Fop.n, ELL_RHO))
    Y = Fop.matvec(xi) - FQ @ (Q.T @ xi)
    T = np.mean(Y**2, axis=1)
    from scipy.stats import chi2
    bound = float(T.max() / (chi2.ppf(S2.DELTA, ELL_RHO) / ELL_RHO))
    t_probe = time.time() - t0
    mem = memory(Fop, [Q, FQ, xi, Y], block=xi)
    exact = float(S2.tails_mf(D["F"], Q, FQ).max())
    FQ_dense = np.asarray(D["F"] @ Q)
    return {"kappa": kappa, "k": K_MF, "rho_exact": exact, "rho_probe": bound, "memory": mem,
            "ratio": bound / exact if exact > 0 else None,
            "solves_basis": sol_basis, "seconds_basis": round(t_basis, 1),
            "solves_probe": ELL_RHO, "seconds_probe": round(t_probe, 1),
            "FQ_err": float(np.linalg.norm(FQ - FQ_dense) / np.linalg.norm(FQ_dense))}


def part_A(kappa):
    D = S2.load(kappa)
    Dz = S2.part_designs(kappa)
    w = Dz["w"][f"A_s{S_MF}"]
    Fop = S1.forward_operator(kappa)
    _, Q, FQ, Z = _basis_and_probes(kappa, Fop)
    obj = DeflatedSAA_A(Fop, Q, Z, cg_tol=CG_TOL)
    t0 = time.time()
    f, g = obj.value_grad(w)
    sec = time.time() - t0
    mem = memory(Fop, [Q, FQ, obj.Yb, g], block=obj.Yb)
    G = ds.G_from(np.asarray(D["F"] @ Q), np.asarray(D["F"] @ Z), Q.T @ Z, N_MF)
    f0, g0 = ds.SAA_A_DS(D["K"], G, D["n"]).value_grad(w)
    fwd, adj = obj.last_solves
    return {"kappa": kappa, "k": K_MF, "N": N_MF, "s": S_MF, "value": f, "value_ds": f0,
            "value_err": abs(f - f0) / abs(f0), "grad_err": float(np.max(np.abs(g - g0)) /
                                                                 np.max(np.abs(g0))),
            "cg_iters": obj.last_cg_iters.tolist(), "solves_forward": fwd,
            "solves_adjoint": adj, "seconds": round(sec, 1), "memory": mem,
            "seconds_per_solve": sec / max(1, fwd + adj),
            "n_cg_stage2": next(x["n_cg"] for x in Dz["rows"]
                                if x["crit"] == "A" and x["s"] == S_MF)}


def part_D(kappa):
    D = S2.load(kappa)
    Dz = S2.part_designs(kappa)
    w = Dz["w"][f"D_s{S_MF}"]
    Fop = S1.forward_operator(kappa)
    _, Q, FQ, Z = _basis_and_probes(kappa, Fop)
    G = ds.G_from(np.asarray(D["F"] @ Q), np.asarray(D["F"] @ Z), Q.T @ Z, N_MF)
    f0 = ds.NegSAA_D_DS(D["K"], G).value(w)
    rows, prev = [], None
    for ell in ELLS:
        obj = DeflatedSAA_D(Fop, Q, Z, ell=ell)
        t0 = time.time()
        f = obj.value(w)
        rows.append({"ell": ell, "value": f, "err": abs(f - f0) / abs(f0),
                     "steps_max": int(obj.last_steps.max()),
                     "breakdown": int(obj.last_breakdown.sum()),
                     "solves": list(obj.last_solves), "seconds": round(time.time() - t0, 1)})
        print(f"  kappa={kappa:g} D ell={ell}: rel err {rows[-1]['err']:.2e} "
              f"({rows[-1]['seconds']} s)", flush=True)
        if prev is not None and abs(f - prev) <= D_RTOL * abs(f):
            break
        if obj.last_breakdown.all():
            break
        prev = f
    b = 1 + S_MF * D["rho0"]
    eta = 1e-6 * abs(f0) / (D["n"] + K_MF)
    return {"kappa": kappa, "value_ds": f0, "rows": rows, "b": b,
            "memory": memory(Fop, [Q, FQ, Z, obj.Yb], block=obj.Yb),
            "ell_req": ell_required(b, eta), "eta": eta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["basis", "A", "D", "all"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        S2.smoke_setup()
        global S_MF, ELLS
        S_MF, ELLS = 8, [5, 10, 20, 40]
    k1, k2 = S1.CFG["kappas"][0], S1.CFG["kappas"][1]
    if a.part in ("basis", "all"):
        for kappa in ([k1] if a.smoke else [k1, k2]):
            print(_cached("basis", kappa, part_basis), flush=True)
    if a.part in ("A", "all"):
        r1 = _cached("A", k1, part_A)
        print({k: v for k, v in r1.items() if k != "cg_iters"}, flush=True)
        if not a.smoke:
            Dz2 = S2.part_designs(k2)
            ncg2 = next(x["n_cg"] for x in Dz2["rows"] if x["crit"] == "A" and x["s"] == S_MF)
            proj_h = r1["seconds"] * ncg2 / max(1, r1["n_cg_stage2"]) / 3600
            print(f"projected kappa={k2:g} time: {proj_h:.1f} h", flush=True)
            if proj_h <= BUDGET_H:
                print(_cached("A", k2, part_A), flush=True)
    if a.part in ("D", "all"):
        print(_cached("D", k1, part_D), flush=True)


if __name__ == "__main__":
    main()
