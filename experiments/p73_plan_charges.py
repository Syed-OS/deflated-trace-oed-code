"""Larger discretization: the certified comparison under the plan's solve charges.

configs/p73_plan.md charges compression with exact truncated-SVD tails the ideal 2k solves
(randomized SVD at 4(k + 10)) and gives correction randomized-SVD tails. The reported
comparison (p73_report.py) uses exact tails charged 4(k + 10) on both sides. This script
reads only the stored results (results/p73_report.json and .npz) and prints the numbers of
Appendix E.1 for the plan's charges:

* the smallest correction-to-compression cost ratio when compression may use exact tails at
  2k (correction keeps exact tails at 4(k + 10)), for measured solver counts and the ideal
  solver;
* the same ratio with randomized tails on both sides, on the ranks where they were computed,
  and the number of accuracies that no such rank certifies (where correction is also compared
  with assembly, p solves);
* the cost of compression at the smallest accuracy with exact tails at 2k and at 4(k + 10)
  (prediction 4 of the plan).

Run from the repository root: python experiments/p73_plan_charges.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code"))

import p73_study as S2  # noqa: E402

KAPPAS = ("0.1", "0.01", "0.001")
TS = S2.T_SAA + (S2.T_WARM,)


def main() -> None:
    z = np.load(HERE / "results" / "p73_report.npz", allow_pickle=True)
    J = json.load(open(HERE / "results" / "p73_report.json"))
    plan = {"measured": np.inf, "ideal": np.inf}
    rand = {"measured": np.inf, "ideal": np.inf}
    no_rank, n_eps, corr_wins = 0, 0, 0
    tight = {}
    for kap in KAPPAS:
        pk = J["summary"]["per_kappa"][kap]
        p = pk["certified"]["p"]
        t = math.log(p * (p + 1) / S2.DELTA)
        st = pk["svd_tail"]
        rows = [x for x in st["rows"] if not x.get("skipped") and x.get("rho_rsvd") is not None]
        ks = [0] + [x["k"] for x in rows]
        rho = {0: st["rho0"], **{x["k"]: x["rho_rsvd"] for x in rows}}
        qc = {0: 0.0, **{x["k"]: 4.0 * (x["k"] + 10) for x in rows}}
        for cs in pk["certified"]["per_s"]:
            s, m, ncg = cs["s"], cs["m"], cs["n_cg"]
            pre = f"k{kap}_s{s}_"
            eps = z[pre + "eps"]
            # (1) plan's charge for compression: exact tails at 2k, plus the randomized and
            # matrix-free options; correction with exact tails at 4(k + 10) as reported
            comp_plan = np.minimum.reduce([z[pre + "comp_ideal"], z[pre + "comp_rsvd"],
                                           z[pre + "comp_mf"]])
            tight[(kap, s)] = (float(z[pre + "comp_ideal"][-1]), float(z[pre + "comp_real"][-1]), p)
            # (2) randomized tails on both sides, on the computed ranks
            comp_r = np.array([min([qc[k] for k in ks if rho[k] * s <= e], default=np.inf)
                               for e in eps])
            for tag, suf, g1 in (("measured", "", 2 * ncg + 1), ("ideal", "_idealsolver", 2.0)):
                corr = np.minimum.reduce([z[pre + f"corr_T{T}_real{suf}"] for T in TS])
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = corr / comp_plan
                ok = np.isfinite(r) & (comp_plan > 0)
                if ok.any():
                    plan[tag] = min(plan[tag], float(r[ok].min()))
                corr_r = np.full(eps.shape, np.inf)
                for T in TS:
                    for k in ks:
                        if rho[k] <= 0:
                            continue
                        a = eps / (2 * s * rho[k] * (1 + m))
                        corr_r = np.minimum(corr_r, qc[k] + T * (k + np.ceil(S2.N_star(a, t))) * g1)
                ok = np.isfinite(corr_r) & np.isfinite(comp_r) & (comp_r > 0)
                if ok.any():
                    rand[tag] = min(rand[tag], float((corr_r[ok] / comp_r[ok]).min()))
                corr_wins += int(np.sum(corr_r < np.minimum(comp_r, p)))
            no_rank += int(np.sum(~np.isfinite(comp_r)))
            n_eps += len(eps)
    print(f"plan's 2k for compression: min correction/compression ratio "
          f"{plan['measured']:.4g} (measured counts), {plan['ideal']:.4g} (ideal solver)")
    print(f"randomized tails on both sides: {rand['measured']:.4g} (measured), "
          f"{rand['ideal']:.4g} (ideal); no certifying rank at {no_rank} of {n_eps} accuracies; "
          f"correction cheaper than min(compression, assembly) in {corr_wins} cases")
    for (kap, s), (c2k, c4k, p) in sorted(tight.items()):
        print(f"kappa={kap} s={s}: compression at the smallest eps costs {c2k:.0f} (2k), "
              f"{c4k:.0f} (4(k+10)); assembly {p}")


if __name__ == "__main__":
    main()
