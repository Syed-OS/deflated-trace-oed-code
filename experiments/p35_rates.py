"""Phase 3.5 post-processing: rate of the actual excess of deflated SAA in N, and its gap to
the certificate.

From results/p35_strategies.json (no new computation):
* for each (kappa, s, k) a least-squares fit of log(median excess) against log N over the
  probe counts N_SAA, using medians above 1e-11 (below that the excess is at rounding level);
* the ratio of the certified excess 2 s rho_k (1 + m(D*)) r_N (Cor. A-excess, delta = 0.05)
  to the median actual excess at N = 1000.

Outputs: results/p35_rates.json, theory/generated/p35_rates.tex.
Run:  .venv/bin/python experiments/p35_rates.py [--macros-only]
"""
from __future__ import annotations

import json
import math

import numpy as np

import p3_common as C
from dtoed import reduced as rd
from dtoed import repro


def main():
    d = json.loads((C.HERE / "results" / "p35_strategies.json").read_text())["summary"]
    st = d["settings"]
    Ns = np.array(st["N_saa"], float)
    cert = {(x["kappa"], x["s"]): x for x in d["certified"] if x["tag"] == "base"}
    rho = {}
    rows = []
    for a in d["actual"]:
        kappa, s = a["kappa"], a["s"]
        x = cert[(kappa, s)]
        if kappa not in rho:
            rho[kappa] = rd.rho_profiles(C.reduced(kappa), max(st["K_saa"]))["svd"]
        for k in st["K_saa"]:
            med = np.array([np.median([r["excess"] for r in a["rows"] if r["kind"] == "saa"
                                       and r["k"] == k and r["N"] == N]) for N in Ns])
            ok = med > 1e-11
            slope = float(np.polyfit(np.log(Ns[ok]), np.log(med[ok]), 1)[0]) \
                if ok.sum() >= 3 else None
            rN = 2 * math.sqrt(x["t"] / Ns[-1]) + 2 * x["t"] / Ns[-1]
            bound = 2 * s * rho[kappa][k] * (1 + x["m"]) * rN
            rows.append({"kappa": kappa, "s": s, "k": k, "slope": slope,
                         "median_excess_N1000": float(med[-1]),
                         "certified_N1000": float(bound),
                         "cert_over_actual": float(bound / med[-1]) if med[-1] > 1e-11
                         else None})
            print(rows[-1], flush=True)
    sl = [r["slope"] for r in rows if r["slope"] is not None]
    ca = [r["cert_over_actual"] for r in rows if r["cert_over_actual"] is not None]
    out = {"rows": rows, "slope_min": min(sl), "slope_max": max(sl),
           "cert_over_actual_min": min(ca), "cert_over_actual_max": max(ca)}
    (C.HERE / "results" / "p35_rates.json").write_text(
        json.dumps(repro.run_metadata(seed=None, summary=out), indent=2, default=str))
    write_macros(out)


def write_macros(out: dict) -> None:
    """theory/generated/p35_rates.tex from the summary. The gap range is printed with one
    decimal (D-089: with none, 2.69e4 and 4.52e8 printed as 3e4 and 5e8)."""
    def sci(v):
        e = int(math.floor(math.log10(v)))
        return f"{v / 10**e:.1f}\\cdot10^{{{e}}}"

    mac = {"pThreeFiveSlopeMin": f"{out['slope_min']:.2f}",
           "pThreeFiveSlopeMax": f"{out['slope_max']:.2f}",
           "pThreeFiveGapMin": sci(out["cert_over_actual_min"]),
           "pThreeFiveGapMax": sci(out["cert_over_actual_max"])}
    (C.HERE.parent / "theory" / "generated" / "p35_rates.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print(mac)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3.5 decay rates of the actual excess. "
                                 "Without options: the full run.")
    ap.add_argument("--macros-only", action="store_true",
                    help="rewrite the macros from results/ only, without recomputing")
    if ap.parse_args().macros_only:
        d = json.loads((C.HERE / "results" / "p35_rates.json").read_text())
        write_macros(d.get("summary", d))
    else:
        main()
