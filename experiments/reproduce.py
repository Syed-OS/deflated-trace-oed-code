"""One command regenerates every figure and every generated number of the paper.

Every figure in experiments/figures/ and every macro file in theory/generated/ is written by
one script from files in experiments/results/ (committed: JSON summaries with seeds, versions
and the commit that produced them, and .npz arrays). This driver knows, for every step, the
script, the command that redraws its figures and macros from results/ alone, and the command
that recomputes its results from scratch.

    .venv/bin/python experiments/reproduce.py list               # the manifest
    .venv/bin/python experiments/reproduce.py figures            # redraw every figure and macro
    .venv/bin/python experiments/reproduce.py figures --check    # ... and require identical bytes
    .venv/bin/python experiments/reproduce.py full STEP [STEP..]  # recompute (see the README)

``--check`` compares SHA-256 before and after, for the figures and for the macro files in
theory/generated/. The figures are written without timestamps (metadata CreationDate/ModDate =
None), so with the pinned environment (code/requirements-lock.txt) a redraw is byte-identical
to the committed PDF. A difference is reported per file and the exit status is 1.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE.parent / ".venv" / "bin" / "python")
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

# step -> (script, figures, figure-only args, full-run argv, results files)
# A figure-only command reads results/ only. "full" recomputes the results (and the figure);
# "PY" in a full-run argv stands for the project's Python.
MANIFEST = [
    ("p31", "p31_regime.py", [], ["--macros-only"], ["PY", "p31_regime.py"], ["p31_regime"]),
    ("p32", "p32_testbed.py", ["p32_spectra"], ["--figure-only"], ["PY", "p32_testbed.py"],
     ["p32_testbed"]),
    ("p34", "p34_designs.py", ["p34_designs"], ["--figure-only"], ["PY", "p34_designs.py"],
     ["p34_designs"]),
    ("p35", "p35_strategies.py", ["p35_actual", "p35_regime"], ["--figure-only", "--macros-only"],
     ["PY", "p35_strategies.py"], ["p35_strategies"]),
    ("p35g", "p35_gate2_macros.py", [], [], ["PY", "p35_gate2_macros.py"], ["p35_strategies"]),
    ("p35r", "p35_rates.py", [], ["--macros-only"], ["PY", "p35_rates.py"], ["p35_rates"]),
    ("p35t", "p35_timing.py", [], ["--macros-only"], ["PY", "p35_timing.py"], ["p35_timing"]),
    ("p35pc", "p35_precond.py", ["p35_ratio"], ["--macros-only", "--figure-only"],
     ["PY", "p35_precond.py"], ["p35_precond"]),
    ("p73", "p73_report.py", ["p73_regime", "p73_winner", "p73_svd_tail", "p73_matched"],
     ["--figure-only"], ["bash", "run_p73.sh"], ["p73_report"]),
    ("p73pc", "p73_precond.py", [], ["--macros-only"], ["PY", "p73_precond.py"], ["p73_precond"]),
    ("p76", "p76_regime.py", ["p76_regime"], ["--figure-only"], ["PY", "p76_regime.py"],
     ["p76_regime"]),
]


MANIFEST_RESULTS = {m[0]: m[5] for m in MANIFEST}


def sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def run(cmd: list[str]) -> int:
    print("  $", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=HERE, env=ENV).returncode


def cmd_list() -> None:
    for step, script, figs, _, full, res in MANIFEST:
        have = all((HERE / "results" / f"{r}.json").exists() for r in res)
        print(f"{step:6s} {script:22s} figures: {', '.join(figs):28s} results: "
              f"{', '.join(res)}{'' if have else '  (MISSING)'}")


def cmd_figures(check: bool, only: list[str]) -> int:
    bad = []
    gen = sorted((HERE.parent / "theory" / "generated").glob("*.tex"))
    gen_before = {g: sha(g) for g in gen}            # macro files some redraws also rewrite
    for step, script, figs, args, _, _ in MANIFEST:
        if only and step not in only:
            continue
        res = MANIFEST_RESULTS[step]
        if not all((HERE / "results" / f"{r}.json").exists() for r in res):
            bad.append((step, "results missing: " + ", ".join(res)))
            continue
        paths = [HERE / "figures" / f"{f}.pdf" for f in figs]
        before = [sha(p) for p in paths]
        t0 = time.time()
        rc = run([PY, script, *args])
        after = [sha(p) for p in paths]
        if rc:
            bad.append((step, "exit status %d" % rc))
            continue
        for p, a, b in zip(paths, before, after):
            if b is None:
                bad.append((step, f"{p.name} not written"))
            elif check and a != b:
                bad.append((step, f"{p.name} differs from the committed file"))
        print(f"  {step}: {len(paths)} figure(s), {time.time() - t0:.1f} s", flush=True)
    if check:
        for g, h in gen_before.items():
            if sha(g) != h:
                bad.append(("macros", f"theory/generated/{g.name} differs from the committed file"))
    for step, why in bad:
        print(f"FAIL {step}: {why}")
    print(f"{'all figures reproduced' if not bad else f'{len(bad)} problem(s)'}"
          f"{' byte-for-byte' if check and not bad else ''}")
    return 1 if bad else 0


def cmd_full(steps: list[str]) -> int:
    known = {m[0]: m for m in MANIFEST}
    for st in steps:
        if st not in known:
            print(f"unknown step {st}; see `reproduce.py list`")
            return 2
        rc = run([a.replace("PY", PY) for a in known[st][4]])
        if rc:
            return rc
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    f = sub.add_parser("figures")
    f.add_argument("--check", action="store_true")
    f.add_argument("steps", nargs="*")
    u = sub.add_parser("full")
    u.add_argument("steps", nargs="+")
    a = ap.parse_args()
    if a.cmd == "list":
        cmd_list()
        return 0
    if a.cmd == "figures":
        return cmd_figures(a.check, a.steps)
    return cmd_full(a.steps)


if __name__ == "__main__":
    sys.exit(main())
