"""Reproduce the headline numbers of both experiments from the tracked runs in runs/.

    python reproduce.py            # both experiments (CPU, about 1-3 minutes)
    python reproduce.py --exp 7b   # only experiment 2 (Qwen2.5-7B students)
    python reproduce.py --exp 3b   # only experiment 1 (Qwen2.5-3B, H1)

How it works: each notebook has an analysis mode (MODE = "analysis") that re-runs every CPU stage on a finished
output folder. This script runs the notebook's own cells in that mode, on a temporary copy of runs/<exp>/, and then
compares the recomputed numbers with the logged ones. Nothing in runs/ is modified. The GPU stages (generation,
scoring, training) are skipped by the notebooks' own `if MODE == "full"` guards; to redo those, run the notebooks
on Kaggle (see README.md).

Two cells are not executed here:
  - Cell 1 (pip installs and the GPU check): replaced by a small stand-in that records versions and N_GPU = 0.
  - `from IPython.display import Image, display` is swapped for a no-op, so figures are written to disk only.
Recomputed outputs are written to reproduced/<exp>/.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile

os.environ.setdefault("MPLBACKEND", "Agg")
from importlib.metadata import PackageNotFoundError, version

ROOT = os.path.dirname(os.path.abspath(__file__))

EXPS = {
    "7b": {"nb": "src/exp2_7b/atlas_7b.ipynb", "runs": "runs/exp2_7b", "result": "results_7b.json"},
    "3b": {"nb": "src/exp1_3b/atlas_from_digits.ipynb", "runs": "runs/exp1_3b", "result": "results.json"},
}


def code_cells(nb_path):
    with open(os.path.join(ROOT, nb_path), encoding="utf-8") as f:
        nb = json.load(f)
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def install_stub(ns):
    """Stand-in for cell 1 (installs). Same variable names, no pip, no GPU."""
    import importlib
    import platform
    import subprocess

    def _ver(pkg):
        try:
            return version(pkg)
        except PackageNotFoundError:
            return "not installed"

    ns.update(importlib=importlib, platform=platform, subprocess=subprocess, _ver=_ver, N_GPU=0)
    ns["VERSIONS"] = {p: _ver(p) for p in ["numpy", "scipy", "matplotlib"]}
    ns["MODEL_LOCAL"], ns["MODEL_HASH"] = ns["MODEL_PATH"], "not resolved (analysis mode)"
    env = os.path.join(ns["OUT"], "env.txt")
    if os.path.exists(env):
        with open(env, encoding="utf-8") as f:
            for line in f:
                if line.startswith("model hash: "):
                    ns["MODEL_HASH"] = line[len("model hash: "):].strip() + " (from the GPU run's env.txt)"
                    break


def run_notebook(exp, keep_dir):
    spec = EXPS[exp]
    cells = code_cells(spec["nb"])
    tmp = tempfile.mkdtemp(prefix=f"atlas_{exp}_")
    src_out = os.path.join(tmp, "input", "out")
    shutil.copytree(os.path.join(ROOT, spec["runs"]), src_out)
    for z in ("data.zip", "C_shards.zip"):
        zp = os.path.join(src_out, z)
        if os.path.exists(zp):
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(src_out)
            os.remove(zp)
    held = os.path.join(tmp, "held_C15")
    if os.path.isdir(os.path.join(src_out, "C15")):
        # In the real run the 1.5B cross-scorer (cell 13) wrote C15/ after Stage 4 (H1). Hold it back until cell 13,
        # so H1's shared random stream is consumed in the same order as on Kaggle.
        shutil.move(os.path.join(src_out, "C15"), held)
    logged = json.load(open(os.path.join(src_out, spec["result"]), encoding="utf-8"))
    for name in (spec["result"], "README_7b.md", "README_results.md", "h1.json"):   # recomputed from scratch below
        p = os.path.join(src_out, name)
        if os.path.exists(p):
            os.remove(p)

    work = os.path.join(tmp, "work")
    os.makedirs(work)
    old_cwd, old_path = os.getcwd(), list(sys.path)
    os.chdir(work)
    import matplotlib
    matplotlib.use("Agg")

    ns = {"__name__": "__main__"}
    t0 = time.time()
    try:
        for i, src in enumerate(cells):
            head = src.lstrip().split("\n", 1)[0]
            if head.startswith("# Cell 0:"):
                src = src.replace('MODE = "full"', 'MODE = "analysis"', 1)
                src = src.replace('INPUT_OUT = "/kaggle/input/', f'INPUT_OUT = {src_out!r}  # "/kaggle/input/', 1)
                exec(compile(src, f"{spec['nb']}[cell {i}]", "exec"), ns)
            elif head.startswith("# Cell 1:"):
                install_stub(ns)
            elif head.startswith("%%writefile atlas.py"):
                with open(os.path.join(work, "atlas.py"), "w", encoding="utf-8") as f:
                    f.write(src.split("\n", 1)[1])
            elif head.startswith("# Cell 13:") and os.path.isdir(held):
                shutil.move(held, os.path.join(ns["OUT"], "C15"))
            else:
                src = src.replace("from IPython.display import Image, display",
                                  "Image = display = lambda *a, **k: None  # figures go to disk only")
                exec(compile(src, f"{spec['nb']}[cell {i}]", "exec"), ns)
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
    out = ns["OUT"]
    new = json.load(open(os.path.join(out, spec["result"]), encoding="utf-8"))
    if os.path.exists(keep_dir):
        shutil.rmtree(keep_dir)
    shutil.copytree(out, keep_dir, ignore=shutil.ignore_patterns("data", "C", "C15", "jobs", "logs", "P", "S"))
    shutil.rmtree(tmp, ignore_errors=True)
    return logged, new, time.time() - t0


def get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


HEADLINES = {
    "7b": [
        ("E1 same-city transfer, T (nats)", "E1.T"),
        ("E1 p (100,000 relabellings)", "E1.p"),
        ("E2 neutral-referenced, T", "E2_neutral_referenced.T"),
        ("E2 p", "E2_neutral_referenced.p"),
        ("students with own city ranked 1st", "n_rank1"),
        ("G1 mean Spearman(R, -log d)", "G1_distance.mean_spearman"),
        ("G1 p", "G1_distance.p"),
        ("G1 beyond region, mean Spearman", "G1_distance_beyond_region.mean_spearman"),
        ("G1 beyond region, p", "G1_distance_beyond_region.p"),
        ("G2 teacher profile, mean Spearman", "G2_teacher_profile.mean_spearman"),
        ("G2 p", "G2_teacher_profile.p"),
        ("P at 7B, beta_std (DSP-MRQAP)", "P_geography_7b.beta_std"),
        ("P at 7B, p", "P_geography_7b.p"),
    ],
    "3b": [
        ("H1 label", "h1.label"),
        ("H1 beta_std (C, distance beyond region)", "h1.tests.primary.beta_std"),
        ("H1 p (DSP-MRQAP, one-sided)", "h1.tests.primary.p"),
        ("H1 power at beta = -0.2", "h1.power_C_at_m0_2"),
        ("P parallel test, beta_std", "h1.tests.P.beta_std"),
        ("P parallel test, p", "h1.tests.P.p"),
        ("GO-S student gate passed", "gos_real_run.pass"),
    ],
}


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", choices=["7b", "3b", "both"], default="both")
    args = ap.parse_args()
    exps = ["7b", "3b"] if args.exp == "both" else [args.exp]
    all_ok = True
    for exp in exps:
        print(f"\n=== experiment {'2 (7B)' if exp == '7b' else '1 (3B)'}: running the notebook's analysis cells ===")
        logged, new, sec = run_notebook(exp, os.path.join(ROOT, "reproduced", exp))
        print(f"\n--- headline numbers, experiment {exp} ({sec:.0f} s) ---")
        print(f"{'quantity':44s} {'logged':>14s} {'recomputed':>14s}  match")
        for label, path in HEADLINES[exp]:
            a, b = get(logged, path), get(new, path)
            if a is None and b is None:
                continue
            ok = (a == b) or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9 * max(1, abs(a)))
            all_ok &= ok
            print(f"{label:44s} {fmt(a):>14s} {fmt(b):>14s}  {'yes' if ok else 'NO'}")
    print("\nAll headline numbers match the logged runs." if all_ok else "\nSome numbers differ from the logged runs (see above).")
    print("Recomputed files: reproduced/<exp>/")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
