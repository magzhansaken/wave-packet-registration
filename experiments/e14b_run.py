#!/usr/bin/env python3
"""Amendment 14.2: one newly opened cycle (D1_SLICES must point to it). Steps, all resumable:
  index  mode-mixing index of the training blocks, 12 frequencies x 6 splits x 66 paths (experiments/e4b_mixing.task)
  band   B = frequencies with median index >= 0.30 (rule fixed in amendment 14.2)
  e2     registration and stretch baselines on B, 66 paths (experiments/e2_run.task, methods br_gp, bss, bss_tr)
  e2out  the same outside B on the 12 fixed paths
  e14    warping delay law and location-specific correction on B, 66 paths (experiments/e14_run.task)
  e13    windowed shift and stretch and the conformal variants on B, 12 fixed paths (experiments/e13_run.task)
usage: D1_SLICES=data/d1_dam04 python3 experiments/e14b_run.py --name dam_D04 [--steps index,band,e2,e2out,e14,e13]"""
import argparse, json, os, sys, time
import multiprocessing as mp
import numpy as np
os.environ.setdefault("E2_NO_IN", "1"); os.environ.setdefault("E2_METHODS", "br_gp,bss,bss_tr")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw
from experiments import e2_run, e4b_mixing, e13_run, e14_run

R = os.path.join(os.path.dirname(__file__), "..", "results")
FREQS = list(range(40, 261, 20)); THR = 0.30


def done_keys(path):
    return {(json.loads(l)["split"], json.loads(l)["f_kHz"]) for l in open(path)} if os.path.exists(path) else set()


def run(fn, jobs, out, workers):
    jobs = [j for j in jobs if (j[0], j[1]) not in done_keys(out)]
    print(f"{os.path.basename(out)}: {len(jobs)} tasks", flush=True); t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for rows in pool.imap_unordered(fn, jobs):
            with open(out, "a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"  [{time.time() - t0:.0f}s] {rows[0]['split']} {rows[0]['f_kHz']}", flush=True)


def f_index(j): return e4b_mixing.task(j[0], j[1])
def f_e2(j): return e2_run.task(j[0], j[1], paths_only=j[2])
def f_e14(j): return e14_run.task(j[0], j[1], ("lsc", "dtwl"))
def f_e13(j): return e13_run.task(j[0], j[1], j[2])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--steps", default="index,band,e2,e2out,e14,e13"); a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    P = lambda k: os.path.join(R, f"{k}_{a.name}.jsonl"); steps = a.steps.split(","); S = list(e2_run.SPLITS)
    if "index" in steps:
        run(f_index, [(s, f) for f in FREQS for s in S], P("e4b_rows"), a.workers)
    rows = [json.loads(l) for l in open(P("e4b_rows"))]
    med = {f: float(np.median([r["e_mix"] for r in rows if r["f_kHz"] == f])) for f in FREQS}
    B = [f for f in FREQS if med[f] >= THR]
    json.dump({"rule": f"median e_mix >= {THR}", "median_index": med, "band": B}, open(os.path.join(R, f"band_{a.name}.json"), "w"), indent=1)
    print("index", {f: round(v, 3) for f, v in med.items()}, "-> band", B, flush=True)
    if "band" in steps and len(steps) == 2:
        return
    sub = e2_run.subset_paths(ogw.load_freq(40, max_files=1)["channels"])
    if "e2" in steps:
        run(f_e2, [(s, f, None) for f in B for s in S], P("e2_rows"), a.workers)
    if "e14" in steps:
        run(f_e14, [(s, f) for f in B for s in S], P("e14_rows"), a.workers)
    if "e13" in steps:
        cfg = e13_run.load_cfg([P("e2_rows")])
        run(f_e13, [(s, f, cfg[(s, f)]) for f in B for s in S], P("e13_rows"), a.workers)
    if "e2out" in steps:
        run(f_e2, [(s, f, sub) for f in FREQS if f not in B for s in S], P("e2_rows_out"), a.workers)


if __name__ == "__main__":
    main()
