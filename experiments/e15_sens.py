#!/usr/bin/env python3
"""E15s (amendment 15): sensitivity of the registration to its tracking and window parameters, a robust slope, and a
delay law with the leg of the temperature cycle as a second covariate. Unit = split x frequency x one of the 12 fixed
paths; the configuration (lam, wf, resid), the plate stiffness scale s and the pooled slopes kappa are those of the
original run (read from its rows), so only the varied part changes. The base variant must reproduce the original error.
Variants: base; rng 0.25 / 0.6 / 1.0 periods (same candidate step); n_c 21 / 81; window width x0.75 / x1.33;
Theil-Sen slopes; leg covariate (legs of training and test records from the time order of the temperature cycle).
usage: D1_SLICES=... python3 experiments/e15_sens.py --set main --out results/e15_sens_main.jsonl"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw, rays
from surrogates import core
from experiments.e2_run import SPLITS, masks, subset_paths
from experiments.bands_eval import SETS
from experiments import r1_variants as V

VARIANTS = {"base": {}, "rng025": {"rng_periods": 0.25, "n_c": 26}, "rng060": {"rng_periods": 0.6, "n_c": 61},
            "rng100": {"rng_periods": 1.0, "n_c": 101}, "nc21": {"n_c": 21}, "nc81": {"n_c": 81},
            "wf075": {"wf_scale": 0.75}, "wf133": {"wf_scale": 4.0 / 3.0}, "theilsen": {"slope": "ts"}, "leg": {"leg": True}}
ROWS = {}
EXTRA = {"icpt": {"intercept": True}, "icpt_leg": {"intercept": True, "leg": True}}   # amendment 15.1 (exploratory)


def task(split, fk, set_name):
    D = ogw.load_freq(fk); t = D["t"]; S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True)
    h = V.legs(T, D["ts"]); side, tr, te, val, inner = masks(T, split); ch = D["channels"]; sub = subset_paths(ch)
    out = []
    for i in sub:
        r0 = ROWS[(split, fk, int(i))]; cfg = dict(r0["cfg"]["br_gp"]); lam = float(cfg.get("lam", 0.0))
        pk = rays.packet_table(ogw.XY[ch[i, 0]], ogw.XY[ch[i, 1]], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=r0["s"])
        row = {"split": split, "f_kHz": fk, "path": int(i), "cfg": cfg, "orig_err": r0["m"]["br_gp"]["err"],
               "bss_best_err": r0["m"]["bss_best"]["err"], "m": {}}
        for vn, opt in VARIANTS.items():
            t0 = time.process_time()
            P = V.fit_br_gp_v(t, S[tr, i], T[tr], T[te], side, fk=fk, packets=pk, kappa=r0["kappa"], lam=lam, wf=float(cfg.get("wf", 1.0)),
                              resid=cfg.get("resid", "gp"), h=h[tr], hq=h[te], **opt)
            e = core.rel_err(P, S[te, i])
            row["m"][vn] = {"err": float(np.mean(e)), "cpu_s": time.process_time() - t0}
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freqs", default=",".join(map(str, ogw.FREQS))); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--variants", default=""); a = ap.parse_args()
    if a.variants:
        keep = {"base": {}, **{k: v for k, v in EXTRA.items() if k in a.variants.split(",")}}
        VARIANTS.clear(); VARIANTS.update(keep)
    from experiments import analyze as A
    if a.set in SETS:
        rows = SETS[a.set]()
    else:          # cycles opened after the review: band rows (66 paths) and outside-band rows (12 paths)
        R_ = os.path.join(os.path.dirname(__file__), "..", "results")
        rows = [json.loads(l) for f in (f"e2_rows_{a.set}.jsonl", f"e2_rows_out_{a.set}.jsonl") for l in open(os.path.join(R_, f))]
    A.add_best_bss([r for r in rows if "bss_best" not in r["m"]])
    ROWS.update({(r["split"], r["f_kHz"], r["path"]): r for r in rows if "br_gp" in r["m"] and "bss_best" in r["m"]})
    done = {(json.loads(l)["split"], json.loads(l)["f_kHz"]) for l in open(a.out)} if os.path.exists(a.out) else set()
    jobs = [(sp, int(f), a.set) for f in a.freqs.split(",") for sp in SPLITS if (sp, int(f)) not in done]
    print(len(jobs), "tasks", flush=True); t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for rr in pool.imap_unordered(_star, jobs):
            with open(a.out, "a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rr)
            dev = max(abs(r["m"]["base"]["err"] - r["orig_err"]) for r in rr)
            print(f"[{time.time() - t0:.0f}s] {rr[0]['split']} {rr[0]['f_kHz']} base-orig max {dev:.2e} "
                  + " ".join(f"{k}:{np.median([(r['m']['base']['err'] - r['m'][k]['err']) / r['m']['base']['err'] for r in rr]) * 100:+.1f}" for k in VARIANTS if k != "base"), flush=True)


def _star(j):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return task(*j)


if __name__ == "__main__":
    main()
