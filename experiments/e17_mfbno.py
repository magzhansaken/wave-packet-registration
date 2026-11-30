#!/usr/bin/env python3
"""E17d (amendment 17): MF-B-NO on more paths of the band and with a doubled training budget.
  paths   4 further fixed paths (every second of the 12, minus the 2 of E2n) x 6 splits x 60, 80, 100 kHz, one seed,
          configuration of E2n per frequency, 600 steps; main half or dam_D16 (D1_SLICES)
  budget  the 2 paths of E2n x 6 splits x 60, 80, 100 kHz with 1200 steps (checkpoint every 120), one seed; main half
Rows: --out (err of MF-B-NO, with the E2 errors of the registration and the strongest stretch of the same unit)."""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw
from surrogates import core, neural
from experiments.e2_run import SPLITS, masks, subset_paths
from experiments.e2_neural import lf_pair
from experiments.bands_eval import SETS
from experiments import analyze as A

R = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--mode", choices=("paths", "budget"), required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    torch.set_num_threads(1)
    cfg = json.load(open(os.path.join(R, "e2_neural_cfg.json")))
    rows = SETS[a.set](); A.add_best_bss([r for r in rows if "bss_best" not in r["m"]]); RW = {(r["split"], r["f_kHz"], r["path"]): r for r in rows}
    done = {(json.loads(l)["split"], json.loads(l)["f_kHz"], json.loads(l)["path"]) for l in open(a.out)} if os.path.exists(a.out) else set()
    steps, every = (600, 60) if a.mode == "paths" else (1200, 120)
    t0 = time.time()
    for fk in (60, 80, 100):
        D = ogw.load_freq(fk); t = D["t"]; S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True)
        sub = list(subset_paths(D["channels"])); old = set(sub[::6])
        paths = [i for i in sub[::2] if i not in old] if a.mode == "paths" else sorted(old)
        c = cfg[str(fk)]["bss"]
        for sp in SPLITS:
            side, tr, te, val, inner = masks(T, sp); vi, ii = val[tr], inner[tr]
            for i in paths:
                if (sp, fk, int(i)) in done:
                    continue
                Str, Ste = S[tr, i], S[te, i]; LF = lf_pair(t, Str, T[tr], T[te], side)["bss"]; LFi = lf_pair(t, Str[ii], T[tr][ii], T[tr][vi], side)["bss"]
                t1 = time.time()
                P, sd, nsteps, curve, Pv = neural.mfbno_unit(t, Str, T[tr], T[te], ii, vi, LF[0], LF[1], fk, seed=0, lr=c["lr"], width=c["width"],
                                                             steps=steps, eval_every=every, LFin=LFi)
                r0 = RW[(sp, fk, int(i))]
                row = {"split": sp, "f_kHz": fk, "path": int(i), "mode": a.mode, "steps": steps, "best_steps": int(nsteps),
                       "err_mfbno": float(np.mean(core.rel_err(P, Ste))), "err_br_gp": r0["m"]["br_gp"]["err"], "err_bss_best": r0["m"]["bss_best"]["err"],
                       "sec": time.time() - t1}
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"[{time.time() - t0:.0f}s] {sp} {fk} {i} mfbno {row['err_mfbno']:.3f} ours {row['err_br_gp']:.3f} bss {row['err_bss_best']:.3f} best step {nsteps}", flush=True)


if __name__ == "__main__":
    main()
