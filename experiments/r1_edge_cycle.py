#!/usr/bin/env python3
"""Revision 1, R1.9 (descriptive): for every split of the two halves of the intact plate, the temperature cycle of the
edge record of the training block and the gain of the registration over the strongest stretch at 40 kHz.
Output: results/r1_edge_cycle.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw
from surrogates import core
from experiments.e2_run import SPLITS, masks
from experiments import r1_variants as V, analyze as A
from experiments.bands_eval import SETS

Df = ogw.load_freq(40, root=os.environ.get("D1_FULL", "data/d1_full")); h = V.legs(Df["T"], Df["ts"]); o = np.argsort(Df["ts"])
st = np.where(np.diff(h[o]) > 0)[0]; t_cyc2 = Df["ts"][o][st[0] + 1]
out = {}
for name, root in (("main", "data/d1"), ("reserve", "data/d1_reserve")):
    D = ogw.load_freq(40, root=root); T = D["T"]; c2 = (D["ts"] >= t_cyc2).astype(int)
    rows = SETS[name](); A.add_best_bss([r for r in rows if "bss_best" not in r["m"]])
    for sp in SPLITS:
        side, tr, te, val, inner = masks(T, sp); itr = np.where(tr)[0]; ie = itr[core.edge_index(T[tr], side)]
        rs = [r for r in rows if r["split"] == sp and r["f_kHz"] == 40]
        g = 100 * float(np.median([(r["m"]["bss_best"]["err"] - r["m"]["br_gp"]["err"]) / r["m"]["bss_best"]["err"] for r in rs]))
        out[f"{name}/{sp}"] = {"edge_cycle": int(c2[ie]) + 1, "edge_T": float(T[ie]), "side": side, "gain_40kHz_pct": g}
        print(name, sp, out[f"{name}/{sp}"])
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "r1_edge_cycle.json"), "w"), indent=1)
