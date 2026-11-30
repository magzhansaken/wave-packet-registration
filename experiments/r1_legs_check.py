#!/usr/bin/env python3
"""Revision 1, R1.9 (descriptive, amendment 15): is the heating/cooling delay offset of the intact plate a leg effect or a drift between its two
cycles? On the widest training block (S4) of the intact plate (both halves together, 322 measurements) and on dam_D16,
energetic windows (share >= 5%) of all 66 paths: lag = b x + c h [+ k (cycle 2) or + g (time)], c in ns and as an
equivalent temperature offset c/b. Output: results/r1_legs_check.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw, rays
from surrogates import core
from experiments.e2_run import masks, calib_s
from experiments import r1_variants as V

out = {}
for name, root in (("intact_both_halves", os.environ.get("D1_FULL", "data/d1_full")), ("dam_D16", "data/d1_dam"), ("dam_D04", "data/d1_dam04"), ("dam_D12", "data/d1_dam12"), ("dam_D24", "data/d1_dam24")):
    out[name] = {}
    for fk in ogw.FREQS:
        D = ogw.load_freq(fk, root=root); t = D["t"]; S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True)
        ts = D["ts"]; o = np.argsort(ts); h = V.legs(T, ts)
        # cycle index: a new cycle starts at the second heating leg
        hs = h[o]; starts = np.where(np.diff(hs) > 0)[0]; cyc = np.zeros(len(T)); 
        if len(starts):
            cyc[o[starts[0] + 1:]] = 1.0
        tn = (ts - ts.min()) / (ts.max() - ts.min())
        side, tr, te, val, inner = masks(T, "S4_ge40_le35"); f = fk * 1e3; s = calib_s("S4_ge40_le35")
        res = {"c": [], "c_cyc": [], "c_time": [], "k_cyc": [], "dT": [], "dT_cyc": []}
        ie = core.edge_index(T[tr], side); x = T[tr] - T[tr][ie]; order = np.argsort(-T[tr]) if side == "up" else np.argsort(T[tr])
        for i in range(66):
            ch = D["channels"]; pk = rays.packet_table(ogw.XY[ch[i, 0]], ogw.XY[ch[i, 1]], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=s)
            cen, hw, lab = core.windows_from_packets(t, pk, fk); ref = S[tr, i][ie]
            p = np.array([np.sum((ref * np.clip(1 - np.abs(t - c) / hw, 0, None)) ** 2) for c in cen]); p /= p.sum()
            for c, pp in zip(cen, p):
                if pp < 0.05:
                    continue
                lg, _ = V.track_lags_v(t, S[tr, i], order, ie, c - hw, c + hw, f)
                hh = h[tr]; cc = cyc[tr]; tt = tn[tr]
                A1 = np.c_[x, hh, np.ones_like(x)]; b1 = np.linalg.lstsq(A1, lg, rcond=None)[0]
                A2 = np.c_[x, hh, cc, np.ones_like(x)]; b2 = np.linalg.lstsq(A2, lg, rcond=None)[0] if cc.std() > 0 else b1
                A3 = np.c_[x, hh, tt, np.ones_like(x)]; b3 = np.linalg.lstsq(A3, lg, rcond=None)[0]
                res["c"].append(b1[1] * 1e9); res["c_cyc"].append(b2[1] * 1e9); res["c_time"].append(b3[1] * 1e9)
                res["k_cyc"].append((b2[2] if cc.std() > 0 else 0.0) * 1e9)
                if abs(b1[0]) > 1e-12:
                    res["dT"].append(b1[1] / b1[0]); res["dT_cyc"].append(b2[1] / b2[0])
        out[name][fk] = {k: {"median": float(np.median(v)), "iqr": [float(np.percentile(v, 25)), float(np.percentile(v, 75))], "n": len(v)} for k, v in res.items()}
        print(name, fk, {k: round(v["median"], 2) for k, v in out[name][fk].items()}, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "r1_legs_check.json"), "w"), indent=1)
