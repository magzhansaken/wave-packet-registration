#!/usr/bin/env python3
"""E17a (amendment 17): group velocities of the plate model (first-order shear deformation, FSDT; bcs/system.py) against
three-dimensional elasticity (SAFE; bcs/safe.py) for the OGW #1 laminate, and both against measured arrivals.
  curves    |c_g(psi)| of S0 and A0 at the 12 frequencies, FSDT at the stiffness factor s of the paper and SAFE at the
            factor s_safe that gives the same S0 group speed along x at 100 kHz (the calibration target of s)
  arrivals  arrival times of the direct packets and the four first edge reflections on all 66 paths, FSDT minus SAFE,
            in microseconds and in units of the half-width of the packet windows
  measured  S0: envelope peak in [tc + L/7500, tc + L/4500] on paths of at least 0.3 m (the calibration picks of s, now at
            all frequencies); A0: envelope peak within +-0.3 burst of the predicted direct A0 arrival on paths where no
            other predicted packet lies within one burst of it; intact cold records (T <= 30 C) of the main half
Output: results/e17_safe.json"""
import json, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw, rays
from bcs.safe import Safe, group_curve_safe, packet_table_safe
from surrogates import core

R = os.path.join(os.path.dirname(__file__), "..", "results")


def s_for_safe(s):
    c_target = float(rays.cg_along(100e3, "S0", 0.0, s=s))
    return brentq(lambda ss: np.linalg.norm(Safe(s=ss).group(100e3, 0.0, "S0")[1]) - c_target, 0.3, 1.5, xtol=1e-5)


def main():
    rows = [json.loads(l) for l in open(os.path.join(R, "e2_rows_confirm.jsonl"))]
    s = float(np.median([r["s"] for r in rows])); s_safe = s_for_safe(s)
    out = {"s_fsdt": s, "s_safe": s_safe, "curves": {}, "arrivals": {}, "measured": {}}
    print("s", s, "s_safe", round(s_safe, 4), flush=True)
    F = ogw.FREQS
    for fk in F:
        f = fk * 1e3; e = {}
        for br in ("S0", "A0"):
            P1, M1 = rays.group_curve(f, br, s=s); P2, M2 = group_curve_safe(f, br, s_safe)
            psi = np.linspace(0, np.pi, 181)[:-1]; a = np.interp(psi, P1, M1); b = np.interp(psi, P2, M2)
            d = (a - b) / b
            e[br] = {"fsdt_mean": float(a.mean()), "safe_mean": float(b.mean()), "rel_diff_median": float(np.median(d)),
                     "rel_diff_maxabs": float(np.max(np.abs(d))), "fsdt_min_max": [float(a.min()), float(a.max())], "safe_min_max": [float(b.min()), float(b.max())]}
        out["curves"][fk] = e
        print(fk, {k: (round(v["fsdt_mean"]), round(v["safe_mean"]), round(100 * v["rel_diff_median"], 2), round(100 * v["rel_diff_maxabs"], 2)) for k, v in e.items()}, flush=True)
    D = ogw.load_freq(60, max_files=1); ch = D["channels"]; t = D["t"]
    for fk in F:
        hw = core.windows_from_packets(t, [], fk)[1] if False else max(5.0 / (fk * 1e3), 20e-6) * 0.75
        dd = {"S0": [], "A0": []}
        for a, b in ch:
            p1 = rays.packet_table(ogw.XY[a], ogw.XY[b], fk, order=1, tmax=1.0, s=s)
            p2 = packet_table_safe(ogw.XY[a], ogw.XY[b], fk, order=1, tmax=1.0, s=s_safe)
            k2 = {(m, n): tk for m, n, L, psi, tk in p2}
            for m, n, L, psi, tk in p1:
                if tk <= t[-1] and (m, n) in k2:
                    dd[m].append(tk - k2[(m, n)])
        out["arrivals"][fk] = {m: {"median_abs_us": 1e6 * float(np.median(np.abs(v))), "max_abs_us": 1e6 * float(np.max(np.abs(v))),
                                   "max_abs_over_hw": float(np.max(np.abs(v)) / hw), "median_abs_over_hw": float(np.median(np.abs(v)) / hw), "n": len(v)}
                               for m, v in dd.items() if v}
        print("arr", fk, {m: (round(v["median_abs_us"], 2), round(v["max_abs_us"], 2), round(v["max_abs_over_hw"], 3)) for m, v in out["arrivals"][fk].items()}, flush=True)
    # measured arrivals
    for fk in F:
        Dk = ogw.load_freq(fk, root="data/d1"); t = Dk["t"]; S = Dk["S"]; T = Dk["T"]; cold = np.where(T <= 30)[0][::2]
        L, psi = ogw.path_geometry(Dk["channels"]); f = fk * 1e3; tc = 2.5 / f; burst = 5 / f
        res = {"S0": {"fsdt": [], "safe": []}, "A0": {"fsdt": [], "safe": []}}
        for i, (a, b) in enumerate(Dk["channels"]):
            p1 = rays.packet_table(ogw.XY[a], ogw.XY[b], fk, order=1, tmax=t[-1], s=s)
            p2 = packet_table_safe(ogw.XY[a], ogw.XY[b], fk, order=1, tmax=t[-1], s=s_safe)
            tS1 = [tk for m, n, *_, tk in p1 if m == "S0" and n == "direct"][0]; tS2 = [tk for m, n, *_, tk in p2 if m == "S0" and n == "direct"][0]
            tA1 = [tk for m, n, *_, tk in p1 if m == "A0" and n == "direct"]; tA2 = [tk for m, n, *_, tk in p2 if m == "A0" and n == "direct"]
            if L[i] >= 0.3:
                for n in cold:
                    tp, _ = ogw.pick_peak(t, S[n, i].astype(float), tc + L[i] / 7500, tc + L[i] / 4500)
                    if np.isfinite(tp):
                        res["S0"]["fsdt"].append((tS1 - tp) / (tp - tc)); res["S0"]["safe"].append((tS2 - tp) / (tp - tc))
            if tA1 and tA1[0] < t[-1] - burst:
                others = [tk for m, n, *_, tk in p1 if not (m == "A0" and n == "direct")]
                if all(abs(tk - tA1[0]) > burst for tk in others):
                    for n in cold:
                        tp, _ = ogw.pick_peak(t, S[n, i].astype(float), tA1[0] - 0.3 * burst, tA1[0] + 0.3 * burst)
                        if np.isfinite(tp):
                            res["A0"]["fsdt"].append((tA1[0] - tp) / (tp - tc)); res["A0"]["safe"].append((tA2[0] - tp) / (tp - tc))
        out["measured"][fk] = {m: {k: {"n": len(v), "mean_rel_pct": 100 * float(np.mean(v)) if v else None, "mae_rel_pct": 100 * float(np.mean(np.abs(v))) if v else None}
                                   for k, v in d.items()} for m, d in res.items()}
        print("meas", fk, {m: {k: (v["n"], v["mean_rel_pct"] and round(v["mean_rel_pct"], 2), v["mae_rel_pct"] and round(v["mae_rel_pct"], 2)) for k, v in d.items()} for m, d in out["measured"][fk].items()}, flush=True)
    json.dump(out, open(os.path.join(R, "e17_safe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
