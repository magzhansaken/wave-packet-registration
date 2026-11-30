#!/usr/bin/env python3
"""E15 (amendment 15): diagnostics on the TRAINING block of every unit (split x frequency x path), no test data used.
  tracking   share of tracked lags at the boundary of the search range; residuals of the lags about the fitted delay law
             (in periods); steps between consecutive tracked lags; difference from an untracked lag search over
             +-1.5 periods (cycle slips); curvature of a quadratic fit                                 [R1.8, R2.3]
  legs       delay offset between heating and cooling legs per window: lag = b x + c h, h = +-1/2      [R1.9]
  cross      the index e_mix of Equation (14) against the exact relative error of the same single stretch for the
             same delay field, and against the error of the best single stretch for it (cross terms)    [R1 minor 4]
  tau        sum of squared temperature offsets of the training block, against tau = 1000 C^2          [R1 minor 3]
Rows: --out (one row per unit, windows inside)."""
import argparse, json, os, sys, time
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw, rays
from surrogates import core
from experiments.e2_run import SPLITS, masks, calib_s
from experiments.e4_law import rho_hann
from experiments import r1_variants as V


def task(split, fk):
    D = ogw.load_freq(fk); t = D["t"]; S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True)
    h_all = V.legs(T, D["ts"])
    side, tr, te, val, inner = masks(T, split); ch = D["channels"]; s = calib_s(split); f = fk * 1e3; tc = 2.5 / f
    ie_tr = core.edge_index(T[tr], side); Tref = T[tr][ie_tr]; dsig = T[te] - Tref
    rows = []
    for i in range(len(ch)):
        pk = rays.packet_table(ogw.XY[ch[i, 0]], ogw.XY[ch[i, 1]], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=s)
        dg = []
        ie, Tr, delta, cen, b, _ = V.br_laws_v(t, S[tr, i], T[tr], side, fk, pk, {}, lam=0.0, h=h_all[tr], diag=dg)
        _, hw, lab = core.windows_from_packets(t, pk, fk)
        ref = S[tr, i][ie]
        p = np.array([np.sum((ref * np.clip(1 - np.abs(t - c) / hw, 0, None)) ** 2) for c in cen]); p = p / p.sum()
        u = cen - tc; beta = float(np.sum(p * b * u) / np.sum(p * u * u)); r = b - beta * u
        e_f, e_x, e_o = [], [], []
        for d in dsig:
            e_f.append(float(np.sqrt(max(np.sum(p * (2 - 2 * rho_hann(np.abs(r * d), f) * np.cos(2 * np.pi * f * r * d))), 0.0))))
            y = core.shift(t, ref, np.interp(t, cen, b * d)); ny = np.linalg.norm(y) + 1e-300
            st = lambda bb: np.linalg.norm(core.shift(t, ref, bb * (t - tc) * d) - y) / ny
            e_x.append(float(st(beta)))
            e_o.append(float(minimize_scalar(st, bracket=(beta * 0.5 - 1e-12, beta * 1.5 + 1e-12)).fun) if abs(beta) > 0 else float(st(0.0)))
        x = T[tr] - Tr
        rows.append({"split": split, "f_kHz": fk, "path": int(i), "side": side, "n_tr": int(tr.sum()), "Sxx": float(np.sum(x * x)),
                     "x_range": [float(x.min()), float(x.max())], "e_mix": float(np.mean(e_f)), "e_exact_beta": float(np.mean(e_x)),
                     "e_exact_opt": float(np.mean(e_o)), "beta": beta, "windows": dg})
    return rows


def _star(j):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return task(*j)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--freqs", default=",".join(map(str, ogw.FREQS)))
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--out", required=True); a = ap.parse_args()
    done = {(json.loads(l)["split"], json.loads(l)["f_kHz"]) for l in open(a.out)} if os.path.exists(a.out) else set()
    jobs = [(sp, int(f)) for f in a.freqs.split(",") for sp in SPLITS if (sp, int(f)) not in done]
    print(len(jobs), "tasks", flush=True); t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for rows in pool.imap_unordered(_star, jobs):
            with open(a.out, "a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
            W = [w for r in rows for w in r["windows"] if w["p"] >= 0.02]
            print(f"[{time.time() - t0:.0f}s] {rows[0]['split']} {rows[0]['f_kHz']} bnd {np.mean([w['share_boundary'] for w in W]):.4f} "
                  f"slip {np.mean([w['share_global_differs'] for w in W]):.4f} emix {np.median([r['e_mix'] for r in rows]):.3f} "
                  f"exact {np.median([r['e_exact_beta'] for r in rows]):.3f}", flush=True)


if __name__ == "__main__":
    main()
