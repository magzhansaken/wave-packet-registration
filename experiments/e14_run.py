#!/usr/bin/env python3
"""E14 (amendment 14 in docs/PROTOCOL.md, written before this run; requested in review): two further baselines on one
set of D1 (D1_SLICES = main half, reserve half or dam_D16), unit = split x frequency x path, same splits, validation
block and tuning rule as E2 (median validation error on the 12 fixed paths, at most 12 configurations).
  lsc   location-specific correction after Mariani, Heinlein and Cawley (2020), adapted to prediction: a global stretch
        law (plain or tracked) maps every training record to the time of the edge record; at every time sample a
        polynomial in temperature (degree 1 or 2; through the edge record or with a free intercept) is fitted over the
        training records and extrapolated; the stretch law is applied to the result.            8 configurations
  dtwl  warping delay law: dynamic time warping (Sakoe-Chiba band) of the edge record, optionally after the tracked
        stretch law, onto every training record gives a delay for every sample; the delays are smoothed over 0, 1 or 2
        bursts and regressed linearly in temperature through the edge; linear gain law.           12 configurations
Rows: --out. The registration and the stretch baselines are not rerun; they are taken from the rows of E2."""
import argparse, json, os, sys, time
import numpy as np
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw
from surrogates import core
from experiments.e2_run import SPLITS, masks, subset_paths

LSC_GRID = [{"base": b, "deg": d, "anchor": a} for b in ("bss", "bss_tr") for d in (1, 2) for a in (True, False)]
DTWL_GRID = [{"base": b, "band": w, "smooth": s} for b in ("none", "bss_tr") for w in (0.01, 0.02) for s in (0, 1, 2)]


# ------------------------------------------------------------------ location-specific correction
def lsc_fit(t, S, T, side, base="bss_tr", deg=1, anchor=True):
    sref, Tref, kf, gf = (core.bss_laws_tracked if base == "bss_tr" else core.bss_laws)(t, S, T, side)
    x = T - Tref
    Z = np.array([core.warp(t, s, 1.0 / kf(Tn)) / gf(Tn) for s, Tn in zip(S, T)])      # records in the time of the edge
    if anchor:
        V = np.stack([x ** k for k in range(1, deg + 1)], 1); C, *_ = np.linalg.lstsq(V, Z - sref, rcond=None)
    else:
        V = np.stack([x ** k for k in range(0, deg + 1)], 1); C, *_ = np.linalg.lstsq(V, Z, rcond=None)
    def predict(Tq):
        xq = np.asarray(Tq) - Tref
        Vq = np.stack([xq ** k for k in range(1 if anchor else 0, deg + 1)], 1)
        Zq = Vq @ C + (sref if anchor else 0.0)
        return np.array([gf(Tv) * core.warp(t, z, kf(Tv)) for z, Tv in zip(Zq, Tq)])
    return predict


# ------------------------------------------------------------------ warping delay law
@njit(cache=True)
def dtw_index_map(a, b, band):
    """DTW of reference a onto target b (squared differences, Sakoe-Chiba band): for each target index the mean index
    of the reference samples matched to it."""
    n = len(a); m = len(b); INF = 1e300
    D = np.full((n + 1, m + 1), INF); D[0, 0] = 0.0
    for i in range(1, n + 1):
        j0 = max(1, i - band); j1 = min(m, i + band)
        for j in range(j0, j1 + 1):
            c = (a[i - 1] - b[j - 1]) ** 2
            best = D[i - 1, j - 1]
            if D[i - 1, j] < best:
                best = D[i - 1, j]
            if D[i, j - 1] < best:
                best = D[i, j - 1]
            D[i, j] = c + best
    out = np.zeros(m); cnt = np.zeros(m)
    i = n; j = m
    while i > 0 and j > 0:
        out[j - 1] += i - 1; cnt[j - 1] += 1
        d0 = D[i - 1, j - 1]; d1 = D[i - 1, j]; d2 = D[i, j - 1]
        if d0 <= d1 and d0 <= d2:
            i -= 1; j -= 1
        elif d1 <= d2:
            i -= 1
        else:
            j -= 1
    for k in range(m):
        out[k] = out[k] / cnt[k] if cnt[k] > 0 else k
    return out


def dtwl_delays(t, S, T, side, base, band):
    """Delay of every sample of every training record against the (stretched) edge record: y_n(t) ~ ref_n(t - D_n(t))."""
    ie = core.edge_index(T, side); sref = S[ie]; Tref = T[ie]; dt = t[1] - t[0]; bw = max(2, int(band * len(t)))
    if base == "bss_tr":
        _, _, kf, _ = core.bss_laws_tracked(t, S, T, side)
    else:
        kf = lambda x: 1.0
    idx = np.arange(len(t)); D = np.zeros((len(T), len(t)))
    for n in range(len(T)):
        if n == ie:
            continue
        ref = core.warp(t, sref, kf(T[n])); y = S[n]
        D[n] = (idx - dtw_index_map(ref / (np.linalg.norm(ref) + 1e-300), y / (np.linalg.norm(y) + 1e-300), bw)) * dt
    return {"D": D, "kf": kf, "sref": sref, "Tref": Tref, "x": T - Tref}


def dtwl_fit(t, S, T, side, fk, dl, smooth):
    D = dl["D"]; x = dl["x"]; sref = dl["sref"]; kf = dl["kf"]; Tref = dl["Tref"]
    if smooth > 0:
        L = max(3, int(round(smooth * 5.0 / (fk * 1e3) / (t[1] - t[0])))) | 1; ker = np.ones(L) / L
        D = np.array([np.convolve(np.pad(d, L // 2, mode="edge"), ker, mode="valid") for d in D])
    b = (x[:, None] * D).sum(0) / (np.sum(x * x) + 1e-12)
    model = lambda Tv: core.shift(t, core.warp(t, sref, kf(Tv)), b * (Tv - Tref))
    P = np.array([model(Tv) for Tv in T]); g = (P * S).sum(1) / ((P * P).sum(1) + 1e-300)
    gl = np.polyfit(x, g, 1) if len(T) > 1 else np.array([0.0, 1.0])
    return lambda Tq: np.array([np.polyval(gl, Tv - Tref) * model(Tv) for Tv in Tq])


def task(split, fk, do=("lsc", "dtwl"), paths=None):
    D = ogw.load_freq(fk); t = D["t"]; S_all = D["S"].astype(np.float64); T = D["T"]
    S_all -= S_all.mean(-1, keepdims=True)
    side, tr, te, val, inner = masks(T, split); ch = D["channels"]; sub = subset_paths(ch)
    best, score = {}, {}
    if "lsc" in do:
        sc = []
        for cfg in LSC_GRID:
            e = [np.mean(core.rel_err(lsc_fit(t, S_all[inner, i], T[inner], side, **cfg)(T[val]), S_all[val, i])) for i in sub]
            sc.append(float(np.median(e)))
        best["lsc"] = LSC_GRID[int(np.argmin(sc))]; score["lsc"] = sc
    if "dtwl" in do:
        sc = {}
        for base in ("none", "bss_tr"):
            for band in (0.01, 0.02):
                dls = [dtwl_delays(t, S_all[inner, i], T[inner], side, base, band) for i in sub]
                for sm in (0, 1, 2):
                    e = [np.mean(core.rel_err(dtwl_fit(t, S_all[inner, i], T[inner], side, fk, dl, sm)(T[val]), S_all[val, i]))
                         for i, dl in zip(sub, dls)]
                    sc[(base, band, sm)] = float(np.median(e))
        k = min(sc, key=sc.get); best["dtwl"] = {"base": k[0], "band": k[1], "smooth": k[2]}
        score["dtwl"] = [sc[(c["base"], c["band"], c["smooth"])] for c in DTWL_GRID]
    rows = []
    for i in (paths if paths is not None else range(len(ch))):
        Str, Ste = S_all[tr, i], S_all[te, i]
        row = {"split": split, "side": side, "f_kHz": fk, "path": int(i), "subset": i in sub, "cfg": dict(best), "val_scores": score, "m": {}}
        for name in do:
            t0 = time.process_time()
            if name == "lsc":
                P = lsc_fit(t, Str, T[tr], side, **best["lsc"])(T[te])
            else:
                c = best["dtwl"]; dl = dtwl_delays(t, Str, T[tr], side, c["base"], c["band"])
                P = dtwl_fit(t, Str, T[tr], side, fk, dl, c["smooth"])(T[te])
            e = core.rel_err(P, Ste)
            row["m"][name] = {"err": float(np.mean(e)), "err_sig": [float(v) for v in e], "cpu_s": time.process_time() - t0}
        rows.append(row)
    return rows


def _star(j):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return task(*j)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--freqs", default="60,80,100"); ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--methods", default="lsc,dtwl"); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--out", required=True)
    ap.add_argument("--subset-only", action="store_true")
    a = ap.parse_args(); done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line); done.add((r["split"], r["f_kHz"]))
    do = tuple(a.methods.split(","))
    paths = None
    jobs = [(sp, int(f), do, paths) for f in a.freqs.split(",") for sp in a.splits.split(",") if (sp, int(f)) not in done]
    if a.subset_only:
        ch = ogw.load_freq(int(a.freqs.split(",")[0]), max_files=1)["channels"]; sp_ = subset_paths(ch); jobs = [(s, f, d, sp_) for s, f, d, _ in jobs]
    print(len(jobs), "tasks", flush=True); t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for rows in pool.imap_unordered(_star, jobs):
            with open(a.out, "a") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            r = rows[0]
            print(f"[{time.time() - t0:.0f}s] {r['split']} {r['f_kHz']}", {k: round(float(np.median([x['m'][k]['err'] for x in rows])), 3) for k in r["m"]}, r["cfg"], flush=True)


if __name__ == "__main__":
    main()
