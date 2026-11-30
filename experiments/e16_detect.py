#!/usr/bin/env python3
"""E16 (amendment 16): prediction intervals at record level and damage detection on paths that cross the damage.
Models are trained on the training block of the MAIN half of the intact plate (configuration, plate scale s and pooled
slopes kappa of the original E2 run, read from its rows). For every split x frequency and every selected path:
  intervals  validation residuals of the inner fit give the time profile s(t); besides the pointwise band of the paper
             (95% quantile of |r|/s over all samples) a simultaneous band uses the 95% quantile of max_t |r(t)|/s(t)
             over the validation records (finite-sample rank ceil((n+1)0.95)); both with and without the growth law.
             Reported: pointwise and record-level coverage on the test records, half-width / RMS, and the integrated
             autocorrelation length of r/s on the validation records (effective number of independent samples).
  detection  negatives: intact test records of the main half; positives: records of each damaged cycle (D04, D12, D16,
             D24) whose temperature lies in the same test block. Damage indices: (whole) relative residual of the record;
             (local) relative residual inside the windows of the S0 and A0 packets scattered by the damage position,
             t = t(A->D) + t(D->S) from the ray model, centred on the burst; (band) share of samples of the local windows
             outside the growth-law band, and outside the split-conformal band. Baselines: the registration (br_gp), the
             strongest stretch baseline (bss_best), and a measured intact record at the nearest temperature (oracle,
             no extrapolation; for a negative the nearest OTHER intact record of the whole main half).
Paths: the 12 fixed paths and, for each damage, every path whose segment passes within 20 mm of its centre (positions
from Schnur et al., Sensors 2022, Table 1). Rows: --out."""
import argparse, json, math, os, sys, time
import numpy as np
from scipy.stats import mannwhitneyu
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw, rays
from surrogates import core
from experiments.e2_run import SPLITS, masks, subset_paths, calib_s
from experiments.bands_eval import SETS
from experiments import analyze as A

MAIN = "data/d1"
DAM = {"D04": ("data/d1_dam04", (0.065, 0.400)), "D12": ("data/d1_dam12", (0.195, 0.330)),
       "D16": ("data/d1_dam", (0.335, 0.260)), "D24": ("data/d1_dam24", (0.450, 0.190))}
NEAR_M = 0.020
ROWS = {}


def segdist(p, a, b):
    p, a, b = map(np.asarray, (p, a, b)); u = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return float(np.linalg.norm(p - (a + u * (b - a))))


def first_direct(pa, pb, fk, s):
    out = {}
    for m in ("S0", "A0"):
        pk = [p for p in rays.packet_table(np.asarray(pa), np.asarray(pb), fk, modes=(m,), order=0, tmax=1.0, s=s) if p[1] == "direct"]
        out[m] = pk[0][4] if pk else None
    return out


def local_mask(t, a, b, dxy, fk, s):
    """Windows of the S0 and A0 packets scattered at dxy: centre t(A->D) + t(D->S) of the burst centre, +-3/f."""
    f = fk * 1e3; w = np.zeros(len(t), bool)
    t1 = first_direct(ogw.XY[a], dxy, fk, s); t2 = first_direct(dxy, ogw.XY[b], fk, s)
    for m in ("S0", "A0"):
        if t1[m] is None or t2[m] is None:
            continue
        c = t1[m] + t2[m] - 2.5 / f      # packet_table times already include the burst centre 2.5/f once
        w |= np.abs(t - c) <= 3.0 / f
    return w


def auc(pos, neg):
    pos = np.asarray(pos); neg = np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0 or not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        return float("nan")
    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))


def iat(z):
    """Integrated autocorrelation length (samples) of each row of z, averaged; window up to the first negative lag."""
    out = []
    for r in z:
        r = r - r.mean(); v = np.correlate(r, r, "full")[len(r) - 1:]; v = v / max(v[0], 1e-300)
        k = int(np.argmax(v < 0)) if np.any(v < 0) else len(v); out.append(1 + 2 * float(np.sum(v[1:k])))
    return float(np.mean(out))


_CACHE = {}


def load(fk, root):
    """Load one frequency of one set once per process (jobs run frequency by frequency)."""
    if (fk, root) not in _CACHE:
        if any(k[0] != fk for k in _CACHE):
            _CACHE.clear()
        Q = ogw.load_freq(fk, root=root); SS = Q["S"].astype(np.float64); SS -= SS.mean(-1, keepdims=True)
        _CACHE[(fk, root)] = (SS, Q["T"], Q["t"], Q["channels"])
    return _CACHE[(fk, root)]


def task(split, fk):
    S, T, t, chm = load(fk, MAIN); D = {"channels": chm}
    side, tr, te, val, inner = masks(T, split); _, lo, hi = SPLITS[split]; ch = D["channels"]
    QD = {}
    for k, (root, xy) in DAM.items():
        SD, TD, tq, chq = load(fk, root); assert np.allclose(tq, t) and np.array_equal(chq, ch)
        pos = (TD >= hi) if side == "up" else (TD <= hi)
        QD[k] = (SD[pos], TD[pos], xy)
    sub = list(subset_paths(ch)); paths = {int(i): ["fixed"] for i in sub}
    for k, (_, _, xy) in QD.items():
        for i, (a, b) in enumerate(ch):
            if segdist(xy, ogw.XY[a], ogw.XY[b]) <= NEAR_M:
                paths.setdefault(i, []).append("near_" + k)
    edge_tr = T[tr].max() if side == "up" else T[tr].min(); edge_in = T[inner].max() if side == "up" else T[inner].min()
    d_te = np.abs(T[te] - edge_tr); d_cal = np.abs(T[val] - edge_in)
    rows = []
    for i, tags in sorted(paths.items()):
        a, b = ch[i]; r0 = ROWS[(split, fk, i)]; cfg = r0["cfg"]["br_gp"]
        cb = {"lam": float(cfg["lam"]), "wf": float(cfg["wf"]), "resid": cfg["resid"]}; pick = r0["m"]["bss_best"]["chosen"]
        pk = rays.packet_table(ogw.XY[a], ogw.XY[b], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=r0["s"])
        pk_in = rays.packet_table(ogw.XY[a], ogw.XY[b], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=r0["s_inner"])
        Tq = np.concatenate([T[te]] + [QD[k][1] for k in QD]); Yq = np.concatenate([S[te, i]] + [QD[k][0][:, i] for k in QD])
        nte = int(te.sum()); off = np.cumsum([nte] + [len(QD[k][1]) for k in QD])
        P = {}
        P["br_gp"], _ = core.fit_br_gp(t, S[tr, i], T[tr], Tq, side, fk=fk, packets=pk, kappa=r0["kappa"], **cb)
        fb = core.fit_bss if pick == "bss" else core.fit_bss_tr
        P["bss_best"], _ = fb(t, S[tr, i], T[tr], Tq, side)
        allT = T; allS = S[:, i]; ore = []
        for j, Tv in enumerate(Tq):
            dd = np.abs(allT - Tv)
            if j < nte:
                dd[np.where(te)[0][j]] = np.inf
            ore.append(allS[int(np.argmin(dd))])
        P["oracle"] = np.array(ore)
        # intervals of the registration
        Pv, _ = core.fit_br_gp(t, S[inner, i], T[inner], T[val], side, fk=fk, packets=pk_in, kappa=r0["kappa_inner"], **cb)
        Rv = S[val, i] - Pv
        s_t, qz, kap, dmean = core.conformal_calibrate(Rv, d_cal, S[val, i])
        zmax = np.max(np.abs(Rv) / s_t, axis=1); nv = len(zmax); kq = min(nv, int(math.ceil((nv + 1) * 0.95)))
        q_sim = float(np.sort(zmax)[kq - 1])
        rte = Yq[:nte] - P["br_gp"][:nte]; rms_te = np.sqrt((Yq[:nte] ** 2).mean(1))
        iv = {"qz": qz, "q_sim": q_sim, "kappa_growth": kap, "n_val": nv, "iat_samples": iat(Rv / s_t), "m": len(t)}
        for lab, law, q in (("point_conf", False, qz), ("point_law", True, qz), ("sim_conf", False, q_sim), ("sim_law", True, q_sim)):
            hw = core.conformal_halfwidth(s_t, q, kap, dmean, d_te, law=law); inside = np.abs(rte) <= hw
            iv[lab] = {"cov_pointwise": float(inside.mean()), "cov_record": float(inside.all(1).mean()),
                       "hw_rel": float(np.mean(hw / rms_te[:, None]))}
        # detection
        hw_law = core.conformal_halfwidth(s_t, qz, kap, dmean, np.abs(Tq - edge_tr), law=True)
        hw_conf = core.conformal_halfwidth(s_t, qz, kap, dmean, np.abs(Tq - edge_tr), law=False)
        det = {}
        for kk, k in enumerate(QD):
            lo_, hi_ = off[kk], off[kk + 1]
            if hi_ - lo_ == 0:
                continue
            w = local_mask(t, a, b, QD[k][2], fk, r0["s"])
            e = {"n_pos": int(hi_ - lo_), "near": ("near_" + k) in tags, "dist_mm": 1e3 * segdist(QD[k][2], ogw.XY[a], ogw.XY[b]), "w_samples": int(w.sum())}
            for mth, PP in P.items():
                R = Yq - PP
                whole = np.linalg.norm(R, axis=1) / (np.linalg.norm(Yq, axis=1) + 1e-300)
                loc = np.linalg.norm(R[:, w], axis=1) / (np.linalg.norm(Yq[:, w], axis=1) + 1e-300) if w.any() else np.full(len(Yq), np.nan)
                e[mth] = {"auc_whole": auc(whole[lo_:hi_], whole[:nte]), "auc_local": auc(loc[lo_:hi_], loc[:nte]),
                          "di_local_neg": float(np.median(loc[:nte])), "di_local_pos": float(np.median(loc[lo_:hi_]))}
                if mth == "br_gp" and w.any():
                    for lab, hw in (("band_law", hw_law), ("band_conf", hw_conf)):
                        ex = (np.abs(R[:, w]) > hw[:, w]).mean(1); e[mth]["auc_" + lab] = auc(ex[lo_:hi_], ex[:nte])
                        e[mth][lab + "_hw_over_change"] = float(np.median(hw[lo_:hi_][:, w]) / (np.median(np.abs((Yq[lo_:hi_] - P["oracle"][lo_:hi_])[:, w])) + 1e-300))
            det[k] = e
        rows.append({"split": split, "side": side, "f_kHz": fk, "path": int(i), "pair": f"T{a + 1}-T{b + 1}", "tags": tags,
                     "n_neg": nte, "iv": iv, "det": det,
                     "err": {m: float(np.median(core.rel_err(P[m][:nte], Yq[:nte]))) for m in P}})
    return rows


def _star(j):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return task(*j)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--freqs", default=",".join(map(str, ogw.FREQS)))
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--out", required=True); a = ap.parse_args()
    rows = SETS["main"](); A.add_best_bss([r for r in rows if "bss_best" not in r["m"]])
    ROWS.update({(r["split"], r["f_kHz"], r["path"]): r for r in rows if "br_gp" in r["m"]})
    done = {(json.loads(l)["split"], json.loads(l)["f_kHz"]) for l in open(a.out)} if os.path.exists(a.out) else set()
    jobs = [(sp, int(f)) for f in a.freqs.split(",") for sp in SPLITS if (sp, int(f)) not in done]
    print(len(jobs), "tasks", flush=True); t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for rr in pool.imap_unordered(_star, jobs):
            with open(a.out, "a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rr)
            near = [r["det"][k] for r in rr for k in r["det"] if r["det"][k]["near"]]
            print(f"[{time.time() - t0:.0f}s] {rr[0]['split']} {rr[0]['f_kHz']} paths {len(rr)} near-units {len(near)} "
                  f"AUC local br {np.nanmedian([n['br_gp']['auc_local'] for n in near]):.2f} bss {np.nanmedian([n['bss_best']['auc_local'] for n in near]):.2f} "
                  f"oracle {np.nanmedian([n['oracle']['auc_local'] for n in near]):.2f} | rec-cov sim_law {np.mean([r['iv']['sim_law']['cov_record'] for r in rr]):.3f} "
                  f"point_law {np.mean([r['iv']['point_law']['cov_record'] for r in rr]):.3f}", flush=True)


if __name__ == "__main__":
    main()
