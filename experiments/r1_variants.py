#!/usr/bin/env python3
"""Revision 1: variants of the registration used only for the diagnostics and sensitivity analyses of amendment 15.
The frozen method is surrogates/core.py; nothing here changes it. With the default options, br_laws_v and fit_br_gp_v
reproduce core.br_laws and core.fit_br_gp exactly (checked in tests/test_r1_variants.py).
Options:
  rng_periods, n_c   search range (in periods) and number of candidate lags of the tracking
  wf_scale           multiplies the tuned window width factor
  slope              'ls' (least squares, as in the method) or 'ts' (Theil-Sen, robust to cycle slips)
  leg                if True, the delay law gets a second term c_k * (h - h_edge), h = +1/2 on heating and -1/2 on
                     cooling legs of the temperature cycle; the prediction uses the leg of the predicted record
  diag               if a list, every window appends its tracking diagnostics to it."""
import numpy as np
from scipy.stats import theilslopes
from surrogates import core
from surrogates.core import windows_from_packets, edge_index, shift, pca_gp


def track_lags_v(t, S, order, ref, lo, hi, f, rng_periods=0.4, n_c=41, info=None):
    """core.track_lags with the index of the selected candidate kept (to count lags at the boundary of the range)."""
    w = np.where((t >= lo) & (t <= hi))[0]
    lags = np.zeros(len(S)); jsel = np.full(len(S), -1)
    if len(w) < 8:
        return lags, jsel
    tap = np.hanning(len(w)); x = S[ref, w] * tap; tw = t[w]
    prev = 0.0
    for n in order:
        if n == ref:
            prev = 0.0; continue
        cands = prev + np.linspace(-rng_periods / f, rng_periods / f, n_c)
        Y = np.stack([np.interp(tw + c, t, S[n]) for c in cands]) * tap
        v = Y @ x; j = int(np.argmax(v)); frac = 0.0
        if 0 < j < n_c - 1:
            den = v[j - 1] - 2 * v[j] + v[j + 1]
            frac = 0.5 * (v[j - 1] - v[j + 1]) / den if den != 0 else 0.0
        lags[n] = cands[j] + frac * (cands[1] - cands[0]); prev = lags[n]; jsel[n] = j
    return lags, jsel


def global_lag(t, S, ref, lo, hi, f, span=1.5, n=301):
    """Untracked lag of every signal: argmax of the tapered correlation over +-span periods around zero."""
    w = np.where((t >= lo) & (t <= hi))[0]
    if len(w) < 8:
        return np.zeros(len(S))
    tap = np.hanning(len(w)); x = S[ref, w] * tap; tw = t[w]; cands = np.linspace(-span / f, span / f, n); out = np.zeros(len(S))
    for k in range(len(S)):
        Y = np.stack([np.interp(tw + c, t, S[k]) for c in cands]) * tap; out[k] = cands[int(np.argmax(Y @ x))]
    return out


def br_laws_v(t, S, T, side, fk, packets, kappa, lam=1.0, wf=1.0, tc=None, h=None, rng_periods=0.4, n_c=41,
              slope="ls", leg=False, diag=None, intercept=False):
    f = fk * 1e3; tc = 2.5 / f if tc is None else tc
    ie = edge_index(T, side); Tref = T[ie]
    cen, hw, lab = windows_from_packets(t, packets, fk, wf)
    order = np.argsort(-T) if side == "up" else np.argsort(T)
    x = T - Tref; Sxx = float(np.sum(x * x)) + 1e-12
    hh = np.zeros(len(T)) if h is None else np.asarray(h, float) - float(h[ie])
    slopes = np.zeros(len(cen)); legc = np.zeros(len(cen)); icpt = np.zeros(len(cen))
    if diag is not None:
        pw = np.array([np.sum((S[ie] * np.clip(1 - np.abs(t - c) / hw, 0, None)) ** 2) for c in cen]); pw = pw / max(pw.sum(), 1e-300)
    for j, (c, l) in enumerate(zip(cen, lab)):
        kap = kappa.get(l, kappa.get("A0", 0.0)); b0 = kap * (c - tc)
        if np.isinf(lam):
            slopes[j] = b0; continue
        lg, js = track_lags_v(t, S, order, ie, c - hw, c + hw, f, rng_periods, n_c)
        if intercept:
            # free intercept (the edge record's own offset is not forced onto the law), optional leg term; prior on the slope
            cols = [x, np.ones_like(x)] + ([hh] if leg else [])
            X = np.stack(cols, 1); Pn = np.zeros((X.shape[1], X.shape[1])); Pn[0, 0] = 0.0 if np.isinf(lam) else lam
            tgt = np.zeros(X.shape[1]); tgt[0] = b0
            coef = np.linalg.solve(X.T @ X + Pn + 1e-30 * np.eye(X.shape[1]), X.T @ lg + Pn @ tgt)
            slopes[j] = coef[0]; icpt[j] = coef[1]; legc[j] = coef[2] if leg else 0.0
        elif leg:
            # weighted least squares on [x, h] with the prior on the slope only
            A = np.array([[Sxx + lam, float(np.sum(x * hh))], [float(np.sum(x * hh)), float(np.sum(hh * hh)) + 1e-12]])
            bvec = np.array([float(np.sum(x * lg)) + lam * b0, float(np.sum(hh * lg))])
            slopes[j], legc[j] = np.linalg.solve(A, bvec)
        elif slope == "ts":
            m = np.arange(len(T)) != ie
            b_ts = float(theilslopes(lg[m], x[m])[0]) if m.sum() > 2 else 0.0
            slopes[j] = (Sxx * b_ts + lam * b0) / (Sxx + lam)
        else:
            slopes[j] = (float(np.sum(x * lg)) + lam * b0) / (Sxx + lam)
        if diag is not None:
            m = np.arange(len(T)) != ie; per = 1.0 / f
            res = lg - slopes[j] * x
            pq = np.polyfit(x[m], lg[m], 2) if m.sum() > 3 else np.zeros(3)
            ordm = [n for n in order if n != ie]
            steps = np.abs(np.diff(lg[ordm])) if len(ordm) > 1 else np.zeros(1)
            g = global_lag(t, S, ie, c - hw, c + hw, f, n=61) if pw[j] >= 0.02 else None
            hc = None
            if h is not None and m.sum() > 3:
                Am = np.c_[x[m], hh[m]]; coef, *_ = np.linalg.lstsq(Am, lg[m], rcond=None)
                r_ = lg[m] - Am @ coef; dof = max(1, m.sum() - 2)
                cov = np.linalg.pinv(Am.T @ Am) * float(r_ @ r_) / dof; hc = (float(coef[1]), float(np.sqrt(max(cov[1, 1], 0))))
            diag.append({"c_us": float(c * 1e6), "label": l, "n": int(m.sum()),
                         "share_boundary": float(np.mean((js[m] == 0) | (js[m] == n_c - 1))),
                         "max_abs_res_per": float(np.max(np.abs(res[m])) / per) if m.any() else 0.0,
                         "rms_res_per": float(np.sqrt(np.mean(res[m] ** 2)) / per) if m.any() else 0.0,
                         "share_res_gt_half": float(np.mean(np.abs(res[m]) > 0.5 * per)) if m.any() else 0.0,
                         "max_step_per": float(steps.max() / per), "n_step_gt_third": int((steps > per / 3).sum()),
                         "quad_curv_per": float(pq[0] * 100 / per),       # curvature over 10 C, in periods
                         "share_global_differs": None if g is None else float(np.mean(np.abs(g[m] - lg[m]) > 0.5 * per)),
                         "p": float(pw[j]),
                         "max_abs_lag_per": float(np.max(np.abs(lg[m])) / per) if m.any() else 0.0,
                         "slope_ns_per_C": float(slopes[j] * 1e9), "leg_c_ns": None if hc is None else hc[0] * 1e9,
                         "leg_se_ns": None if hc is None else hc[1] * 1e9})
    hq_ref = 0.0 if h is None else float(h[ie])

    def delta(Tv, hq=None):
        d = np.interp(t, cen, slopes * (Tv - Tref) + icpt)
        if leg and hq is not None:
            d = d + np.interp(t, cen, legc * (hq - hq_ref))
        return d
    return ie, Tref, delta, cen, slopes, legc


def fit_br_gp_v(t, S, T, Tq, side, fk=40, packets=(), kappa=None, lam=1.0, wf=1.0, n_pca=10, resid="gp", tc=None,
                h=None, hq=None, wf_scale=1.0, **opt):
    kappa = kappa or {}
    ie, Tref, delta, cen, slopes, legc = br_laws_v(t, S, T, side, fk, packets, kappa, lam, wf * wf_scale, tc=tc, h=h, **opt)
    sref = S[ie]; leg = opt.get("leg", False)
    hs = (list(h) if (leg and h is not None) else [None] * len(T)); hqs = (list(hq) if (leg and hq is not None) else [None] * len(Tq))
    Reg = np.array([shift(t, s, -delta(x, hv)) for s, x, hv in zip(S, T, hs)])
    g = (Reg @ sref) / (sref @ sref + 1e-300)
    gl = np.polyfit(T - Tref, g, 1) if len(T) > 1 else np.array([0.0, 1.0])
    gf = lambda xv: np.polyval(gl, xv - Tref)
    Reg = Reg / gf(T)[:, None]
    if resid == "none":
        return np.array([gf(x) * shift(t, sref, delta(x, hv)) for x, hv in zip(Tq, hqs)])
    R, _ = pca_gp(T, Reg - sref, Tq, n_pca, "rbf", False, center=False)
    return np.array([gf(x) * shift(t, sref + r, delta(x, hv)) for r, x, hv in zip(R, Tq, hqs)])


def legs(T, ts):
    """+1/2 on heating and -1/2 on cooling legs, from the temperature sequence ordered in time (central differences)."""
    o = np.argsort(ts); d = np.gradient(T[o]); h = np.zeros(len(T)); h[o] = np.where(d >= 0, 0.5, -0.5)
    return h
