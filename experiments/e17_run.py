#!/usr/bin/env python3
"""E17b (amendment 17): the registration with windows placed by three-dimensional elasticity (SAFE) instead of the FSDT
plate model, and with one pooled slope for all window labels. Configuration (lam, wf, resid) of the original run per
split x frequency; stiffness factor s_safe per split such that the SAFE S0 group speed along x at 100 kHz equals that of
FSDT at the s of the original run; pooled slopes recomputed with the windows used. Units: band 60-100 kHz on all 66
paths, the other frequencies on the 12 fixed paths. Rows: --out.
usage: D1_SLICES=... python3 experiments/e17_run.py --set main --out results/e17_rows_main.jsonl"""
import argparse, json, os, sys, time
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw, rays
from bcs.safe import Safe, packet_table_safe
from surrogates import core
from experiments.e2_run import SPLITS, masks, subset_paths, pooled_kappa
from experiments.bands_eval import SETS
from experiments import analyze as A

ROWS = {}; BAND = (60, 80, 100); _SS = {}


def s_safe(s):
    if s not in _SS:
        c_target = float(rays.cg_along(100e3, "S0", 0.0, s=s))
        S1 = lambda ss: np.linalg.norm(Safe(s=ss, n_el=1).group(100e3, 0.0, "S0")[1]) - c_target
        _SS[s] = brentq(S1, 0.3, 1.5, xtol=1e-5)
    return _SS[s]


def task(split, fk):
    D = ogw.load_freq(fk); t = D["t"]; S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True)
    side, tr, te, val, inner = masks(T, split); ch = D["channels"]
    paths = range(len(ch)) if fk in BAND else subset_paths(ch)
    r0 = ROWS[(split, fk, 0)] if (split, fk, 0) in ROWS else next(v for k, v in ROWS.items() if k[:2] == (split, fk))
    s = r0["s"]; ss = s_safe(s)
    pk_f = [rays.packet_table(ogw.XY[a], ogw.XY[b], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=s) for a, b in ch]
    pk_s = [packet_table_safe(ogw.XY[a], ogw.XY[b], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=ss) for a, b in ch]
    kap_s = pooled_kappa(t, S[tr], T[tr], side, fk, pk_s)
    kap_f = r0["kappa"]; merged = float(np.median(list(kap_f.values())))
    kap_m = {k: merged for k in kap_f}
    rows = []
    for i in paths:
        r = ROWS[(split, fk, int(i))]; c = r["cfg"]["br_gp"]; cb = {"lam": float(c["lam"]), "wf": float(c["wf"]), "resid": c["resid"]}
        m = {}
        for name, pk, kap in (("safe", pk_s[i], kap_s), ("one_label", pk_f[i], kap_m)):
            P, _ = core.fit_br_gp(t, S[tr, i], T[tr], T[te], side, fk=fk, packets=pk, kappa=kap, **cb)
            m[name] = float(np.mean(core.rel_err(P, S[te, i])))
        dc = [abs(a[4] - b[4]) for a, b in zip(sorted(pk_f[i], key=lambda x: (x[0], x[1])), sorted(pk_s[i], key=lambda x: (x[0], x[1])))]
        rows.append({"split": split, "f_kHz": fk, "path": int(i), "s": s, "s_safe": ss, "cfg": cb, "err_fsdt": r["m"]["br_gp"]["err"],
                     "err_bss_best": r["m"]["bss_best"]["err"], "m": m, "max_arrival_diff_us": 1e6 * float(max(dc)) if dc else None,
                     "kappa_safe": kap_s, "kappa_fsdt": kap_f})
    return rows


def _star(j):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return task(*j)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--freqs", default="60,80,100,40,120,140,160,180,200,220,240,260"); a = ap.parse_args()
    rows = SETS[a.set](); A.add_best_bss([r for r in rows if "bss_best" not in r["m"]])
    ROWS.update({(r["split"], r["f_kHz"], r["path"]): r for r in rows if "br_gp" in r["m"] and "bss_best" in r["m"]})
    done = {(json.loads(l)["split"], json.loads(l)["f_kHz"]) for l in open(a.out)} if os.path.exists(a.out) else set()
    jobs = [(sp, int(f)) for f in a.freqs.split(",") for sp in SPLITS if (sp, int(f)) not in done]
    print(len(jobs), "tasks", flush=True); t0 = time.time()
    for j in jobs:
        rr = _star(j)
        with open(a.out, "a") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rr)
        g = lambda k: np.median([(r["err_bss_best"] - (r["m"][k] if k != "fsdt" else r["err_fsdt"])) / r["err_bss_best"] for r in rr]) * 100
        print(f"[{time.time() - t0:.0f}s] {j[0]} {j[1]} gain fsdt {g('fsdt'):.1f} safe {g('safe'):.1f} one_label {g('one_label'):.1f} "
              f"max dt {max(r['max_arrival_diff_us'] for r in rr):.1f} us", flush=True)


if __name__ == "__main__":
    main()
