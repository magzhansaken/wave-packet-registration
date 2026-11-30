#!/usr/bin/env python3
"""Summary of amendment 15 (diagnostics and sensitivity). Output: results/e15_eval.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments import analyze as A

R = os.path.join(os.path.dirname(__file__), "..", "results"); P = lambda f: os.path.join(R, f)
FREQS = list(range(40, 261, 20)); BAND = (60, 80, 100)
UP = ("S1_le30_ge35", "S2_le35_ge40", "S3_le40_ge45")


def load(f):
    return [json.loads(l) for l in open(P(f))] if os.path.exists(P(f)) else []


def wmean(v, w):
    v = np.asarray(v, float); w = np.asarray(w, float); return float(np.sum(v * w) / max(np.sum(w), 1e-300))


def diag(rows):
    o = {}
    for fk in FREQS:
        rs = [r for r in rows if r["f_kHz"] == fk]
        if not rs:
            continue
        W = [w for r in rs for w in r["windows"] if w["p"] >= 0.02]; p = [w["p"] for w in W]
        e = {"n_units": len(rs), "n_windows": len(W),
             "boundary_pct": 100 * wmean([w["share_boundary"] for w in W], p),
             "windows_with_boundary_pct": 100 * float(np.mean([w["share_boundary"] > 0 for w in W])),
             "rms_res_per_median": float(np.median([w["rms_res_per"] for w in W])),
             "rms_res_per_p95": float(np.percentile([w["rms_res_per"] for w in W], 95)),
             "windows_res_gt_half_pct": 100 * float(np.mean([w["share_res_gt_half"] > 0 for w in W])),
             "records_res_gt_half_pct": 100 * wmean([w["share_res_gt_half"] for w in W], p),
             "steps_gt_third_per_window": float(np.mean([w["n_step_gt_third"] for w in W])),
             "max_step_per_p95": float(np.percentile([w["max_step_per"] for w in W], 95)),
             "untracked_slip_pct": 100 * wmean([w["share_global_differs"] for w in W], p),
             "max_abs_lag_per_median": float(np.median([w["max_abs_lag_per"] for w in W])),
             "curv_per_10C_median_abs": float(np.median(np.abs([w["quad_curv_per"] for w in W]))),
             "e_mix": float(np.median([r["e_mix"] for r in rs])), "e_exact_beta": float(np.median([r["e_exact_beta"] for r in rs])),
             "e_exact_opt": float(np.median([r["e_exact_opt"] for r in rs])),
             "cross_abs_diff_median": float(np.median([abs(r["e_mix"] - r["e_exact_beta"]) for r in rs])),
             "cross_rel_diff_median_pct": 100 * float(np.median([(r["e_mix"] - r["e_exact_beta"]) / max(r["e_exact_beta"], 1e-9) for r in rs])),
             "corr_emix_exact": float(np.corrcoef([r["e_mix"] for r in rs], [r["e_exact_beta"] for r in rs])[0, 1])}
        legs = {}
        for lab in ("S0", "A0"):
            L = [w for w in W if w["label"] == lab and w["leg_c_ns"] is not None and w["leg_se_ns"] and w["leg_se_ns"] > 0]
            if len(L) < 10:
                continue
            c = np.array([w["leg_c_ns"] for w in L]); se = np.array([w["leg_se_ns"] for w in L]); b = np.array([w["slope_ns_per_C"] for w in L])
            per_ns = 1e6 / fk
            ok = np.abs(b) > 1e-3
            legs[lab] = {"n": len(L), "median_c_ns": float(np.median(c)), "median_abs_c_per": float(np.median(np.abs(c)) / per_ns),
                         "share_sig_pct": 100 * float(np.mean(np.abs(c / se) > 2)), "share_neg_pct": 100 * float(np.mean(c < 0)),
                         "median_equiv_dT_C": float(np.median(c[ok] / b[ok])), "iqr_equiv_dT_C": [float(np.percentile(c[ok] / b[ok], 25)), float(np.percentile(c[ok] / b[ok], 75))]}
        e["legs"] = legs
        o[fk] = e
    return o


def sens(rows):
    o = {}
    vs = [k for k in rows[0]["m"] if k != "base"]
    o["base_reproduces_max_abs_diff"] = float(max(abs(r["m"]["base"]["err"] - r["orig_err"]) for r in rows))
    for g, fs in [("band", BAND), ("40", (40,)), ("high", tuple(range(120, 261, 20)))] + [(str(f), (f,)) for f in BAND]:
        rs = [r for r in rows if r["f_kHz"] in fs]
        if not rs:
            continue
        b = np.array([r["m"]["base"]["err"] for r in rs]); bb = np.array([r["bss_best_err"] for r in rs])
        sp = np.array([r["split"] for r in rs]); up = np.isin(sp, UP)
        e = {"n": len(rs), "gain_vs_bss_base_pct": 100 * float(np.median((bb - b) / bb))}
        for v in vs:
            x = np.array([r["m"][v]["err"] for r in rs]); d = (b - x) / b
            lo, hi = A.boot_ci(d, B=2000)
            e[v] = {"change_pct": 100 * float(np.median(d)), "ci": [100 * lo, 100 * hi], "units_changed_gt1pct": 100 * float(np.mean(np.abs(d) > 0.01)),
                    "gain_vs_bss_pct": 100 * float(np.median((bb - x) / bb)), "change_up_pct": 100 * float(np.median(d[up])), "change_down_pct": 100 * float(np.median(d[~up])),
                    "gain_vs_bss_up_pct": 100 * float(np.median(((bb - x) / bb)[up])), "gain_vs_bss_down_pct": 100 * float(np.median(((bb - x) / bb)[~up]))}
        e["base_gain_up_pct"] = 100 * float(np.median(((bb - b) / bb)[up])); e["base_gain_down_pct"] = 100 * float(np.median(((bb - b) / bb)[~up]))
        o[g] = e
    return o


def main():
    out = {"diag": {}, "sens": {}}
    for s in ("main", "reserve", "dam_D16"):
        rows = load(f"e15_diag_{s}.jsonl")
        if rows:
            out["diag"][s] = diag(rows)
    out["sens_icpt"] = {}
    for s in ("main", "reserve", "dam_D16", "dam_D04", "dam_D12", "dam_D24"):
        rows = load(f"e15_sens_{s}.jsonl")
        if rows:
            out["sens"][s] = sens(rows)
        rows = load(f"e15b_sens_{s}.jsonl")
        if rows:
            out["sens_icpt"][s] = sens(rows)
    if os.path.exists(P("r1_tau_scale.json")):
        out["tau"] = json.load(open(P("r1_tau_scale.json")))
    json.dump(out, open(P("e15_eval.json"), "w"), indent=1)
    for s, o in out["diag"].items():
        print("DIAG", s)
        for fk, e in o.items():
            lg = {k: (round(v["median_c_ns"]), round(v["median_equiv_dT_C"], 2), round(v["share_sig_pct"]), round(v["share_neg_pct"])) for k, v in e["legs"].items()}
            print(f"  {fk:>3} bnd {e['boundary_pct']:.3f}% win {e['windows_with_boundary_pct']:.1f}% rms {e['rms_res_per_median']:.4f}/{e['rms_res_per_p95']:.3f} "
                  f">half {e['records_res_gt_half_pct']:.3f}% slipU {e['untracked_slip_pct']:.1f}% emix {e['e_mix']:.3f} ex {e['e_exact_beta']:.3f} opt {e['e_exact_opt']:.3f} "
                  f"r {e['corr_emix_exact']:.3f} legs {lg}")
    for s, o in list(out["sens"].items()) + [(k + " [15.1]", v) for k, v in out["sens_icpt"].items()]:
        print("SENS", s, "base dev", o["base_reproduces_max_abs_diff"])
        for g in ("band", "40", "high"):
            if g in o:
                e = o[g]
                print(f"  {g:>5} n {e['n']} base gain {e['gain_vs_bss_base_pct']:.1f} (up {e['base_gain_up_pct']:.1f} down {e['base_gain_down_pct']:.1f}) | " +
                      " ".join(f"{v}:{e[v]['change_pct']:+.1f}[{e[v]['gain_vs_bss_pct']:.1f}]" for v in e if isinstance(e[v], dict)))


if __name__ == "__main__":
    main()
