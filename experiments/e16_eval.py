#!/usr/bin/env python3
"""Summary of amendment 16 (intervals at record level, detection on crossing paths). Output: results/e16_eval.json"""
import collections, glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments import analyze as A

R = os.path.join(os.path.dirname(__file__), "..", "results")
BAND = (60, 80, 100)


def med_ci(x):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 3:
        return [float("nan")] * 3
    lo, hi = A.boot_ci(x, B=2000); return [float(np.median(x)), float(lo), float(hi)]


def main():
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(R, "e16_rows_*.jsonl"))) for l in open(f)]
    seen = {}; [seen.setdefault((r["split"], r["f_kHz"], r["path"]), r) for r in rows]; rows = list(seen.values())
    out = {"n_rows": len(rows), "intervals": {}, "detection": {}}
    # ---------------- intervals: blocks = splits, averaged over paths and frequencies
    for grp, fs in (("all", None), ("band", BAND)):
        rs = [r for r in rows if fs is None or r["f_kHz"] in fs]
        o = {}
        for lab in ("point_conf", "point_law", "sim_conf", "sim_law"):
            blk = collections.defaultdict(list); blkr = collections.defaultdict(list)
            for r in rs:
                blk[r["split"]].append(r["iv"][lab]["cov_pointwise"]); blkr[r["split"]].append(r["iv"][lab]["cov_record"])
            o[lab] = {"pointwise_min_block": float(min(np.mean(v) for v in blk.values())), "pointwise_mean": float(np.mean([x for v in blk.values() for x in v])),
                      "record_mean": float(np.mean([x for v in blkr.values() for x in v])), "record_min_block": float(min(np.mean(v) for v in blkr.values())),
                      "record_max_block": float(max(np.mean(v) for v in blkr.values())),
                      "hw_rel_mean": float(np.mean([r["iv"][lab]["hw_rel"] for r in rs]))}
        o["iat_samples_median"] = float(np.median([r["iv"]["iat_samples"] for r in rs]))
        o["n_eff_per_record_median"] = float(np.median([r["iv"]["m"] / r["iv"]["iat_samples"] for r in rs]))
        o["n_val_median"] = float(np.median([r["iv"]["n_val"] for r in rs]))
        o["guarantee_bound_median"] = float(np.median([0.95 * r["iv"]["n_val"] / (r["iv"]["n_val"] + 1) for r in rs]))
        o["q_point_median"] = float(np.median([r["iv"]["qz"] for r in rs])); o["q_sim_median"] = float(np.median([r["iv"]["q_sim"] for r in rs]))
        out["intervals"][grp] = o
    # ---------------- detection
    units = []
    for r in rows:
        for k, e in r["det"].items():
            units.append({"split": r["split"], "f": r["f_kHz"], "path": r["path"], "pair": r["pair"], "dam": k, "near": e["near"],
                          "fixed": "fixed" in r["tags"], "dist": e["dist_mm"], **{f"{m}_{s}": e[m].get("auc_" + s, np.nan) for m in ("br_gp", "bss_best", "oracle")
                                                                                     for s in ("whole", "local", "band_law", "band_conf")},
                          "hw_over_change_law": e["br_gp"].get("band_law_hw_over_change", np.nan), "hw_over_change_conf": e["br_gp"].get("band_conf_hw_over_change", np.nan)})
    def summ(us):
        o = {"n": len(us)}
        for m in ("br_gp", "bss_best", "oracle"):
            for s in ("whole", "local"):
                o[f"{m}_{s}"] = med_ci([u[f"{m}_{s}"] for u in us])
        for s in ("band_law", "band_conf"):
            o[f"br_gp_{s}"] = med_ci([u[f"br_gp_{s}"] for u in us])
        a = np.array([u["br_gp_local"] for u in us]); b = np.array([u["bss_best_local"] for u in us]); ok = np.isfinite(a) & np.isfinite(b)
        o["d_local_br_minus_bss"] = med_ci(a[ok] - b[ok]); o["p_local_br_vs_bss"] = float(wilcoxon(a[ok], b[ok]).pvalue) if ok.sum() > 5 else None
        o["hw_over_change_law"] = float(np.nanmedian([u["hw_over_change_law"] for u in us])); o["hw_over_change_conf"] = float(np.nanmedian([u["hw_over_change_conf"] for u in us]))
        o["share_oracle_local_ge_080"] = float(np.nanmean([u["oracle_local"] >= 0.8 for u in us]))
        return o
    det = {}
    for k in ("D04", "D12", "D16", "D24"):
        for g, sel in (("crossing", lambda u: u["near"]), ("fixed", lambda u: u["fixed"])):
            for fg, fs in (("all", None), ("band", BAND)):
                us = [u for u in units if u["dam"] == k and sel(u) and (fs is None or u["f"] in fs)]
                if us:
                    det[f"{k}/{g}/{fg}"] = summ(us)
    for g in ("crossing", "fixed"):
        for fg, fs in (("all", None), ("band", BAND)):
            us = [u for u in units if (u["near"] if g == "crossing" else u["fixed"]) and (fs is None or u["f"] in fs)]
            det[f"pooled/{g}/{fg}"] = summ(us)
    # per crossing path, median over splits and frequencies (which path/damage pairs are detectable at all)
    pp = collections.defaultdict(list)
    for u in units:
        if u["near"]:
            pp[(u["dam"], u["pair"], round(u["dist"]))].append(u)
    det["per_crossing_path"] = {f"{k[0]} {k[1]} ({k[2]} mm)": {m: float(np.nanmedian([u[f"{m}_local"] for u in v])) for m in ("br_gp", "bss_best", "oracle")} for k, v in sorted(pp.items())}
    # by frequency, crossing paths
    det["crossing_by_freq"] = {f: {m: float(np.nanmedian([u[f"{m}_local"] for u in units if u["near"] and u["f"] == f])) for m in ("br_gp", "bss_best", "oracle")}
                               for f in sorted({u["f"] for u in units})}
    out["detection"] = det
    json.dump(out, open(os.path.join(R, "e16_eval.json"), "w"), indent=1)
    for g, o in out["intervals"].items():
        print("IV", g, {lab: (round(o[lab]["pointwise_min_block"], 3), round(o[lab]["record_mean"], 3), round(o[lab]["record_min_block"], 3), round(o[lab]["hw_rel_mean"], 2)) for lab in ("point_conf", "point_law", "sim_conf", "sim_law")},
              "iat", round(o["iat_samples_median"], 1), "n_eff", round(o["n_eff_per_record_median"]), "n_val", o["n_val_median"], "bound", round(o["guarantee_bound_median"], 3), "q", round(o["q_point_median"], 2), round(o["q_sim_median"], 2))
    for k, o in det.items():
        if k.startswith("per") or k.startswith("crossing_by"):
            continue
        print(k, o["n"], {m: round(o[m][0], 2) for m in o if isinstance(o[m], list) and m != "d_local_br_minus_bss"}, "d", [round(x, 3) for x in o["d_local_br_minus_bss"]], "p", o["p_local_br_vs_bss"] and float("%.2g" % o["p_local_br_vs_bss"]), "oracle>=.8", round(o["share_oracle_local_ge_080"], 2), "hw/change", round(o["hw_over_change_law"], 2), round(o["hw_over_change_conf"], 2))
    for k, v in det["per_crossing_path"].items():
        print("  ", k, {m: round(x, 2) for m, x in v.items()})
    print("by freq", {f: {m: round(x, 2) for m, x in v.items()} for f, v in det["crossing_by_freq"].items()})


if __name__ == "__main__":
    main()
