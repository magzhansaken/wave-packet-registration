#!/usr/bin/env python3
"""Revision 1, analyses that need only the per-unit rows of the original runs (no raw data, no new fit).
(a) absolute median errors of both methods by band and frequency;                         [R1 minor 1]
(b) gain in the band by direction of extrapolation, by split, and leave-one-split-out;    [R1.7]
(c) dependence between units: gain re-aggregated at the level of paths, of tasks (split x frequency) and of splits,
    with tests and intervals at each level;                                               [R2.9]
(d) main half, six first frequencies: summary before and after the correction of the validation leak. [R2.17]
Output: results/r1_rows_eval.json"""
import collections, json, os, sys
import numpy as np
from scipy.stats import wilcoxon, binomtest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments import analyze as A
from experiments.dam_evaluate import BANDS, ALL, rel
from experiments.bands_eval import SETS, P

UP = ("S1_le30_ge35", "S2_le35_ge40", "S3_le40_ge45")


def med_ci(d, cl=None):
    lo, hi = A.boot_ci(d, clusters=cl, B=4000)
    return [100 * float(np.median(d)), 100 * lo, 100 * hi]


def agg(rows, key):
    G = collections.defaultdict(list)
    for r in rows:
        a, b = r["m"]["bss_best"]["err"], r["m"]["br_gp"]["err"]
        G[tuple(r[k] for k in key)].append((a - b) / a)
    return np.array([np.median(v) for v in G.values()])


def level(d):
    """Median gain, bootstrap CI, Wilcoxon and sign test for gains aggregated at one level."""
    lo, hi = A.boot_ci(d, B=4000) if len(d) > 6 else (float(d.min()), float(d.max()))
    return {"n": int(len(d)), "median_pct": 100 * float(np.median(d)), "ci_pct": [100 * lo, 100 * hi],
            "ci_kind": "bootstrap" if len(d) > 6 else "range",
            "n_pos": int((d > 0).sum()), "p_wilcoxon": float(wilcoxon(d).pvalue) if len(d) > 5 else None,
            "p_sign": float(binomtest(int((d > 0).sum()), len(d), 0.5).pvalue)}


def main():
    out = {}
    for name, f in SETS.items():
        rows = f(); A.add_best_bss([r for r in rows if "bss_best" not in r["m"]])
        rows = [r for r in rows if "bss_best" in r["m"] and "br_gp" in r["m"]]
        o = {"abs": {}, "band": {}}
        for g, fs in list(BANDS.items()) + [(str(fk), [fk]) for fk in ALL]:
            rs = [r for r in rows if r["f_kHz"] in fs]; a, b, d = rel(rs, "br_gp")
            o["abs"][g] = {"n": len(rs), "median_err_bss_best": float(np.median(a)), "median_err_br_gp": float(np.median(b)),
                           "iqr_bss_best": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
                           "iqr_br_gp": [float(np.percentile(b, 25)), float(np.percentile(b, 75))],
                           "median_abs_diff": float(np.median(a - b)), "median_rel_pct": 100 * float(np.median(d))}
        for g, fs in BANDS.items():
            rs = [r for r in rows if r["f_kHz"] in fs]; _, _, d = rel(rs, "br_gp"); sp = np.array([r["split"] for r in rs])
            up = np.isin(sp, UP)
            e = {"all": med_ci(d), "up": med_ci(d[up]), "down": med_ci(d[~up]),
                 "by_split": {s: 100 * float(np.median(d[sp == s])) for s in sorted(set(sp))},
                 "leave_one_split_out": {s: 100 * float(np.median(d[sp != s])) for s in sorted(set(sp))},
                 "p_up": float(wilcoxon(d[up]).pvalue), "p_down": float(wilcoxon(d[~up]).pvalue),
                 "levels": {"unit": level(d), "path": level(agg(rs, ("path",))), "task": level(agg(rs, ("split", "f_kHz"))),
                            "split": level(agg(rs, ("split",))), "path_x_dir": level(agg(rs, ("path", "side")))}}
            # two-way cluster bootstrap: resample splits and paths together
            pa = np.array([r["path"] for r in rs]); us, up_ = sorted(set(sp)), sorted(set(pa)); bs = []
            idx = {(s, p): np.where((sp == s) & (pa == p))[0] for s in us for p in up_}
            for _ in range(1000):
                ss = A.RNG.choice(us, len(us)); pp = A.RNG.choice(up_, len(up_))
                bs.append(np.median(np.concatenate([d[idx[(s, p)]] for s in ss for p in pp])))
            e["ci_two_way_split_path_pct"] = [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
            o["band"][g] = e
        out[name] = o
        b = o["band"]["mix_60_100"]
        print(name, "band", [round(x, 1) for x in b["all"]], "up", [round(x, 1) for x in b["up"]], "down", [round(x, 1) for x in b["down"]])
        print("  split", {k[:2]: round(v, 1) for k, v in b["by_split"].items()}, "LOSO", {k[:2]: round(v, 1) for k, v in b["leave_one_split_out"].items()})
        print("  levels", {k: (v["n"], round(v["median_pct"], 1), [round(x, 1) for x in v["ci_pct"]], v["n_pos"], v["p_wilcoxon"] and float("%.1e" % v["p_wilcoxon"]), float("%.2g" % v["p_sign"])) for k, v in b["levels"].items()})
        print("  two-way", [round(x, 1) for x in b["ci_two_way_split_path_pct"]])
        for g in ("low_40", "high_120_260"):
            bb = o["band"][g]; print("  ", g, "up", [round(x, 1) for x in bb["up"]], "down", [round(x, 1) for x in bb["down"]], "split", {k[:2]: round(v, 1) for k, v in bb["by_split"].items()})
    # (d) validation leak: main half, six first frequencies, before (v1 summary) and after
    v1 = json.load(open(P("e2_stats_main_v1.json")))["D1"]
    rows = A.load(P("e2_rows.jsonl"), [P("e2_rows_bss_tr.jsonl"), P("e2_rows_brgp_fix.jsonl")])
    now = {m: {"mean": float(np.mean([r["m"][m]["err"] for r in rows])), "median": float(np.median([r["m"][m]["err"] for r in rows]))}
           for m in ("br_gp", "bss", "bss_gp", "br")}
    out["leak"] = {"n_units": len(rows), "before": {m: {k: v1["summary"][m][k] for k in ("mean", "median")} for m in now}, "after": now,
                   "before_ours_vs": {b: {k: v1["ours_vs"][b].get(k) for k in ("median_rel_gain", "ci95", "wins", "p_holm")} for b in v1["ours_vs"]}}
    print("leak before", {m: (round(v["mean"], 4), round(v["median"], 4)) for m, v in out["leak"]["before"].items()})
    print("leak after ", {m: (round(v["mean"], 4), round(v["median"], 4)) for m, v in now.items()})
    print("before ours_vs", {b: (round(100 * v["median_rel_gain"], 1), v["wins"]) for b, v in out["leak"]["before_ours_vs"].items() if v["median_rel_gain"] is not None})
    json.dump(out, open(P("r1_rows_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
