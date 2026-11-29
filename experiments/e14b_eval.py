#!/usr/bin/env python3
"""Verdict of amendment 14.2 on the three newly opened cycles (dam_D04, dam_D12, dam_D24), with the rules written before
they were opened: band B from the mode-mixing index of the training blocks; on B, H14a br_gp vs the strongest stretch
baseline, H14b vs the warping delay law (dtwl), H14c vs the windowed shift and stretch (sdws, 12 fixed paths); Holm over
the three sets per claim; criterion p_Holm < 0.05 and unit CI above zero; H14d growth-law coverage >= 0.90 in every block.
Outside B: descriptive, 12 fixed paths. Output: results/e14b_eval.json"""
import collections, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments import analyze as A

R = os.path.join(os.path.dirname(__file__), "..", "results"); P = lambda f: os.path.join(R, f)
NEW = ["dam_D04", "dam_D12", "dam_D24"]


def cmp(a, b, sp):
    d = (a - b) / a; lo, hi = A.boot_ci(d); clo, chi = A.boot_ci(d, clusters=sp)
    return {"n": int(len(d)), "median_pct": 100 * float(np.median(d)), "ci_units": [100 * lo, 100 * hi], "ci_splits": [100 * clo, 100 * chi],
            "p": float(wilcoxon(a, b).pvalue), "wins": int((d > 0).sum()), "median_base": float(np.median(a)), "median_ours": float(np.median(b)),
            "by_split": {s: 100 * float(np.median(d[sp == s])) for s in sorted(set(sp))},
            "by_freq": None}


def load(f):
    return [json.loads(l) for l in open(P(f))] if os.path.exists(P(f)) else []


def main():
    out = {}
    for name in NEW:
        if not os.path.exists(P(f"band_{name}.json")):
            continue
        band = json.load(open(P(f"band_{name}.json"))); B = band["band"]
        e2 = load(f"e2_rows_{name}.jsonl"); A.add_best_bss(e2)
        K = lambda r: (r["split"], r["f_kHz"], r["path"])
        E2 = {K(r): r for r in e2 if r["f_kHz"] in B}
        o = {"band": B, "median_index": band["median_index"], "n_units_band": len(E2), "claims": {}}
        rs = list(E2.values())
        if rs:
            sp = np.array([r["split"] for r in rs]); fk = np.array([r["f_kHz"] for r in rs])
            a = np.array([r["m"]["bss_best"]["err"] for r in rs]); b = np.array([r["m"]["br_gp"]["err"] for r in rs])
            c = cmp(a, b, sp); c["by_freq"] = {int(f): 100 * float(np.median(((a - b) / a)[fk == f])) for f in B}
            c["abs_by_freq"] = {int(f): [float(np.median(a[fk == f])), float(np.median(b[fk == f]))] for f in B}
            o["claims"]["H14a_vs_stretch"] = c
            blk = collections.defaultdict(list); blk_c = collections.defaultdict(list); hw = []; hwc = []
            for r in rs:
                iv = r["iv"]["br_gp"]; blk[r["split"]].append(np.mean(iv["law"]["cov_sig"])); blk_c[r["split"]].append(np.mean(iv["conf"]["cov_sig"]))
                hw.append(iv["law"]["hw_rel"]); hwc.append(iv["conf"]["hw_rel"])
            bl = {s: float(np.mean(v)) for s, v in blk.items()}; bc = {s: float(np.mean(v)) for s, v in blk_c.items()}
            o["claims"]["H14d_coverage"] = {"blocks_law": bl, "min_law": min(bl.values()), "min_conf": min(bc.values()), "max_conf": max(bc.values()),
                                            "hw_law": float(np.mean(hw)), "hw_conf": float(np.mean(hwc)), "met": bool(min(bl.values()) >= 0.90)}
        for meth, f in (("dtwl", f"e14_rows_{name}.jsonl"), ("sdws", f"e13_rows_{name}.jsonl")):
            nr = [r for r in load(f) if r["f_kHz"] in B and K(r) in E2 and meth in r["m"]]
            if not nr:
                continue
            sp = np.array([r["split"] for r in nr]); fk = np.array([r["f_kHz"] for r in nr])
            a = np.array([r["m"][meth]["err"] for r in nr]); b = np.array([E2[K(r)]["m"]["br_gp"]["err"] for r in nr])
            c = cmp(a, b, sp); c["by_freq"] = {int(f): 100 * float(np.median(((a - b) / a)[fk == f])) for f in B}
            o["claims"]["H14b_vs_dtwl" if meth == "dtwl" else "H14c_vs_sdws"] = c
            if meth == "dtwl":
                bb = np.array([E2[K(r)]["m"]["bss_best"]["err"] for r in nr]); o["dtwl_vs_stretch_pct"] = 100 * float(np.median((bb - a) / bb))
                lr = np.array([r["m"]["lsc"]["err"] for r in nr]); o["lsc"] = {"median_err": float(np.median(lr)), "ours_vs_lsc_pct": 100 * float(np.median((lr - b) / lr))}
        eo = load(f"e2_rows_out_{name}.jsonl"); A.add_best_bss(eo)
        if eo:
            o["outside"] = {}
            for f in sorted({r["f_kHz"] for r in eo}):
                r_ = [r for r in eo if r["f_kHz"] == f]; a = np.array([r["m"]["bss_best"]["err"] for r in r_]); b = np.array([r["m"]["br_gp"]["err"] for r in r_])
                o["outside"][int(f)] = {"n": len(r_), "median_pct": 100 * float(np.median((a - b) / a)), "median_base": float(np.median(a)), "median_ours": float(np.median(b))}
        out[name] = o
    for cl in ("H14a_vs_stretch", "H14b_vs_dtwl", "H14c_vs_sdws"):
        ss = [s for s in out if cl in out[s]["claims"]]
        for s, ph in zip(ss, A.holm([out[s]["claims"][cl]["p"] for s in ss])):
            c = out[s]["claims"][cl]; c["p_holm"] = float(ph); c["met"] = bool(ph < 0.05 and c["ci_units"][0] > 0)
    for s, o in out.items():
        print(s, "band", o["band"], {f: round(v, 2) for f, v in o["median_index"].items()})
        for cl, c in o["claims"].items():
            if "median_pct" in c:
                print("  %s: %.1f%% [%.1f, %.1f] splits [%.1f, %.1f] wins %d/%d p_holm=%.1e met=%s base %.3f ours %.3f by f %s" % (
                    cl, c["median_pct"], *c["ci_units"], *c["ci_splits"], c["wins"], c["n"], c.get("p_holm", np.nan), c.get("met"), c["median_base"], c["median_ours"],
                    {k: round(v, 1) for k, v in c["by_freq"].items()}))
            else:
                print("  %s: min law %.3f (conf %.3f-%.3f) hw %.2f / %.2f met=%s" % (cl, c["min_law"], c["min_conf"], c["max_conf"], c["hw_law"], c["hw_conf"], c["met"]))
        if "outside" in o:
            print("  outside", {f: round(v["median_pct"], 1) for f, v in o["outside"].items()})
        if "lsc" in o:
            print("  dtwl over stretch %.1f%%; lsc err %.2f, ours over lsc %.1f%%" % (o["dtwl_vs_stretch_pct"], o["lsc"]["median_err"], o["lsc"]["ours_vs_lsc_pct"]))
    json.dump(out, open(P("e14b_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
