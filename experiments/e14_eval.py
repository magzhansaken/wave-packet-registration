#!/usr/bin/env python3
"""Evaluation of amendment 14.1: registration (br_gp) against the location-specific correction (lsc) and the warping
delay law (dtwl), unit by unit, with the rows of E2 for br_gp and the strongest stretch baseline.
Output: results/e14_eval.json"""
import json, os, sys, collections
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments import analyze as A
from experiments.bands_eval import SETS, P

E14 = {"main": "e14_rows_main.jsonl", "reserve": "e14_rows_reserve.jsonl", "dam_D16": "e14_rows_dam.jsonl"}
BAND = (60, 80, 100)


def cmp(a, b, sp):
    """Gain of method b over method a: median of (a - b) / a."""
    d = (a - b) / a; lo, hi = A.boot_ci(d, B=4000); clo, chi = A.boot_ci(d, clusters=sp)
    return {"n": int(len(d)), "median_pct": 100 * float(np.median(d)), "ci_units": [100 * lo, 100 * hi], "ci_splits": [100 * clo, 100 * chi],
            "p": float(wilcoxon(a, b).pvalue), "wins": int((d > 0).sum()), "median_a": float(np.median(a)), "median_b": float(np.median(b)),
            "by_split": {s: 100 * float(np.median(d[sp == s])) for s in sorted(set(sp))},
            "loso": [100 * float(np.median(d[sp != s])) for s in sorted(set(sp))]}


def main():
    out = {}
    for name, f in SETS.items():
        if not os.path.exists(P(E14[name])):
            continue
        base = f(); A.add_best_bss([r for r in base if "bss_best" not in r["m"]])
        B = {(r["split"], r["f_kHz"], r["path"]): r for r in base}
        new = [json.loads(l) for l in open(P(E14[name]))]
        o = {"n_rows": len(new), "cfg": {}}
        for m in ("lsc", "dtwl"):
            rs = [r for r in new if m in r["m"] and (r["split"], r["f_kHz"], r["path"]) in B]
            if not rs:
                continue
            fk = np.array([r["f_kHz"] for r in rs]); sp = np.array([r["split"] for r in rs])
            e = {k: np.array([B[(r["split"], r["f_kHz"], r["path"])]["m"][k]["err"] for r in rs]) for k in ("br_gp", "bss_best")}
            e[m] = np.array([r["m"][m]["err"] for r in rs])
            o[m] = {"cpu_s_median": float(np.median([r["m"][m]["cpu_s"] for r in rs]))}
            for g, sel in [("band", np.isin(fk, BAND))] + [(str(x), fk == x) for x in sorted(set(fk))] + [("outside", ~np.isin(fk, BAND))]:
                if sel.sum() < 6:
                    continue
                o[m][g] = {"ours_vs": cmp(e[m][sel], e["br_gp"][sel], sp[sel]), "vs_bss_best": cmp(e["bss_best"][sel], e[m][sel], sp[sel])}
            c = collections.Counter(json.dumps(r["cfg"][m], sort_keys=True) for r in rs if r["path"] == rs[0]["path"])
            o["cfg"][m] = c.most_common(4)
        out[name] = o
    for m in ("lsc", "dtwl"):
        ss = [s for s in out if m in out[s] and "band" in out[s][m]]
        for s, ph in zip(ss, A.holm([out[s][m]["band"]["ours_vs"]["p"] for s in ss])):
            out[s][m]["band"]["ours_vs"]["p_holm"] = float(ph)
        for s in ss:
            for g in out[s][m]:
                if not isinstance(out[s][m][g], dict):
                    continue
                v = out[s][m][g]["ours_vs"]; w = out[s][m][g]["vs_bss_best"]
                print(s, m, g, "ours over it: %.1f [%.1f, %.1f] splits [%.1f, %.1f] wins %d/%d p=%.1e | err %s %.3f ours %.3f | it over stretch %.1f [%.1f, %.1f]" % (
                    v["median_pct"], *v["ci_units"], *v["ci_splits"], v["wins"], v["n"], v["p"], m, v["median_a"], v["median_b"], w["median_pct"], *w["ci_units"]))
            print("   by split", {k[:2]: round(x, 1) for k, x in out[s][m]["band"]["ours_vs"]["by_split"].items()}, "cfg", out[s]["cfg"][m][:2])
    json.dump(out, open(P("e14_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
