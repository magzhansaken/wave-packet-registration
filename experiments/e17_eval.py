#!/usr/bin/env python3
"""Summary of amendment 17: SAFE windows (E17b), f-VAE in its authors' setting (E17c), MF-B-NO on more paths and with a
doubled budget (E17d). Gains: median over units of (e_bss_best - e) / e_bss_best. Output: results/e17_eval.json"""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

R = os.path.join(os.path.dirname(__file__), "..", "results"); P = lambda f: os.path.join(R, f)
FREQS = list(range(40, 261, 20)); BAND = (60, 80, 100)
rng = np.random.default_rng(0)


def load(f):
    return [json.loads(l) for l in open(P(f))] if os.path.exists(P(f)) else []


def gain(e, b):
    e, b = np.asarray(e, float), np.asarray(b, float); return 100 * float(np.median((b - e) / b))


def boot(e, b, n=2000):
    e, b = np.asarray(e, float), np.asarray(b, float); g = (b - e) / b; i = rng.integers(0, len(g), (n, len(g)))
    return [100 * float(np.percentile(np.median(g[i], 1), q)) for q in (2.5, 97.5)]


def wil(x, y):
    d = np.asarray(x) - np.asarray(y)
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def safe_rows(rows):
    o = {}
    for fk in FREQS + ["band"]:
        rs = [r for r in rows if (r["f_kHz"] in BAND if fk == "band" else r["f_kHz"] == fk)]
        if not rs:
            continue
        b = [r["err_bss_best"] for r in rs]; ef = [r["err_fsdt"] for r in rs]; es = [r["m"]["safe"] for r in rs]; eo = [r["m"]["one_label"] for r in rs]
        o[str(fk)] = {"n": len(rs), "gain_fsdt": gain(ef, b), "gain_safe": gain(es, b), "gain_one_label": gain(eo, b),
                      "ci_safe": boot(es, b), "median_rel_change_safe_vs_fsdt_pct": 100 * float(np.median((np.array(es) - ef) / np.array(ef))),
                      "share_units_safe_better_pct": 100 * float(np.mean(np.array(es) < np.array(ef))), "p_safe_vs_fsdt": wil(es, ef),
                      "max_arrival_diff_us": float(np.max([r["max_arrival_diff_us"] for r in rs])),
                      "median_max_arrival_diff_us": float(np.median([r["max_arrival_diff_us"] for r in rs]))}
    s = sorted({(r["split"], r["s"], round(r["s_safe"], 4)) for r in rows})
    return {"by_freq": o, "s_by_split": s}


def mfbno(rows):
    o = {}
    for fk in BAND + ("band",):
        rs = [r for r in rows if (r["f_kHz"] in BAND if fk == "band" else r["f_kHz"] == fk)]
        if not rs:
            continue
        m = np.array([r["err_mfbno"] for r in rs]); g = np.array([r["err_br_gp"] for r in rs]); b = np.array([r["err_bss_best"] for r in rs])
        o[str(fk)] = {"n": len(rs), "gain_mfbno": gain(m, b), "gain_ours": gain(g, b), "ci_mfbno": boot(m, b), "ci_ours": boot(g, b),
                      "ours_vs_mfbno_pct": 100 * float(np.median((m - g) / m)), "share_ours_better_pct": 100 * float(np.mean(g < m)),
                      "p_ours_vs_mfbno": wil(g, m), "median_best_step": float(np.median([r["best_steps"] for r in rs])),
                      "share_best_at_last_pct": 100 * float(np.mean([r["best_steps"] == r["steps"] for r in rs])), "median_sec": float(np.median([r["sec"] for r in rs]))}
    return o


def fvae2():
    o = {}
    if os.path.exists(P("e17_fvae2_A.json")):
        Aj = json.load(open(P("e17_fvae2_A.json"))); a = {}
        for sc in ("inside", "at_25", "at_55"):
            ms = sorted({m for v in Aj.values() for m, x in v[sc].items() if isinstance(x, list) and m != "vae_forced_gammas"})
            a[sc] = {m: {"median_rel": float(np.median([v[sc][m][0] for v in Aj.values()])),
                         "median_nrmse_pct": (float(np.median([v[sc][m][1] for v in Aj.values()])) if Aj[next(iter(Aj))][sc][m][1] is not None else None)} for m in ms}
        a["units"] = len(Aj); a["gammas"] = {k: v["inside"]["vae_forced_gammas"] for k, v in Aj.items()}
        o["A"] = a
    for st in ("main", "dam_D16"):
        rs = load(f"e17_fvae2_B_{st}.jsonl")
        if not rs:
            continue
        g = np.array([r["err_br_gp"] for r in rs]); e = {"n": len(rs)}
        for k in ("err_fvae", "err_forced", "err_fvae_collapsed", "err_copy", "err_br_gp", "err_bss_best"):
            v = np.array([r[k] for r in rs], float); e[k] = {"median": float(np.median(v)), "mean": float(np.mean(v))}
            if k in ("err_fvae", "err_forced", "err_copy"):
                e[k].update(ours_vs_pct=100 * float(np.median((v - g) / v)), ci=boot(g, v), ours_better=int(np.sum(g < v)), p=wil(g, v))
        e["fvae_vs_copy_better"] = int(np.sum(np.array([r["err_fvae"] for r in rs]) < np.array([r["err_copy"] for r in rs])))
        e["sd_seeds_median"] = float(np.median([np.std(r["err_fvae_seeds"]) for r in rs]))
        e["gammas"] = {str(x): int(sum(r["gamma"] == x for r in rs)) for x in (0.1, 1.0, 10.0)}
        o["B_" + st] = e
    return o


def main():
    out = {"E17a": json.load(open(P("e17_safe.json"))) if os.path.exists(P("e17_safe.json")) else None}
    out["E17b"] = {s: safe_rows(load(f"e17_rows_{s}.jsonl")) for s in ("main", "reserve", "dam_D16") if load(f"e17_rows_{s}.jsonl")}
    if os.path.exists(P("e17_fvae.json")):
        F = json.load(open(P("e17_fvae.json"))); out["E17c"] = {"A": F["A"], "B_summary": F["B_summary"]}
    out["E17c2"] = fvae2()
    out["E17d"] = {k: mfbno(load(f)) for k, f in (("paths_main", "e17_mfbno_paths_main.jsonl"), ("paths_dam", "e17_mfbno_paths_dam.jsonl"),
                                                   ("budget_main", "e17_mfbno_budget_main.jsonl")) if load(f)}
    json.dump(out, open(P("e17_eval.json"), "w"), indent=1, default=float)
    for s, v in out["E17b"].items():
        print(s, "s per split", v["s_by_split"])
        for fk, e in v["by_freq"].items():
            print(f"  {fk:>5} n {e['n']:4d} fsdt {e['gain_fsdt']:6.1f} safe {e['gain_safe']:6.1f} {[round(x, 1) for x in e['ci_safe']]} one {e['gain_one_label']:6.1f} "
                  f"chg {e['median_rel_change_safe_vs_fsdt_pct']:+5.2f}% better {e['share_units_safe_better_pct']:4.0f}% p {e['p_safe_vs_fsdt']:.3g} maxdt {e['max_arrival_diff_us']:.1f}")
    print(json.dumps(out["E17c2"], indent=0, default=float)[:3000])
    for k, v in out["E17d"].items():
        for fk, e in v.items():
            print(k, fk, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in e.items()})


if __name__ == "__main__":
    main()
