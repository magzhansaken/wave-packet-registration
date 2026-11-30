#!/usr/bin/env python3
"""LaTeX macros for the numbers added in revision 1, written from the result files only (no number by hand).
Output: paper/numbers_r1.tex (input after numbers.tex)."""
import json, os
FW = {60: "sixty", 80: "eighty", 100: "hundred"}   # LaTeX command names cannot contain digits
R = os.path.join(os.path.dirname(__file__), "..", "results")
J = lambda f: json.load(open(os.path.join(R, f)))
OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "numbers_r1.tex")
L = []


def m(name, v, nd=1):
    if isinstance(v, (int,)) and not isinstance(v, bool):
        s = f"{v:,}".replace(",", "{,}")
    elif isinstance(v, float):
        s = f"{v:.{nd}f}"
    else:
        s = str(v)
    s = s.replace("-", "$-$") if s.startswith("-") else s
    L.append(f"\\newcommand{{\\{name}}}{{{s}}}")


def ci(name, a, nd=1):
    f = lambda x: (f"{x:.{nd}f}").replace("-", "$-$")
    L.append(f"\\newcommand{{\\{name}}}{{{f(a[0])} to {f(a[1])}}}")


SET = {"main": "Main", "reserve": "Res", "dam_D16": "Dam", "dam_D04": "Dfour", "dam_D12": "Dtwelve", "dam_D24": "Dtwfour"}

# --- E14: further baselines on the three original sets
e = J("e14_eval.json")
for s, k in (("main", "Main"), ("reserve", "Res"), ("dam_D16", "Dam")):
    for meth, mk in (("lsc", "Lsc"), ("dtwl", "Dtw")):
        b = e[s][meth]["band"]
        m(f"Num{mk}{k}", b["ours_vs"]["median_pct"]); ci(f"Num{mk}{k}Ci", b["ours_vs"]["ci_units"]); ci(f"Num{mk}{k}Cc", b["ours_vs"]["ci_splits"])
        m(f"Num{mk}{k}Nb", f"{b['ours_vs']['wins']}/{b['ours_vs']['n']:,}".replace(",", "{,}"))
        m(f"Num{mk}{k}Err", b["ours_vs"]["median_a"], 2); m(f"Num{mk}{k}VsBss", b["vs_bss_best"]["median_pct"])
        m(f"Num{mk}{k}P", "%.1e" % b["ours_vs"]["p_holm"])
        for f_ in ("60", "80", "100"):
            if f_ in e[s][meth]:
                m(f"Num{mk}{k}F{FW[int(f_)]}", e[s][meth][f_]["ours_vs"]["median_pct"])
    o = e["outside_12paths"][s]
    for g, gk in (("40", "Forty"), ("120_260", "High")):
        for meth, mk in (("dtwl", "Dtw"), ("lsc", "Lsc")):
            m(f"Num{mk}{k}Out{gk}", o[g][meth]["ours_over_pct"]); m(f"Num{mk}{k}Out{gk}VsBss", o[g][meth]["over_stretch_pct"])
m("NumDtwCpu", e["main"]["dtwl"]["cpu_s_median"], 2); m("NumLscCpu", e["main"]["lsc"]["cpu_s_median"], 2)

# --- robustness of the main result (rows only)
r = J("r1_rows_eval.json")
for s, k in (("main", "Main"), ("reserve", "Res"), ("dam_D16", "Dam")):
    b = r[s]["band"]["mix_60_100"]
    m(f"NumUp{k}", b["up"][0]); m(f"NumDown{k}", b["down"][0])
    v = list(b["by_split"].values()); m(f"NumSplitMin{k}", min(v)); m(f"NumSplitMax{k}", max(v))
    v = list(b["leave_one_split_out"].values()); m(f"NumLosoMin{k}", min(v)); m(f"NumLosoMax{k}", max(v))
    lv = b["levels"]
    m(f"NumPathMed{k}", lv["path"]["median_pct"]); m(f"NumPathPos{k}", lv["path"]["n_pos"])
    m(f"NumTaskPos{k}", lv["task"]["n_pos"]); ci(f"NumTwoWay{k}", b["ci_two_way_split_path_pct"])
    for g, gk in (("low_40", "Forty"), ("high_120_260", "High")):
        m(f"NumUp{gk}{k}", r[s]["band"][g]["up"][0]); m(f"NumDown{gk}{k}", r[s]["band"][g]["down"][0])
    for g, gk in (("low_40", "Forty"), ("mix_60_100", "Band"), ("high_120_260", "High"), ("60", "Sixty"), ("80", "Eighty"), ("100", "Hundred")):
        a = r[s]["abs"][g]; m(f"NumAbsBss{gk}{k}", a["median_err_bss_best"], 2); m(f"NumAbsOurs{gk}{k}", a["median_err_br_gp"], 2)
lk = r["leak"]
m("NumLeakBefore", lk["before"]["br_gp"]["median"], 4); m("NumLeakAfter", lk["after"]["br_gp"]["median"], 4)

# --- amendment 14.2: three cycles opened after the review
if os.path.exists(os.path.join(R, "e14b_eval.json")):
    n = J("e14b_eval.json")
    for s, k in (("dam_D04", "Dfour"), ("dam_D12", "Dtwelve"), ("dam_D24", "Dtwfour")):
        if s not in n:
            continue
        c = n[s]["claims"]; mi = n[s]["median_index"]
        m(f"NumIdxBandMin{k}", min(mi[f] for f in ("60", "80", "100")), 2); m(f"NumIdxOutMax{k}", max(v for f, v in mi.items() if f not in ("60", "80", "100")), 2)
        for cl, ck in (("H14a_vs_stretch", "Bss"), ("H14b_vs_dtwl", "Dtw"), ("H14c_vs_sdws", "Sw")):
            if cl in c:
                m(f"NumNew{ck}{k}", c[cl]["median_pct"]); ci(f"NumNew{ck}{k}Ci", c[cl]["ci_units"]); ci(f"NumNew{ck}{k}Cc", c[cl]["ci_splits"])
                m(f"NumNew{ck}{k}Nb", f"{c[cl]['wins']}/{c[cl]['n']:,}".replace(",", "{,}")); m(f"NumNew{ck}{k}P", "%.1e" % c[cl].get("p_holm", float("nan")))
                for f_, v in c[cl]["by_freq"].items():
                    m(f"NumNew{ck}{k}F{FW[int(f_)]}", v)
        a = c["H14a_vs_stretch"]
        m(f"NumNewErrBss{k}", a["median_base"], 2); m(f"NumNewErrOurs{k}", a["median_ours"], 2)
        d = c["H14d_coverage"]; m(f"NumNewCov{k}", d["min_law"], 3); m(f"NumNewCovConf{k}", d["min_conf"], 3)
        m(f"NumNewHw{k}", d["hw_law"], 2); m(f"NumNewHwConf{k}", d["hw_conf"], 2)
        if "dtwl_vs_stretch_pct" in n[s]:
            m(f"NumNewDtwVsBss{k}", n[s]["dtwl_vs_stretch_pct"])
    for s in ("dam_D04", "dam_D12", "dam_D24"):
        ck = json.load(open(os.path.join(R, f"data_checks_{s}.json")))
        m(f"NumHours{SET[s]}", ck["hours"])

for s, k in (("main half", "Main"), ("reserve half", "Res"), ("dam_D16 (held out)", "Dam")):
    m(f"NumHours{k}", J("fig2_data.json")[s]["hours"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("% generated by experiments/make_numbers_r1.py - do not edit by hand\n" + "\n".join(L) + "\n")
print(len(L), "macros ->", OUT)
