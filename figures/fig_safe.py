#!/usr/bin/env python3
"""Figure (revision 1): plate model (FSDT) against the three-dimensional SAFE dispersion curves. (a) relative difference of the group
speeds of S0 and A0 over directions; (b) mean absolute error of the predicted arrivals against the measured picks; (c) gain of
the registration over the strongest stretch with FSDT and SAFE windows, three sets. Data: results/e17_safe.json,
results/e17_eval.json."""
import json, os
from style import plt, C, W_FULL, panel

R = os.path.join(os.path.dirname(__file__), "..", "results")
S = json.load(open(os.path.join(R, "e17_safe.json"))); E = json.load(open(os.path.join(R, "e17_eval.json")))
F = list(range(40, 261, 20))
fig, ax = plt.subplots(1, 3, figsize=(W_FULL, W_FULL * 0.46), gridspec_kw={"width_ratios": [1, 1, 1.12]})

a = ax[0]
for m, mk, col in (("S0", "o", C["third"]), ("A0", "s", C["ink2"])):
    a.plot(F, [-100 * S["curves"][str(f)][m]["rel_diff_median"] for f in F], "-" + mk, color=col, ms=2.8, lw=1.0, label=f"{m} med.")
    a.plot(F, [100 * S["curves"][str(f)][m]["rel_diff_maxabs"] for f in F], ":" + mk, color=col, ms=2.8, lw=1.0, mfc="white", label=f"{m} max")
a.axhline(0, color=C["ink2"], lw=0.6)
a.set_xlabel("Frequency (kHz)"); a.set_ylabel("$c_g$: SAFE − plate model (%)"); a.set_ylim(-5.5, 8.5)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=7, ncol=2, columnspacing=0.8, handlelength=1.8, frameon=False); panel(a, "(a)")

b = ax[1]
for m, mk in (("S0", "o"), ("A0", "s")):
    ff = [f for f in F if S["measured"][str(f)][m]["fsdt"]["n"]]
    b.plot(ff, [S["measured"][str(f)][m]["fsdt"]["mae_rel_pct"] for f in ff], "-" + mk, color=C["base"], ms=2.8, lw=1.0)
    b.plot(ff, [S["measured"][str(f)][m]["safe"]["mae_rel_pct"] for f in ff], "--" + mk, color=C["ours"], ms=2.8, lw=1.0, mfc="white")
b.text(145, 8.9, "S0", fontsize=7.5, color=C["ink2"]); b.text(108, 3.3, "A0", ha="right", fontsize=7.5, color=C["ink2"])
b.set_xlabel("Frequency (kHz)"); b.set_ylabel("Arrival MAE vs. picks (%)"); b.set_ylim(0, 12.5)
from matplotlib.lines import Line2D
b.legend([Line2D([], [], color=C["base"], lw=1.0), Line2D([], [], color=C["ours"], lw=1.0, ls="--")], ["plate model", "SAFE"], loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=7, ncol=1, handlelength=1.8, frameon=False); panel(b, "(b)")

c = ax[2]; sets = [("main", "main"), ("reserve", "reserve"), ("dam_D16", "D16")]; x = range(len(sets))
fs = [E["E17b"][s]["by_freq"]["band"]["gain_fsdt"] for s, _ in sets]; sf = [E["E17b"][s]["by_freq"]["band"]["gain_safe"] for s, _ in sets]
ci = [E["E17b"][s]["by_freq"]["band"]["ci_safe"] for s, _ in sets]
c.bar([i - 0.19 for i in x], fs, 0.36, color=C["base"], label="plate-model windows")
c.bar([i + 0.19 for i in x], sf, 0.36, color=C["ours"], label="SAFE windows",
      yerr=[[v - l for v, (l, h) in zip(sf, ci)], [h - v for v, (l, h) in zip(sf, ci)]], error_kw=dict(lw=0.7, capsize=2, ecolor=C["ink2"]))
c.set_xticks(list(x)); c.set_xticklabels([n for _, n in sets], fontsize=7); c.set_ylabel("Gain in 60–100 kHz (%)"); c.set_ylim(0, 27)
c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7, ncol=1, handlelength=1.2, frameon=False); panel(c, "(c)")
fig.tight_layout(w_pad=1.6)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(os.path.dirname(__file__), f"fig_safe.{ext}"), dpi=600 if ext == "png" else None)
print("ok")
