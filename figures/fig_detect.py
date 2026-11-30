#!/usr/bin/env python3
"""Figure (revision 1): damage detection on the paths that cross the damage, and coverage at sample and record level.
Data: results/e16_eval.json."""
import json, os
import numpy as np
from style import plt, C, W_FULL, panel

R = os.path.join(os.path.dirname(__file__), "..", "results")
E = json.load(open(os.path.join(R, "e16_eval.json")))
fig, ax = plt.subplots(1, 2, figsize=(W_FULL, W_FULL * 0.40), gridspec_kw={"width_ratios": [1.25, 1]})

a = ax[0]; d = E["detection"]["crossing_by_freq"]; F = sorted(int(f) for f in d)
for m, col, mk, lab in (("oracle", C["muted"], "D", "measured baseline, nearest T"), ("bss_best", C["base"], "s", "strongest stretch"), ("br_gp", C["ours"], "o", "registration")):
    a.plot(F, [d[str(f)][m] for f in F], "-" + mk, color=col, ms=3.2, label=lab)
a.axhline(0.5, color=C["ink2"], lw=0.6); a.axvspan(60, 100, color=C["muted"], alpha=0.12, lw=0)
a.set_xlabel("Frequency (kHz)"); a.set_ylabel("Median AUC, local index"); a.set_ylim(0.35, 0.95)
a.legend(loc="upper right", fontsize=6.3); panel(a, "a")

b = ax[1]; iv = E["intervals"]["all"]
labs = [("point_conf", "point\nplain"), ("point_law", "point\ngrowth"), ("sim_conf", "simult.\nplain"), ("sim_law", "simult.\ngrowth")]
x = np.arange(len(labs)); w = 0.36
b.bar(x - w / 2 - 0.01, [iv[k]["pointwise_mean"] for k, _ in labs], w, color=C["ours"], label="share of samples")
b.bar(x + w / 2 + 0.01, [iv[k]["record_mean"] for k, _ in labs], w, color=C["base"], label="share of whole records")
for xi, (k, _) in zip(x, labs):
    b.text(xi, 1.03, f"{iv[k]['hw_rel_mean']:.2f}", ha="center", fontsize=6.3, color=C["ink2"])
b.text(-0.5, 1.13, "half-width / RMS:", ha="left", fontsize=6.3, color=C["ink2"])
b.axhline(0.95, color=C["ink2"], lw=0.6, ls="--")
b.set_xticks(x); b.set_xticklabels([l for _, l in labs], fontsize=6.3); b.set_ylim(0, 1.42); b.set_ylabel("Coverage")
b.legend(loc="upper center", fontsize=6.0, ncol=2, frameon=False, columnspacing=0.8, handlelength=1.0, bbox_to_anchor=(0.5, 1.02)); b.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); panel(b, "b")
fig.tight_layout(w_pad=1.4)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(os.path.dirname(__file__), f"fig_detect.{ext}"), dpi=600 if ext == "png" else None)
print("ok")
