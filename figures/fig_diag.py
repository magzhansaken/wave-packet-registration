#!/usr/bin/env python3
"""Figure (revision 1): diagnostics of the delay tracking, sensitivity to the search range, heating/cooling offset and
the cross terms of the mode-mixing index. Data: results/e15_eval.json, results/e15_diag_main.jsonl,
results/r1_legs_check.json."""
import json, os
import numpy as np
from style import plt, C, W_FULL, panel

R = os.path.join(os.path.dirname(__file__), "..", "results")
E = json.load(open(os.path.join(R, "e15_eval.json"))); LG = json.load(open(os.path.join(R, "r1_legs_check.json")))
F = list(range(40, 261, 20))
fig, ax = plt.subplots(2, 2, figsize=(W_FULL, W_FULL * 0.74))

# (a) tracked lags at the boundary of the range and slips of an untracked search, main half
a = ax[0, 0]; d = E["diag"]["main"]
a.semilogy(F, [d[str(f)]["untracked_slip_pct"] for f in F], "-o", color=C["base"], ms=3.5, label="untracked search: lag > ½ period off")
bp = [d[str(f)]["boundary_pct"] for f in F]
a.semilogy([f for f, v in zip(F, bp) if v > 0], [v for v in bp if v > 0], "-s", color=C["ours"], ms=3.5, label="tracked: lag at range boundary")
a.plot([f for f, v in zip(F, bp) if v == 0], [1.0e-4] * sum(v == 0 for v in bp), "s", mfc="white", mec=C["ours"], ms=3.5, label="tracked: none at the boundary")
a.set_xlabel("Frequency (kHz)"); a.set_ylabel("Training records (%)"); a.set_ylim(2.5e-5, 1e6)
a.legend(loc="upper center", fontsize=5.9, borderaxespad=0.2, handlelength=1.5); panel(a, "(a)")

# (b) band gain over the strongest stretch against the search range
b = ax[0, 1]; rng = [0.25, 0.4, 0.6, 1.0]; key = ["rng025", "base", "rng060", "rng100"]
for s, col, mk, lab in (("main", C["ours"], "o", "main half"), ("reserve", C["base"], "s", "reserve half"), ("dam_D16", C["third"], "^", "D16")):
    o = E["sens"][s]["band"]; y = [o["gain_vs_bss_base_pct"] if k == "base" else o[k]["gain_vs_bss_pct"] for k in key]
    b.plot(rng, y, "-" + mk, color=col, ms=3.5, label=lab)
b.axhline(0, color=C["ink2"], lw=0.6); b.axvline(0.5, ymin=0.5, color=C["muted"], lw=0.6, ls="--"); b.text(0.51, -12, "½ period", fontsize=6.5, color=C["ink2"])
b.set_xlabel("Search range (periods)"); b.set_ylabel("Gain in 60–100 kHz (%)"); b.legend(loc="lower left", fontsize=6.3); panel(b, "(b)")

# (c) heating minus cooling, as an equivalent temperature offset c / b
c = ax[1, 0]
for s, col, mk, lab in (("intact_both_halves", C["ours"], "o", "intact, 2 cycles"), ("dam_D16", C["base"], "s", "D16"),
                        ("dam_D04", C["third"], "^", "D04"), ("dam_D12", C["fourth"], "v", "D12"), ("dam_D24", C["muted"], "D", "D24")):
    if s in LG:
        y = [LG[s][str(f)]["dT"]["median"] for f in F if str(f) in LG[s]]; c.plot([f for f in F if str(f) in LG[s]], y, "-" + mk, color=col, ms=3, lw=1.0, label=lab)
c.axhline(0, color=C["ink2"], lw=0.6); c.set_xlabel("Frequency (kHz)"); c.set_ylabel("Heating − cooling (°C equiv.)")
c.set_ylim(-1.12, 0.05); c.legend(fontsize=6, ncol=3, loc="lower center", columnspacing=0.8, handlelength=1.6); panel(c, "(c)")

# (d) index of Equation (14) against the exact error of the same single stretch
dd = ax[1, 1]; rows = [json.loads(l) for l in open(os.path.join(R, "e15_diag_main.jsonl"))]
x = np.array([r["e_exact_beta"] for r in rows]); y = np.array([r["e_mix"] for r in rows]); fk = np.array([r["f_kHz"] for r in rows])
band = np.isin(fk, (60, 80, 100))
dd.scatter(x[~band], y[~band], s=2.5, color=C["muted"], alpha=0.35, lw=0, label="other frequencies")
dd.scatter(x[band], y[band], s=2.5, color=C["ours"], alpha=0.35, lw=0, label="60–100 kHz")
m = max(x.max(), y.max()) * 1.02; dd.plot([0, m], [0, m], color=C["ink2"], lw=0.7)
dd.set_xlim(0, m); dd.set_ylim(0, m); dd.set_xlabel("Exact error of the stretch"); dd.set_ylabel("Index $e_{\\mathrm{mix}}$")
dd.legend(loc="upper left", fontsize=6.3, markerscale=3); panel(dd, "(d)")
fig.tight_layout(w_pad=1.2, h_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(os.path.dirname(__file__), f"fig_diag.{ext}"), dpi=600 if ext == "png" else None)
print("ok")
