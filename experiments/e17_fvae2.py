#!/usr/bin/env python3
"""E17c' (amendment 17.1): f-VAE with the corrected loss scaling (reconstruction summed over the samples).
  --part A  setting of its authors on the main half (as in E17c): training on 30-50 C without the records within 0.25 C of
            35, 40, 45 C; tests on those records and within 0.5 C of 25 and 55 C; 2 paths x 40, 100, 180 kHz, 3 seeds; plain
            and forced VAE (weight from {0.1, 1, 10} on 15% of the training records), copy of the nearest record, and at
            25 and 55 C the tracked stretch and the registration.
  --part B  the 36 neural units of E2n (2 fixed paths x 6 splits x 40, 100, 180 kHz) of the set given by --set
            (D1_SLICES must point at its slices): plain f-VAE, 3 seeds; forced VAE, 1 seed, weight chosen on the
            validation block (fit on the inner part). Errors as in E2n (mean relative L2 error over the test records).
Output: results/e17_fvae2_A.json, results/e17_fvae2_B_<set>.jsonl"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcs import ogw, rays
from surrogates import core, neural
from experiments.e2_run import SPLITS, masks, subset_paths
from experiments.bands_eval import SETS
from experiments import analyze as A

torch.set_num_threads(1)
R = os.path.join(os.path.dirname(__file__), "..", "results")
FREQS = (40, 100, 180); SEEDS = (0, 1, 2); GAMMAS = (0.1, 1.0, 10.0)


def nrmse(P, Y):
    return 100 * np.sqrt(((P - Y) ** 2).mean(1)) / (Y.max(1) - Y.min(1))


def pick_gamma(Sfit, Tfit, Sval, Tval, seed):
    sc = {g: float(np.mean(core.rel_err(neural.fvae_unit(Sfit, Tfit, Tval, seed=seed, gamma=g), Sval))) for g in GAMMAS}
    return min(sc, key=sc.get), sc


def part_a():
    out = {}
    for fk in FREQS:
        D = ogw.load_freq(fk); t = D["t"]; S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True)
        ch = D["channels"]; held = np.zeros(len(T), bool)
        for c in (35, 40, 45):
            held |= np.abs(T - c) <= 0.25
        tr = (T >= 30) & (T <= 50) & ~held; lo = np.abs(T - 25) <= 0.5; hi = np.abs(T - 55) <= 0.5
        for i in subset_paths(ch)[::6]:
            Str, Ttr = S[tr, i], T[tr]; o = {"n_train": int(tr.sum()), "n_inside": int(held.sum()), "n_25": int(lo.sum()), "n_55": int(hi.sum())}
            gam = []
            for sd in SEEDS:
                v = np.zeros(len(Ttr), bool); v[np.random.default_rng(100 + sd).permutation(len(Ttr))[: max(2, int(0.15 * len(Ttr)))]] = True
                gam.append(pick_gamma(Str[~v], Ttr[~v], Str[v], Ttr[v], sd)[0])
            for name, sel in (("inside", held), ("at_25", lo), ("at_55", hi)):
                Y = S[sel, i]; Tq = T[sel]; e = {}
                near = np.array([Str[np.argmin(np.abs(Ttr - x))] for x in Tq])
                e["copy_nearest"] = (float(np.median(core.rel_err(near, Y))), float(np.median(nrmse(near, Y))))
                e["mean_record"] = (float(np.median(core.rel_err(np.repeat(Str.mean(0, keepdims=True), len(Y), 0), Y))), None)
                for lab in ("vae_plain", "vae_forced"):
                    r1, r2 = [], []
                    for k, sd in enumerate(SEEDS):
                        P = neural.fvae_unit(Str, Ttr, Tq, seed=sd, gamma=(gam[k] if lab == "vae_forced" else 0.0))
                        r1.append(np.median(core.rel_err(P, Y))); r2.append(np.median(nrmse(P, Y)))
                    e[lab] = (float(np.mean(r1)), float(np.mean(r2)), float(np.std(r1)))
                e["vae_forced_gammas"] = gam
                if name != "inside":
                    side = "down" if name == "at_25" else "up"
                    P, _ = core.fit_bss_tr(t, Str, Ttr, Tq, side)
                    e["stretch_tracked"] = (float(np.median(core.rel_err(P, Y))), float(np.median(nrmse(P, Y))))
                    pk = rays.packet_table(ogw.XY[ch[i, 0]], ogw.XY[ch[i, 1]], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=0.84)
                    P, _ = core.fit_br_gp(t, Str, Ttr, Tq, side, fk=fk, packets=pk, kappa={}, lam=0.0, wf=1.0, resid="gp")
                    e["registration"] = (float(np.median(core.rel_err(P, Y))), float(np.median(nrmse(P, Y))))
                o[name] = e
            out[f"{fk}/{int(i)}"] = o
            print("A", fk, int(i), {n: {m: round(v[0], 3) for m, v in e_.items() if isinstance(v, tuple)} for n, e_ in o.items() if isinstance(e_, dict)}, flush=True)
    json.dump(out, open(os.path.join(R, "e17_fvae2_A.json"), "w"), indent=1)


def part_b(st, outp):
    rows = SETS[st](); A.add_best_bss([r for r in rows if "bss_best" not in r["m"]]); RW = {(r["split"], r["f_kHz"], r["path"]): r for r in rows}
    old = {}
    for f in (("e2_neural_rows.jsonl", "e2_neural_rows_seed2.jsonl") if st == "main" else ("e2_neural_rows_dam.jsonl",)):
        p = os.path.join(R, f)
        if os.path.exists(p):
            for l in open(p):
                r = json.loads(l)
                if "fvae" in r["m"]:
                    old.setdefault((r["split"], r["f_kHz"], r["path"]), []).extend(x["err"] for x in r["m"]["fvae"])
    done = {(json.loads(l)["split"], json.loads(l)["f_kHz"], json.loads(l)["path"]) for l in open(outp)} if os.path.exists(outp) else set()
    for fk in FREQS:
        D = ogw.load_freq(fk); S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True)
        for sp in SPLITS:
            side, tr, te, val, inner = masks(T, sp)
            for i in subset_paths(D["channels"])[::6]:
                if (sp, fk, int(i)) in done:
                    continue
                t0 = time.time(); Str, Ste = S[tr, i], S[te, i]
                plain = [float(np.mean(core.rel_err(neural.fvae_unit(Str, T[tr], T[te], seed=sd), Ste))) for sd in SEEDS]
                g, sc = pick_gamma(S[inner, i], T[inner], S[val, i], T[val], 0)
                forced = float(np.mean(core.rel_err(neural.fvae_unit(Str, T[tr], T[te], seed=0, gamma=g), Ste)))
                near = np.array([Str[np.argmin(np.abs(T[tr] - x))] for x in T[te]])
                r0 = RW[(sp, fk, int(i))]
                row = {"split": sp, "f_kHz": fk, "path": int(i), "err_fvae": float(np.mean(plain)), "err_fvae_seeds": plain, "err_forced": forced,
                       "gamma": g, "val_scores": sc, "err_fvae_collapsed": float(np.mean(old[(sp, fk, int(i))])) if (sp, fk, int(i)) in old else None,
                       "err_copy": float(np.mean(core.rel_err(near, Ste))), "err_br_gp": r0["m"]["br_gp"]["err"], "err_bss_best": r0["m"]["bss_best"]["err"],
                       "sec": time.time() - t0}
                with open(outp, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print("B", st, sp, fk, int(i), round(row["err_fvae"], 3), round(forced, 3), "ours", round(row["err_br_gp"], 3), "copy", round(row["err_copy"], 3),
                      "old", row["err_fvae_collapsed"] and round(row["err_fvae_collapsed"], 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=("A", "B"), required=True); ap.add_argument("--set", default="main")
    a = ap.parse_args()
    part_a() if a.part == "A" else part_b(a.set, os.path.join(R, f"e17_fvae2_B_{a.set}.jsonl"))
