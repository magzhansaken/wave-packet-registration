#!/usr/bin/env python3
"""E17c (amendment 17): the f-VAE baseline in the setting of its authors (Junges et al., Sensors 24 (2024) 1494) and the
forced VAE with their singular-value loss.
  A  authors' setting on the main half: training on 30-50 C without the records within 0.25 C of 35, 40 and 45 C; tests
     on those records (interpolation) and on the records within 0.5 C of 25 and 55 C (5 C outside); 2 paths x 40, 100,
     180 kHz (the neural units of the paper); 3 seeds. Methods: plain VAE with the latent line (the variant of the
     paper), forced VAE (loss + gamma * sigma_2 / sigma_1 of the centred latent means of each batch; gamma from
     {0.1, 1, 10} on 15% of the training records), copying the nearest training record, and, at 25 and 55 C, the
     tracked stretch and the registration.
  B  the forced VAE on the 36 neural units of E2n (extrapolation protocol of the paper), gamma chosen on the validation
     block of each split.
Metrics: relative L2 error (paper) and RMSE in % of the peak-to-peak amplitude of the true record (authors' scale).
Output: results/e17_fvae.json"""
import json, os, sys, time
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


def train_vae(Str, Ttr, seed, gamma, epochs=100, batch=20, kl=0.05, lr=5e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    lo, hi = float(Str.min()), float(Str.max()); X = torch.tensor((Str - lo) / (hi - lo), dtype=torch.float32)
    net = neural.VAE(X.shape[1]); opt = torch.optim.Adam(net.parameters(), lr)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for b in range(0, len(X), batch):
            xb = X[perm[b:b + batch]]
            rec, mu, lv = net(xb)
            loss = ((rec - xb) ** 2).mean(1).mean() + kl * (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean()
            if gamma > 0 and len(xb) > 2:
                sv = torch.linalg.svdvals(mu - mu.mean(0, keepdim=True))
                loss = loss + gamma * (sv[1:] / (sv[0] + 1e-8)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        Z = net.mu(net.enc(X)).numpy()
    P = np.c_[Z, Ttr]; c = P.mean(0); _, _, Vt = np.linalg.svd(P - c, full_matrices=False); d = Vt[0]

    def gen(Tq):
        zq = np.repeat(c[None, :2], len(Tq), 0) if abs(d[2]) < 1e-9 else c[None, :2] + ((np.asarray(Tq) - c[2]) / d[2])[:, None] * d[None, :2]
        with torch.no_grad():
            return net.dec(torch.tensor(zq, dtype=torch.float32)).numpy() * (hi - lo) + lo
    return gen


def forced(Str, Ttr, Tq, seed, rng):
    """Forced VAE with gamma chosen on 15% of the training records (generation at their temperatures)."""
    n = len(Ttr); v = np.zeros(n, bool); v[rng.permutation(n)[: max(2, int(0.15 * n))]] = True
    sc = {g: np.mean(core.rel_err(train_vae(Str[~v], Ttr[~v], seed, g)(Ttr[v]), Str[v])) for g in GAMMAS}
    g = min(sc, key=sc.get)
    return train_vae(Str, Ttr, seed, g)(Tq), g


def nrmse(P, Y):
    return 100 * np.sqrt(((P - Y) ** 2).mean(1)) / (Y.max(1) - Y.min(1))


def part_a():
    out = {}
    for fk in FREQS:
        D = ogw.load_freq(fk); t = D["t"]; S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True)
        ch = D["channels"]; paths = subset_paths(ch)[::6]
        held = np.zeros(len(T), bool)
        for c in (35, 40, 45):
            held |= np.abs(T - c) <= 0.25
        tr = (T >= 30) & (T <= 50) & ~held
        out_lo = np.abs(T - 25) <= 0.5; out_hi = np.abs(T - 55) <= 0.5
        for i in paths:
            key = f"{fk}/{int(i)}"; o = {"n_train": int(tr.sum()), "n_inside": int(held.sum()), "n_25": int(out_lo.sum()), "n_55": int(out_hi.sum())}
            Str, Ttr = S[tr, i], T[tr]
            for name, sel in (("inside", held), ("at_25", out_lo), ("at_55", out_hi)):
                Y = S[sel, i]; Tq = T[sel]; e = {}
                near = np.array([Str[np.argmin(np.abs(Ttr - x))] for x in Tq])
                e["copy_nearest"] = (float(np.median(core.rel_err(near, Y))), float(np.median(nrmse(near, Y))))
                for lab in ("vae_plain", "vae_forced"):
                    r1, r2, gs = [], [], []
                    for sd in SEEDS:
                        if lab == "vae_plain":
                            P = neural.fvae_unit(Str, Ttr, Tq, seed=sd)
                        else:
                            P, g = forced(Str, Ttr, Tq, sd, np.random.default_rng(100 + sd)); gs.append(g)
                        r1.append(np.median(core.rel_err(P, Y))); r2.append(np.median(nrmse(P, Y)))
                    e[lab] = (float(np.mean(r1)), float(np.mean(r2))) + ((gs,) if gs else ())
                if name != "inside":
                    side = "down" if name == "at_25" else "up"
                    P, _ = core.fit_bss_tr(t, Str, Ttr, Tq, side)
                    e["stretch_tracked"] = (float(np.median(core.rel_err(P, Y))), float(np.median(nrmse(P, Y))))
                    pk = rays.packet_table(ogw.XY[ch[i, 0]], ogw.XY[ch[i, 1]], fk, modes=("S0", "A0"), order=1, tmax=t[-1], s=0.84)
                    P, _ = core.fit_br_gp(t, Str, Ttr, Tq, side, fk=fk, packets=pk, kappa={}, lam=0.0, wf=1.0, resid="gp")
                    e["registration"] = (float(np.median(core.rel_err(P, Y))), float(np.median(nrmse(P, Y))))
                o[name] = e
            out[key] = o
            print("A", key, {n: {m: tuple(round(x, 3) for x in v[:2]) for m, v in e_.items()} for n, e_ in o.items() if isinstance(e_, dict)}, flush=True)
    return out


def part_b():
    rows = SETS["main"](); A.add_best_bss([r for r in rows if "bss_best" not in r["m"]])
    RW = {(r["split"], r["f_kHz"], r["path"]): r for r in rows}
    out = []
    for fk in FREQS:
        D = ogw.load_freq(fk); S = D["S"].astype(np.float64); T = D["T"]; S -= S.mean(-1, keepdims=True); ch = D["channels"]
        for sp in SPLITS:
            side, tr, te, val, inner = masks(T, sp)
            for i in subset_paths(ch)[::6]:
                r1 = []; gs = []
                for sd in SEEDS:
                    sc = {g: np.mean(core.rel_err(train_vae(S[inner, i], T[inner], sd, g)(T[val]), S[val, i])) for g in GAMMAS}
                    g = min(sc, key=sc.get); gs.append(g)
                    r1.append(np.mean(core.rel_err(train_vae(S[tr, i], T[tr], sd, g)(T[te]), S[te, i])))
                r0 = RW[(sp, fk, int(i))]
                out.append({"split": sp, "f_kHz": fk, "path": int(i), "err_forced": float(np.mean(r1)), "gammas": gs,
                            "err_br_gp": r0["m"]["br_gp"]["err"], "err_bss_best": r0["m"]["bss_best"]["err"]})
                print("B", sp, fk, int(i), round(out[-1]["err_forced"], 3), round(out[-1]["err_br_gp"], 3), gs, flush=True)
    return out


def main():
    t0 = time.time(); a = part_a(); b = part_b()
    e = np.array([r["err_forced"] for r in b]); o = np.array([r["err_br_gp"] for r in b]); bb = np.array([r["err_bss_best"] for r in b])
    summ = {"n": len(b), "median_forced": float(np.median(e)), "median_ours": float(np.median(o)), "median_bss": float(np.median(bb)),
            "gain_ours_over_forced_pct": 100 * float(np.median((e - o) / e)), "ours_better": int((o < e).sum())}
    json.dump({"A": a, "B": b, "B_summary": summ, "seconds": time.time() - t0}, open(os.path.join(R, "e17_fvae.json"), "w"), indent=1)
    print("B summary", summ)


if __name__ == "__main__":
    main()
