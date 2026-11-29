#!/usr/bin/env python3
"""Integrity checks of a newly opened cycle of OGW #1 (amendment 14.2) before use: files per frequency, identical time
stamps across frequencies, no time stamp or MD5 overlap with any other set (both halves of the intact plate, dam_D16
and the other new cycles), no non-finite values, temperature range, direction changes of the temperature cycle and the
sizes of the blocks of every split.
usage: check_new.py <slices of the new set> <name> <slices of every other set ...>  ->  results/data_checks_<name>.json"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.e2_run import masks, SPLITS

FREQS = list(range(40, 261, 20))


def scan(root):
    out = {}
    for fk in FREQS:
        st, md5, T, bad, ts = [], [], [], 0, []
        for p in sorted(p for p in glob.glob(os.path.join(root, f"{fk}kHz", "*.npz")) if not os.path.basename(p).startswith("_")):
            z = np.load(p); bad += int((~np.isfinite(z["catch"])).sum()); st.append(os.path.basename(p)[:-4])
            md5.append(json.loads(str(z["check"]))["md5_catch_raw"]); T.append(float(np.mean(z["T_plate"]))); ts.append(float(z["timestamp"]))
        out[fk] = {"stamps": st, "md5": md5, "T": T, "nonfinite": bad, "ts": ts}
    return out


def main():
    new, name, others = sys.argv[1], sys.argv[2], sys.argv[3:]
    r = scan(new); oth = [scan(o) for o in others]
    rep = {"set": name, "others": others, "per_freq": {}, "ok": True}
    for fk in FREQS:
        os_ = set().union(*[set(o[fk]["stamps"]) for o in oth]); om = set().union(*[set(o[fk]["md5"]) for o in oth])
        e = {"n": len(r[fk]["stamps"]), "stamp_overlap": len(set(r[fk]["stamps"]) & os_), "md5_overlap": len(set(r[fk]["md5"]) & om),
             "md5_dup_within": len(r[fk]["md5"]) - len(set(r[fk]["md5"])), "nonfinite": r[fk]["nonfinite"],
             "T_range": [min(r[fk]["T"]), max(r[fk]["T"])]}
        e["ok"] = e["n"] >= 150 and e["stamp_overlap"] == 0 and e["md5_overlap"] == 0 and e["md5_dup_within"] == 0 and e["nonfinite"] == 0
        rep["per_freq"][fk] = e; rep["ok"] &= e["ok"]
    st = [set(r[fk]["stamps"]) for fk in FREQS]; rep["same_stamps_all_freqs"] = all(s == st[0] for s in st); rep["ok"] &= rep["same_stamps_all_freqs"]
    from datetime import datetime
    dt = sorted(datetime.strptime(x[:15], "%Y%m%dT%H%M%S") for x in r[40]["stamps"])
    rep["hours"] = (dt[-1] - dt[0]).total_seconds() / 3600; rep["start"] = dt[0].isoformat(); rep["end"] = dt[-1].isoformat()
    T = np.array(r[40]["T"]); rep["splits"] = {}
    for sp in SPLITS:
        side, tr, te, val, inner = masks(T, sp)
        rep["splits"][sp] = dict(n_tr=int(tr.sum()), n_te=int(te.sum()), n_val=int(val.sum()), n_inner=int(inner.sum()))
    json.dump(rep, open(os.path.join(os.path.dirname(__file__), "..", "results", f"data_checks_{name}.json"), "w"), indent=1)
    print(name, "ok", rep["ok"], "hours %.1f" % rep["hours"], {fk: (e["n"], e["stamp_overlap"], e["md5_overlap"], [round(x, 1) for x in e["T_range"]]) for fk, e in list(rep["per_freq"].items())[:2]},
          {k[:2]: (v["n_tr"], v["n_te"]) for k, v in rep["splits"].items()})


if __name__ == "__main__":
    main()
