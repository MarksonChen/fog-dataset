"""Experiment 2: what neural activity adds about an imminent freeze beyond time and body.

In 100 ms bins of clock-linked treadmill walks: is a FOG onset 0.5-1 s ahead? A baseline of history (time, EMG,
marker kinematics, time since heel strikes) against the same plus ECoG/STN band power; logistic regression, leave one
recording out within patient; gain in AUROC against circular shifts of the neural features. Secondary: next heel strike.
usage: python experiments/exp2_neural_surplus.py [--shifts 100] [--workers 6]
"""
import argparse
import json
import os
import re
import warnings
import zlib
from multiprocessing import Pool

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fog import dflow
from fog import features as F

SEED = 20261201
TARGETS = {"fog_onset": "FOG onset in 0.5-1 s", "heel_strike": "FP1 heel strike in the next 0.2 s"}


def causal_mean(a, k):
    """Mean over each bin and the k - 1 bins before it, ignoring NaN."""
    v, c = np.nan_to_num(a), np.isfinite(a).astype(float)
    cs = np.cumsum(np.r_[np.zeros((1, a.shape[1])), v], 0)
    cc = np.cumsum(np.r_[np.zeros((1, a.shape[1])), c], 0)
    i = np.arange(len(a))
    lo = np.maximum(i + 1 - k, 0)
    with np.errstate(all="ignore"):
        return np.where(cc[i + 1] - cc[lo] > 0, (cs[i + 1] - cs[lo]) / (cc[i + 1] - cc[lo]), np.nan)


def kinematics(mk, ft, edges):
    """Per 100 ms bin: median and 90th percentile over markers of 3D speed, median |vertical speed|."""
    p = mk.reshape(len(mk), -1, 3)
    v = np.diff(p, axis=0) / np.diff(ft)[:, None, None]
    sp = np.linalg.norm(v, axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                   # all-NaN frames
        fs = (np.nanmedian(sp, 1), np.nanpercentile(sp, 90, axis=1), np.nanmedian(np.abs(v[:, :, 1]), 1))
    idx = np.searchsorted(edges, 0.5 * (ft[1:] + ft[:-1]), side="right") - 1
    out = np.full((len(edges) - 1, 3), np.nan)
    for j, f in enumerate(fs):
        g = (idx >= 0) & (idx < len(out)) & np.isfinite(f)
        c = np.bincount(idx[g], minlength=len(out))
        out[:, j] = np.where(c > 0, np.bincount(idx[g], f[g], len(out)) / np.maximum(c, 1), np.nan)
    return out


def recording(stem):
    """Bins of all clock-linked walks of a recording -> {'B', 'N', 'fog_onset', 'heel_strike'} (labels 1, 0, -1 = unused)."""
    walks = dflow.walks(stem)
    if not walks:
        return None
    d = F.recording(stem)
    t0, n = float(d["t0"]), len(d["bad"])
    rows = {k: [] for k in ("B", "N", "fog_onset", "heel_strike", "keep")}
    for w in walks:
        ft = w["t"]
        b0, b1 = max(int(np.ceil((ft[0] - t0) / 0.1)), 0), min(int(np.floor((ft[-1] - t0) / 0.1)), n)
        if b1 - b0 < 20:
            continue
        cen = t0 + (np.arange(b0, b1) + 0.5) * 0.1
        fb = d["fog"][b0:b1] > 0
        lead = np.zeros(len(cen), bool)
        for o in d["onsets"]:
            lead |= (cen >= o - 1.0) & (cen < o - 0.5)
        near3 = np.convolve(fb, np.ones(61), "same") > 0                  # FOG within 3 s
        near2 = np.convolve(fb, np.ones(41), "same") > 0
        m = dflow.table(w["marker"])
        hs = [np.sort(ft[dflow.heel_strikes(m[f"FP{k}.ForY"])]) for k in (1, 2)]
        moving = False
        if w["treadmill"]:                                                 # belt moving: median speed > 0.05 m/s
            tm = dflow.table(w["treadmill"])[["Time", "Left Belt Speed", "Right Belt Speed"]].dropna().sort_values("Time")
            moving = np.median(np.interp(m["TimeStamp"], tm["Time"], tm.iloc[:, 1:].mean(axis=1))) > 0.05
        nxt = np.array([((hs[0] > c) & (hs[0] <= c + 0.2)).any() for c in cen])
        pos = [c for c in m.columns if re.fullmatch(r"[A-Za-z0-9_]+\.Pos[XYZ]", c) and not re.fullmatch(r"S\d+\.Pos[XYZ]", c)]
        mk = m[pos].to_numpy(float, copy=True)                            # 26 markers; S<n> columns are zeros
        mk[np.repeat((mk.reshape(len(mk), -1, 3) == 0).all(2), 3, axis=1)] = np.nan   # untracked markers
        since = [np.array([min(3.0, c - h[h <= c][-1]) if (h <= c).any() else 3.0 for c in cen]) for h in hs]
        hist = np.c_[np.log(np.maximum(d["emg"][b0:b1], 0.1)), kinematics(mk, ft, t0 + np.arange(b0, b1 + 1) * 0.1)]
        nx = np.c_[d["ecog"][b0:b1], d["stn"][b0:b1]]
        rows["B"].append(np.c_[cen - t0, causal_mean(hist, 5), causal_mean(hist, 20), since[0], since[1]])
        rows["N"].append(np.c_[causal_mean(nx, 5), causal_mean(nx, 20)])
        rows["fog_onset"].append(np.where(lead & ~fb, 1, np.where(~near3, 0, -1)))
        rows["heel_strike"].append(np.where(moving & ~near2 & (len(hs[0]) > 0), nxt.astype(int), -1))
        rows["keep"].append(~d["bad"][b0:b1])
    if not rows["B"]:
        return None
    r = {k: np.concatenate(v) for k, v in rows.items()}
    k = r.pop("keep")
    return {"stem": stem, "B": F.zscore(r["B"][k]), "N": F.zscore(r["N"][k]), **{t: r[t][k] for t in TARGETS}}


def auroc(s, y):
    rk = stats.rankdata(s)
    p = y == 1
    return (rk[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())


def loro(recs, t, N=None):
    """Pooled held-out AUROC of leave-one-recording-out logistic regression on B (N None) or B + N."""
    X, Y, g = [], [], []
    for i, r in enumerate(recs):
        m = r[t] >= 0
        X.append((r["B"] if N is None else np.c_[r["B"], N[i]])[m])
        Y.append(r[t][m])
        g.append(np.full(m.sum(), i))
    X, Y, g = np.concatenate(X), np.concatenate(Y), np.concatenate(g)
    sc = np.full(len(Y), np.nan)
    for i in np.unique(g):
        te, tr = g == i, g != i
        if len(np.unique(Y[tr])) < 2:
            continue
        s = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(s.transform(X[tr]), Y[tr])
        sc[te] = clf.decision_function(s.transform(X[te]))
    ok = np.isfinite(sc)
    return auroc(sc[ok], Y[ok])


def run(job):
    """One patient and target: baseline AUROC, gain, shift null, and the gain of a planted 0.5 SD neural signal."""
    P, t, shifts = job
    recs = [r for r in G["recs"] if r["stem"][:4] == P and (r[t] == 1).any() and (r[t] == 0).any()]
    npos = int(sum((r[t] == 1).sum() for r in recs))
    o = {"n_recordings": len(recs), "n_pos": npos, "n_neg": int(sum((r[t] == 0).sum() for r in recs))}
    if len(recs) < 3 or npos < 10:
        return P, t, {**o, "status": "cannot be judged (< 3 recordings or < 10 positive bins)"}
    rng = np.random.default_rng([SEED, zlib.crc32(P.encode()), zlib.crc32(t.encode())])
    base = loro(recs, t)
    gain = loro(recs, t, [r["N"] for r in recs]) - base
    null = [loro(recs, t, [np.roll(r["N"], rng.integers(100, max(101, len(r["N"]) - 100)), 0) for r in recs]) - base
            for _ in range(shifts)]
    planted = [r["N"] + 0.5 * np.outer(r[t] == 1, np.eye(24)[2] + np.eye(24)[14]) for r in recs]   # ECoG 13-20 Hz
    return P, t, {**o, "auroc_baseline": base, "gain": gain, "p": (1 + sum(x >= gain for x in null)) / (1 + shifts),
                  "null_q95": float(np.percentile(null, 95)), "planted_gain": loro(recs, t, planted) - base}


G = {}


def init(recs):
    G["recs"] = recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    recs = [r for r in map(recording, F.annotated()) if r is not None]
    jobs = [(P, t, a.shifts) for P in ("CF01", "CF02", "CF04") for t in TARGETS]
    with Pool(a.workers, init, (recs,)) as pool:
        out = pool.map(run, jobs)
    pats = ("CF01", "CF02", "CF04")
    res = {"targets": TARGETS, "n_recordings_with_walks": {P: sum(r["stem"][:4] == P for r in recs) for P in pats},
           "patients": {P: {t: o for P_, t, o in out if P_ == P} for P in pats}}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/exp2_neural_surplus.json", "w"), indent=1, default=float)
    figure(res)
    print(json.dumps(res, indent=1, default=float))


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    pats = list(res["patients"])
    for ax, t in zip(axs, TARGETS):
        o = [res["patients"][P][t] for P in pats]
        x = np.arange(len(pats))
        ax.bar(x - 0.2, [q.get("gain", np.nan) for q in o], 0.4, label="neural gain (real)")
        ax.bar(x + 0.2, [q.get("planted_gain", np.nan) for q in o], 0.4, label="gain of a planted 0.5 SD signal")
        ax.scatter(x - 0.2, [q.get("null_q95", np.nan) for q in o], marker="_", s=400, color="k",
                   label="shift null, 95th pct")
        for i, q in enumerate(o):
            txt, y = ("not enough\nheel strikes", 0) if "gain" not in q else \
                (f"base {q['auroc_baseline']:.2f}\np {q['p']:.2f}", max(q["gain"], q["null_q95"], 0))
            ax.annotate(txt, (i - 0.2, y), ha="center", va="bottom", fontsize=8, xytext=(0, 4), textcoords="offset points")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, pats)
        ax.set_ylabel("AUROC gain from neural band power")
        ax.set_title(TARGETS[t])
    axs[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("figures/exp2_neural_surplus.png", dpi=150)


if __name__ == "__main__":
    main()
