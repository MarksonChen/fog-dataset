"""Experiment 1: cross-validation does not protect against slow drift (Harris, preprint).

(a) Targets generated independently of the data are decoded by least squares from 10 real band-power features; a
"success" is a held-out MSE below that of the training mean. (b) Slow-only features decode the real FOG labels.
usage: python experiments/exp1_cv_drift.py [--reps 1000] [--workers 8]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression

from fog import features as F

KINDS = ("continuous", "block", "random walk", "white")
SPLITS = ("random 10-fold", "10 blocks", "leave one recording out", "session permutation")
SEED = 20261201


def sessions():
    """Annotated recordings with >= 8 good ECoG contacts, >= 1 good STN pair and >= 120 valid 1 s windows."""
    out = []
    for stem in F.annotated():
        d = F.recording(stem)
        nw = len(d["bad"]) // 10
        valid = ~d["bad"][:nw * 10].reshape(nw, 10).any(1)
        if d["n_ecog"] < 8 or d["n_stn"] < 1 or valid.sum() < 120:
            continue
        w = lambda a: a[:nw * 10].reshape(nw, 10, -1).mean(1)[valid]
        X = np.c_[w(d["ecog"][:, :5]), w(d["stn"][:, :5])]          # 4-8, 8-12, 13-20, 20-35, 65-115 Hz
        slow = np.c_[np.arange(nw), d["dc"][:nw], d["slow"][:nw]][valid]
        out.append({"stem": stem, "patient": stem[:4], "X": F.zscore(X), "slow": F.zscore(slow),
                    "fog": w(d["fog"][:, None])[:, 0] > 0.5})
    return out


# targets (Harris's generators)

def target(kind, n, rng):
    if kind == "continuous":           # sigmoids of width 10 at Poisson times (rate 1/100) + 0.1 x pink noise (tau 5000)
        L = 3 * n
        c = rng.uniform(0, L, rng.poisson(L / 100))
        sg = rng.choice([-1.0, 1.0], len(c))
        seq = (1 / (1 + np.exp(np.clip(sg * (np.arange(L)[:, None] - c) / 10, -50, 50)))).sum(1)
        al = np.exp(-2 / 5000)
        pink = signal.lfilter([np.sqrt(1 - al)], [1, -np.sqrt(al)], rng.standard_normal(n), zi=rng.standard_normal(1))[0]
        return seq[n:2 * n] + 0.1 * pink
    if kind == "block":                # alternating 0/1 blocks of 50-69 steps
        flips = np.cumsum(rng.integers(50, 70, n // 50 + 2))
        f = flips[flips < n]
        return np.cumsum(np.bincount(f, (-1.0) ** np.arange(len(f)), n))
    if kind == "random walk":
        return np.cumsum(rng.standard_normal(n))
    return rng.standard_normal(n)      # white: the no-drift reference


# part (a)

def ols(X, y):
    return np.linalg.lstsq(np.c_[X, np.ones(len(X))], y, rcond=None)[0]


def pred(w, X):
    return X @ w[:-1] + w[-1]


def cv_success(X, y, random, rng):
    """10-fold CV (random or contiguous folds): held-out MSE below that of the training-set mean?"""
    idx = rng.permutation(len(y)) if random else np.arange(len(y))
    e1 = e0 = 0.0
    for te in np.array_split(idx, 10):
        tr = np.setdiff1d(np.arange(len(y)), te)
        e1 += ((y[te] - pred(ols(X[tr], y[tr]), X[te])) ** 2).sum()
        e0 += ((y[te] - y[tr].mean()) ** 2).sum()
    return e1 < e0


def logmse(X, y):
    r = y - pred(ols(X, y), X)
    return np.log((r ** 2).sum() / (len(y) - X.shape[1] - 1))


def perm_p(D, rng, groups=None, n_perm=500):
    """Harris's session permutation: p = (1 + #{sum_s D[s, pi(s)] <= 0}) / (1 + n_perm), pi within groups if given."""
    S = len(D)
    groups = np.zeros(S) if groups is None else np.asarray(groups)
    hits = 0
    for _ in range(n_perm):
        pi = np.arange(S)
        for g in np.unique(groups):
            k = np.flatnonzero(groups == g)
            pi[k] = rng.permutation(k)
        hits += D[np.arange(S), pi].sum() <= 0
    return (1 + hits) / (1 + n_perm)


def pair_diffs(Xs, ys, stat):
    """D[s, j] = stat(X_j, y_s) - stat(X_s, y_s) on the first min(n_s, n_j) points."""
    D = np.zeros((len(ys), len(ys)))
    for s in range(len(ys)):
        for j in range(len(ys)):
            if j != s:
                m = min(len(ys[s]), len(Xs[j]))
                a, b = stat(Xs[j][:m], ys[s][:m]), stat(Xs[s][:m], ys[s][:m])
                D[s, j] = a - b if np.isfinite(a) and np.isfinite(b) else 0.0
    return D


def replicate(rep):
    """One replicate: fresh targets; session = next in a fixed shuffled cycle. -> {kind: [success per split]}."""
    S = G["sess"]
    rng = np.random.default_rng([SEED, rep])
    s = S[G["order"][rep % len(S)]]
    out = {}
    for kind in KINDS:
        y = target(kind, len(s["X"]), rng)
        tr = [o for o in S if o["patient"] == s["patient"] and o is not s]
        ys = [target(kind, len(o["X"]), rng) for o in tr]
        w = ols(np.concatenate([o["X"] for o in tr]), np.concatenate(ys))
        loro = ((y - pred(w, s["X"])) ** 2).mean() < ((y - np.concatenate(ys).mean()) ** 2).mean()
        yall = [target(kind, len(o["X"]), rng) for o in S]
        ens = perm_p(pair_diffs([o["X"] for o in S], yall, logmse), rng) < 0.05
        out[kind] = [cv_success(s["X"], y, True, rng), cv_success(s["X"], y, False, rng), loro, ens]
    return out


# part (b)

def auroc(score, y):
    r = stats.rankdata(score)
    n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (~y).sum())


def logit_scores(Z, y, random, rng):
    idx = rng.permutation(len(y)) if random else np.arange(len(y))
    sc = np.zeros(len(y))
    for te in np.array_split(idx, 10):
        tr = np.setdiff1d(np.arange(len(y)), te)
        if y[tr].all() or not y[tr].any():
            continue
        sc[te] = LogisticRegression(C=1.0, max_iter=1000).fit(Z[tr], y[tr]).decision_function(Z[te])
    return sc


def logloss(Z, y):
    y = np.asarray(y, bool)
    if y.sum() < 5 or (~y).sum() < 5:
        return np.nan
    p = np.clip(LogisticRegression(C=1.0, max_iter=1000).fit(Z, y).predict_proba(Z)[:, 1], 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + ~y * np.log(1 - p))


def real_labels(S):
    """Per recording: held-out AUROC and one-sided Mann-Whitney p < 0.05 under the three splits; ensemble session
    permutation of in-sample logistic log-loss, permutations within patient (pooled and per patient)."""
    S = [s for s in S if s["fog"].sum() >= 5 and (~s["fog"]).sum() >= 5]
    rng = np.random.default_rng([SEED, 1])
    rows = []
    for s in S:
        Z, y = s["slow"], s["fog"]
        tr = [o for o in S if o["patient"] == s["patient"] and o is not s]
        Zt, yt = np.concatenate([o["slow"] for o in tr]), np.concatenate([o["fog"] for o in tr])
        m = LogisticRegression(C=1.0, max_iter=1000).fit(Zt, yt)
        rows.append([(auroc(sc, y), stats.mannwhitneyu(sc[y], sc[~y], alternative="greater").pvalue < 0.05)
                     for sc in (logit_scores(Z, y, True, rng), logit_scores(Z, y, False, rng), m.decision_function(Z))])
    pats = np.array([s["patient"] for s in S])
    D = np.zeros((len(S), len(S)))
    for p in np.unique(pats):
        k = np.flatnonzero(pats == p)
        D[np.ix_(k, k)] = pair_diffs([S[i]["slow"] for i in k], [S[i]["fog"] for i in k], logloss)
    perm = {"pooled": perm_p(D, rng, pats)}
    perm.update({p: perm_p(D[np.ix_(k, k)], rng) for p in np.unique(pats) for k in [np.flatnonzero(pats == p)]})
    return {"n_recordings": len(S), "per_patient": {p: int((pats == p).sum()) for p in np.unique(pats)},
            "splits": {sp: {"success": rate([r[i][1] for r in rows]),
                            "median_auroc": float(np.median([r[i][0] for r in rows]))}
                       for i, sp in enumerate(SPLITS[:3])},
            "session_permutation_p": perm}


def rate(x):
    """Share with a Wilson 95% interval."""
    n, k = len(x), int(np.sum(x))
    p, z = k / n, 1.96
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"rate": round(p, 4), "ci": [round(c - h, 4), round(c + h, 4)], "n": n}


G = {}


def init(S, order):
    G["sess"], G["order"] = S, order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    S = sessions()
    order = np.random.default_rng(SEED).permutation(len(S))
    with Pool(a.workers, init, (S, order)) as pool:
        reps = pool.map(replicate, range(a.reps), chunksize=4)
    res = {"n_sessions": len(S), "per_patient": {p: sum(s["patient"] == p for s in S) for p in ("CF01", "CF02", "CF04")},
           "synthetic_targets": {k: {sp: rate([r[k][i] for r in reps]) for i, sp in enumerate(SPLITS)} for k in KINDS},
           "real_labels": real_labels(S)}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/exp1_cv_drift.json", "w"), indent=1, default=float)
    figure(res)
    print(json.dumps(res, indent=1, default=float))


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    x = np.arange(len(SPLITS))
    for i, k in enumerate(KINDS):
        r = [res["synthetic_targets"][k][sp] for sp in SPLITS]
        v = np.array([q["rate"] for q in r])
        err = np.abs(np.array([q["ci"] for q in r]).T - v)
        ax.bar(x + (i - 1.5) * 0.2, v, 0.2, yerr=err, label=k)
    ax.axhline(0.05, color="k", ls="--", lw=1)
    ax.set_xticks(x, ["random\n10-fold", "10 contiguous\nblocks", "leave one\nrecording out", "session\npermutation"])
    ax.set_ylabel("share of replicates called a success")
    ax.set_title(f"(a) targets independent of the data ({res['n_sessions']} recordings)")
    ax.legend(title="target")
    pa = res["real_labels"]
    for i, sp in enumerate(SPLITS[:3]):
        s = pa["splits"][sp]
        bx.bar(i, s["median_auroc"], color="C0")
        bx.text(i, s["median_auroc"] + 0.02, f"success {s['success']['rate']:.2f}", ha="center")
    bx.axhline(0.5, color="k", ls="--", lw=1)
    bx.set_xticks(range(3), ["random\n10-fold", "10 contiguous\nblocks", "leave one\nrecording out"])
    bx.set_ylim(0, 1)
    bx.set_ylabel("median held-out AUROC")
    bx.set_title(f"(b) slow features -> real FOG labels ({pa['n_recordings']} rec.)\n"
                 f"session permutation p = {pa['session_permutation_p']['pooled']:.2f}")
    fig.tight_layout()
    fig.savefig("figures/exp1_cv_drift.png", dpi=150)


if __name__ == "__main__":
    main()
