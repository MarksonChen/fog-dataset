"""Experiment 2: elapsed time alone ranks FOG windows within a recording.

Windows and labels are those of the lab's saved leave-one-recording-out predictions (100 ms steps). Within each
recording that has both labels, the time since its start is the score; nothing is fitted.
usage: python experiments/exp2_time_alone.py
"""
import json
import os

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from fog import other

PATIENTS = ("CF01", "CF02", "CF04")                                  # CF05 is held out


def patient(p):
    w = other.xgb_predictions(p)
    w["stem"] = w["recording"].str.extract(r"(CF0\d_\d{4})", expand=False)
    auc, n, fog = [], np.zeros(10), np.zeros(10)                     # windows and FOG windows per tenth of a recording
    for _, g in w.groupby("stem"):
        t, y = g["time_sec"].to_numpy(float), g["y_true_fog"].to_numpy(int)
        if 0 < y.sum() < len(y):
            auc.append(roc_auc_score(y, t))
        k = np.minimum((10 * (t - t.min()) / (t.max() - t.min())).astype(int), 9)
        n += np.bincount(k, minlength=10)
        fog += np.bincount(k, weights=y, minlength=10)
    auc = np.array(auc)
    above = int((auc > 0.5).sum())
    return {"n_recordings": len(auc), "median_auc": float(np.median(auc)), "auc_range": [float(auc.min()), float(auc.max())],
            "n_above_half": above, "sign_test_p": float(stats.binomtest(above, len(auc)).pvalue),
            "fog_share_of_each_tenth": (fog / n).tolist(),          # share of a tenth's windows labelled FOG
            "share_of_fog_in_each_tenth": (fog / fog.sum()).tolist(),  # share of all FOG windows in that tenth
            "auc": auc}


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2))
    rng = np.random.default_rng(0)
    for i, p in enumerate(PATIENTS):
        a = res[p].pop("auc")
        ax.plot(i + rng.uniform(-0.15, 0.15, len(a)), a, "o", color="C0", alpha=0.6)
        ax.plot([i - 0.3, i + 0.3], [res[p]["median_auc"]] * 2, "k", lw=2)
        ax.text(i + 0.32, res[p]["median_auc"], f"{res[p]['median_auc']:.2f}", va="center")
        bx.plot(np.arange(1, 11), res[p]["fog_share_of_each_tenth"], "o-", label=p)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xticks(range(3), [f"{p}\n{res[p]['n_above_half']} of {res[p]['n_recordings']} > 0.5" for p in PATIENTS])
    ax.set_ylabel("AUC of time since start")
    ax.set_title("time alone, within each recording (line: median)")
    bx.set_xticks(range(1, 11))
    bx.set_xlabel("tenth of the recording")
    bx.set_ylabel("share of windows labelled FOG")
    bx.set_title("where FOG sits in a recording")
    bx.legend()
    fig.tight_layout()
    fig.savefig("figures/exp2_time_alone.png", dpi=150)


def main():
    res = {p: patient(p) for p in PATIENTS}
    figure(res)                                                      # drops the per-recording AUCs
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/exp2_time_alone.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
