"""Per-recording features on the span of the lab's FIF, computed from the raw .nf6."""
import os
import warnings

import numpy as np
from scipy import fft, signal

from fog import io

BANDS = [(4, 8), (8, 12), (13, 20), (20, 35), (65, 115), (125, 175)]
GROUPS = {"ecog_l": range(1, 33), "ecog_r": range(33, 65), "stn_l": range(65, 73), "stn_r": range(73, 81)}
EMG = list(range(97, 109))
FS, DEC = 500, 15                   # 7.5 kHz -> 500 Hz
CACHE = os.environ.get("FOG_CACHE", os.path.expanduser("~/.cache/fog-dataset"))


def recording(stem):
    """Features of an annotated recording on 100 ms bins from the FIF's first sample (cached in $FOG_CACHE):
    t0 (s, raw clock), ecog / stn (n, 6): log10 band power (BANDS) averaged over good ECoG contacts (common average per
    strip) / good adjacent STN bipolar pairs; emg (n, 12): envelope (uV) of ids 97-108, NaN where unusable; fog (n,):
    share of the bin in FOG; bad (n,): a lost sample, or within [train start - 0.5 s, end + 5 s] of stimulation;
    dc, slow (s,): per second, DC level and log10 0.1-1 Hz power of the unreferenced good ECoG contacts; onsets (s)."""
    f = os.path.join(CACHE, f"{stem}.npz")
    if not os.path.exists(f):
        os.makedirs(CACHE, exist_ok=True)
        np.savez(f + ".tmp.npz", **_compute(stem))
        os.replace(f + ".tmp.npz", f)
    return dict(np.load(f))


def _read(rel, ids, a, b, q):
    """Samples [a, b) decimated by q in 60 s chunks (chunk mean removed, lost samples -> 0) and raw sample indices lost."""
    ys, lost, step, pad = [], [], 60 * 7500, 7500
    for s in range(a, b, step):
        e = min(s + step, b)
        x, _ = io.read(rel, ids, max(a, s - pad), min(b, e + pad))
        nan = np.isnan(x).any(1)
        lost.append(max(a, s - pad) + np.flatnonzero(nan))
        mu = np.nan_to_num(np.nanmean(x, 0))
        y = signal.resample_poly(np.nan_to_num(x - mu).astype(np.float64), 1, q, axis=0) + mu
        o = (s - max(a, s - pad)) // q
        ys.append(y[o:o + -(-(e - s) // q)])
    return np.concatenate(ys), np.unique(np.concatenate(lost))


def qc(y):
    """Good contacts of one strip or lead (y: 0.5 Hz high-passed, 500 Hz): robust SD in 3-250 uV and within 5x of the
    group median; 59-61 Hz power not above max(10 x group median, 100) x its 50-70 Hz neighbourhood."""
    rsd = 1.4826 * np.median(np.abs(y - np.median(y, 0)), 0)
    fr, p = signal.welch(y[:120 * FS], fs=FS, nperseg=FS, axis=0)
    with np.errstate(all="ignore"):                             # flat contacts: 0 / 0
        line = p[(fr >= 59) & (fr <= 61)].mean(0) / np.median(p[((fr >= 50) & (fr <= 58)) | ((fr >= 62) & (fr <= 70))], 0)
    ok = (rsd >= 3) & (rsd <= 250)
    if not ok.any():
        return ok
    m, lm = np.median(rsd[ok]), np.median(line[ok])
    return ok & (rsd <= 5 * m) & (rsd >= m / 5) & (line <= max(10 * lm, 100))


def _compute(stem):
    files = io.files(stem)
    raw, eps = io.fif(stem)
    a, b = raw.first_samp, raw.first_samp + raw.n_times
    nid = [i for i in range(1, 81)]
    y, lost = _read(files["nf6"], nid, a, b, DEC)
    n = len(y) // 50                                            # 100 ms bins
    ns = len(y) // FS
    dc = y[:ns * FS].reshape(ns, FS, -1).mean(1)
    y10 = signal.resample_poly(y - y.mean(0), 1, 50, axis=0)
    sp = signal.sosfiltfilt(signal.butter(2, [0.1, 1.0], "bandpass", fs=10, output="sos"), y10, axis=0) ** 2
    slow = np.log10(sp[:ns * 10].reshape(ns, 10, -1).mean(1) + 1e-12)
    yh = signal.sosfiltfilt(signal.butter(2, 0.5, "highpass", fs=FS, output="sos"), y, axis=0)
    del y, y10, sp
    good = np.zeros(80, bool)
    for g in GROUPS.values():
        k = [i - 1 for i in g]
        good[k] = qc(yh[:, k])
    ref = []                                                    # re-referenced signals: ECoG CAR per strip, STN bipolar
    for g in ("ecog_l", "ecog_r"):
        k = [i - 1 for i in GROUPS[g] if good[i - 1]]
        ref += [yh[:, j] - yh[:, k].mean(1) for j in k]
    n_ecog = len(ref)
    for g in ("stn_l", "stn_r"):
        ids = list(GROUPS[g])
        ref += [yh[:, p - 1] - yh[:, q - 1] for p, q in zip(ids[:-1], ids[1:]) if good[p - 1] and good[q - 1]]
    z = np.array(ref).T if ref else np.zeros((len(yh), 0))
    pw = np.full((n, z.shape[1], len(BANDS)), np.nan)
    L = fft.next_fast_len(len(z))
    for k, (lo, hi) in enumerate(BANDS):
        sos = signal.butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
        for c in range(0, z.shape[1], 16):
            env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, z[:, c:c + 16], axis=0), N=L, axis=0)[:len(z)]) ** 2
            lp = np.log10(env[:n * 50].reshape(n * 10, 5, -1).mean(1) + 1e-6)      # 10 ms log power
            pw[:, c:c + 16, k] = lp.reshape(n, 10, -1).mean(1)
    mean = lambda v: np.nanmean(v, 1) if v.shape[1] else np.full((n, len(BANDS)), np.nan)
    ecog, stn = mean(pw[:, :n_ecog]), mean(pw[:, n_ecog:])
    del z, yh, pw
    emg = np.full((n, len(EMG)), np.nan)
    have = io.read(files["nf6"], EMG, a, a + 1)[1]
    if have and stem[:4] != "CF02":                             # CF02's EMG inputs carry one shared signal: unusable
        e, _ = _read(files["nf6"], have, a, b, 3)
        fe = 2500
        hp = signal.sosfiltfilt(signal.butter(4, 20, "highpass", fs=fe, output="sos"), e, axis=0)
        env = signal.sosfiltfilt(signal.butter(2, 10, "lowpass", fs=fe, output="sos"), np.abs(hp), axis=0)
        m = min(n, len(env) // 250)
        v = env[:m * 250].reshape(m, 250, -1).mean(1)
        med = np.median(v, 0)
        for j, i in enumerate(have):
            if 5 <= med[j] <= 500:                              # EMG QC: envelope median in 5-500 uV
                emg[:m, EMG.index(i)] = v[:, j]
    t10 = (a + (np.arange(n * 10) + 0.5) * 75) / io.FS          # 10 ms bin centres, raw clock
    fog10 = np.zeros(n * 10, bool)
    for s, e_ in eps:
        fog10 |= (t10 >= s) & (t10 < e_)
    bad10 = np.zeros(n * 10, bool)
    li = (lost - a) // 75
    bad10[li[li < n * 10]] = True
    for tr in io.stim_trains(io.nev(files["nev"])) if "nev" in files else []:
        bad10 |= (t10 >= tr["t0"] - 0.5) & (t10 <= tr["t1"] + 5.0)
    return {"t0": a / io.FS, "ecog": ecog, "stn": stn, "emg": emg, "fog": fog10.reshape(n, 10).mean(1),
            "bad": bad10.reshape(n, 10).any(1), "dc": dc[:, :64][:, good[:64]].mean(1) if n_ecog else np.zeros(ns),
            "slow": slow[:, :64][:, good[:64]].mean(1) if n_ecog else np.zeros(ns),
            "onsets": t10[1:][~fog10[:-1] & fog10[1:]] - 0.005, "n_ecog": n_ecog, "n_stn": len(ref) - n_ecog}


def annotated(patients=("CF01", "CF02", "CF04")):
    """Recordings with lab FOG annotations (an MNE_Preprocessed FIF). CF05 is held out by default."""
    return sorted({os.path.basename(p)[:9] for p in io.listing() if p.endswith("_preproc-raw.fif") and p[:4] in patients})


def zscore(a):
    """Column z-scores ignoring NaN; constant or empty columns and NaN become 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(a, 0), np.nanstd(a, 0)
    return np.nan_to_num((a - mu) / np.where(sd > 0, sd, 1.0) * (sd > 0))
