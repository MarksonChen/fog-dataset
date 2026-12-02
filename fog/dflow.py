"""D-Flow treadmill and motion-capture files (CF01, CF02, CF04 treadmill days), and their link to the Ripple clock."""
import functools
import os
import re

import numpy as np

from fog import io

MARKER = "-Gait recording - Castle wall.txt"


def table(rel):
    """D-Flow text export -> DataFrame. Marker file 'HHMM-Gait recording - Castle wall.txt': 100 Hz rows (TimeStamp,
    FrameNumber, 26 markers '<name>.PosX/Y/Z' in m, Y up, (0, 0, 0) = untracked; force plates FP1/FP2; joint angles).
    '..._Treadmill0001.txt': belt speeds and gait parameters at render-frame times (column Time, uneven rate)."""
    import pandas as pd
    df = pd.read_csv(io.path(rel), sep="\t", index_col=False)
    df.columns = [c.strip() for c in df.columns]
    return df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]].apply(pd.to_numeric, errors="coerce")


def mox(rel):
    """Motek gait-analysis XML (.mox) -> {channel label: 100 Hz values}."""
    import xml.etree.ElementTree as ET
    out = {}
    for ch in ET.parse(io.path(rel)).getroot().findall(".//{*}viewer_channel"):
        d = ch.find(".//{*}channel_data")
        out[ch.findtext("{*}channel_label")] = np.array((d.text or "").split(), float) if d is not None else np.zeros(0)
    return out


def tpose(rel):
    """Calibration pose (.tpose) -> {'frame', 'timestamp', 'markers': (46, 3) m}."""
    L = open(io.path(rel)).read().split("\n")
    n = int(L[2].split()[1])
    return {"frame": int(L[0].split()[1]), "timestamp": float(L[1].split()[1]),
            "markers": np.array([l.split()[1:4] for l in L[3:3 + n]], float)}


def sync(stem):
    """Sync lines on a recording's .ns2 analog inputs: frame-pulse runs (rising crossings of +2 V, <= 50 ms apart, >= 200
    pulses; times in s) and gate segments (< -1.2 V for >= 2 s; (start, end) s). Which input carries which differs
    by patient."""
    x, _ = io.read(io.files(stem)["ns2"])
    runs, gates = [], []
    for v in np.nan_to_num(x.T) / 1000.0:                       # mV -> V
        hi = v > 2.0
        up = np.flatnonzero(~hi[:-1] & hi[1:]) + 1
        for r in np.split(up, np.flatnonzero(np.diff(up) > 50) + 1):
            if len(r) >= 200:
                runs.append(r / 1000.0)
        d = np.diff(np.r_[0, (v < -1.2).astype(np.int8), 0])
        gates += [(a / 1000.0, b / 1000.0) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= 2000]
    return runs, gates


def _cols(rel, cols):
    import pandas as pd
    t = pd.read_csv(io.path(rel), sep="\t", index_col=False, usecols=lambda c: c.strip() in cols)
    t.columns = [c.strip() for c in t.columns]
    return t.apply(pd.to_numeric, errors="coerce")


@functools.lru_cache(None)
def _frames(rel):
    t = _cols(rel, ("TimeStamp", "FrameNumber"))
    return t["FrameNumber"].to_numpy(float), t["TimeStamp"].to_numpy(float)


def walks(stem):
    """D-Flow walks recorded during a Ripple recording -> [{'marker', 'treadmill', 'how', 't'}], t = Ripple time (s) of
    each marker-file row. Pulses: row with FrameNumber f <-> pulse f - f0, matched if the pulse count is within 2 of the
    frame span. Gate only: t = gate fall + 23 ms + (TimeStamp - TimeStamp0), matched if durations agree within 0.05 s.
    Both require the file's minute (local, D-Flow clock fast) within -2..+10 min of the start of the run or gate."""
    f = io.files(stem)
    if "ns2" not in f:
        return []
    day = "/".join(f["ns2"].split("/")[:2]) + "/"
    cand = [p for p in io.listing() if p.startswith(day) and p.endswith(MARKER)]
    if not cand:
        return []
    t0 = io.local_start(io.nsx(f["ns2"])[0], stem) / 60.0
    runs, gates = sync(stem)
    used, out = set(), []

    def minute_ok(p, t):
        m = os.path.basename(p)[:4]
        return -2 <= int(m[:2]) * 60 + int(m[2:]) - (t0 + t / 60.0) <= 10

    for r in runs:
        c = [(abs(len(r) - (fn[-1] - fn[0] + 1)), p) for p in cand if p not in used and minute_ok(p, r[0])
             for fn in [_frames(p)[0]] if len(fn) and abs(len(r) - (fn[-1] - fn[0] + 1)) <= 2]
        if c:
            p = min(c)[1]
            k = (_frames(p)[0] - _frames(p)[0][0]).astype(int)
            t = np.where(k < len(r), r[np.minimum(k, len(r) - 1)], r[-1] + (k - len(r) + 1) * 0.01)
            used.add(p)
            out.append({"marker": p, "how": "pulses", "t": t})
    for a, b in gates:
        if any(r[0] < b and r[-1] > a for r in runs):
            continue
        c = [(abs(ts[-1] - ts[0] - (b - a)), p) for p in cand if p not in used and minute_ok(p, a)
             for ts in [_frames(p)[1]] if len(ts) and abs(ts[-1] - ts[0] - (b - a)) <= 0.05]
        if c:
            p = min(c)[1]
            ts = _frames(p)[1]
            used.add(p)
            out.append({"marker": p, "how": "gate", "t": a + 0.023 + ts - ts[0]})
    for w in out:
        w["treadmill"] = _treadmill(w["marker"])
    return out


def _treadmill(marker):
    """The treadmill file of the same folder whose Time range overlaps the walk's TimeStamp range most."""
    ts = _frames(marker)[1]
    best, ov = None, 0.0
    d = os.path.dirname(marker) + "/"
    for p in io.listing():
        if p.startswith(d) and "/" not in p[len(d):] and re.search(r"treadmill\d+\.txt$", p, re.I):
            t = _frames_t(p)
            o = min(t[1], ts[-1]) - max(t[0], ts[0])
            if o > ov:
                best, ov = p, o
    return best


@functools.lru_cache(None)
def _frames_t(rel):
    t = _cols(rel, ("Time",))["Time"].dropna().to_numpy(float)
    return (t.min(), t.max()) if len(t) else (np.inf, -np.inf)


def heel_strikes(force, fs=100.0):
    """Rows of heel strikes on one force plate (vertical force, e.g. 'FP1.ForY'): upward crossings of max(50 N, 0.1 x
    99th percentile), >= 0.1 s below before and >= 0.2 s above after. Empty if the plate reads < 50 N (not connected)."""
    F = np.nan_to_num(np.asarray(force, float))
    if np.percentile(F, 99) < -np.percentile(F, 1):
        F = -F
    if np.percentile(F, 99) < 50:
        return np.array([], int)
    on = F > max(50.0, 0.1 * np.percentile(F, 99))
    a, b = int(0.1 * fs), int(0.2 * fs)
    up = np.flatnonzero(~on[:-1] & on[1:]) + 1
    return np.array([k for k in up if k >= a and k + b <= len(F) and not on[k - a:k].any() and on[k:k + b].all()], int)
