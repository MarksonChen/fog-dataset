"""Data access and readers for Ripple, stimulation and lab FIF files."""
import functools
import os
import re
import struct

import numpy as np

REPO = "MarksonChen/FOG"
FS = 7500.0                       # .nf6 and FIF rate
FILL = {"<f4": 3.4e38, "<i2": -32768}   # lost samples


def path(rel):
    """Local path of dataset file `rel`: under $FOG_ROOT if set, else downloaded from the Hugging Face copy."""
    root = os.environ.get("FOG_ROOT")
    if root:
        return os.path.join(root, rel)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, rel, repo_type="dataset")


@functools.lru_cache(None)
def listing():
    """All dataset paths."""
    root = os.environ.get("FOG_ROOT")
    if root:
        return tuple(sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs))
    from huggingface_hub import list_repo_files
    return tuple(sorted(list_repo_files(REPO, repo_type="dataset")))


def files(stem):
    """Paths of one recording ('CF04_0026') by kind: nf6 nf3 ns2 ns5 nev xfg (npy: HMM input cache), fif
    (MNE_Preprocessed), hmm (HMM_Prepared), stim_logs (logs named after the recording)."""
    P, out, seen = stem[:4], {"stim_logs": []}, set()
    for p in listing():
        b = os.path.basename(p)
        if b.split(".")[0] == stem and "." in b:
            out[b.rsplit(".", 1)[1]] = p
        elif b in (f"{stem}_preproc-raw.fif", f"{stem}_hmm-prepped-raw.fif") and f"/{P}/{b}" in p:
            out["fif" if "preproc" in b else "hmm"] = p       # skips CF02's old copies under .../CF01/
        elif re.fullmatch(rf"\d{{4}}-\d\d-\d\d_\d{{6}}_{stem}(\.csv)?", b) and b.removesuffix(".csv") not in seen:
            seen.add(b.removesuffix(".csv"))                   # copies of a log sit in several folders
            out["stim_logs"].append(p)
    return out


# Ripple (Blackrock NSx / NEV layout)

def nsx(rel):
    """Continuous file (.nf6 .nf3 .ns2 .ns5) -> (header, memmap (samples, channels)). int16 files: multiply by
    channel 'scale' (mV). Lost samples are fill values (see FILL); 256-entry .nf6 files hold 'hifreq' and 'raw' copies."""
    p = path(rel)
    size = os.path.getsize(p)
    with open(p, "rb") as f:
        b = f.read(314)
        fid, (hb,), (nch,) = b[:8].decode(), struct.unpack("<I", b[10:14]), struct.unpack("<I", b[310:314])
        period, tres = struct.unpack("<II", b[286:294])
        ch = []
        for _ in range(nch):
            e = f.read(66)
            mind, maxd, mina, maxa = struct.unpack("<hhhh", e[22:30])
            ch.append({"id": struct.unpack("<H", e[2:4])[0], "label": e[4:20].split(b"\0")[0].decode("latin1"),
                       "unit": e[30:46].split(b"\0")[0].decode("latin1"),
                       "scale": (maxa - mina) / (maxd - mind) if fid == "NEURALCD" and maxd != mind else 1.0})
        dt = np.dtype("<i2" if fid == "NEURALCD" else "<f4")
        row = nch * dt.itemsize
        for off in (hb, hb + 16384 // row * row):          # damaged headers: packet after a 16 KiB stray block
            f.seek(off)
            if f.read(1) == b"\x01":
                break
        n = (size - off - 9) // row                        # one packet per file, from timestamp 0
    h = {"fs": tres / period, "start_utc": struct.unpack("<8H", b[294:310]), "channels": ch, "dtype": dt.str, "n": n}
    return h, np.memmap(p, dt, "r", off + 9, (n, nch))


def local_start(h, stem):
    """Local clock time (s of day) of the recording start: header UTC minus 4 h (CF02, January: 5 h). The header's
    day-of-month field is off by one in most files; take the date from the folder name."""
    _, _, _, _, hh, mm, ss, _ = h["start_utc"]
    return ((hh - (5 if stem[:4] == "CF02" else 4)) % 24) * 3600 + mm * 60 + ss


def read(rel, ids=None, a=0, b=None):
    """Samples [a, b) of channel ids (default all) as float32 (uV for .nf*, mV for .ns*), fill values -> NaN.
    Returns (x, ids). Uses the 'raw N' entry when an id appears twice."""
    h, m = nsx(rel)
    col = {}
    for j, c in enumerate(h["channels"]):
        if not c["label"].startswith("hifreq"):
            col.setdefault(c["id"], j)
    ids = sorted(col) if ids is None else [i for i in ids if i in col]
    j = [col[i] for i in ids]
    raw = np.asarray(m[a:b][:, j])
    x = raw.astype(np.float32) * np.float32([h["channels"][k]["scale"] for k in j])
    x[(raw == -32768) if h["dtype"] == "<i2" else (np.abs(raw) > 1e37)] = np.nan
    return x, ids


def nev(rel):
    """Event file -> {'fs': 30000, 'packets': (ts, id, payload), 'digital': (ts, reason, sma)}. Stimulation packets have
    id >= 5121 (id - 5120 = stimulated channel). The four damaged recordings have empty .nev files."""
    raw = open(path(rel), "rb").read()
    if len(raw) < 336:
        return {"fs": 30000, "packets": np.zeros(0, [("ts", "<u4"), ("id", "<u2")]),
                "digital": np.zeros(0, [("ts", "<u4"), ("reason", "u1")])}
    hb, pk = struct.unpack("<II", raw[12:20])
    pkts = np.frombuffer(raw, [("ts", "<u4"), ("id", "<u2"), ("payload", f"V{pk - 6}")], (len(raw) - hb) // pk, hb)
    dig = pkts[pkts["id"] == 0]
    pay = np.frombuffer(dig["payload"].tobytes(), np.uint8).reshape(len(dig), pk - 6)
    digital = np.zeros(len(dig), [("ts", "<u4"), ("reason", "u1"), ("sma", "<i2", (4,))])
    digital["ts"], digital["reason"] = dig["ts"], pay[:, 0]
    digital["sma"] = np.ascontiguousarray(pay[:, 4:12]).view("<i2")
    return {"fs": struct.unpack("<I", raw[20:24])[0], "packets": pkts, "digital": digital}


def stim_trains(ev, gap=0.12):
    """Stimulation pulses grouped into trains: same electrode set, pulses < gap s apart; steady single pulses (<= 1.2 s
    apart) form one low-rate train. -> [{'t0', 't1' (s on the Ripple clock), 'n', 'rate', 'electrodes'}]."""
    st = ev["packets"][ev["packets"]["id"] >= 5121]
    if not len(st):
        return []
    fs = float(ev["fs"])
    ts, el = st["ts"].astype(np.int64), st["id"].astype(int) - 5120
    o = np.lexsort((el, ts))
    ts, el = ts[o], el[o]
    ut, first, cnt = np.unique(ts, return_index=True, return_counts=True)
    sets = [tuple(el[a:a + c]) for a, c in zip(first, cnt)]
    runs, a = [], 0
    for i in range(1, len(ut) + 1):
        if i == len(ut) or ut[i] - ut[i - 1] > gap * fs or sets[i] != sets[a]:
            runs.append((ut[a:i], sets[a]))
            a = i
    out, i = [], 0
    while i < len(runs):
        pt, e = runs[i]
        j = i
        if len(pt) == 1:
            while j + 1 < len(runs) and len(runs[j + 1][0]) == 1 and runs[j + 1][1] == e:
                g = runs[j + 1][0][0] - runs[j][0][0]
                g0 = runs[i + 1][0][0] - runs[i][0][0]
                if g > 1.2 * fs or abs(g - g0) > 0.03 * g0:
                    break
                j += 1
            pt = np.array([r[0][0] for r in runs[i:j + 1]])
        out.append({"t0": pt[0] / fs, "t1": pt[-1] / fs, "n": len(pt), "electrodes": [int(i) for i in e],
                    "rate": float(fs / np.median(np.diff(pt))) if len(pt) > 1 else np.nan})
        i = j + 1
    return out


def stim_log(rel):
    """Hand-stimulation parameter log -> DataFrame, one row per train in order (no time stamps; match to stim_trains)."""
    import pandas as pd
    return pd.read_csv(path(rel), encoding="latin1", skip_blank_lines=True)


def xfg(rel):
    """Trellis configuration (XML) -> ElementTree root."""
    import xml.etree.ElementTree as ET
    return ET.parse(path(rel)).getroot()


# lab FIFs

def fif(stem, hmm=False):
    """Lab FIF (MNE Raw, not loaded) and its FOG episodes [(start, end)] in s on the raw Ripple clock.
    Values are uV although the unit field says V. MNE_Preprocessed: raw.first_samp = samples cropped from the raw file and
    annotation onsets already count from the raw file's first sample. HMM_Prepared (hmm=True) starts at the crop, so its
    onsets are shifted by the MNE_Preprocessed first_samp."""
    import mne
    f = files(stem)
    raw = mne.io.read_raw_fif(path(f["hmm" if hmm else "fif"]), preload=False, verbose="error")
    off = 0.0
    if hmm:
        off = mne.io.read_raw_fif(path(f["fif"]), preload=False, verbose="error").first_samp / FS
    a = raw.annotations
    return raw, [(o + off, o + off + d) for o, d, s in zip(a.onset, a.duration, a.description) if s == "FOG"]
