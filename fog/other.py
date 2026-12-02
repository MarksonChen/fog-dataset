"""Recording sheets, impedance tests, BCI files (BrainVision, OpenViBE .ov) and the lab's analysis products."""
import json
import os
import re

import numpy as np

from fog.io import path


def sheet(rel, header=2):
    """Recording sheet (.xlsx) -> DataFrame. RECORDINGS_CF01 / CF02_recording_sheet: the table header is row 2, the
    code legends row 1 (task codes differ between the two sheets). Electrode maps: header=0."""
    import pandas as pd
    return pd.read_excel(path(rel), header=header).dropna(how="all")


def impedance(rel):
    """Impedance test (1 kHz, 10 nA) -> DataFrame: Ripple channel id (32 x (front end - 1) + pin), kOhm (open ~3.4e35)."""
    import pandas as pd
    rows = []
    for line in open(path(rel), encoding="latin1"):
        m = re.search(r"Nip\d+:([A-Z])-(\d+)-(\d+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s+(\S+)", line)
        if m and not line.startswith("#"):
            rows.append({"id": 32 * (int(m[2]) - 1) + int(m[3]), "port": m[1], "front_end": m[4], "kohm": float(m[5])})
    return pd.DataFrame(rows)


def brainvision(vhdr):
    """BCI session in BrainVision format (CF05; same signal as the .ov): MNE Raw. Channel k = Ripple id k + 1, 2 kHz."""
    import mne
    for ext in (".eeg", ".vmrk"):
        path(vhdr[:-5] + ext)                                     # fetch the companions next to the header
    return mne.io.read_raw_brainvision(path(vhdr), preload=False, verbose="error")


# OpenViBE .ov (EBML; ids are extended vints)
C_HEADER, C_TYPE, C_BUFFER = 0xF59505AB3684C8D8, 0x732EC1D1FE904087, 0x2E60AD1887A29BDF
C_INDEX, C_START, C_END = 0x30A56D8AB9C12238, 0x093E6A0AC5A9467B, 0x8B5CCCD9C5024F29
T_SIGNAL, T_STIM = 0x5BA36127195FEAE1, 0x6F752DD0082A321E
K_HEADER, K_BUFFER, SIG_HEADER, SIG_RATE = 0x2B395F108ADFAE, 0xCF210102375310, 0x7855DE3748D375, 0x141C430C37006B
MAT_HEADER, MAT_DIM, MAT_SIZE, MAT_LABEL = 0x72F5607ED2CBED, 0xE3C03A7D5141, 0x1302F736D8438A, 0x153E40190227E0
MAT_BUFFER, MAT_RAW = 0x12066308FBC165, 0xB18C10427D098C
STIM_BUFFER, STIM_ONE, STIM_ID = 0x6DEABE7FC05A20, 0x16EAC629FBCAA1, 0x6FA5DB4BAC31E9
STIM_DATE, STIM_DUR = 0xB866D814DA5374, 0x14EE055F87FBCC9C


def _vint(b, i, ident):
    z = 0
    while ident and b[i + z] == 0:                               # a leading zero byte extends an id by 8 bits
        z += 1
    k = 0
    while not b[i + z] & (0x80 >> k):
        k += 1
    n = 8 * z + k + 1
    return int.from_bytes(b[i + z:i + n], "big") & ((1 << (8 * (n - z) - k - 1)) - 1), n


def _elements(b, s, e):
    while s < e:
        eid, n1 = _vint(b, s, True)
        size, n2 = _vint(b, s + n1, False)
        yield eid, s + n1 + n2, size
        s += n1 + n2 + size


def _find(b, s, e, *ids):
    out = []
    for eid, d, n in _elements(b, s, e):
        if eid == ids[0]:
            out += [(d, n)] if len(ids) == 1 else _find(b, d, d + n, *ids[1:])
    return out


def openvibe(rel):
    """OpenViBE stream file (.ov) -> {'fs', 'labels', 'x' (channels, samples), 'stims' (n, 3: time s, code, duration s)}.
    Channel k = Ripple id k + 1; 2 kHz. Times are 32.32 fixed point. Stimulation codes, e.g. 0x301/0x302 = left/right cue."""
    b = open(path(rel), "rb").read()
    u = lambda d, n: int.from_bytes(b[d:d + n], "big")
    types = [u(*x) for x in _find(b, 0, len(b), C_HEADER, C_TYPE)]
    out, x = {"fs": None, "labels": [], "stims": []}, []
    for d, n in _find(b, 0, len(b), C_BUFFER):
        parts = list(_elements(b, d, d + n))
        idx = next(u(p, q) for e, p, q in parts if e == C_INDEX)
        cd, cn = next((p, q) for e, p, q in parts if e not in (C_INDEX, C_START, C_END))
        if types[idx] == T_SIGNAL:
            for r in _find(b, cd, cd + cn, K_HEADER, SIG_HEADER, SIG_RATE):
                out["fs"] = u(*r)
            dims = _find(b, cd, cd + cn, K_HEADER, MAT_HEADER, MAT_DIM)
            if dims:
                out["labels"] = [b[p:p + q].decode("latin1") for p, q in _find(b, dims[0][0], sum(dims[0]), MAT_LABEL)]
            for p, q in _find(b, cd, cd + cn, K_BUFFER, MAT_BUFFER, MAT_RAW):
                x.append(np.frombuffer(b, "<f8", q // 8, p).reshape(len(out["labels"]), -1).astype(np.float32))
        elif types[idx] == T_STIM:
            for p, q in _find(b, cd, cd + cn, K_BUFFER, STIM_BUFFER, STIM_ONE):
                f = {e: u(p2, q2) for e, p2, q2 in _elements(b, p, p + q)}
                out["stims"].append((f.get(STIM_DATE, 0) / 2 ** 32, f.get(STIM_ID, -1), f.get(STIM_DUR, 0) / 2 ** 32))
    out["x"] = np.concatenate(x, 1) if x else np.zeros((0, 0), np.float32)
    out["stims"] = np.array(out["stims"], float).reshape(-1, 3)
    return out


# lab analysis products

def xgb_predictions(patient, kind="window"):
    """The lab's XGBoost leave-one-recording-out predictions (kind 'window' or 'episode') -> DataFrame.
    'recording' names the HMM_Prepared FIF; window rows: time_sec, y_true_fog, p_fog, state_true... Do not score CF05."""
    import pandas as pd
    return pd.read_csv(path(f"{patient}/XGBoost_classifiers/loro_{kind}_predictions.csv"))


def load(rel):
    """Any other file by extension: .npy/.npz (numpy, no pickles), .csv (pandas), .json, .xlsx, text (.yml .cfg .xml .lua
    .py .md .txt). Pickled models (.pkl .joblib .pt .h5) and media (.pdf .png .html .zip) return their local path:
    unpickling runs code. HMM state series hold one state per 7.5 kHz sample although the folders say 250 Hz."""
    p, ext = path(rel), os.path.splitext(rel)[1].lower()
    if ext in (".npy", ".npz"):
        return np.load(p, allow_pickle=False)
    if ext == ".csv":
        import pandas as pd
        return pd.read_csv(p)
    if ext == ".json":
        return json.load(open(p))
    if ext == ".xlsx":
        return sheet(rel, header=0)
    if ext in (".yml", ".cfg", ".xml", ".lua", ".py", ".md", ".txt", ""):
        return open(p, encoding="latin1").read()
    return p
