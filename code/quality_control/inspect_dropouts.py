"""Where are the flat (dropout) stretches of the channels PyPREP flagged, and where are the breaks?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find config.py in code/

import json

import mne
import numpy as np

import config as cfg


def ranges(mask):
    idx = np.flatnonzero(mask)
    out = []
    if len(idx) == 0:
        return out
    start = prev = idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            out.append((int(start), int(prev + 1)))
            start = i
        prev = i
    out.append((int(start), int(prev + 1)))
    return out


def diagnose(raw, flagged):
    sf = int(raw.info["sfreq"])
    picks = [c for c in flagged if c in raw.ch_names]
    data = raw.get_data(picks=picks) * 1e6
    n_win = data.shape[1] // sf
    sd = data[:, : n_win * sf].reshape(len(picks), n_win, sf).std(axis=2)
    flat = sd < 0.01
    print(f"recording length: {raw.times[-1]:.0f} s")
    print("share of 1-s windows that are flat, per flagged channel:")
    for c, f in zip(picks, flat):
        print(f"   {c}: {100 * f.mean():.1f} %")
    r = ranges(flat.any(axis=0))
    print(f"seconds where at least one flagged channel is flat: {len(r)} stretch(es)")
    for a, b in r[:12]:
        print(f"   {a} - {b} s  ({b - a} s)")
    ev, ev_id = mne.events_from_annotations(raw, verbose="WARNING")
    inv = {v: k for k, v in ev_id.items()}
    t = np.sort(np.array([(e[0] - raw.first_samp) / raw.info["sfreq"] for e in ev if "/s30" in inv[e[2]]]))
    print(f"first / last task marker: {t[0]:.0f} s / {t[-1]:.0f} s")
    gaps = np.diff(t)
    for i in np.flatnonzero(gaps > 30):
        print(f"event-free gap (break): {t[i]:.0f} -> {t[i + 1]:.0f} s  ({gaps[i]:.0f} s)")


if __name__ == "__main__":
    log = json.load(open(cfg.OUT_DIR / f"sub-{cfg.SUBJECT}_cleaning_log.json", encoding="utf-8"))
    if not log["bad_channels"]:
        print("No bad channels in the log, nothing to check.")
        raise SystemExit(0)
    raw = mne.io.read_raw_brainvision(cfg.vhdr_path(), preload=True, verbose="WARNING")
    diagnose(raw, log["bad_channels"])
