"""
Does the time-frequency result depend on our choices? Same trials, same analysis, one thing changed at a time:
  main            our pipeline (3 cycles, 250 uV, total power)
  authors_data    the authors' own cleaned data (manual ICA, 0.5-36 Hz) for exactly the same trials
  induced         evoked response (condition average) subtracted from every trial first
  cycles_f/2      frequency-dependent wavelets (f/2 cycles, at least 3)
  reject_150uV    stricter artefact threshold

Run after 03_time_frequency.py:  python quality_control/verify_robustness.py
"""
import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from utils import authors_epochs

tf = importlib.import_module("03_time_frequency")   # file names that start with a number need this

mne.set_log_level("ERROR")


def induced(epochs):
    ep = epochs.copy().load_data()
    data = ep.get_data()
    for cond in ep.metadata["condition"].unique():
        m = (ep.metadata["condition"] == cond).to_numpy()
        data[m] -= data[m].mean(axis=0, keepdims=True)
    return mne.EpochsArray(data, ep.info, events=ep.events, event_id=ep.event_id, tmin=ep.tmin,
                           metadata=ep.metadata)


def main(subject):
    ep = mne.read_epochs(cfg.OUT_DIR / f"sub-{subject}_epochs-epo.fif")
    ptp = np.ptp(ep.get_data(), axis=2).max(axis=1) * 1e6
    runs = {"main": ep, "authors_data": authors_epochs(ep), "induced": induced(ep),
            "cycles_f/2": ep, "reject_150uV": ep[ptp <= 150]}
    tables, maps = [], {}
    for name, e in runs.items():
        keep = cfg.TFR_CYCLES
        if name == "cycles_f/2":
            cfg.TFR_CYCLES = np.maximum(3, np.arange(cfg.TFR_FMIN, cfg.TFR_FMAX + 1) / 2)
        res = tf.analyse(e, n_boot=1000)
        cfg.TFR_CYCLES = keep
        tables.append(tf.window_table(res).assign(run=name))
        maps[name] = np.stack([res["db"][k][res["roi"]].mean(axis=0) for k in sorted(res["db"])])
        r = np.corrcoef(maps["main"].ravel(), maps[name].ravel())[0, 1]
        print(f"{name:14s} {len(e)} trials, ROI time-frequency maps correlate with main: r = {r:.2f}")
    tab = pd.concat(tables)
    tab.round(3).to_csv(cfg.OUT_DIR / f"sub-{subject}_robustness.csv", index=False)
    enc = tab[tab.window.isin(["encoding", "maintenance"])]
    print(enc[["run", "cue", "band", "window", "valid_db", "invalid_db", "valid_minus_invalid_db", "ci95_low",
               "ci95_high", "n_valid", "n_invalid"]].round(2).to_string(index=False))
    print("\nCIs that exclude 0:\n", tab[tab.ci_excludes_0][["run", "cue", "band", "window",
          "valid_minus_invalid_db", "ci95_low", "ci95_high"]].round(2).to_string(index=False))

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=True, sharex=True, layout="constrained")
    for ax, (band, cue) in zip(axes, [(b, c) for b in cfg.BANDS for c in tf.CUES]):
        d = tab[(tab.window == "encoding") & (tab.band == band) & (tab.cue == cue)]
        y = np.arange(len(d))[::-1]
        ax.axvline(0, color="#c2c2c2", lw=1)
        ax.hlines(y, d.ci95_low, d.ci95_high, color="#2a78d6", lw=2)
        ax.plot(d.valid_minus_invalid_db, y, "o", color="#2a78d6", ms=8)
        ax.set_yticks(y, d.run)
        ax.set_title(f"{cue}: {band}", loc="left", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("valid − invalid (dB), 95 % CI")
    fig.savefig(cfg.FIG_DIR / f"sub-{subject}_robustness_encoding.png", dpi=170)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else cfg.SUBJECT)
