"""
Are the avatar trials rejected in step 02 caused by a component that step 01 kept?
Removes the borderline components IC8 (muscle 0.65) and IC3 (brain 0.48) on top of the saved
ICA solution and repeats the amplitude check and the time-frequency analysis. Saved files are not changed.

Run:  python quality_control/verify_borderline_components.py
"""
import importlib
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

tf = importlib.import_module("03_time_frequency")   # file names that start with a number need this

mne.set_log_level("ERROR")
SUB, LIMIT_UV = "01", 250
raw = mne.io.read_raw_fif(cfg.OUT_DIR / f"sub-{SUB}_clean-raw.fif", preload=True)
ica = mne.preprocessing.read_ica(cfg.OUT_DIR / f"sub-{SUB}_ica.fif")
ica.exclude = []                      # the saved data already lacks the 24 removed components
kept = pd.read_csv(cfg.OUT_DIR / f"sub-{SUB}_trial_metadata.csv")
rejected = pd.read_csv(cfg.OUT_DIR / f"sub-{SUB}_rejected_trials.csv")
md = pd.concat([kept, rejected]).sort_values("cue_sample").reset_index(drop=True)
events = np.c_[md.cue_sample, np.zeros(len(md), int), np.where(md.cue == "avatar", 3021, 3041)]
rej = md.trial_id.isin(rejected.trial_id).to_numpy()

rows = []
for name, extra in {"as saved": [], "also remove IC8": [8], "also remove IC3": [3],
                    "also remove IC3 + IC8": [3, 8]}.items():
    r = raw.copy()
    if extra:
        ica.apply(r, exclude=extra)
    ep = mne.Epochs(r, events, {"avatar": 3021, "stick": 3041}, -1.5, 7.0, baseline=None, metadata=md,
                    preload=True)
    ptp = np.ptp(ep.get_data(), axis=2) * 1e6
    mx = ptp.max(axis=1)
    worst = pd.Series(np.array(ep.ch_names)[ptp.argmax(axis=1)]).value_counts().head(3).to_dict()
    print(f"\n{name}: {int((mx > LIMIT_UV).sum())} of 210 trials > {LIMIT_UV} uV, "
          f"{int((mx > 150).sum())} > 150 uV; the 10 rejected trials now at median {np.median(mx[rej]):.0f} uV; "
          f"channel with the largest amplitude: {worst}")
    tab = tf.window_table(tf.analyse(ep[mx <= LIMIT_UV], n_boot=1000)).assign(run=name)
    rows.append(tab)
tab = pd.concat(rows)
tab.round(3).to_csv(cfg.OUT_DIR / f"sub-{SUB}_borderline_ICs.csv", index=False)
print(tab[tab.window == "encoding"][["run", "cue", "band", "valid_db", "invalid_db", "valid_minus_invalid_db",
      "ci95_low", "ci95_high", "n_valid", "n_invalid"]].round(2).to_string(index=False))
