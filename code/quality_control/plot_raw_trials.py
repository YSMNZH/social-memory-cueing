"""One raw avatar and one raw stick trial with the recorded triggers (Milestone 2 figure)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find config.py in code/

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

import config as cfg

vhdr = cfg.vhdr_path()
raw = mne.io.read_raw_brainvision(vhdr, preload=True)
sf = raw.info["sfreq"]
events, event_id = mne.events_from_annotations(raw)

wanted = ["Fz", "Cz", "Pz", "Oz", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
picks = [c for c in wanted if c in raw.ch_names]
raw_vis = raw.copy().pick(picks).filter(0.5, 40.0)    # display only

labels = ["Cue", "Targets", "Maintenance", "Probe", "Resp 1", "Q2", "Resp 2"]
cues = {"avatar": 3021, "stick": 3041}

for cue_name, base in cues.items():
    ids = [event_id[f"Stimulus/s{base + k}"] for k in range(7)]
    ev = events[np.isin(events[:, 2], ids)]
    trial = None
    for i in range(35, len(ev) - 6):                  # first complete trial after the first few
        if np.array_equal(ev[i:i + 7, 2], ids):
            trial = ev[i:i + 7]
            break
    if trial is None:
        print("No complete trial found for", cue_name)
        continue

    start, end = trial[0, 0] / sf, trial[-1, 0] / sf
    i0, i1 = int((start - 1) * sf), int((end + 1.5) * sf)
    data, times = raw_vis[:, i0:i1]
    t = times - start                                  # 0 = cue onset
    step = 100e-6
    n = len(picks)

    fig, ax = plt.subplots(figsize=(12, 6))
    for k in range(n):
        ax.plot(t, data[k] - data[k].mean() + (n - k) * step, lw=0.6, color="k")
    ax.set_yticks([(n - k) * step for k in range(n)])
    ax.set_yticklabels(picks)
    for j, (lab, e) in enumerate(zip(labels, trial)):
        x = e[0] / sf - start
        ax.axvline(x, color="tab:red", lw=1, alpha=0.7)
        ax.text(x, (n + 1.2 + (j % 2) * 0.9) * step, lab, ha="center", fontsize=9, color="tab:red")
    ax.axvline(3.0, ls="--", color="gray", lw=1)
    ax.text(2.95, (n + 3.0) * step, "Cue shift (3 s, from design)", ha="right", va="center", fontsize=8, color="gray")
    ax.set_ylim(0, (n + 3.5) * step)
    ax.set_xlabel("Time from cue onset (s)")
    ax.set_ylabel("Channel (spacing = 100 µV)")
    ax.set_title(f"sub-01, continuous EEG (0.5-40 Hz, display only), one {cue_name} trial")
    fig.savefig(cfg.FIG_DIR / f"continuous_sub01_{cue_name}.png", dpi=200, bbox_inches="tight")
    print("Saved", cue_name)
