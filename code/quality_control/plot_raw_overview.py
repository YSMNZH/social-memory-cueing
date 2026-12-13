"""Overview of the raw recording: channels, event counts, first seconds (Milestone 2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find config.py in code/

import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import mne

import config as cfg

vhdr = cfg.vhdr_path()
raw = mne.io.read_raw_brainvision(vhdr, preload=True)

print(raw.info)
print("Duration (min):", raw.times[-1] / 60)
print(raw.ch_names)

events, event_id = mne.events_from_annotations(raw)
print(event_id)
inv = {v: k for k, v in event_id.items()}
print(collections.Counter(inv[c] for c in events[:, 2]))

# first cue onset (avatar s3021 or stick s3041)
cue_ids = [v for k, v in event_id.items() if k.endswith(("3021", "3041"))]
cue_times = events[np.isin(events[:, 2], cue_ids), 0] / raw.info["sfreq"]
t0 = cue_times[0] if len(cue_times) else 0.0

raw_vis = raw.copy().filter(0.5, 40.0)   # display only
fig = raw_vis.plot(events=events, event_id=event_id,
                   start=max(t0 - 1, 0), duration=15, n_channels=20,
                   scalings=dict(eeg=60e-6), show=False)
fig.savefig(cfg.FIG_DIR / "continuous_sub01.png", dpi=200, bbox_inches="tight")
print("Saved plot")
