"""Did ICA remove brain signal? Compare power BEFORE vs AFTER ICA in the first task block.
'Before' = same steps without ICA (channels dropped, 0.5-40 Hz, average reference). Takes ~2 minutes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find config.py in code/

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

import config as cfg

log = json.load(open(cfg.OUT_DIR / f"sub-{cfg.SUBJECT}_cleaning_log.json", encoding="utf-8"))
if log["bad_channels"]:
    print("NOTE: channels were interpolated; 'before' below is only approximate:", log["bad_channels"])
a, b = log["task_segments_s"][0]                     # first task block (seconds)

before = mne.io.read_raw_brainvision(cfg.vhdr_path(cfg.SUBJECT), preload=True, verbose="WARNING")
before.drop_channels(log["dropped_channels"])
before.filter(*cfg.ANALYSIS_BAND, verbose="WARNING")
before.set_eeg_reference("average", projection=False, verbose="WARNING")
before.crop(a, b)
after = mne.io.read_raw_fif(cfg.OUT_DIR / f"sub-{cfg.SUBJECT}_clean-raw.fif", preload=True, verbose="WARNING")
after.crop(a, b)

groups = {"occipital/parietal": ["Oz", "O1", "O2", "POz", "Pz"],
          "frontal": ["Fz", "F3", "F4", "Fp1", "Fp2"]}
bands = {"theta 3-7 Hz": (3, 7), "alpha 8-12 Hz": (8, 12), "beta 20-30 Hz": (20, 30)}
fig, ax = plt.subplots(figsize=(8, 4.5))
print(f"{'group':20s} {'band':14s} {'before':>9s} {'after':>9s} {'change':>8s}   (uV^2/Hz)")
for color, (label, names) in zip(("C0", "C1"), groups.items()):
    picks = [n for n in names if n in after.ch_names]
    res = {}
    for tag, r in (("before", before), ("after", after)):
        psd = r.compute_psd(method="welch", fmin=1, fmax=40, n_fft=2048, picks=picks, verbose="WARNING")
        res[tag] = (psd.freqs, psd.get_data().mean(axis=0) * 1e12)
    ax.semilogy(*res["before"], color=color, ls="--", lw=1, label=f"{label} before ICA")
    ax.semilogy(*res["after"], color=color, lw=1.5, label=f"{label} after ICA")
    for bname, (lo, hi) in bands.items():
        f = res["after"][0]
        m = (f >= lo) & (f <= hi)
        pb, pa = res["before"][1][m].mean(), res["after"][1][m].mean()
        print(f"{label:20s} {bname:14s} {pb:9.2f} {pa:9.2f} {100 * (pa - pb) / pb:7.0f} %")
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("power (uV^2/Hz)")
ax.legend(fontsize=8)
fig.savefig(cfg.FIG_DIR / f"sub-{cfg.SUBJECT}_psd_before_after.png", dpi=150, bbox_inches="tight")
print("saved", cfg.FIG_DIR / f"sub-{cfg.SUBJECT}_psd_before_after.png")
