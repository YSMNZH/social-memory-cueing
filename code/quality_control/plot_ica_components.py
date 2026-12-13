"""Topographies of all ICA components (grey titles = removed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find config.py in code/

import matplotlib
matplotlib.use("Agg")
import mne

import config as cfg

ica = mne.preprocessing.read_ica(cfg.OUT_DIR / f"sub-{cfg.SUBJECT}_ica.fif")
figs = ica.plot_components(show=False)
figs = figs if isinstance(figs, list) else [figs]
for k, f in enumerate(figs):
    f.savefig(cfg.FIG_DIR / f"sub-{cfg.SUBJECT}_ica_components_{k + 1}.png", dpi=120, bbox_inches="tight")
print("saved", len(figs), "figures")
