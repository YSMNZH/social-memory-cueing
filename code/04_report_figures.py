"""
Step 04: compact figures for the milestone slide (needs the raw recording for the 'before' traces).

Run after steps 01 to 03:  python 04_report_figures.py
"""
import importlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

import config as cfg
from utils import authors_epochs, montage_name

tf = importlib.import_module("03_time_frequency")   # file names that start with a number need this

mne.set_log_level("ERROR")
sub = sys.argv[1] if len(sys.argv) > 1 else cfg.SUBJECT
log = json.load(open(cfg.OUT_DIR / f"sub-{sub}_cleaning_log.json", encoding="utf-8"))
epochs = mne.read_epochs(cfg.OUT_DIR / f"sub-{sub}_epochs-epo.fif")

# ---- 1. before vs after ICA in one plot, first avatar trial after epoching
raw = mne.io.read_raw_brainvision(cfg.vhdr_path(sub), preload=True)
raw.drop_channels(log["dropped_channels"]).set_montage(montage_name(), match_case=False)
raw.filter(*cfg.ANALYSIS_BAND).set_eeg_reference("average", projection=False)
clean = mne.io.read_raw_fif(cfg.OUT_DIR / f"sub-{sub}_clean-raw.fif", preload=True)
md = epochs.metadata
trial = md[md.cue == "avatar"].iloc[0]
sf = raw.info["sfreq"]
i0, i1 = int(trial.cue_sample - 1 * sf), int(trial.cue_sample + 6 * sf)
chans = ["Fp1", "F7", "Fz", "T8", "Cz", "Pz", "Oz"]
t = np.arange(i0, i1) / sf - trial.cue_sample / sf
fig, ax = plt.subplots(figsize=(4.7, 2.85), layout="constrained")
step = 90
for k, c in enumerate(chans):
    y0 = -k * step
    for r, col, lw, lab in ((raw, "#1a1a1a", 0.7, "before ICA"), (clean, "#e34948", 0.9, "after ICA")):
        y = r.get_data(picks=[c], start=i0, stop=i1)[0] * 1e6
        ax.plot(t, y - np.median(y) + y0, color=col, lw=lw, label=lab if k == 0 else None)
ax.set_yticks([-k * step for k in range(len(chans))], chans)
ax.set_ylim(-(len(chans) - 0.3) * step, step * 1.6)
ax.set_xlim(t[0], t[-1])
ax.set_xlabel(f"time from cue onset (s); channel spacing {step} µV")
ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
fig.savefig(cfg.FIG_DIR / f"sub-{sub}_slide_before_after.png", dpi=200)

# ---- 2. ICA: typical components and the ones we are unsure about
ica = mne.preprocessing.read_ica(cfg.OUT_DIR / f"sub-{sub}_ica.fif")
comps = log["ica"]["components"]
show = [0, 1, 6, 13, 15, 3, 8, 12, 27, 42]
fig, axes = plt.subplots(2, 5, figsize=(5.2, 3.0), layout="constrained")
ica.plot_components(picks=show, axes=axes.ravel(), show=False, colorbar=False)
for ax, i in zip(axes.ravel(), show):
    c = comps[i]
    ax.set_title(f"IC{i}: {c['label'].replace(' artifact', '').replace('channel noise', 'noise')} {c['probability']:.2f}\n"
                 f"{'REMOVED' if c['removed'] else 'kept'}", fontsize=7,
                 color="#c0392b" if c["removed"] else "#191919")
fig.savefig(cfg.FIG_DIR / f"sub-{sub}_slide_ica.png", dpi=200)
plt.close("all")

# ---- 3. did the cleaning work? frontal spectrum in three versions, same trials
before = mne.Epochs(raw, epochs.events, epochs.event_id, epochs.tmin, epochs.tmax, baseline=None, preload=True)
fig, ax = plt.subplots(figsize=(3.4, 2.85), layout="constrained")
for name, e, col in (("before ICA", before, "#8a8a8a"), ("ours (ICLabel)", epochs, "#2a78d6"),
                     ("authors (by hand)", authors_epochs(epochs), "#eb6834")):
    psd = e.copy().crop(-1, 6).compute_psd("welch", fmin=1, fmax=35, n_fft=1000,
                                           picks=["Fp1", "Fpz", "Fp2", "AF3", "AF4", "Fz"])
    ax.semilogy(psd.freqs, psd.get_data().mean(axis=(0, 1)) * 1e12, color=col, lw=2, label=name)
ax.set_xlabel("frequency (Hz), frontal channels")
ax.set_ylabel("power (µV²/Hz)")
ax.legend(frameon=False, fontsize=8.5)
fig.savefig(cfg.FIG_DIR / f"sub-{sub}_slide_psd.png", dpi=200)

# ---- 4. main analysis in slide size
res = tf.analyse(epochs)
tf.fig_courses(res, cfg.FIG_DIR / f"sub-{sub}_slide_timecourses.png", figsize=(7.4, 4.0))
tf.fig_tfr(res, cfg.FIG_DIR / f"sub-{sub}_slide_tfr.png", figsize=(9, 4.6))
tf.fig_topo(res, cfg.FIG_DIR / f"sub-{sub}_slide_topographies.png", figsize=(9, 3.6))
plt.close("all")

# ---- 5. response to the memory targets: butterfly plot (same trials as the main analysis)
# Rationale: locked to the recorded target markers, not to "cue + 3.5 s", because the onset varies by about 10 ms.
events, event_id = mne.events_from_annotations(clean, event_id={"Stimulus/s3022": 3022, "Stimulus/s3042": 3042})
first_after_cue = np.searchsorted(events[:, 0], md.cue_sample.to_numpy())
targets = events[first_after_cue]
delay = (targets[:, 0] - md.cue_sample.to_numpy()) / sf
assert (np.abs(delay - 3.5) < 0.05).all(), "target marker missing in a trial"
target_epochs = mne.Epochs(clean, targets, {"avatar": 3022, "stick": 3042}, tmin=-0.2, tmax=0.8,
                           baseline=(-0.2, 0), metadata=md.reset_index(drop=True), preload=True)
assert len(target_epochs) == len(epochs)

fig, ax = plt.subplots(figsize=(4.1, 2.0), layout="constrained")
target_epochs.average().plot(axes=ax, spatial_colors=True, gfp=True, show=False, selectable=False,
                             time_unit="s", titles="")
ax.axvline(0, color="#555555", lw=0.8)
ax.set_title("")
ax.set_xlabel("time from target onset (s)")
fig.savefig(cfg.FIG_DIR / f"sub-{sub}_slide_butterfly.png", dpi=200)

ev = target_epochs.average()
print("butterfly:", ev.nave, "trials; largest GFP at", ev.times[ev.data.std(axis=0).argmax()], "s")

print("saved slide figures to", cfg.FIG_DIR)
