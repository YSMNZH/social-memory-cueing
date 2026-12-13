"""
Verify the preprocessing (step 01) against the raw recording (needs on003702/sub-XX/eeg, see README).

1. Which dropped channels really carry no signal?
2. raw -> same filter / reference -> saved ICA applied -> identical to the saved clean file?
3. Re-run PyPREP: does it again find no bad channel, and how close are AF7 and C6?
4. Re-run ICLabel on the saved ICA: same labels?
5. Posterior power: before ICA, after our ICA, and in the authors' cleaned data (same trials).

Run:  python quality_control/verify_preprocessing.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from utils import authors_epochs, montage_name, task_only, task_segments

mne.set_log_level("ERROR")
sub = sys.argv[1] if len(sys.argv) > 1 else cfg.SUBJECT
log = json.load(open(cfg.OUT_DIR / f"sub-{sub}_cleaning_log.json", encoding="utf-8"))
out = {}

raw = mne.io.read_raw_brainvision(cfg.vhdr_path(sub), preload=True)
segs = task_segments(raw)
print("--- 1. dropped channels, SD in uV (whole recording | task blocks)")
task = task_only(raw.copy().pick(log["dropped_channels"]), segs)
for c in log["dropped_channels"]:
    print(f"   {c:6s} {raw.get_data(picks=[c]).std() * 1e6:10.4f} | {task.get_data(picks=[c]).std() * 1e6:10.4f}")

raw.drop_channels(log["dropped_channels"])
raw.set_montage(montage_name(), match_case=False)
before = raw.copy().filter(*cfg.ANALYSIS_BAND).set_eeg_reference("average", projection=False)
clean = mne.io.read_raw_fif(cfg.OUT_DIR / f"sub-{sub}_clean-raw.fif", preload=True)
ica = mne.preprocessing.read_ica(cfg.OUT_DIR / f"sub-{sub}_ica.fif")
redo = ica.apply(before.copy())
diff = np.abs(redo.get_data() - clean.get_data()).max() * 1e6
print(f"--- 2. excluded in ICA file == log: {sorted(ica.exclude) == sorted(log['ica']['removed'])}; "
      f"largest difference to the saved clean file: {diff:.4f} uV")

raw_ica = raw.copy().filter(*cfg.ICA_BAND).notch_filter(cfg.LINE_FREQ)
from pyprep import NoisyChannels
nc = NoisyChannels(task_only(raw_ica, segs), do_detrend=False, random_state=cfg.ICA_SEED)
nc.find_bad_by_nan_flat()
nc.find_bad_by_deviation(deviation_threshold=cfg.PYPREP_DEVIATION_Z)
nc.find_bad_by_hfnoise(HF_zscore_threshold=cfg.PYPREP_HF_Z)
nc.find_bad_by_correlation(correlation_secs=1.0, correlation_threshold=cfg.PYPREP_CORR_THRESHOLD,
                           frac_bad=cfg.PYPREP_CORR_FRAC_BAD)
print("--- 3. PyPREP bad channels:", nc.get_bads(),
      "| with the PREP default frac_bad=0.01:", end=" ")
nc2 = NoisyChannels(task_only(raw_ica, segs), do_detrend=False, random_state=cfg.ICA_SEED)
nc2.find_bad_by_correlation(correlation_secs=1.0, correlation_threshold=cfg.PYPREP_CORR_THRESHOLD, frac_bad=0.01)
print(nc2.get_bads())
for key in ("bad_by_deviation", "bad_by_hf_noise"):
    z = nc._extra_info[key].get("robust_channel_deviations", nc._extra_info[key].get("hf_noise_zscores"))
    if z is not None:
        o = np.argsort(-np.asarray(z))[:5]
        print(f"   highest z, {key}:", [(nc.ch_names_original[i], round(float(z[i]), 1)) for i in o])

raw_ica.set_eeg_reference("average", projection=False)
from mne_icalabel import label_components
res = label_components(task_only(raw_ica, segs), ica, method="iclabel")
old = [c["label"] for c in log["ica"]["components"]]
same = sum(a == b for a, b in zip(old, res["labels"]))
redo_ex = [i for i, (l, p) in enumerate(zip(res["labels"], res["y_pred_proba"]))
           if l in cfg.ICLABEL_REMOVE and p >= cfg.ICLABEL_THRESHOLD]
print(f"--- 4. ICLabel: {same}/{len(old)} labels identical; same components removed: "
      f"{redo_ex == log['ica']['removed']}")

print("--- 5. posterior ROI power (uV^2/Hz) on the final trials")
ep = mne.read_epochs(cfg.OUT_DIR / f"sub-{sub}_epochs-epo.fif")
ep_before = mne.Epochs(before, ep.events, ep.event_id, ep.tmin, ep.tmax, baseline=None, preload=True,
                       metadata=ep.metadata)
sets = {"before ICA": ep_before, "after our ICA": ep, "authors' cleaned": authors_epochs(ep)}
colors = {"before ICA": "#999999", "after our ICA": "#2a78d6", "authors' cleaned": "#eb6834"}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True, layout="constrained")
for ax, (region, picks) in zip(axes, {"posterior ROI": cfg.ROI,
                                      "frontal": ["Fp1", "Fpz", "Fp2", "AF3", "AF4", "Fz"]}.items()):
    for name, e in sets.items():
        psd = e.copy().crop(-1, 6).compute_psd("welch", fmin=1, fmax=40, n_fft=1000, picks=picks)
        p = psd.get_data().mean(axis=(0, 1)) * 1e12
        ax.semilogy(psd.freqs, p, color=colors[name], lw=2, label=name)
        b = {k: p[(psd.freqs >= lo) & (psd.freqs <= hi)].mean()
             for k, (lo, hi) in {**cfg.BANDS, "beta": (15, 30)}.items()}
        print(f"   {region:14s} {name:18s}", {k: round(float(v), 2) for k, v in b.items()})
    ax.set_title(region, loc="left", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("frequency (Hz)")
axes[0].set_ylabel("power (µV²/Hz)")
axes[0].legend(frameon=False, fontsize=9)
fig.savefig(cfg.FIG_DIR / f"sub-{sub}_psd_three_versions.png", dpi=170)
