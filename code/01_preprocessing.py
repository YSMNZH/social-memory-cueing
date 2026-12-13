"""
Step 01: preprocessing (cleaning) of one subject.

Steps: drop empty channels -> montage -> task blocks -> filter (analysis copy + ICA copy)
       -> bad channels (PyPREP, task blocks only) -> interpolate -> average reference
       -> ICA (extended Infomax) -> ICLabel -> remove artefact components
       -> save cleaned continuous data + ICA + log + figures.

Run:  python 01_preprocessing.py            (subject from config.py)
      python 01_preprocessing.py 02         (another subject)
"""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne_icalabel import label_components
from pyprep import NoisyChannels

import config as cfg
from utils import montage_name, task_only, task_segments


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(raw, subject=cfg.SUBJECT):
    log = {"subject": subject}
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    prefix = cfg.OUT_DIR / f"sub-{subject}"

    # ---- 1. channels without signal -------------------------------------------
    std_uv = raw.get_data().std(axis=1) * 1e6
    flat = [n for n, s in zip(raw.ch_names, std_uv) if s < cfg.FLAT_STD_UV]
    keep_flat = [c for c in flat if c == cfg.ONLINE_REF]
    drop = [n for n in raw.ch_names
            if n in cfg.ALWAYS_DROP or n.startswith(cfg.DROP_PREFIXES)
            or (n in flat and n not in keep_flat)]
    raw.drop_channels(drop)
    say(f"channels in file: {len(raw.ch_names) + len(drop)}; flat: {flat}")
    say(f"dropped: {drop}; flat online reference kept: {keep_flat}")
    log.update(flat_channels=flat, dropped_channels=drop, kept_flat_reference=keep_flat,
               n_channels_after_drop=len(raw.ch_names))

    # ---- 2. electrode positions -----------------------------------------------
    montage = montage_name()
    raw.set_montage(montage, match_case=False, on_missing="warn")
    log["montage"] = montage
    no_pos = [n for n in raw.ch_names
              if not np.isfinite(raw.info["chs"][raw.ch_names.index(n)]["loc"][:3]).all()]
    if no_pos:
        say(f"WARNING: no electrode position for {no_pos} (interpolation will fail for them)")
    log["channels_without_position"] = no_pos

    segs = task_segments(raw)
    used = sum(b - a_ for a_, b in segs)
    say(f"task blocks (s): {[(round(a_), round(b)) for a_, b in segs]}; "
        f"used {used:.0f} of {raw.times[-1]:.0f} s")
    log["task_segments_s"] = [(round(a_, 1), round(b, 1)) for a_, b in segs]
    log["seconds_used"] = round(used, 1)
    log["seconds_total"] = round(float(raw.times[-1]), 1)

    # ---- 3. two filtered copies -----------------------------------------------
    raw_ica = raw.copy()
    say(f"filter analysis copy {cfg.ANALYSIS_BAND} Hz")
    raw.filter(*cfg.ANALYSIS_BAND, verbose="WARNING")
    say(f"filter ICA copy {cfg.ICA_BAND} Hz + notch {cfg.LINE_FREQ} Hz")
    raw_ica.filter(*cfg.ICA_BAND, verbose="WARNING")
    raw_ica.notch_filter(cfg.LINE_FREQ, verbose="WARNING")
    raw_an = raw  # same object, now filtered

    # ---- 4. bad channels (task periods only, ICA copy = high-passed at 1 Hz) ----
    det = task_only(raw_ica, segs)
    if keep_flat:
        det.drop_channels(keep_flat)
    say("PyPREP bad-channel detection ...")
    nc = NoisyChannels(det, do_detrend=False, random_state=cfg.ICA_SEED)
    nc.find_bad_by_nan_flat()
    nc.find_bad_by_deviation(deviation_threshold=cfg.PYPREP_DEVIATION_Z)
    nc.find_bad_by_hfnoise(HF_zscore_threshold=cfg.PYPREP_HF_Z)
    nc.find_bad_by_correlation(correlation_secs=1.0, correlation_threshold=cfg.PYPREP_CORR_THRESHOLD,
                               frac_bad=cfg.PYPREP_CORR_FRAC_BAD)
    reasons = nc.get_bads(as_dict=True)
    bads = list(nc.get_bads())
    del det
    log["bad_channels"] = bads
    log["bad_channel_reasons"] = {k: [str(x) for x in v] for k, v in reasons.items()
                                  if isinstance(v, (list, tuple, np.ndarray)) and len(v)}
    say(f"bad channels: {bads}")
    say(f"reasons: {log['bad_channel_reasons']}")
    if len(bads) > cfg.MAX_BAD_CHANNELS:
        say(f"WARNING: {len(bads)} bad channels; the authors interpolated only 5 in total "
            f"(all participants). Check the reasons above.")

    for r in (raw_an, raw_ica):
        r.info["bads"] = list(bads)
        r.interpolate_bads(reset_bads=True, verbose="WARNING")

    # ---- 5. average reference --------------------------------------------------
    raw_an.set_eeg_reference("average", projection=False, verbose="WARNING")
    raw_ica.set_eeg_reference("average", projection=False, verbose="WARNING")

    # ---- 6. ICA ----------------------------------------------------------------
    n_eeg = len(mne.pick_types(raw_ica.info, eeg=True))
    n_comp = n_eeg - 1 - len(bads)          # -1 average reference, -n interpolated channels
    fit_params = dict(extended=True) if cfg.ICA_METHOD == "infomax" \
        else dict(ortho=False, extended=True)
    say(f"fitting ICA ({cfg.ICA_METHOD}, {n_comp} components) - this is the slow step ...")
    ica = mne.preprocessing.ICA(n_components=n_comp, method=cfg.ICA_METHOD,
                                fit_params=fit_params, random_state=cfg.ICA_SEED,
                                max_iter="auto")
    raw_fit = task_only(raw_ica, segs)
    t0 = time.time()
    ica.fit(raw_fit, decim=cfg.ICA_DECIM, reject=dict(eeg=cfg.ICA_REJECT_UV * 1e-6), verbose="WARNING")
    say(f"ICA fitted in {(time.time() - t0) / 60:.1f} min on {ica.n_samples_} samples")
    log["ica_fit_minutes"] = round((time.time() - t0) / 60, 1)

    # ---- 7. ICLabel ------------------------------------------------------------
    say("ICLabel ...")
    res = label_components(raw_fit, ica, method="iclabel")
    labels, proba = list(res["labels"]), np.asarray(res["y_pred_proba"])
    exclude = [i for i, (lab, p) in enumerate(zip(labels, proba))
               if lab in cfg.ICLABEL_REMOVE and p >= cfg.ICLABEL_THRESHOLD]
    ica.exclude = exclude
    table = [{"component": i, "label": l, "probability": round(float(p), 3),
              "removed": i in exclude} for i, (l, p) in enumerate(zip(labels, proba))]
    log["ica"] = {"method": cfg.ICA_METHOD, "n_components": n_comp,
                  "n_removed": len(exclude), "removed": exclude,
                  "threshold": cfg.ICLABEL_THRESHOLD, "remove_categories": cfg.ICLABEL_REMOVE,
                  "components": table}
    lo, hi = cfg.EXPECTED_COMPONENTS
    say(f"removed {len(exclude)} of {n_comp} components: "
        f"{[(i, labels[i], round(float(proba[i]), 2)) for i in exclude]}")
    if not lo <= len(exclude) <= hi:
        say(f"NOTE: the authors removed {lo}-{hi} components (about 11 on average); "
            f"you removed {len(exclude)}. Check the component maps.")

    # ---- 8. apply to the analysis copy (before/after snapshot for a figure) ----
    eeg_names = [n for n in ("Fp1", "Fpz", "Fz", "Oz") if n in raw_an.ch_names]
    tmax = min(30.0, raw_an.times[-1])
    before = raw_an.copy().crop(0, tmax).pick(eeg_names).get_data() * 1e6
    ica.apply(raw_an, verbose="WARNING")
    after = raw_an.copy().crop(0, tmax).pick(eeg_names).get_data() * 1e6

    # ---- 9. save ---------------------------------------------------------------
    raw_an.save(f"{prefix}_clean-raw.fif", overwrite=True, verbose="WARNING")
    ica.save(f"{prefix}_ica.fif", overwrite=True, verbose="WARNING")
    log["settings"] = {k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in vars(cfg).items()
                       if k.isupper() and not isinstance(v, __import__("pathlib").Path)}
    log["final_n_channels"] = len(raw_an.ch_names)
    log["sfreq"] = raw_an.info["sfreq"]
    log["n_annotations"] = len(raw_an.annotations)
    with open(f"{prefix}_cleaning_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=str)

    say("saved clean-raw.fif, ica.fif and cleaning_log.json; now the figures ...")

    # ---- 10. figures for sanity checks and the slide (errors here do not matter) --
    try:
        _figures(cfg.FIG_DIR / f"sub-{subject}", eeg_names, before, after, raw_an, ica)
    except Exception as err:   # the main results are already saved
        say(f"WARNING: figures failed ({err!r}); run quality_control/plot_ica_components.py separately")

    say(f"DONE. saved to {cfg.OUT_DIR}")
    return raw_an, ica, log


def _figures(prefix, eeg_names, before, after, raw_an, ica):
    t = np.arange(before.shape[1]) / raw_an.info["sfreq"]
    fig, axes = plt.subplots(len(eeg_names), 1, figsize=(11, 2 * len(eeg_names)), sharex=True)
    for ax, name, b, a in zip(np.atleast_1d(axes), eeg_names, before, after):
        ax.plot(t, b, color="0.6", lw=0.6, label="before ICA")
        ax.plot(t, a, color="k", lw=0.6, label="after ICA")
        ax.set_ylabel(f"{name} (uV)")
    np.atleast_1d(axes)[0].legend(loc="upper right", ncol=2)
    np.atleast_1d(axes)[-1].set_xlabel("time (s)")
    fig.savefig(f"{prefix}_before_after_ICA.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    figs = ica.plot_components(show=False)
    figs = figs if isinstance(figs, list) else [figs]
    for k, f in enumerate(figs):
        f.savefig(f"{prefix}_ica_components_{k + 1}.png", dpi=120, bbox_inches="tight")
        plt.close(f)


if __name__ == "__main__":
    subject = sys.argv[1] if len(sys.argv) > 1 else cfg.SUBJECT
    say(f"loading sub-{subject}")
    raw = mne.io.read_raw_brainvision(cfg.vhdr_path(subject), preload=True, verbose="WARNING")
    clean(raw, subject)
