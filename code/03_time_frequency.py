"""
Step 03: time-frequency analysis of one subject.

Steps: epochs from step 02 -> Morlet power per trial -> average per condition -> dB baseline
       -> alpha / theta in a posterior ROI, valid vs invalid per cue -> tables + figures.

Run:  python 03_time_frequency.py            (subject from config.py)
      python 03_time_frequency.py 02         (another subject)

One subject gives a DESCRIPTION, not a test: the confidence intervals below come from
resampling this person's trials and say nothing about the population. The cluster
permutation test needs all subjects (one value per subject and condition).
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import config as cfg

CUES = ("avatar", "stick")
VALIDITY = ("valid", "invalid")
COLORS = {"valid": "#2a78d6", "invalid": "#eb6834"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ computation
def single_trial_power(epochs):
    """Morlet power, trials x channels x freqs x times, every 50 ms between TFR_TMIN and TFR_TMAX."""
    step = round(cfg.TFR_STEP_S * epochs.info["sfreq"])
    freqs = np.arange(cfg.TFR_FMIN, cfg.TFR_FMAX + 1.0)
    tfr = epochs.compute_tfr("morlet", freqs=freqs, n_cycles=cfg.TFR_CYCLES, output="power",
                             decim=step, average=False, verbose="ERROR")
    tfr.crop(cfg.TFR_TMIN, cfg.TFR_TMAX)
    return tfr.get_data(), freqs, np.round(tfr.times, 3)


def to_db(mean_power, times):
    """dB change from the pre-cue baseline. Trials are averaged BEFORE the ratio, like the authors."""
    b = (times >= cfg.BASELINE[0] - 1e-6) & (times <= cfg.BASELINE[1] + 1e-6)
    return 10 * np.log10(mean_power / mean_power[..., b].mean(axis=-1, keepdims=True))


def in_range(x, lo, hi):
    return (x >= lo - 1e-6) & (x <= hi + 1e-6)


def bootstrap_band(power, times, freqs, band, n_boot, rng):
    """Resample trials; return n_boot x times dB courses of one band in the ROI."""
    sel = power[:, :, in_range(freqs, *band)]                    # trials x roi x f x t
    n = len(sel)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=n_boot) / n
    out = np.empty((n_boot, len(times)))
    for start in range(0, n_boot, 100):                          # blocks keep memory low
        w = weights[start:start + 100]
        out[start:start + 100] = to_db(np.tensordot(w, sel, axes=1), times).mean(axis=(1, 2))
    return out


def analyse(epochs, n_boot=cfg.N_BOOT):
    """Everything the figures and tables need, from an Epochs object with metadata."""
    roi = [epochs.ch_names.index(c) for c in cfg.ROI]
    power, freqs, times = single_trial_power(epochs)
    rng = np.random.default_rng(cfg.BOOT_SEED)
    res = {"freqs": freqs, "times": times, "info": epochs.info, "roi": roi,
           "db": {}, "boot": {}, "n": {}}
    for cue in CUES:
        for val in VALIDITY:
            key = f"{cue}/{val}"
            p = power[(epochs.metadata["condition"] == key).to_numpy()]
            res["n"][key] = len(p)
            res["db"][key] = to_db(p.mean(axis=0), times)        # channels x freqs x times
            for band, lim in cfg.BANDS.items():
                res["boot"][key, band] = bootstrap_band(p[:, roi], times, freqs, lim, n_boot, rng)
    return res


def course(res, key, band):
    f = in_range(res["freqs"], *cfg.BANDS[band])
    return res["db"][key][res["roi"]][:, f].mean(axis=(0, 1))


def window_table(res):
    """Mean dB per cue, band and time window, and valid - invalid with a trial-bootstrap 95 % CI."""
    rows = []
    for cue in CUES:
        for band in cfg.BANDS:
            for win, lim in cfg.WINDOWS.items():
                t = in_range(res["times"], *lim)
                v, i = (course(res, f"{cue}/{x}", band)[t].mean() for x in VALIDITY)
                bv, bi = (res["boot"][f"{cue}/{x}", band][:, t].mean(axis=1) for x in VALIDITY)
                lo, hi = np.percentile(bv - bi, [2.5, 97.5])
                rows.append(dict(cue=cue, band=band, window=win, tmin=lim[0], tmax=lim[1],
                                 valid_db=v, invalid_db=i, valid_minus_invalid_db=v - i,
                                 ci95_low=lo, ci95_high=hi, ci_excludes_0=bool(lo > 0 or hi < 0),
                                 n_valid=res["n"][f"{cue}/valid"], n_invalid=res["n"][f"{cue}/invalid"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def mark_events(ax, labels=False, rotation=30):
    for name, t in cfg.TRIAL_EVENTS.items():
        ax.axvline(t, color="#555555", lw=0.8, ls=":" if name == "cue shift" else "-", zorder=3)
        if labels:
            ax.annotate(name, (t, 1), xycoords=("data", "axes fraction"), xytext=(2, 3),
                        textcoords="offset points", fontsize=7.5, color=MUTED, rotation=rotation,
                        ha="left", va="bottom")


def fig_tfr(res, path, figsize=(12.5, 6)):
    roi, times, freqs = res["roi"], res["times"], res["freqs"]
    maps = {k: d[roi].mean(axis=0) for k, d in res["db"].items()}
    lim = np.ceil(max(np.percentile(np.abs(m), 99) for m in maps.values()))
    dlim = lim / 2
    fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True, sharey=True, layout="constrained")
    for r, cue in enumerate(CUES):
        v, i = maps[f"{cue}/valid"], maps[f"{cue}/invalid"]
        for c, (title, m, vmax) in enumerate(((f"{cue}, valid (n={res['n'][cue + '/valid']})", v, lim),
                                              (f"{cue}, invalid (n={res['n'][cue + '/invalid']})", i, lim),
                                              (f"{cue}, valid − invalid", v - i, dlim))):
            ax = axes[r, c]
            im = ax.pcolormesh(times, freqs, m, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="nearest",
                               rasterized=True)
            mark_events(ax, labels=r == 0, rotation=55)
            for lo, hi in cfg.BANDS.values():
                ax.axhline(lo, color="k", lw=0.4, ls="--")
                ax.axhline(hi, color="k", lw=0.4, ls="--")
            ax.set_title(title, fontsize=10.5, loc="left", pad=48 if r == 0 else 5, fontweight="bold")
            if c == 0:
                ax.set_ylabel("frequency (Hz)")
            if r == 1:
                ax.set_xlabel("time from cue onset (s)")
            if c >= 1:
                fig.colorbar(im, ax=ax, label="power (dB)" if c == 1 else "difference (dB)", shrink=0.85)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_courses(res, path, figsize=(11, 5.6)):
    times = res["times"]
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey="col", layout="constrained")
    for c, band in enumerate(cfg.BANDS):
        for r, cue in enumerate(CUES):
            ax = axes[r, c]
            ax.axvspan(*cfg.WINDOWS["encoding"], color="#efefef", lw=0, zorder=0)
            ax.axhline(0, color="#c2c2c2", lw=0.8)
            mark_events(ax, labels=r == 0)
            for val in VALIDITY:
                key = f"{cue}/{val}"
                lo, hi = np.percentile(res["boot"][key, band], [2.5, 97.5], axis=0)
                ax.fill_between(times, lo, hi, color=COLORS[val], alpha=0.18, lw=0)
                ax.plot(times, course(res, key, band), color=COLORS[val], lw=2,
                        label=f"{val} (n={res['n'][key]})")
            f0, f1 = cfg.BANDS[band]
            ax.set_title(f"{cue}: {band} ({f0}–{f1} Hz)", fontsize=10.5, loc="left",
                         pad=34 if r == 0 else 5, fontweight="bold")
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if c == 0:
                ax.set_ylabel("power (dB)")
                ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.2, 1.02),
                          handlelength=1.4, labelspacing=0.2)
            if r == 1:
                ax.set_xlabel("time from cue onset (s)")
            ax.set_xlim(times[0], times[-1])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_topo(res, path, window="encoding", figsize=(13, 5)):
    t = in_range(res["times"], *cfg.WINDOWS[window])
    vals = {}
    for band, lim in cfg.BANDS.items():
        f = in_range(res["freqs"], *lim)
        for k, d in res["db"].items():
            vals[k, band] = d[:, f][:, :, t].mean(axis=(1, 2))
    fig, axes = plt.subplots(2, 6, figsize=figsize, layout="constrained")
    mask = np.zeros(len(res["info"]["ch_names"]), bool)
    mask[res["roi"]] = True
    dot = dict(marker="o", markerfacecolor="k", markeredgecolor="none", markersize=3)
    for b, band in enumerate(cfg.BANDS):
        lim = max(np.abs(vals[k, band]).max() for k in res["db"])
        diffs = {cue: vals[f"{cue}/valid", band] - vals[f"{cue}/invalid", band] for cue in CUES}
        dlim = max(np.abs(d).max() for d in diffs.values())
        for r, cue in enumerate(CUES):
            for c, (name, v, vmax) in enumerate((("valid", vals[f"{cue}/valid", band], lim),
                                                 ("invalid", vals[f"{cue}/invalid", band], lim),
                                                 ("valid − invalid", diffs[cue], dlim))):
                ax = axes[r, 3 * b + c]
                im, _ = mne.viz.plot_topomap(v, res["info"], axes=ax, show=False, cmap="RdBu_r",
                                             vlim=(-vmax, vmax), contours=0, sensors=False,
                                             mask=mask, mask_params=dot)
                ax.set_title((f"{band}\n" if r == 0 and c == 0 else "\n" if r == 0 else "") + name,
                             fontsize=10)
                if c == 0 and b == 0:
                    ax.text(-0.18, 0.5, cue, transform=ax.transAxes, rotation=90, va="center",
                            fontweight="bold")
                if r == 1 and c in (1, 2):
                    fig.colorbar(im, ax=axes[:, 3 * b + c], location="bottom", shrink=0.8, label="dB")
    lo, hi = cfg.WINDOWS[window]
    fig.suptitle(f"{window} window, {lo}–{hi} s after cue onset (black dots: ROI electrodes)",
                 fontsize=10.5, x=0.01, ha="left")
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ run
def main(subject):
    cfg.FIG_DIR.mkdir(exist_ok=True)
    prefix = f"sub-{subject}"
    epochs = mne.read_epochs(cfg.OUT_DIR / f"{prefix}_epochs-epo.fif", verbose="ERROR")
    missing = [c for c in cfg.ROI if c not in epochs.ch_names]
    assert not missing, f"ROI channels missing: {missing}"
    print(f"{len(epochs)} epochs:", epochs.metadata["condition"].value_counts().to_dict())

    res = analyse(epochs)
    table = window_table(res)
    table.round(3).to_csv(cfg.OUT_DIR / f"{prefix}_alpha_theta_windows.csv", index=False)
    print(table.round(2).to_string(index=False))

    for key, d in res["db"].items():                             # condition averages for the group step
        tfr = mne.time_frequency.AverageTFRArray(res["info"], d, res["times"], res["freqs"],
                                                 nave=res["n"][key], comment=key, method="morlet, dB")
        tfr.save(cfg.OUT_DIR / f"{prefix}_{key.replace('/', '-')}_db-tfr.h5", overwrite=True, verbose="ERROR")

    fig_tfr(res, cfg.FIG_DIR / f"{prefix}_tfr_roi.png")
    fig_courses(res, cfg.FIG_DIR / f"{prefix}_alpha_theta_timecourses.png")
    fig_topo(res, cfg.FIG_DIR / f"{prefix}_topographies_encoding.png")

    log = {"subject": subject, "n_epochs": res["n"], "method": "Morlet (MNE), power averaged over trials, then dB",
           "freqs_hz": [cfg.TFR_FMIN, cfg.TFR_FMAX], "n_cycles": cfg.TFR_CYCLES, "step_s": cfg.TFR_STEP_S,
           "baseline_s": cfg.BASELINE, "bands_hz": cfg.BANDS, "windows_s": cfg.WINDOWS, "roi": cfg.ROI,
           "bootstrap_samples": cfg.N_BOOT, "bootstrap_seed": cfg.BOOT_SEED, "mne_version": mne.__version__}
    with open(cfg.OUT_DIR / f"{prefix}_analysis_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print("DONE: table, log and TFRs in", cfg.OUT_DIR, "| figures in", cfg.FIG_DIR)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else cfg.SUBJECT)
