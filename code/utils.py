"""Functions shared by several pipeline steps."""
import mne
import numpy as np
from scipy.io import loadmat

import config as cfg


def montage_name():
    """'standard_1005' is deprecated in newer MNE versions ('colin27_1005' replaces it)."""
    return "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else cfg.MONTAGE


def task_segments(raw):
    """(tmin, tmax) in seconds of each task block, from the task markers (s30xx)."""
    events, event_id = mne.events_from_annotations(raw, verbose="WARNING")
    inv = {v: k for k, v in event_id.items()}
    t = np.sort(np.array([(e[0] - raw.first_samp) / raw.info["sfreq"] for e in events
                          if "/s30" in inv[e[2]]]))
    cuts = np.flatnonzero(np.diff(t) > cfg.BREAK_GAP_S)
    starts = np.r_[t[0], t[cuts + 1]]
    ends = np.r_[t[cuts], t[-1]]
    return [(max(a - cfg.TASK_PAD_S, 0.0), min(b + cfg.TASK_PAD_S, raw.times[-1]))
            for a, b in zip(starts, ends)]


def task_only(raw, segs):
    """Copy of the recording that contains only the task blocks (breaks removed)."""
    parts = [raw.copy().crop(a, b) for a, b in segs]
    return mne.concatenate_raws(parts) if len(parts) > 1 else parts[0]


def authors_epochs(like):
    """The authors' data_ica.mat as Epochs (-1 to 7 s), restricted to the trials in `like`."""
    mat = loadmat(cfg.AUTHORS_MAT, simplify_cells=True)
    cue = mat["trialinfo"][:, 8].astype(int) - 1
    n = int(8 * mat["fsample"]) + 1
    rows = [int(np.flatnonzero(cue == c)[0]) for c in like.metadata["cue_sample"]]
    assert all(abs(mat["time"][r][0] + 1) < 1e-6 for r in rows)
    data = np.stack([mat["trial"][r][:, :n] for r in rows]) * 1e-6
    info = mne.create_info([str(x) for x in mat["label"]], float(mat["fsample"]), "eeg")
    ep = mne.EpochsArray(data, info, events=like.events, event_id=like.event_id, tmin=-1.0,
                         metadata=like.metadata)
    return ep.reorder_channels(like.ch_names)
