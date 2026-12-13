"""
Step 02: trials of sub-01 (cue events -> labels -> epochs -> artefact rejection).

Run:  python 02_epoching.py
"""

from pathlib import Path
import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat

# Project directory
ROOT = Path(__file__).resolve().parents[1]

# Input files
RAW_PATH = ROOT / "derivatives" / "sub-01_clean-raw.fif"
MAT_PATH = ROOT / "authors_data" / "data_ica.mat"

# ==========================================
# B1: Load EEG and inspect events
# ==========================================

raw = mne.io.read_raw_fif(RAW_PATH, preload=False)

# Print recording information
print(raw.info)

# Count all recorded event markers
print("\nAnnotation counts:")
print(pd.Series(raw.annotations.description).value_counts())

# Extract events from annotations
events, event_id = mne.events_from_annotations(raw)

print("\nEvent mapping:")
print(event_id)

print("\nTotal events:", len(events))


# ==========================================
# B2: Extract cue events
# ==========================================

cue_event_id = {
    "Stimulus/s3021": 3021,
    "Stimulus/s3041": 3041
}

cue_events, cue_event_id = mne.events_from_annotations(
    raw,
    event_id=cue_event_id
)

# Separate avatar and stick trials
avatar_events = cue_events[cue_events[:, 2] == 3021]
stick_events = cue_events[cue_events[:, 2] == 3041]

print("\nCue event counts:")
print("Avatar:", len(avatar_events))
print("Stick:", len(stick_events))
print("Total:", len(cue_events))

print("\nFirst 10 cue events:")
print(cue_events[:10])



# ==========================================
# B3: Inspect authors' MATLAB data
# ==========================================

print("\nMATLAB file exists:", MAT_PATH.exists())

# Load MATLAB file
mat = loadmat(MAT_PATH, simplify_cells=True)

print("\nMATLAB variables:")

for key, value in mat.items():

    # Ignore MATLAB system variables
    if key.startswith("__"):
        continue

    print("\nVariable:", key)
    print("Type:", type(value))
    print("Shape:", getattr(value, "shape", None))

    # Inspect fields if the variable is a dictionary
    if isinstance(value, dict):
        print("Fields:", list(value.keys()))



# ==========================================
# B4: Inspect trial information
# ==========================================

trialinfo = mat["trialinfo"]
sampleinfo = mat["sampleinfo"]

print("\nAuthors' sampling frequency:")
print(mat["fsample"])

print("\nTrialinfo shape:")
print(trialinfo.shape)

# Convert trialinfo into a readable table
trial_df = pd.DataFrame(
    trialinfo,
    columns=[f"col_{i+1}" for i in range(trialinfo.shape[1])]
)

# Display all columns
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\nFirst 10 trials:")
print(trial_df.head(10))

print("\nLast 10 trials:")
print(trial_df.tail(10))

# Inspect the values in each column
print("\nColumn information:")

for col in trial_df.columns:
    values = trial_df[col].unique()

    print(f"\n{col}")
    print("Number of unique values:", len(values))
    print("Unique values:", values[:20])

# Inspect the sample indices
print("\nFirst 10 sampleinfo rows:")
print(sampleinfo[:10])

print("\nLast 10 sampleinfo rows:")
print(sampleinfo[-10:])

# Inspect the time boundaries of authors' trials
print("\nFirst 5 authors' epoch time ranges:")

for i in range(5):
    t = np.asarray(mat["time"][i]).ravel()
    print(i + 1, t[0], t[-1])


# ==========================================
# B5: Select last 112 trials per cue
# ==========================================

assert len(avatar_events) >= 112
assert len(stick_events) >= 112

# Select the last 112 trials of each cue
avatar_selected = avatar_events[-112:]
stick_selected = stick_events[-112:]

# Combine both conditions
selected_events = np.concatenate(
    [avatar_selected, stick_selected],
    axis=0
)

# Sort chronologically by sample index
selected_events = selected_events[
    np.argsort(selected_events[:, 0])
]

print("\nSelected trial counts:")
print("Avatar:", len(avatar_selected))
print("Stick:", len(stick_selected))
print("Total:", len(selected_events))

print("\nFirst 10 selected events:")
print(selected_events[:10])

print("\nLast 10 selected events:")
print(selected_events[-10:])


# ==========================================
# B6: Verify EEG and MATLAB trial alignment
# ==========================================

# Convert MATLAB samples to Python indexing
matlab_cue_samples = trialinfo[:, 8].astype(int) - 1

# Our EEG cue samples
eeg_cue_samples = selected_events[:, 0]

# Compare sample positions
differences = matlab_cue_samples - eeg_cue_samples

print("\nTrial alignment:")
print("Matching trials:", np.sum(differences == 0))
print("Non-matching trials:", np.sum(differences != 0))
print("Unique sample differences:", np.unique(differences))

# Stop if the trial samples do not match
assert np.array_equal(
    matlab_cue_samples, eeg_cue_samples
), "EEG and MATLAB trial samples do not match!"

# Independently verify cue type
expected_codes = np.where(
    trialinfo[:, 5] == 1, 3041, 3021
)

assert np.array_equal(
    expected_codes, selected_events[:, 2]
), "Cue types do not match!"

print("All trial samples and cue types match!")


# ==========================================
# B7: Create trial metadata
# ==========================================

metadata = pd.DataFrame({
    "subject": "sub-01",
    "trial_id": np.arange(1, 225),
    "cue_sample": matlab_cue_samples,
    "main_condition": trialinfo[:, 0].astype(int),
    "cue": np.where(
        trialinfo[:, 5] == 1, "stick", "avatar"
    ),
    "validity": np.where(
        trialinfo[:, 3] == 1, "valid", "invalid"
    ),
    "location_correct": trialinfo[:, 15].astype(int),
    "status_correct": trialinfo[:, 16].astype(int)
})

# Create combined condition labels
metadata["condition"] = (
    metadata["cue"] + "/" + metadata["validity"]
)

print("\nTrial metadata:")
print(metadata.head(10))

print("\nCondition counts:")
print(metadata["condition"].value_counts())

print("\nLocation accuracy:")
print(metadata["location_correct"].value_counts())

print("\nStatus accuracy:")
print(metadata["status_correct"].value_counts())



# ==========================================
# B8: Select location-correct trials
# ==========================================

correct_mask = metadata["location_correct"] == 1

# Apply the same selection to EEG and metadata
correct_events = selected_events[correct_mask.to_numpy()]

correct_metadata = metadata.loc[
    correct_mask
].reset_index(drop=True)

print("\nBehavioural trial selection:")
print("Trials before selection:", len(metadata))
print("Incorrect trials:", np.sum(~correct_mask))
print("Correct trials:", len(correct_metadata))

print("\nRemaining trials per condition:")
print(correct_metadata["condition"].value_counts())

print("\nLocation accuracy (%):")
print(round(correct_mask.mean() * 100, 2))

assert len(correct_events) == len(correct_metadata)



# ==========================================
# B9: Create EEG epochs
# ==========================================

epochs = mne.Epochs(
    raw,
    events=correct_events,
    event_id={
        "avatar": 3021,
        "stick": 3041
    },
    tmin=-1.5,
    tmax=7.0,
    baseline=None,
    metadata=correct_metadata,
    preload=True,
    reject_by_annotation=True
)

print("\nEpoch information:")
print(epochs)

print("\nEpoch data shape:")
print(epochs.get_data().shape)

print("\nEpoch time range:")
print(epochs.times[0], epochs.times[-1])

print("\nCondition counts after epoching:")
print(epochs.metadata["condition"].value_counts())



# ==========================================
# B10.1: Inspect peak-to-peak amplitudes
# ==========================================

import matplotlib.pyplot as plt

# EEG data in volts
data = epochs.get_data()

# Peak-to-peak amplitude for every trial and channel
# Convert volts to microvolts
ptp = np.ptp(data, axis=2) * 1e6

# Maximum channel amplitude within each epoch
max_ptp = ptp.max(axis=1)

print("\nPeak-to-peak amplitude statistics (uV):")
print("Minimum:", np.min(max_ptp))
print("Median:", np.median(max_ptp))
print("Maximum:", np.max(max_ptp))

print("\nAmplitude percentiles:")

for p in [90, 95, 98, 99, 100]:
    print(f"{p}%: {np.percentile(max_ptp, p):.2f} uV")

# Identify the 10 epochs with the largest amplitudes
worst = np.argsort(max_ptp)[-10:][::-1]

print("\n10 epochs with highest amplitudes:")

for i in worst:
    channel_idx = np.argmax(ptp[i])

    print(
        "Trial:", epochs.metadata.iloc[i]["trial_id"],
        "| Condition:", epochs.metadata.iloc[i]["condition"],
        "| Channel:", epochs.ch_names[channel_idx],
        "| Amplitude:", round(max_ptp[i], 2), "uV"
    )



# ==========================================
# B10.2: Visualize amplitude distribution
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Histogram
axes[0].hist(max_ptp, bins=30, edgecolor="black")
axes[0].set_xlabel("Maximum peak-to-peak amplitude (uV)")
axes[0].set_ylabel("Number of epochs")
axes[0].set_title("Amplitude distribution")

# Sorted amplitudes
axes[1].plot(np.sort(max_ptp), marker=".", markersize=3)
axes[1].set_xlabel("Sorted epoch index")
axes[1].set_ylabel("Peak-to-peak amplitude (uV)")
axes[1].set_title("Sorted epoch amplitudes")

plt.tight_layout()

# Save figure
figures_dir = ROOT / "figures"
figures_dir.mkdir(exist_ok=True)

plt.savefig(
    figures_dir / "sub-01_epoch_amplitudes.png",
    dpi=150
)

plt.show()



# ==========================================
# B10.3: Evaluate possible thresholds
# ==========================================

print("\nThreshold evaluation:")

for threshold in [75, 100, 125, 150, 175, 200, 250, 300]:

    n_rejected = np.sum(max_ptp > threshold)
    rejection_rate = n_rejected / len(epochs) * 100

    print(
        f"{threshold:3d} uV | "
        f"Rejected: {n_rejected:3d} | "
        f"Rate: {rejection_rate:.2f}%"
    )



# ==========================================
# B10.4: Investigate problematic channels
# ==========================================

channel_stats = pd.DataFrame({
    "channel": epochs.ch_names,
    "median_ptp": np.median(ptp, axis=0),
    "p95_ptp": np.percentile(ptp, 95, axis=0),
    "max_ptp": np.max(ptp, axis=0),
    "epochs_above_150": np.sum(ptp > 150, axis=0),
    "epochs_above_200": np.sum(ptp > 200, axis=0)
})

channel_stats = channel_stats.sort_values(
    "p95_ptp", ascending=False
)

print("\nChannel amplitude statistics:")
print(channel_stats.head(15).to_string(index=False))

# Compare C6 across cue types
c6_idx = epochs.ch_names.index("C6")

c6_stats = epochs.metadata.copy()
c6_stats["C6_ptp"] = ptp[:, c6_idx]

print("\nC6 amplitude by condition:")
print(
    c6_stats.groupby("condition")["C6_ptp"].agg(
        ["count", "median", "mean", "max"]
    )
)



# ==========================================
# B10.5: C6 amplitude over trials
# ==========================================

plt.figure(figsize=(12, 4))

for cue, color in [
    ("stick", "steelblue"),
    ("avatar", "darkorange")
]:
    mask = c6_stats["cue"] == cue

    plt.scatter(
        c6_stats.loc[mask, "trial_id"],
        c6_stats.loc[mask, "C6_ptp"],
        label=cue,
        color=color,
        s=15
    )

plt.axhline(
    150, color="red",
    linestyle="--", label="150 uV"
)

plt.xlabel("Trial ID")
plt.ylabel("Peak-to-peak amplitude (uV)")
plt.title("C6 amplitude across experimental trials")
plt.legend()
plt.tight_layout()

plt.savefig(
    figures_dir / "sub-01_C6_amplitudes.png",
    dpi=150
)

plt.show()


# ==========================================
# B10.6: Inspect high-amplitude epochs
# ==========================================

channels_to_inspect = [
    "C4", "C6", "T8", "FT8", "TP8", "CP6"
]

channel_indices = [
    epochs.ch_names.index(ch)
    for ch in channels_to_inspect
]

# Five epochs with highest amplitudes
worst_five = np.argsort(max_ptp)[-5:][::-1]

fig, axes = plt.subplots(
    5, 1, figsize=(14, 14),
    sharex=True
)

for ax, idx in zip(axes, worst_five):

    for ch, ch_idx in zip(
        channels_to_inspect,
        channel_indices
    ):
        ax.plot(
            epochs.times,
            data[idx, ch_idx] * 1e6,
            label=ch,
            linewidth=0.8
        )

    trial_id = epochs.metadata.iloc[idx]["trial_id"]

    ax.set_title(f"Trial {trial_id}")
    ax.set_ylabel("Amplitude (uV)")
    ax.axvline(0, color="black", linestyle="--")
    ax.legend(loc="upper right", ncol=6)

axes[-1].set_xlabel("Time from cue onset (s)")

plt.tight_layout()

plt.savefig(
    figures_dir / "sub-01_noisy_epochs.png",
    dpi=150
)

plt.close()



# ==========================================
# B10.7: Check overlap with next trial
# ==========================================

# Cue times and following trial start times
cue_samples = trialinfo[:, 8] - 1
trial_starts = trialinfo[:, 7] - 1

# Our epochs end 7 seconds after the cue
epoch_ends = cue_samples + 7 * raw.info["sfreq"]

# Compare each epoch end to next trial start
gaps = (
    trial_starts[1:] - epoch_ends[:-1]
) / raw.info["sfreq"]

print("\nOverlap check:")
print("Minimum gap:", gaps.min(), "seconds")
print("Median gap:", np.median(gaps), "seconds")
print("Overlapping trials:", np.sum(gaps < 0))


# ==========================================
# B11: Automatic artefact rejection
# ==========================================

import json

REJECT_THRESHOLD_UV = 250

n_before = len(epochs)

counts_before = (
    epochs.metadata["condition"]
    .value_counts()
    .to_dict()
)

bad_mask = max_ptp > REJECT_THRESHOLD_UV

rejected_metadata = epochs.metadata.loc[bad_mask].copy()

# Reject epochs exceeding the threshold
epochs.drop_bad(
    reject={"eeg": REJECT_THRESHOLD_UV * 1e-6}
)

n_after = len(epochs)
n_rejected = n_before - n_after
rejection_rate = n_rejected / n_before * 100

assert n_rejected == int(bad_mask.sum())

print("\nAutomatic artefact rejection:")
print("Threshold:", REJECT_THRESHOLD_UV, "uV")
print("Before rejection:", n_before)
print("After rejection:", n_after)
print("Rejected:", n_rejected)
print("Rejection rate:", round(rejection_rate, 2), "%")

print("\nRejected trials:")
print(rejected_metadata[["trial_id", "condition"]])

print("\nFinal condition counts:")
print(epochs.metadata["condition"].value_counts())


# ==========================================
# B12: Save final results
# ==========================================

output_dir = ROOT / "derivatives"
output_dir.mkdir(exist_ok=True)

# Save cleaned epochs
epochs.save(
    output_dir / "sub-01_epochs-epo.fif",
    overwrite=True
)

# Save trial metadata
epochs.metadata.to_csv(
    output_dir / "sub-01_trial_metadata.csv",
    index=False
)

# Save rejected trials
rejected_metadata.to_csv(
    output_dir / "sub-01_rejected_trials.csv",
    index=False
)

# Save processing log
log = {
    "subject": "sub-01",
    "sampling_frequency": float(raw.info["sfreq"]),
    "n_channels": len(epochs.ch_names),
    "epoch_tmin": -1.5,
    "epoch_tmax": 7.0,
    "baseline": None,
    "original_avatar_trials": len(avatar_events),
    "original_stick_trials": len(stick_events),
    "selected_trials": len(selected_events),
    "matched_trials": int(np.sum(differences == 0)),
    "location_incorrect_excluded": int(np.sum(~correct_mask)),
    "location_correct_trials": len(correct_metadata),
    "epochs_before_rejection": n_before,
    "rejection_method": "peak-to-peak amplitude",
    "rejection_threshold_uV": REJECT_THRESHOLD_UV,
    "threshold_status": "provisional",
    "epochs_rejected": n_rejected,
    "rejection_rate_percent": rejection_rate,
    "final_epochs": n_after,
    "condition_counts_before_rejection": counts_before,
    "final_condition_counts": (
        epochs.metadata["condition"]
        .value_counts()
        .to_dict()
    ),
    "overlaps_with_next_selected_trial": int(np.sum(gaps < 0)),
    "quality_control_note": (
        "Intermittent high amplitudes at C6 and "
        "neighbouring electrodes, particularly "
        "during the avatar block."
    )
}

with open(
    output_dir / "sub-01_epoching_log.json", "w"
) as f:
    json.dump(log, f, indent=4)

print("\nAll epoching files saved.")


# ==========================================
# B13: Verify exported epochs
# ==========================================

saved_epochs = mne.read_epochs(
    output_dir / "sub-01_epochs-epo.fif",
    preload=False
)

assert len(saved_epochs) == n_after
assert len(saved_epochs.metadata) == n_after
assert np.array_equal(
    saved_epochs.events, epochs.events
)

print("\nSaved epochs verification:")
print(saved_epochs)
print(saved_epochs.metadata["condition"].value_counts())

print("\nEPOCHING COMPLETED SUCCESSFULLY!")
