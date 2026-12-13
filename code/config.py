"""
Shared settings for the Zombies EEG pipeline (Milestone 3).

ROOT is found automatically (the folder that contains code/), so nothing needs editing.
All analysis choices live below, so the slide table and the code always agree.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
SUBJECT = "01"
TASK = "SocialMemoryCuing"
RAW_DIR = ROOT / "on003702"
AUTHORS_MAT = ROOT / "authors_data" / "data_ica.mat"   # authors' cleaned data + trial info
OUT_DIR = ROOT / "derivatives"    # cleaned files, epochs, tables and logs go here
FIG_DIR = ROOT / "figures"        # all figures go here


def vhdr_path(subject=SUBJECT):
    return RAW_DIR / f"sub-{subject}" / "eeg" / f"sub-{subject}_task-{TASK}_eeg.vhdr"


# ---------------------------------------------------------------- A: cleaning
# Channels without signal. The paper says mastoid and EOG electrodes were not used.
ALWAYS_DROP = ["M1", "M2"]
DROP_PREFIXES = ("EOG", "BIP")        # dropped if such channels exist
FLAT_STD_UV = 0.01                    # std below this (microvolt) = flat channel
ONLINE_REF = "CPz"                    # paper: online reference. If flat, it is KEPT
                                      # (a real electrode at 0 V) and enters the average reference
MONTAGE = "standard_1005"             # used if the newer "colin27_1005" does not exist in your MNE

# Filters
ANALYSIS_BAND = (0.5, 40.0)           # copy that is analysed
ICA_BAND = (1.0, 100.0)               # copy used only to fit ICA / run ICLabel
LINE_FREQ = 50.0                      # notch on the ICA copy only (mains in Germany)

# Task periods: bad-channel detection and ICA use ONLY data around the task markers.
# Breaks between blocks (and anything before the first / after the last trial) are excluded,
# because electrode drop-outs, movement and headset handling there are not part of the task.
BREAK_GAP_S = 30.0                    # a gap between task markers longer than this = break
TASK_PAD_S = 5.0                      # seconds kept before the first / after the last marker of a block

# Bad channels (PyPREP, criteria applied on task periods only)
PYPREP_DEVIATION_Z = 5.0              # PREP default
PYPREP_HF_Z = 5.0                     # PREP default
PYPREP_CORR_THRESHOLD = 0.4           # PREP default
PYPREP_CORR_FRAC_BAD = 0.05           # PREP default is 0.01; 5 % of 1-s windows is more tolerant for a 45-min VR recording
MAX_BAD_CHANNELS = 5                  # warning only: the paper interpolated 5 channels in TOTAL

# ICA + ICLabel
ICA_METHOD = "infomax"                # infomax = extended Infomax (works without scikit-learn); "picard" is faster if it imports
ICA_DECIM = 2 if ICA_METHOD == "picard" else 10  # use every n-th sample to fit ICA (speed)
ICA_REJECT_UV = 400                   # 2-s windows with peak-to-peak above this (microvolt) are left out of the ICA fit
ICA_SEED = 97
ICLABEL_REMOVE = ("eye blink", "muscle artifact", "heart beat", "channel noise")
ICLABEL_THRESHOLD = 0.8               # minimum ICLabel probability to remove a component
EXPECTED_COMPONENTS = (2, 23)         # authors: 11 on average, range 2-23 (sanity check only)

# ---------------------------------------------------------------- C: time-frequency analysis
# Rationale, 3 cycles: encoding lasts only 0.5 s, so time resolution matters more than frequency
# resolution. Checked: f/2 cycles give the same picture (quality_control/verify_robustness.py).
TFR_FMIN, TFR_FMAX = 2, 30            # Hz, in 1-Hz steps
TFR_CYCLES = 3                        # constant: good time resolution for the 0.5-s encoding window
TFR_STEP_S = 0.05
TFR_TMIN, TFR_TMAX = -0.7, 6.0        # kept output; the epoch edges (-1.5 and 7 s) are only wavelet padding
# Rationale, baseline: fixation period before the cue; it ends at -0.1 s to limit smearing from the cue response.
BASELINE = (-0.5, -0.1)               # s before cue onset, dB
BANDS = {"alpha": (8, 12), "theta": (3, 7)}
TRIAL_EVENTS = {"cue": 0.0, "cue shift": 3.0, "targets": 3.5, "maintenance": 4.0, "probe": 5.0}
WINDOWS = {"cue shift": (2.5, 3.5), "encoding": (3.5, 4.0),          # tested in the paper
           "maintenance": (4.0, 5.0),                                # ours: not tested in the paper
           "retrieval": (5.0, 6.0)}                                  # tested in the paper
# ROI fixed BEFORE looking at our data: all electrodes of the paper's encoding theta clusters (Fig. 4)
ROI = ["CP1", "P3", "P1", "Pz", "P2", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2"]
# Rationale, bootstrap: one subject allows no group test, but trials show how (un)certain an effect is.
N_BOOT = 2000                         # trial bootstrap for the 95 % CIs (single subject = descriptive)
BOOT_SEED = 97
