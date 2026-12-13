# Social Memory Cuing EEG
Do social gaze (avatar) and non-social movement (stick) cues influence visual working memory in the same
way, and do they produce different alpha (8–12 Hz) and theta (3–7 Hz) effects?

Data: OpenNeuro ds003702 / NEMAR on003702. Paper: Gregory, Wang & Kessler, doi 10.1093/scan/nsab123.
So far the pipeline has been run for **sub-01** only.

## Folders

```
EEG/
├ code/
│ ├ config.py                 all parameters and paths (nothing to edit: the folder is found automatically)
│ ├ utils.py                  functions shared by several steps
│ ├ 00_fix_header.py          once per download: repairs the file names inside the BrainVision header
│ ├ 01_preprocessing.py       raw            -> clean-raw.fif, ica.fif, cleaning_log.json
│ ├ 02_epoching.py            clean-raw.fif  -> epochs-epo.fif, trial_metadata.csv, rejected_trials.csv, epoching_log.json
│ ├ 03_time_frequency.py      epochs-epo.fif -> *_db-tfr.h5, alpha_theta_windows.csv, analysis_log.json, figures
│ ├ 04_report_figures.py      small versions of the figures for the slide
│ └ quality_control/          optional; steps 00-04 do not depend on it
│   ├ verify_preprocessing.py          re-applies step 01 to the raw data and compares it with the saved file
│   ├ verify_robustness.py             same analysis with other choices and with the authors' cleaned data
│   ├ verify_borderline_components.py  effect of the ICA components IC3 and IC8
│   ├ inspect_cleaning_log.py, inspect_dropouts.py
│   └ plot_raw_overview.py, plot_raw_trials.py, plot_ica_components.py, plot_psd_clean.py, plot_psd_before_after.py
├ on003702/sub-XX/eeg/        raw BrainVision files
├ authors_data/               data_ica.mat: the authors' cleaned data and trial information (sub-01)
├ derivatives/                everything the scripts compute (no figures)
├ figures/                    all figures
└ slides/                     milestone slides
```

## Run

```
python -m pip install -r requirements.txt
cd code
python 00_fix_header.py
python 01_preprocessing.py
python 02_epoching.py
python 03_time_frequency.py
python 04_report_figures.py
```

To start from the saved epochs, only step 03 is needed. Step 02 opens two plot windows; close them to continue.

## Main choices in the time-frequency analysis

- Power is averaged over trials first and then turned into dB (baseline −0.5 to −0.1 s), as in the authors' script.
- ROI: the 13 electrodes of the paper's two encoding theta clusters (Fig. 4), fixed before looking at our data.
- Windows: cue shift 2.5–3.5 s, encoding 3.5–4 s, retrieval 5–6 s (tested in the paper) and maintenance 4–5 s (ours).
- The epoch runs to 7 s only so that the slow wavelets have enough data around 6 s.
- The 95 % intervals resample the trials of one subject. They describe sub-01 and are not a group test.

## Open points

- IC8 (ICLabel: muscle, 0.65) is below the 0.8 limit and was kept. It causes most of the artefacts at C6:
  without it 3 instead of 10 trials exceed 250 µV.
- `02_epoching.py` has sub-01 written into its file names, and it needs `data_ica.mat` for each subject.
  Both must be solved before running all 47 subjects.
- The group cluster permutation test is not written yet.

## Reproducibility

- Steps 00 to 04 were run from the raw data on a second computer (Windows, Python 3.10) with mne 1.12.1,
  mne-icalabel 0.10.0, pyprep 0.9.0, onnxruntime 1.23.2, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3,
  matplotlib 3.10.9 and h5io 0.2.6.
- Step 01 fits the ICA again, and the result differs slightly between computers. On the second computer 23 instead of
  24 components were removed and 201 instead of 200 trials were kept. Valid − invalid changed by at most 0.07 dB and
  the conclusions stayed the same.
- All numbers on the slides come from the files in `derivatives/`. Running step 01 again overwrites them. The component
  numbers (such as IC3 and IC8) in `verify_borderline_components.py` and `04_report_figures.py` are then no longer valid.
