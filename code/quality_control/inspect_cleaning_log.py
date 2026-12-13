"""Print the preprocessing log (step 01) in readable form."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find config.py in code/

import json

import config as cfg
d = json.load(open(cfg.OUT_DIR / f"sub-{cfg.SUBJECT}_cleaning_log.json", encoding="utf-8"))
print("flat channels:", d["flat_channels"])
print("dropped:", len(d["dropped_channels"]), "channels; kept after drop:", d["n_channels_after_drop"])
print("bad channels:", d["bad_channels"])
print("reasons:")
for k, v in d["bad_channel_reasons"].items():
    print("  ", k, v)
print("components (index, label, probability, removed):")
for c in d["ica"]["components"]:
    print("  ", c["component"], c["label"], c["probability"], c["removed"])
