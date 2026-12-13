"""One-time step after downloading: the BrainVision header still names the original recording files
("Sam_P101_..."), so MNE cannot find the .eeg / .vmrk. Point it to the BIDS names. Safe to run twice."""
import re

import config as cfg

vhdr = cfg.vhdr_path()
for p in (vhdr, vhdr.with_suffix(".vmrk")):
    old = p.read_bytes()
    new = re.sub(rb"(DataFile|MarkerFile)=[^\r\n]*(\.eeg|\.vmrk)",
                 lambda m: m[1] + b"=" + vhdr.stem.encode() + m[2], old)
    p.write_bytes(new)
    print(p.name, "updated" if new != old else "already correct")
