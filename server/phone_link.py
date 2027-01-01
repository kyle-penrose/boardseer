"""Shows the private link that turns on training mode, as a QR code to scan with the phone.

Usage: python server/phone_link.py

Anyone with this link can add pictures to your server (not see them), so don't share it.
"""
import json
import os
from pathlib import Path

import segno

PRIVATE = Path(__file__).resolve().parent.parent / "private"   # ignored by Git

if __name__ == "__main__":
    key = json.loads((PRIVATE / "keys.json").read_text())["phone"]
    picture = PRIVATE / "phone-link.png"
    segno.make(f"https://kyle-penrose.github.io/boardseer/app/#train={key}").save(str(picture), scale=12, border=4)
    print(f"Saved {picture}")
    if "NO_OPEN" not in os.environ:
        os.startfile(picture)
