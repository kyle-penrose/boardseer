"""Brings new training pictures from the server to this PC, then deletes them there.

Usage: python training/collect.py [keep]     "keep" leaves them on the server too

Fills training-data/pictures/<id>.jpg and training-data/about/<id>.json (what the
scanner thought it saw, and what was wrong). Git ignores that folder.
"""
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training-data"
PICTURES, ABOUT = DATA / "pictures", DATA / "about"


def call(keys, method, path):
    headers = {"Authorization": f"Bearer {keys['pc']}", "User-Agent": "table-pictures/1"}
    with urllib.request.urlopen(urllib.request.Request(keys["server"] + path, headers=headers, method=method), timeout=120) as r:
        return r.read()


def main():
    keys = json.loads((ROOT / "private" / "keys.json").read_text())
    PICTURES.mkdir(parents=True, exist_ok=True), ABOUT.mkdir(exist_ok=True)
    waiting, kinds = json.loads(call(keys, "GET", "/pictures")), Counter()
    for entry in waiting:
        body = call(keys, "GET", f"/pictures/{entry['id']}")
        if hashlib.sha256(body).hexdigest() != entry["sha256"]:
            sys.exit(f"{entry['id']} arrived damaged. Nothing was deleted; run this again.")
        about, _, jpeg = body.partition(b"\n")
        picture, notes = PICTURES / f"{entry['id']}.jpg", ABOUT / f"{entry['id']}.json"
        picture.write_bytes(jpeg), notes.write_bytes(about)
        if notes.read_bytes() + b"\n" + picture.read_bytes() != body:
            sys.exit(f"{entry['id']} was not saved properly. It is still on the server.")
        if "keep" not in sys.argv:
            call(keys, "DELETE", f"/pictures/{entry['id']}")
        about = json.loads(about)
        kinds[about.get("mistake", {}).get("type", "automatic")] += 1
    print(f"{len(waiting)} new pictures:", dict(kinds), f"| {len(list(PICTURES.glob('*.jpg')))} on this PC in all")


if __name__ == "__main__":
    main()
