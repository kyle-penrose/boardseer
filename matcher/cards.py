"""The card list, and a local cache of one thumbnail per card face.

Usage: python matcher/cards.py      downloads whatever is missing from cache/

Needs cache/unique-artwork.jsonl.gz, Scryfall's Unique Artwork bulk file:
https://scryfall.com/docs/api/bulk-data
"""
import concurrent.futures as futures
import gzip
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parent.parent / "cache"
THUMBS = CACHE / "thumb"
HEADERS = {"User-Agent": "mtg-table-scanner/0.1", "Accept": "*/*"}


def load_faces():
    """One entry per card face with its own picture. Skips cards nobody plays at a table."""
    faces = []
    with gzip.open(CACHE / "unique-artwork.jsonl.gz", "rt", encoding="utf-8") as lines:
        for line in lines:
            card = json.loads(line)
            if card["layout"] == "art_series" or card["digital"] or card["image_status"] in ("missing", "placeholder"):
                continue
            parts = [card] if "image_uris" in card else card.get("card_faces", [])
            for i, part in enumerate(parts):
                if "image_uris" in part:
                    faces.append({
                        "key": f"{card['id']}_{i}", "id": card["id"], "face": i, "name": card["name"],
                        "layout": card["layout"], "set": card["set"], "url": part["image_uris"]["thumb"],
                    })
    return faces


def thumb_path(face):
    return THUMBS / face["key"][:2] / f"{face['key']}.webp"


refused = threading.Event()   # Scryfall said no: stop asking


def fetch(face):
    path = thumb_path(face)
    if path.exists():
        return None
    if refused.is_set():
        return f"{face['name']}: skipped"
    time.sleep(0.1)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(face["url"], headers=HEADERS), timeout=30) as r:
                body = r.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_bytes(body)
            os.replace(temp, path)
            return None
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                refused.set()
            return f"{face['name']}: {e}"
        except OSError as e:
            error = f"{face['name']}: {e}"
            time.sleep(2 ** attempt)
    return error


if __name__ == "__main__":
    faces = load_faces()
    print(f"{len(faces)} card faces", flush=True)
    with futures.ThreadPoolExecutor(4) as pool:
        errors = []
        for done, error in enumerate(pool.map(fetch, faces), 1):
            if error:
                errors.append(error)
            if done % 5000 == 0:
                print(f"{done} done, {len(errors)} failed", flush=True)
    print(f"Finished. {len(errors)} failed.", *errors[:20], sep="\n")
