"""Packs the cached pictures into single arrays that training can read quickly.

Usage: python training/pack.py cards | scenes
"""
import concurrent.futures as futures
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "matcher"))
from cards import CACHE, load_faces, thumb_path  # noqa: E402

W, H = 112, 160  # every card is stored, and later matched, at this size
# Printed upside down on purpose. Left that way, they resemble every upside-down card.
UPSIDE_DOWN = {"83a86763-c3fe-4cff-8b65-22cb329d112c_1",   # The Upside Down
               "cdca743d-f861-4aec-b9cb-b7490dd3425a_0"}   # Topsy Turvy


def read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)


def card(face):
    image = read(thumb_path(face))
    if face["key"] in UPSIDE_DOWN:
        image = cv2.rotate(image, cv2.ROTATE_180)
    return cv2.resize(image[..., :3], (W, H), interpolation=cv2.INTER_AREA)


def texture(path):
    image = read(path)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image[..., :3]
    return cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA).astype(np.uint8)


def room(path):
    image = cv2.resize(cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR), (1024, 512))
    image = image / (np.percentile(image, 90) + 1e-6)
    return (np.clip(image, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def pack(items, function, shape, out):
    array = np.lib.format.open_memmap(out, "w+", np.uint8, (len(items), *shape))
    with futures.ThreadPoolExecutor(12) as pool:
        for i in range(0, len(items), 1024):
            array[i:i + 1024] = np.stack(list(pool.map(function, items[i:i + 1024])))
    print(out.name, array.shape)


if __name__ == "__main__":
    faces = [f for f in load_faces() if thumb_path(f).exists()]
    if sys.argv[1] == "cards":
        pack(faces, card, (H, W, 3), CACHE / "cards.npy")
        keep = ("id", "face", "name", "layout", "set")
        (CACHE / "cards.json").write_text(json.dumps([{k: f[k] for k in keep} for f in faces]), encoding="utf-8")
    else:
        # Finding cards takes variety, not every card.
        faces = random.Random(0).sample(faces, min(12000, len(faces)))
        pack(faces, card, (H, W, 3), CACHE / "scene_cards.npy")
        folder = CACHE / "backgrounds"
        pack(sorted((folder / "textures").iterdir()), texture, (512, 512, 3), CACHE / "textures.npy")
        pack(sorted((folder / "hdris").iterdir()), room, (512, 1024, 3), CACHE / "rooms.npy")
