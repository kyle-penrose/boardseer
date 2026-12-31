"""Draws the training scenes ahead of time, so training doesn't have to wait for them.

Usage: python training/render.py [scenes] [processes]     fills cache/scenes
"""
import multiprocessing
import pickle
import random
import sys

from scenes import CACHE, Scenes

import cv2
import numpy as np

OUT, CHUNK = CACHE / "scenes", 100


def render(number):
    path = OUT / f"{number:04}.pkl"
    if path.exists():
        return
    random.seed(number), np.random.seed(number)
    global scenes
    if "scenes" not in globals():
        scenes = Scenes()
    made = []
    for _ in range(CHUNK):
        image, quads, seen = scenes.make()
        made.append((cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])[1], quads, seen))
    path.write_bytes(pickle.dumps(made))


if __name__ == "__main__":
    count, processes = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((1, 14000), (2, 7)))
    OUT.mkdir(exist_ok=True)
    with multiprocessing.Pool(processes) as pool:
        for i, _ in enumerate(pool.imap_unordered(render, range(count // CHUNK)), 1):
            if i % 10 == 0:
                print(f"{i * CHUNK} scenes", flush=True)
