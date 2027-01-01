"""Draws the training scenes ahead of time, so training doesn't have to wait for them.

Usage: python training/render.py [scenes] [processes] [low]     fills cache/scenes

"low" makes test scenes instead, all at low camera angles, in cache/holdout-low.
"""
import multiprocessing
import pickle
import random
import sys

from scenes import CACHE, Scenes

import cv2
import numpy as np

LOW = "low" in sys.argv
OUT, CHUNK = CACHE / ("holdout-low" if LOW else "scenes"), 100


def render(number):
    path = OUT / f"{number:04}.pkl"
    if path.exists():
        return
    seed = number + (900_000 if LOW else 50_000)   # never the same scenes for training and testing
    random.seed(seed), np.random.seed(seed)
    global scenes
    if "scenes" not in globals():
        scenes = Scenes(LOW)
    made = []
    for _ in range(CHUNK):
        image, quads, seen = scenes.make()
        made.append((cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])[1], quads, seen))
    path.with_suffix(".tmp").write_bytes(pickle.dumps(made))
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    count, processes = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((1, 14000), (2, 7)))
    OUT.mkdir(exist_ok=True)
    with multiprocessing.Pool(processes) as pool:
        for i, _ in enumerate(pool.imap_unordered(render, range(count // CHUNK)), 1):
            if i % 10 == 0:
                print(f"{i * CHUNK} scenes", flush=True)
