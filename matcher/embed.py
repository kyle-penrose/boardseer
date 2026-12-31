"""Turns card pictures into vectors, and builds the index of every card.

Usage: python matcher/embed.py      writes cache/index.npz

Model: DINOv2-small (Apache 2.0), ONNX build from
https://huggingface.co/onnx-community/dinov2-small saved as cache/model/dinov2-small.onnx
"""
import concurrent.futures as futures
import json
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

from cards import CACHE, load_faces, thumb_path

SIZE = 224


def prepare(image):
    """Squash an upright BGR card to 224x224 and cancel out the colour of the room light."""
    shrink = image.shape[1] > SIZE
    image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    x = image[..., ::-1].astype(np.float32)
    x = (x - x.mean((0, 1))) / (x.std((0, 1)) + 8)
    return x.transpose(2, 0, 1)


def open_model(path=CACHE / "model" / "dinov2-small.onnx", gpu=True):
    options = ort.SessionOptions()
    options.enable_mem_pattern = False  # required by DirectML
    options.log_severity_level = 3
    providers = ["DmlExecutionProvider"] if gpu else []
    return ort.InferenceSession(str(path), options, providers=providers + ["CPUExecutionProvider"])


def embed(model, inputs, batch=64):
    out = []
    for i in range(0, len(inputs), batch):
        v = model.run(None, {"pixel_values": np.stack(inputs[i:i + batch])})[0]
        v = v[:, 0] if v.ndim == 3 else v
        out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    return np.concatenate(out)


def read_thumb(face):
    return cv2.imdecode(np.fromfile(str(thumb_path(face)), np.uint8), cv2.IMREAD_COLOR)


if __name__ == "__main__":
    faces = [f for f in load_faces() if thumb_path(f).exists()]
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(faces)
    faces = faces[:limit]
    model, start, vectors = open_model(), time.time(), []
    with futures.ThreadPoolExecutor(8) as pool:
        for i in range(0, len(faces), 1024):
            chunk = faces[i:i + 1024]
            vectors.append(embed(model, list(pool.map(lambda f: prepare(read_thumb(f)), chunk))))
            print(f"{i + len(chunk)}/{len(faces)}  {time.time() - start:.0f}s", flush=True)
    np.savez(CACHE / "index.npz", vectors=np.concatenate(vectors).astype(np.float32),
             faces=json.dumps([{k: f[k] for k in ("id", "face", "name", "layout", "set")} for f in faces]))
