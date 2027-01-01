"""Writes everything the phone page needs into app/data.

Usage: python training/export.py [new]

"new" first makes the newly trained weights the current ones. The ones they replace are
kept as cache/finder-before.pt and cache/matcher-before.pt.
"""
import json
import sys
import uuid
from pathlib import Path

import numpy as np
import torch

from train_finder import Finder
from train_matcher import CACHE, H, W, Matcher

OUT = Path(__file__).resolve().parent.parent / "app" / "data"


def write(model, weights, example, inputs, outputs, axes, name):
    model.load_state_dict(torch.load(CACHE / weights, map_location="cpu"))
    torch.onnx.export(model.eval(), example, str(OUT / name), input_names=[inputs], output_names=[outputs],
                      dynamic_axes=axes, opset_version=17, dynamo=False)
    print(name, f"{(OUT / name).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in ("finder", "matcher") if "new" in sys.argv else ():
        if (CACHE / f"{kind}-new.pt").exists():
            (CACHE / f"{kind}.pt").replace(CACHE / f"{kind}-before.pt")
            (CACHE / f"{kind}-new.pt").replace(CACHE / f"{kind}.pt")
    write(Finder(False), "finder.pt", torch.zeros(1, 3, 672, 384), "image", "cards", {"image": {2: "h", 3: "w"}, "cards": {2: "gh", 3: "gw"}}, "finder.onnx")
    matcher = Matcher(False)
    write(matcher, "matcher.pt", torch.zeros(2, 3, H, W), "card", "vector", {"card": {0: "n"}, "vector": {0: "n"}}, "matcher.onnx")

    faces = json.loads((CACHE / "cards.json").read_text(encoding="utf-8"))
    cards = np.load(CACHE / "cards.npy", mmap_mode="r")
    matcher, vectors = matcher.cuda(), []
    with torch.no_grad():
        for i in range(0, len(cards), 512):
            x = torch.from_numpy(cards[i:i + 512].copy()).cuda().permute(0, 3, 1, 2).flip(1).float() / 255
            vectors.append(matcher(x).cpu().numpy())
    (np.concatenate(vectors) * 127).round().clip(-127, 127).astype(np.int8).tofile(OUT / "index.bin")
    (OUT / "ids.bin").write_bytes(b"".join(uuid.UUID(f["id"]).bytes for f in faces))
    names = sorted({f["name"] for f in faces})
    number = {n: i for i, n in enumerate(names)}
    (OUT / "cards.json").write_text(json.dumps({
        "names": names, "name": [number[f["name"]] for f in faces], "back": [i for i, f in enumerate(faces) if f["face"]],
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for f in sorted(OUT.iterdir()):
        print(f.name, f"{f.stat().st_size / 1e6:.1f} MB")
