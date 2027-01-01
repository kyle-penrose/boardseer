"""The checked pictures from real use, cut up for training.

Pictures marked "hold" are never returned for training. They are the test.
"""
import json
import math
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "training-data"
SHAPE = 384   # the phone shrinks a picture until its short side is about this


def entries(hold):
    """(path, labels, weight) of each checked picture. Shots taken moments apart share their weight."""
    file, found = DATA / "pictures" / "labels.json", []
    if not file.exists():
        return found
    last, group = None, -1
    for name, entry in sorted(json.loads(file.read_text(encoding="utf-8")).items()):
        about = DATA / "about" / f"{name[:-4]}.json"
        when = datetime.fromisoformat(json.loads(about.read_text(encoding="utf-8"))["when"].replace("Z", "+00:00"))
        group += last is None or (when - last).total_seconds() > 15
        last = when
        if entry.get("checked") and bool(entry.get("hold")) == hold:
            found.append((DATA / "pictures" / name, entry, group))
    sizes = np.bincount([g for *_, g in found]) if found else []
    return [(p, e, 1 / math.sqrt(sizes[g])) for p, e, g in found]


class Crops:
    """Random square pieces of real pictures, with the card finder's answers."""

    def __init__(self, size):
        self.size, self.items = size, []
        for path, entry, weight in entries(hold=False):
            image = cv2.imread(str(path))
            k = 3 * SHAPE / min(image.shape[:2])   # keep up to 3 times the detail the phone uses
            self.items.append((cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), k, entry, weight))

    def make(self, targets, stride):
        image, k, entry, _ = random.choices(self.items, [i[3] for i in self.items])[0]
        groups = {g: [np.float32(q) * k for q in entry.get(g, [])] for g in ("not", "unsure")}
        groups["cards"] = [np.float32(c["corners"]) * k for c in entry["cards"]]
        everything = groups["cards"] * 2 + groups["not"] + groups["unsure"]
        h, w = image.shape[:2]
        if everything and random.random() < 0.8:
            middle = random.choice(everything).mean(0)
        else:
            middle = np.float32([random.uniform(0, w), random.uniform(0, h)])
        scale = math.exp(random.uniform(math.log(0.8), math.log(2.2))) / 3
        angle = random.uniform(0, 360) if random.random() < 0.25 else random.gauss(0, 12)
        m = cv2.getRotationMatrix2D(tuple(map(float, middle)), angle, scale)
        m[:, 2] += self.size / 2 - middle + np.random.uniform(-0.35, 0.35, 2) * self.size
        source = cv2.GaussianBlur(image, (0, 0), 0.45 / scale) if scale < 0.7 else image
        piece = cv2.warpAffine(source, m, (self.size, self.size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        within = cv2.warpAffine(np.full((h, w), 255, np.uint8), m, (self.size, self.size), flags=cv2.INTER_NEAREST)
        move = lambda q: q @ m[:, :2].T.astype(np.float32) + m[:, 2].astype(np.float32)
        quads, seen = [move(q) for q in groups["cards"]], []
        frame = np.float32([[0, 0], [self.size, 0], [self.size, self.size], [0, self.size]])
        for q in quads:
            seen.append(cv2.intersectConvexConvex(q, frame)[0] / max(1.0, cv2.contourArea(q)))
        for q in groups["unsure"]:
            quads.append(move(q)), seen.append(0.3)   # partly hidden: no opinion either way
        heat, care, who, kept = targets(np.float32(quads).reshape(-1, 4, 2), np.float32(seen))
        gy, gx = np.mgrid[0:len(heat), 0:len(heat)] + 0.5
        for q in groups["not"]:   # things that fooled it before count for more
            q = move(q)
            c, r = q.mean(0) / stride, max(1.5, math.sqrt(cv2.contourArea(q)) / stride * 0.35)
            care[((gx - c[0]) ** 2 + (gy - c[1]) ** 2 < r * r) & (heat < 0.05) & (care > 0)] = 4
        care[cv2.resize(within, heat.shape, interpolation=cv2.INTER_NEAREST) == 0] = 0
        return piece[..., ::-1].transpose(2, 0, 1).copy(), heat, care, who, kept


def cards(width, height, room=0.2):
    """Real photos of known cards, upright with some surroundings, and their face numbers."""
    photos, faces = [], []
    mx, my = round(width * room), round(height * room)
    for path, entry, _ in entries(hold=False):
        image = cv2.imread(str(path))
        for card in entry["cards"]:
            if "face" not in card or card["fit"] < 0.75:
                continue
            q = np.float32(card["corners"])
            shrink = math.sqrt(cv2.contourArea(q) / (width * height))
            source = cv2.GaussianBlur(image, (0, 0), 0.4 * shrink) if shrink > 1.5 else image
            to = np.float32([[mx, my], [mx + width, my], [mx + width, my + height], [mx, my + height]])
            photos.append(cv2.warpPerspective(source, cv2.getPerspectiveTransform(q, to), (width + 2 * mx, height + 2 * my)))
            faces.append(card["face"])
    return np.stack(photos) if photos else None, faces
