"""Applies corrections to the drafted labels and marks those pictures as checked.

Usage: python training/review.py fixes.json [sheet folder]

fixes.json: {"<start of a picture's name>": {
    "add": [["Mind Stone", [[x, y] * 4]], ...]   rough corners are enough; no name = null
    "unsure": [[[x, y] * 4], ...]                might be a card, or mostly hidden: ignored in training
    "like": "<start of another picture's name>"  the same scene: carry its "add" and "unsure" over
    "hold": true                                 never train on this one, only test on it
}}
Every picture named there counts as looked at, so any spot still marked "unsure" by
teach.py becomes "not a card", unless it touches a card.
"""
import json
import sys

import check  # noqa: F401

import cv2
import numpy as np
import torch

from teach import LABELS, PICTURES, Namer, draw, overlap


def carry(source, target, spots):
    """Moves corners from one picture to another of the same scene, using what surrounds the cards."""
    points = np.concatenate([np.float32(s) for s in spots])
    low, high = points.min(0), points.max(0)
    room = (high - low).max() * 0.25
    mask = np.zeros(source.shape[:2], np.uint8)
    cv2.rectangle(mask, tuple(map(int, low - room)), tuple(map(int, high + room)), 255, -1)
    sift = cv2.SIFT_create(6000)
    a, da = sift.detectAndCompute(cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), mask)
    b, db = sift.detectAndCompute(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    h, inside = cv2.findHomography(np.float32([a[m.queryIdx].pt for m in good]), np.float32([b[m.trainIdx].pt for m in good]), cv2.RANSAC, 6)
    print(f"   carried over using {int(inside.sum())} of {len(good)} points")
    return [cv2.perspectiveTransform(np.float32(s).reshape(-1, 1, 2), h).reshape(4, 2) for s in spots]


def inside(q, width, height):
    """How much of a card is within the picture."""
    frame = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    return cv2.intersectConvexConvex(np.float32(q), frame)[0] / max(1.0, cv2.contourArea(np.float32(q)))


def main():
    labels, fixes = json.loads(LABELS.read_text(encoding="utf-8")), json.loads(open(sys.argv[1], encoding="utf-8").read())
    full = lambda start: next(n for n in labels if n.startswith(start))
    namer, plain = Namer(), lambda q: [[round(float(x), 1), round(float(y), 1)] for x, y in q]
    for start, fix in fixes.items():
        name = full(start)
        entry, image = labels[name], cv2.imread(str(PICTURES / name))
        add, unsure = fix.get("add", []), fix.get("unsure", [])
        print(name)
        if "like" in fix:
            other = fixes[next(k for k in fixes if full(k) == full(fix["like"]))]
            theirs = other.get("add", []) + [[None, u] for u in other.get("unsure", [])]
            moved = carry(cv2.imread(str(PICTURES / full(fix["like"]))), image, [s for _, s in theirs])
            n = len(other.get("add", []))
            add = add + [[t[0], m] for t, m in zip(theirs[:n], moved)]
            unsure = unsure + moved[n:]
        for title, rough in add:
            if inside(rough, *image.shape[1::-1]) < 0.5:
                unsure = unsure + [rough]
                continue
            fit, lead, exact, face = namer.name(image, rough, title)
            sure = exact is not None and fit > (0.6 if title else 0.85)
            card = {"name": str(namer.titles[face]) if sure else title or "", "corners": plain(exact if sure else rough), "fit": round(float(fit), 3)}
            if sure:
                card["face"] = int(face)
            entry["cards"] = [c for c in entry["cards"] if overlap(c["corners"], card["corners"]) < 0.6] + [card]
            print(f"   {title}: fits {fit:.2f}, lead {lead:.2f} {'' if sure else '<-- kept the rough corners'} {card['name']}")
        ruled_out = [u for u in entry["unsure"] if all(overlap(u, k) < 0.25 for k in [c["corners"] for c in entry["cards"]] + list(unsure))]
        entry.update(unsure=[plain(u) for u in unsure], checked=True, hold=bool(fix.get("hold")))
        entry["not"] = entry["not"] + ruled_out
        if len(sys.argv) > 2:
            cv2.imwrite(f"{sys.argv[2]}/{name}", draw(image, entry))
    LABELS.write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    with torch.no_grad():
        main()
